"""Opt-in text and image inference on a user-started, single-model llama.cpp server.

The pinned stock build and TernaryNet fork expose the real chat tokenizer at
/v1/chat/completions/input_tokens, including image tokens. The server owns its
template, weights, and acceleration flags; this adapter owns no process.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
import io
import ipaddress
import json
import math
import os
import re
import socket
import stat
import threading
from urllib.parse import urlsplit

from core.context_memory import ContextOverflow
from core.generation_metrics import TokenMeter
from core.tool_boundary_stop import ToolBoundaryStopper

_CHAT = "/v1/chat/completions"
_COUNT = _CHAT + "/input_tokens"
_MAX_IMAGE = 10 * 1024 * 1024
_MAX_BODY = 16 * 1024 * 1024
_MAX_JSON = 2 * 1024 * 1024
_MAX_EVENT = 1024 * 1024
_MAX_STREAM = 64 * 1024 * 1024
_MODEL_ID = re.compile(r"[A-Za-z0-9_.+-]{1,255}")
_GGUF_NAME = re.compile(r"[A-Za-z0-9_.+-]{1,250}\.gguf")


class Qwen4ServerError(RuntimeError):
    """The selected user-managed Qwen4 server could not serve the request."""


class _Cancelled(Qwen4ServerError):
    pass


def _origin(url):
    try:
        if (not isinstance(url, str) or not url or len(url) > 256 or "?" in url or "#" in url
                or any(ord(char) <= 32 or ord(char) >= 127 for char in url)):
            raise ValueError
        parsed = urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or parsed.username is not None
                or parsed.password is not None or parsed.path not in {"", "/", "/v1", "/v1/"}
                or not parsed.hostname or "%" in parsed.hostname):
            raise ValueError
        host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        address = ipaddress.ip_address(host)
        if not address.is_loopback or parsed.port == 0:
            raise ValueError
        return parsed.scheme, str(address), parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        raise ValueError("Qwen4 requires a literal loopback HTTP(S) server URL with no credentials.") from None


@dataclass(frozen=True)
class Qwen4ServerConfig:
    base_url: str
    checkpoint_filename: str
    model_id: str = ""
    projector_filename: str = ""
    lora_filename: str = ""

    def __post_init__(self):
        scheme, host, port = _origin(self.base_url)
        authority = f"[{host}]" if ":" in host else host
        object.__setattr__(self, "base_url", f"{scheme}://{authority}:{port}")
        if not isinstance(self.checkpoint_filename, str) or not _GGUF_NAME.fullmatch(self.checkpoint_filename):
            raise ValueError("Qwen4 requires the exact preset checkpoint GGUF filename.")
        if not isinstance(self.projector_filename, str) or (
            self.projector_filename and not _GGUF_NAME.fullmatch(self.projector_filename)
        ):
            raise ValueError("Qwen4 requires a valid preset projector GGUF filename.")
        if not isinstance(self.lora_filename, str) or (self.lora_filename and not _GGUF_NAME.fullmatch(self.lora_filename)):
            raise ValueError("Qwen4 requires a valid preset LoRA GGUF filename.")
        model = self.model_id if self.model_id != "" else self.checkpoint_filename
        if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
            raise ValueError("Qwen4 requires an exact server model alias.")
        object.__setattr__(self, "model_id", model)


def _json(value, shape=dict):
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError
            result[key] = item
        return result

    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError
        return result

    try:
        result = json.loads(value, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    except (ValueError, UnicodeError, RecursionError):
        raise Qwen4ServerError("Qwen4 returned malformed JSON.") from None
    if not isinstance(result, shape):
        raise Qwen4ServerError("Qwen4 returned the wrong JSON response type.")
    return result


def _cancelled(check):
    if check is None:
        return False
    try:
        return bool(check())
    except Exception:
        return True


class _Request:
    def __init__(self, origin, key, cancelled):
        scheme, host, port = origin
        # http.client uses the given socket address directly, not proxy environment
        # variables. It never follows redirects or disables HTTPS certificates.
        connection = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        self.connection = connection(host, port, timeout=5)
        self.key = key
        self.cancelled = cancelled
        self.stopped = threading.Event()
        self.wire = None

    def cancel(self):
        self.stopped.set()
        if self.wire is not None:
            try:
                self.wire.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check(self):
        if self.stopped.is_set() or _cancelled(self.cancelled):
            raise _Cancelled("Qwen4 request cancelled.")

    @contextmanager
    def response(self, path, payload=None, *, stream=False):
        self.check()
        body = None if payload is None else json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if body is not None and len(body) > _MAX_BODY:
            raise Qwen4ServerError("Qwen4 request exceeds the local request size limit.")
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        response = None
        try:
            if self.connection.sock is None:
                self.connection.connect()
            # Retain it even when HTTPConnection detaches a compatible
            # Connection: close response; cancellation must still break a read.
            self.wire = self.connection.sock
            self.check()
            self.wire.settimeout(900 if stream else (90 if path == _COUNT else 5))
            self.connection.request("GET" if body is None else "POST", path, body=body, headers=headers)
            response = self.connection.getresponse()
            self.check()
            if response.status != 200:
                # Server error bodies may repeat private requests, filenames or
                # credentials. Never include those bodies in a user-visible error.
                raise Qwen4ServerError(f"Qwen4 server rejected {path} (HTTP {response.status}).")
            expected = headers["Accept"]
            if response.getheader("Content-Type", "").partition(";")[0].strip().lower() != expected:
                raise Qwen4ServerError(f"Qwen4 did not return {expected} for {path}.")
            yield response
            self.check()
        except (OSError, http.client.HTTPException):
            self.check()
            raise Qwen4ServerError("Connection to the configured Qwen4 server failed or timed out.") from None
        finally:
            if response is not None:
                response.close()

    def json(self, path, payload=None, *, shape=dict):
        with self.response(path, payload) as response:
            raw = response.read(_MAX_JSON + 1)
            self.check()
            if len(raw) > _MAX_JSON:
                raise Qwen4ServerError("The Qwen4 server returned an oversized response.")
            return _json(raw, shape)

    def events(self, response):
        parts, size, total = [], 0, 0
        while True:
            self.check()
            raw = response.readline(_MAX_EVENT + 1)
            self.check()
            if not raw:
                raise Qwen4ServerError("The Qwen4 stream ended before its completion marker.")
            total += len(raw)
            if len(raw) > _MAX_EVENT or total > _MAX_STREAM:
                raise Qwen4ServerError("The Qwen4 stream exceeded its response size limit.")
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeError:
                raise Qwen4ServerError("The Qwen4 stream contained invalid UTF-8.") from None
            if not line and parts:
                data = "\n".join(parts)
                if data == "[DONE]":
                    return
                yield _json(data)
                parts, size = [], 0
            elif line.startswith("data:"):
                size += len(raw)
                if size > _MAX_EVENT:
                    raise Qwen4ServerError("The Qwen4 stream contained an oversized event.")
                parts.append(line[5:].removeprefix(" "))


def _messages(messages):
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("Qwen4 needs a nonempty structured conversation.")
    tools_error = "Qwen4 server presets do not expose structured tools."
    system_parts, turns = [], []
    for item in messages:
        if not isinstance(item, dict):
            raise ValueError("Each Qwen4 turn must be a structured message.")
        role, content = item.get("role"), item.get("content")
        if item.get("tool_calls") or item.get("function_call") or role in ("function", "tool"):
            raise ValueError(tools_error)
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Qwen4 does not support this message role.")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") == "text"
                       and isinstance(part.get("text"), str) for part in content):
                raise ValueError("Qwen4 accepts text here; attach local images using the image chip.")
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise ValueError("Qwen4 message content must be text.")
        if role in ("system", "developer"):
            system_parts.append(content)
        else:
            entry = {"role": role, "content": content}
            if role == "assistant" and isinstance(item.get("reasoning_content"), str):
                entry["reasoning_content"] = item["reasoning_content"]
            turns.append(entry)
    if system_parts:
        turns.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return turns


class Qwen4ChatPrompt(str):
    """Keep chat roles intact when Studio passes a string-compatible prompt."""

    def __new__(cls, messages, enable_thinking=None):
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("Qwen4 enable_thinking must be true or false.")
        value = super().__new__(cls, json.dumps(_messages(messages), ensure_ascii=False, separators=(",", ":")))
        value.enable_thinking = enable_thinking
        value._smartai_formatted_chat = True
        return value

    @property
    def messages(self):
        return json.loads(str(self))

    def __reduce__(self):
        return type(self), (self.messages, self.enable_thinking), self.__dict__


def _basename(path):
    if not isinstance(path, str) or len(path) > 8192:
        return None
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _image_data(path):
    from PIL import Image, ImageOps

    try:
        filename = os.fspath(path)
        if not isinstance(filename, str) or "://" in filename or filename.startswith(("//", "\\\\")):
            raise ValueError
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(filename, flags), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_IMAGE:
                raise ValueError
            raw = source.read(_MAX_IMAGE + 1)
        if not 0 < len(raw) <= _MAX_IMAGE:
            raise ValueError
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 25_000_000 or max(image.size) > 8192 or image.n_frames != 1:
                raise ValueError
            jpeg = image.format == "JPEG"
            # Decode and re-encode only the approved image pixels: never send a
            # file path, EXIF metadata, a remote URL or image parser side data.
            image.load()
            clean = ImageOps.exif_transpose(image).convert("RGB" if jpeg else "RGBA")
            clean.info.clear()
            output = io.BytesIO()
            if jpeg:
                clean.save(output, "JPEG", quality=95)
            else:
                # Stock llama.cpp needs external ffmpeg for WebP; PNG needs none.
                clean.save(output, "PNG")
            if output.tell() > _MAX_IMAGE:
                raise ValueError
    except (OSError, TypeError, ValueError, Image.DecompressionBombError):
        raise Qwen4ServerError("Attach one valid local JPEG, PNG, or WebP image under 10 MiB and 25 MP.") from None
    mime = "image/jpeg" if jpeg else "image/png"
    return "data:" + mime + ";base64," + base64.b64encode(output.getvalue()).decode("ascii")


class Qwen4ServerReasoningBackend:
    runtime = "qwen4_server"
    can_train = supports_learning_modes = supports_entropy = False
    token_count_kind = "server_exact_chat"
    learning_unavailable_reason = "The user-managed Qwen4 server is inference-only."

    def __init__(self, config, *, api_key="", context_tokens=32768):
        if not isinstance(config, Qwen4ServerConfig):
            raise TypeError("Qwen4 requires a validated Qwen4ServerConfig.")
        if not isinstance(api_key, str) or len(api_key) > 4096 or any(not 33 <= ord(c) <= 126 for c in api_key):
            raise ValueError("Qwen4 server authentication key is invalid.")
        self.config = config
        self.model_id = config.model_id
        self._origin = _origin(config.base_url)
        self._key = api_key
        self.context_budget_tokens = self._context(context_tokens)
        self.n_ctx = self.context_budget_tokens
        self.is_loaded = False
        self.model = self.tokenizer = self.processor = None
        self.last_error = ""
        self.last_generation = {}
        self.last_usage = {}
        self._vision_ready = False
        self.projector_path_verified = False
        self._lock = threading.RLock()
        self._active_lock = threading.Lock()
        self._active = None

    @staticmethod
    def _context(value):
        if type(value) is not int or not 1 < value <= 10_000_000:
            raise ValueError("Qwen4 context must be a positive token capacity.")
        return value

    @contextmanager
    def _session(self, cancelled=None):
        with self._lock:
            active = _Request(self._origin, self._key, cancelled)
            stop = threading.Event()

            def monitor():
                while not stop.wait(0.05):
                    if _cancelled(cancelled):
                        active.cancel()
                        return

            watcher = None
            with self._active_lock:
                self._active = active
            try:
                active.check()
                if cancelled is not None:
                    watcher = threading.Thread(target=monitor, name="qwen4-cancel", daemon=True)
                    watcher.start()
                yield active
            finally:
                stop.set()
                active.cancel()
                active.connection.close()
                with self._active_lock:
                    if self._active is active:
                        self._active = None
                if watcher is not None:
                    watcher.join(timeout=0.2)

    def cancel_current_request(self):
        with self._active_lock:
            active = self._active
        if active is None:
            return False
        active.cancel()
        return True

    cancel_generation = cancel_current_request

    def _verify(self, session, *, image=False):
        self._vision_ready = self.projector_path_verified = False
        props = session.json("/props")
        if _basename(props.get("model_path")) != self.config.checkpoint_filename:
            raise Qwen4ServerError("The Qwen4 server is not serving this preset's exact checkpoint filename.")
        if props.get("model_alias") != self.model_id:
            raise Qwen4ServerError("The Qwen4 server alias does not match the selected preset.")
        if props.get("is_sleeping") is True:
            raise Qwen4ServerError("The configured Qwen4 server model is sleeping. Start or wake it first.")
        generation = props.get("default_generation_settings")
        try:
            slot_context = self._context(generation.get("n_ctx") if isinstance(generation, dict) else None)
        except ValueError:
            raise Qwen4ServerError("The Qwen4 server did not report a valid loaded context.") from None
        listing = session.json("/v1/models").get("data")
        if (not isinstance(listing, list) or len(listing) != 1 or not isinstance(listing[0], dict)
                or listing[0].get("id") != self.model_id or listing[0].get("object") != "model"
                or listing[0].get("owned_by") != "llamacpp"):
            raise Qwen4ServerError("The llama.cpp model list does not confirm the selected Qwen4 preset.")
        metadata = listing[0].get("meta")
        if isinstance(metadata, dict) and "n_ctx" in metadata and (
            type(metadata["n_ctx"]) is not int or metadata["n_ctx"] != slot_context
        ):
            raise Qwen4ServerError("The Qwen4 server disagrees about its loaded context.")
        self._verify_lora(session)
        self.n_ctx = min(self._context(self.context_budget_tokens), slot_context)
        modalities = props.get("modalities")
        projector_fields = [props[key] for key in ("mmproj_path", "projector_path") if key in props]
        expected = self.config.projector_filename
        if expected and isinstance(modalities, dict) and modalities.get("vision") is True:
            # Stock and the pinned fork report image capability, but not the
            # projector path. The preset specifies the user's required file.
            # If a compatible server does disclose it, an observed mismatch is
            # definitive and image requests must fail closed.
            self.projector_path_verified = bool(projector_fields) and all(
                _basename(path) == expected for path in projector_fields
            )
            self._vision_ready = not projector_fields or self.projector_path_verified
        if image and not self._vision_ready:
            raise Qwen4ServerError("Qwen4 image input needs the preset's matching projector and live vision support.")
        return self.n_ctx

    def _verify_lora(self, session):
        # Both pinned servers expose the active scale and file path without
        # changing the global state. A loaded but disabled asset is not active.
        rows = session.json("/lora-adapters", shape=list)
        active, ids = [], set()
        for row in rows:
            if not isinstance(row, dict):
                raise Qwen4ServerError("The Qwen4 server returned invalid LoRA metadata.")
            identity, scale = row.get("id"), row.get("scale")
            if (type(identity) is not int or identity < 0 or identity in ids
                    or type(scale) not in (int, float) or not -100 <= scale <= 100):
                raise Qwen4ServerError("The Qwen4 server returned invalid LoRA metadata.")
            ids.add(identity)
            if scale != 0:
                active.append(row)
        expected = self.config.lora_filename
        if not expected and active:
            raise Qwen4ServerError("The selected Qwen4 checkpoint must run without an active LoRA.")
        if expected and (len(active) != 1 or _basename(active[0].get("path")) != expected
                         or active[0].get("scale") != 1 or active[0].get("alora_invocation_tokens")
                         or active[0].get("alora_invocation_string") or active[0].get("prompt_prefix")):
            raise Qwen4ServerError("The Qwen4 server must report the exact preset LoRA active at scale 1.")

    def _count(self, session, body):
        counted = session.json(_COUNT, body)
        value = counted.get("input_tokens")
        if counted.get("object") != "response.input_tokens" or type(value) is not int or value <= 0:
            raise Qwen4ServerError("The Qwen4 runtime did not provide an exact chat input token count.")
        return value

    def load_model(self, progress=None, cancelled=None, context_tokens=None):
        self.unload_model()
        with self._lock:
            self.last_error = ""
            if context_tokens is not None:
                self.context_budget_tokens = self._context(context_tokens)
            try:
                if progress is not None:
                    progress("Checking the selected user-managed Qwen4 server…")
                with self._session(cancelled) as session:
                    self._verify(session)
                    # Use public synthetic data once; no private prompt or
                    # generation before identity and the exact tokenizer work.
                    self._count(session, self._body("x"))
                    session.check()
                self.is_loaded = True
                self.model = self
                return True
            except Qwen4ServerError as exc:
                self._vision_ready = self.projector_path_verified = False
                self.last_error = str(exc)
                return False

    def unload_model(self):
        self.cancel_current_request()
        with self._lock:
            self.is_loaded = False
            self.model = None
            self._vision_ready = self.projector_path_verified = False
            self.last_usage = {}
            self.last_generation = {}

    def training_ready(self):
        return False

    @property
    def input_modalities(self):
        return {"text", "image"} if self.supports_media_input("image") else {"text"}

    def supports_media_input(self, kind):
        return str(kind or "").lower() == "image" and self.is_loaded and self._vision_ready

    @staticmethod
    def prepare_chat_prompt(messages):
        return Qwen4ChatPrompt(messages)

    def format_messages(self, messages, *, tokenize=False, add_generation_prompt=True,
                        tools=None, enable_thinking=None):
        if tools:
            raise ValueError("Qwen4 server presets do not expose structured tools.")
        if not add_generation_prompt:
            raise ValueError("Qwen4 supports only server-owned chat generation formatting.")
        if tokenize:
            raise ValueError("Qwen4's chat endpoint exposes exact counts, not the token ID sequence.")
        return Qwen4ChatPrompt(messages, enable_thinking)

    @staticmethod
    def _prompt(prompt):
        if isinstance(prompt, Qwen4ChatPrompt):
            return prompt
        if isinstance(prompt, (list, tuple)):
            return Qwen4ChatPrompt(prompt)
        if not isinstance(prompt, str) or getattr(prompt, "_smartai_formatted_chat", False):
            raise ValueError("Qwen4 expects a raw text prompt or its structured chat messages.")
        return Qwen4ChatPrompt([{"role": "user", "content": prompt}])

    def wrap_prompt(self, prompt, max_tokens=None, api_request=True):
        prompt = self._prompt(prompt)
        wrapped = Qwen4ChatPrompt(prompt.messages, prompt.enable_thinking)
        wrapped._smartai_api_max_tokens = max_tokens
        wrapped._smartai_api_request = bool(api_request)
        return wrapped

    def _body(self, prompt):
        prompt = self._prompt(prompt)
        body = {"model": self.model_id, "messages": prompt.messages, "reasoning_format": "deepseek"}
        if prompt.enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": prompt.enable_thinking}
        return body

    def api_prompt_count(self, prompt, speedups=None):
        with self._session() as session:
            if not self.is_loaded:
                raise Qwen4ServerError("Load the selected Qwen4 server preset first.")
            self._verify(session)
            return self._count(session, self._body(prompt))

    def count_tokens(self, messages):
        if not messages:
            return 0
        if isinstance(messages, (list, tuple)) and len(messages) == 1 and isinstance(messages[0], dict):
            nested = messages[0].get("content")
            if isinstance(nested, Qwen4ChatPrompt):
                messages = nested
        return self.api_prompt_count(messages)

    @staticmethod
    def _sampling(temperature, top_p, options):
        def real(name, value, low, high=None):
            try:
                valid = (type(value) in (int, float) and math.isfinite(value)
                         and value >= low and (high is None or value <= high))
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"Invalid Qwen4 sampling value: {name}.")
            return float(value)

        sampling = {"temperature": real("temperature", temperature, 0), "top_p": real("top_p", top_p, 0, 1)}
        for name, value in options.items():
            if name in {"top_k", "seed"} and type(value) is int and -1 <= value < 2**32:
                sampling[name] = value
            elif name == "min_p":
                sampling[name] = real(name, value, 0, 1)
            elif name == "repeat_penalty":
                sampling[name] = real(name, value, 0.00001)
            elif name in {"presence_penalty", "frequency_penalty"}:
                sampling[name] = real(name, value, -2, 2)
            elif name == "stop" and isinstance(value, (list, tuple)) and all(
                isinstance(item, str) and item for item in value
            ):
                sampling[name] = list(value)
            else:
                raise ValueError("Unsupported or invalid Qwen4 sampling option.")
        return sampling

    @staticmethod
    def _usage(data, prompt_count):
        keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        if (not isinstance(data, dict) or any(type(data.get(key)) is not int or data[key] < 0 for key in keys)
                or data["prompt_tokens"] != prompt_count
                or data["total_tokens"] != data["prompt_tokens"] + data["completion_tokens"]):
            raise Qwen4ServerError("Qwen4 returned inconsistent token usage.")
        return {key: data[key] for key in keys}

    def _decode(self, body, maximum, sampling, cancelled, *, image=False):
        if maximum is not None and (type(maximum) is not int or maximum < 0):
            raise ValueError("Qwen4 max_tokens must be a nonnegative integer.")
        with self._lock:
            self.last_error = ""
            self.last_usage = {}
            self.last_generation = {"status": "streaming", "model": self.model_id}
            meter = TokenMeter(self, source=self.runtime)
            try:
                with self._session(cancelled) as session:
                    if not self.is_loaded:
                        raise Qwen4ServerError("Load the selected Qwen4 server preset first.")
                    self._verify(session, image=image)
                    body = body() if image else body
                    prompt_count = self._count(session, body)
                    # Revalidate after tokenization before any actual inference,
                    # including on a service that closed/replaced its socket.
                    context = self._verify(session, image=image)
                    remaining = context - prompt_count
                    if remaining <= 0 or (maximum and maximum > remaining):
                        raise ContextOverflow("Qwen4 input and requested output exceed the loaded context; no messages were truncated.")
                    meter.observe(prompt_tokens=prompt_count, prompt_from_inputs=True)
                    limit = maximum or remaining
                    payload = dict(body, **sampling, max_tokens=limit, stream=True,
                                   stream_options={"include_usage": True})
                    reason, completion_id = None, None
                    with session.response(_CHAT, payload, stream=True) as response:
                        for event in session.events(response):
                            if "error" in event:
                                raise Qwen4ServerError("Qwen4 server returned a generation error.")
                            if event.get("model") != self.model_id or event.get("object") != "chat.completion.chunk":
                                raise Qwen4ServerError("Qwen4 streamed a different model or response type.")
                            stream_id = event.get("id")
                            if not isinstance(stream_id, str) or not stream_id or (
                                completion_id is not None and stream_id != completion_id
                            ):
                                raise Qwen4ServerError("Qwen4 streamed an inconsistent completion identity.")
                            completion_id = stream_id
                            choices = event.get("choices")
                            if not isinstance(choices, list) or len(choices) > 1:
                                raise Qwen4ServerError("Qwen4 returned invalid stream choices.")
                            if event.get("usage") is not None:
                                self.last_usage = self._usage(event["usage"], prompt_count)
                                if self.last_usage["completion_tokens"] > limit:
                                    raise Qwen4ServerError("Qwen4 exceeded the requested output token budget.")
                                meter.observe(count=self.last_usage["completion_tokens"])
                            timings = event.get("timings")
                            if isinstance(timings, dict):
                                meter.observe(rate=timings.get("predicted_per_second"))
                            for choice in choices:
                                if (reason is not None or not isinstance(choice, dict)
                                        or type(choice.get("index")) is not int or choice["index"] != 0
                                        or not isinstance(choice.get("delta"), dict)):
                                    raise Qwen4ServerError("Qwen4 returned an invalid text delta.")
                                delta = choice["delta"]
                                if delta.get("tool_calls") or delta.get("function_call"):
                                    raise Qwen4ServerError("Qwen4 returned tools to a no-tools request.")
                                for kind, key in (("reasoning", "reasoning_content"), ("text", "content")):
                                    part = delta.get(key)
                                    if part is not None and not isinstance(part, str):
                                        raise Qwen4ServerError("Qwen4 returned a non-text delta.")
                                    if part:
                                        meter.observe(text=True)
                                        yield kind, part
                                reason = choice.get("finish_reason")
                                if reason is not None and reason not in ("stop", "length"):
                                    raise Qwen4ServerError("Qwen4 returned an unsupported finish reason.")
                    if reason is None:
                        raise Qwen4ServerError("Qwen4 ended its stream without a finish event.")
                self.last_generation.update(status="completed", finish_reason=reason, usage=dict(self.last_usage))
            except _Cancelled:
                self.last_generation["status"] = "cancelled"
            except GeneratorExit:
                self.last_generation["status"] = "cancelled"
                raise
            except (Qwen4ServerError, ContextOverflow) as exc:
                self.last_error = str(exc)
                self.last_generation.update(status="error", error=self.last_error)
                raise
            finally:
                meter.finish()

    def _text_pieces(self, stream, stop_at_tool_boundary=False):
        thinking = False
        boundary = ToolBoundaryStopper() if stop_at_tool_boundary else None
        hit = False
        try:
            for kind, part in stream:
                prefix = ""
                if kind == "reasoning" and not thinking:
                    thinking, prefix = True, "<think>"
                elif kind == "text" and thinking:
                    thinking, prefix = False, "</think>"
                part = prefix + part
                if boundary is not None:
                    offset = len(boundary.text)
                    hit = boundary.feed(part)
                    part = boundary.text[offset:]
                if part:
                    yield part
                if hit:
                    break
            if thinking and not hit:
                yield "</think>"
        finally:
            stream.close()
            if hit:
                self.last_generation.update(status="completed", finish_reason="tool_boundary")

    def stream_generate_tokens(self, prompt, max_tokens=0, temperature=0.65, top_p=0.92,
                               image_bytes=None, cancelled=None, stop_at_tool_boundary=False, **sampling):
        if image_bytes is not None:
            raise ValueError("Qwen4 image input must come from the local image chip.")
        api_max = getattr(prompt, "_smartai_api_max_tokens", None)
        if api_max is not None:
            if type(api_max) is not int or api_max <= 0:
                raise ValueError("Qwen4 API max_tokens must be positive.")
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
                raise ValueError("Qwen4 max_tokens must be a nonnegative integer.")
            max_tokens = min(api_max, max_tokens) if max_tokens else api_max
        body = self._body(prompt)
        options = self._sampling(temperature, top_p, sampling)
        yield from self._text_pieces(self._decode(body, max_tokens, options, cancelled), stop_at_tool_boundary)

    def _image_body(self, path, kind, prompt):
        if not self.supports_media_input(kind):
            raise Qwen4ServerError("Qwen4 image input needs the preset's matching projector and live vision support.")
        if not isinstance(prompt, str):
            raise ValueError("Qwen4 image prompt must be text.")
        # Defer opening the selected image until the active model, LoRA, and
        # projector support have all been checked again for this request.
        def body():
            return {"model": self.model_id, "reasoning_format": "deepseek",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": _image_data(path)}},
                        {"type": "text", "text": prompt or "Describe this image."},
                    ]}]}

        return body

    def stream_review_media_input(self, path, kind, prompt="", *, cancelled=None):
        body = self._image_body(path, kind, prompt)
        yield from self._text_pieces(self._decode(body, 0, self._sampling(.65, .92, {}), cancelled, image=True))

    def review_media_input(self, path, kind, prompt="", *, cancelled=None):
        with self._lock:
            try:
                body = self._image_body(path, kind, prompt)
                answer, thoughts = [], []
                for phase, piece in self._decode(body, 0, self._sampling(.65, .92, {}), cancelled, image=True):
                    (thoughts if phase == "reasoning" else answer).append(piece)
                if self.last_generation.get("status") == "cancelled":
                    raise _Cancelled("Qwen4 image review cancelled.")
                text = "".join(answer)
                if not text.strip():
                    raise Qwen4ServerError("Qwen4 finished without an image answer.")
                return {"perception_available": True, "review": text, "description": text,
                        "reasoning": "".join(thoughts), "input_tokens": self.last_prompt_token_count,
                        "completion_tokens": self.last_generation_tokens}
            except (Qwen4ServerError, ContextOverflow, ValueError) as exc:
                return {"perception_available": False, "reason": str(exc)}
