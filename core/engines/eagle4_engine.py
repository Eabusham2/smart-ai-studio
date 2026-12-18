"""Opt-in client for an existing, verified loopback EAGLE-4 SGLang server.

This does not install an engine, download weights, start processes, or claim a
native MLX/GGUF implementation. Server chat token IDs are submitted unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from copy import deepcopy
import http.client
import io
import json
import math
import select
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from core.eagle4_config import Eagle4Config, probe_eagle4
from core.generation_metrics import TokenMeter, valid_count


class Eagle4Prompt(str):
    """Rendered text retaining the exact server-owned chat-template token IDs."""
    def __new__(cls, text, token_ids, identity):
        value = super().__new__(cls, text)
        value._eagle4_token_ids = tuple(token_ids)
        value._eagle4_identity = identity
        value._smartai_formatted_chat = True
        return value


class _Cancellation:
    def __init__(self, event, predicate=None):
        self.event, self.predicate = event, predicate

    def is_set(self):
        return self.event.is_set() or bool(self.predicate and self.predicate())


class _SocketReader(io.RawIOBase):
    """Cancellable socket reads, including partial SSE lines and TLS records."""
    def __init__(self, sock, cancelled):
        super().__init__()
        self.sock, self.cancelled = sock, cancelled
        self.timeout = sock.gettimeout()
        sock.setblocking(False)

    def readable(self):
        return True

    def readinto(self, buffer):
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        write = False
        while True:
            if self.cancelled.is_set():
                raise InterruptedError("EAGLE-4 request cancelled")
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("EAGLE-4 response timed out")
            wait = .05 if remaining is None else min(.05, remaining)
            pending = isinstance(self.sock, ssl.SSLSocket) and self.sock.pending() > 0
            readable, writable, _ = select.select([] if write else [self.sock], [self.sock] if write else [], [],
                                                 0 if pending else wait)
            if not (pending or readable or writable):
                continue
            try:
                return self.sock.recv_into(buffer)
            except ssl.SSLWantWriteError:
                write = True
            except (BlockingIOError, InterruptedError, ssl.SSLWantReadError):
                write = False


class _ResponseSocket:
    def __init__(self, sock, cancelled):
        self.sock, self.cancelled = sock, cancelled

    def makefile(self, mode):
        if mode != "rb":
            raise ValueError("Binary response reads only")
        return io.BufferedReader(_SocketReader(self.sock, self.cancelled))


class _Response(http.client.HTTPResponse):
    def __init__(self, sock, *args, cancelled, **kwargs):
        super().__init__(_ResponseSocket(sock, cancelled), *args, **kwargs)

    def begin(self):
        super().begin()
        # One request per connection. Keep its socket alive until our finally,
        # even for Connection:close; this also preserves the TLS socket object.
        self.will_close = False


class _ServerTokenizer:
    chat_template = "server-owned EAGLE-4 target template"

    def __init__(self, owner):
        self.owner = owner

    def encode(self, prompt, *args, **kwargs):
        if args or set(kwargs) - {"add_special_tokens"}:
            raise ValueError("Unsupported EAGLE-4 tokenizer option")
        return self.owner._prompt_ids(prompt, add_special_tokens=kwargs.get("add_special_tokens", False))

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                            tools=None, enable_thinking=None, **kwargs):
        if kwargs:
            raise ValueError("Unsupported EAGLE-4 template option")
        return self.owner.format_messages(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt,
                                          tools=tools, enable_thinking=enable_thinking)

    def decode(self, token_ids, *, skip_special_tokens=False, **kwargs):
        if kwargs:
            raise ValueError("Unsupported EAGLE-4 detokenizer option")
        return self.owner._detokenize(token_ids, skip_special_tokens=skip_special_tokens)


class Eagle4ReasoningBackend:
    runtime = "eagle4"
    supports_entropy = False
    supports_learning_modes = False
    can_train = False
    sampling_defaults = {"top_k": -1, "min_p": 0.0, "repeat_penalty": 1.0,
                         "presence_penalty": 0.0, "frequency_penalty": 0.0}

    def __init__(self, config: Eagle4Config, *, api_key="", timeout=30.0, n_ctx=32768):
        if not isinstance(config, Eagle4Config):
            raise TypeError("Pass a validated Eagle4Config")
        if not isinstance(api_key, str) or any(ord(c) < 32 or ord(c) == 127 for c in api_key):
            raise ValueError("Invalid EAGLE-4 API key")
        if type(n_ctx) is not int or n_ctx <= 0:
            raise ValueError("EAGLE-4 context must be a positive integer")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("EAGLE-4 timeout must be positive and finite")
        self.config, self._api_key, self.timeout = config, api_key, float(timeout)
        self.n_ctx = self.context_tokens = n_ctx
        self.context_budget_tokens = None
        self.is_loaded = False
        self.model = self.tokenizer = None
        self.last_error = ""
        self.last_generation = {}
        self.last_generation_tokens = self.last_tok_per_sec = None
        self.memory_placement = {"location": "external_loopback_server", "owned": False}
        self._served_model = ""
        self._identity = (config.base_url, config.target_model, config.draft_model)
        self._runtime_model_lock = threading.RLock()
        self._request_cancelled = threading.Event()

    def _verify(self):
        result = probe_eagle4(self.config, timeout=min(self.timeout, 3), api_key=self._api_key)
        if not result.available:
            raise RuntimeError(result.reason)
        self._served_model = result.served_model or self.config.target_model
        limit = getattr(result, "context_limit", None)
        if type(limit) is int and limit > 0:
            self.n_ctx = min(self.n_ctx, limit)

    @contextmanager
    def _response(self, path, payload=None, *, cancelled=None, stream=False):
        # http.client neither consults environment proxy settings nor follows
        # redirects. Eagle4Config restricts this origin to literal loopback.
        parsed = urlsplit(self.config.base_url)
        cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = cls(parsed.hostname, parsed.port, timeout=min(self.timeout, 5))
        cancelled = cancelled or _Cancellation(self._request_cancelled)
        conn.response_class = partial(_Response, cancelled=cancelled)
        response = None
        try:
            if cancelled.is_set():
                raise InterruptedError("EAGLE-4 request cancelled")
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
            if self._api_key:
                headers["Authorization"] = "Bearer " + self._api_key
            body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            conn.request("GET" if body is None else "POST", path, body, headers)
            conn.sock.settimeout(self.timeout)
            response = conn.getresponse()
            if response.status != 200:
                # Never echo server bodies, credentials, or private prompts.
                raise RuntimeError(f"EAGLE-4 server returned HTTP {response.status} for {path}")
            expected = "text/event-stream" if stream else "application/json"
            if response.headers.get_content_type() != expected:
                raise RuntimeError(f"EAGLE-4 server did not return {expected}")
            yield response
        finally:
            if response is not None:
                response.close()
            conn.close()

    def _request(self, path, payload=None, *, cancelled=None):
        with self._response(path, payload, cancelled=cancelled or getattr(self, "_active_cancel", None)) as response:
            raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise RuntimeError("EAGLE-4 JSON response exceeds 16 MiB")
        value = json.loads(raw)
        if not isinstance(value, dict) or "error" in value:
            raise RuntimeError("Invalid EAGLE-4 JSON response")
        return value

    def _tokenize(self, payload):
        data = self._request("/tokenize", {"model": self._served_model, **payload})
        tokens = data.get("tokens")
        if (not isinstance(tokens, list) or not tokens or not all(valid_count(t) for t in tokens)
                or not valid_count(data.get("count")) or data["count"] != len(tokens)):
            raise RuntimeError("EAGLE-4 tokenizer returned invalid token IDs")
        maximum = data.get("max_model_len")
        if not valid_count(maximum) or maximum <= 0:
            raise RuntimeError("EAGLE-4 tokenizer did not report its context limit")
        self.n_ctx = min(self.n_ctx, maximum)
        return tokens

    def _detokenize(self, token_ids, *, skip_special_tokens=False):
        if not isinstance(token_ids, (tuple, list)) or not all(valid_count(t) for t in token_ids):
            raise ValueError("Invalid EAGLE-4 token IDs")
        result = self._request("/detokenize", {"model": self._served_model, "tokens": list(token_ids),
                                              "skip_special_tokens": bool(skip_special_tokens)})
        if not isinstance(result.get("text"), str):
            raise RuntimeError("EAGLE-4 detokenizer returned invalid text")
        return result["text"]

    def _prompt_ids(self, prompt, *, add_special_tokens=False):
        if isinstance(prompt, Eagle4Prompt):
            if prompt._eagle4_identity != self._identity:
                raise ValueError("The EAGLE-4 prompt belongs to another server or model")
            return list(prompt._eagle4_token_ids)
        if not isinstance(prompt, str):
            raise TypeError("EAGLE-4 requires text or a server-formatted prompt")
        return self._tokenize({"prompt": prompt, "add_special_tokens": bool(add_special_tokens)})

    @staticmethod
    def _messages(messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("EAGLE-4 requires a nonempty conversation")
        result, system = [], []
        for original in messages:
            if not isinstance(original, dict) or original.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
                raise ValueError("Invalid EAGLE-4 message role")
            message = deepcopy(original)
            content = message.get("content")
            if isinstance(content, list):
                if not all(isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str) for x in content):
                    raise ValueError("The EAGLE-4 adapter accepts text-only messages")
                content = "".join(x["text"] for x in content)
            if content is None and message["role"] == "assistant" and message.get("tool_calls"):
                content = ""
            if not isinstance(content, str):
                raise ValueError("Invalid EAGLE-4 message content")
            message["content"] = content
            if message["role"] in {"system", "developer"}:
                system.append(content)
                continue
            if "tool_calls" in message:
                calls = message["tool_calls"]
                if not isinstance(calls, list):
                    raise ValueError("Invalid EAGLE-4 tool call list")
                for call in calls:
                    if (not isinstance(call, dict) or not isinstance(call.get("function"), dict)
                            or not isinstance(call["function"].get("name"), str)):
                        raise ValueError("Invalid EAGLE-4 tool call")
                    function = call["function"]
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except ValueError:
                            raise ValueError("EAGLE-4 tool arguments must be a JSON object") from None
                    if not isinstance(arguments, dict):
                        raise ValueError("EAGLE-4 tool arguments must be a JSON object")
                    function["arguments"] = arguments
            result.append(message)
        # Qwen3.8's official template requires a single leading system turn.
        # Match Studio's existing API normalization without mutating caller data.
        if system:
            result.insert(0, {"role": "system", "content": "\n\n".join(system)})
        if not any(m["role"] == "user" for m in result):
            raise ValueError("EAGLE-4 chat requires a user turn")
        if result[-1]["role"] == "assistant":
            raise ValueError("EAGLE-4 chat assistant-prefill is unsupported; it must not be relabeled as a user turn")
        return result

    def format_messages(self, messages, *, tokenize=False, add_generation_prompt=True, tools=None, enable_thinking=None):
        with self._runtime_model_lock:
            if not self.is_loaded:
                raise RuntimeError("Connect to EAGLE-4 before formatting a conversation")
            if add_generation_prompt is not True:
                raise ValueError("The pinned EAGLE-4 server only supports adding a chat generation prompt")
            messages = self._messages(messages)
            self._request_cancelled.clear()
            self._verify()  # Validate the live model before sending any conversation.
            payload = {"messages": messages, "add_generation_prompt": bool(add_generation_prompt),
                       "add_special_tokens": False}
            if tools:
                payload["tools"] = tools
            if enable_thinking is not None:
                payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
            tokens = self._tokenize(payload)
            if tokenize:
                return tokens
            return Eagle4Prompt(self._detokenize(tokens), tokens, self._identity)

    def prepare_chat_prompt(self, messages):
        return self.format_messages(messages)

    def wrap_prompt(self, prompt, max_tokens=None, api_request=True):
        value = Eagle4Prompt(str(prompt), self._prompt_ids(prompt), self._identity)
        value._smartai_api_max_tokens = max_tokens
        value._smartai_api_request = bool(api_request)
        return value

    def api_prompt_count(self, prompt, speedups=None):
        return len(self._prompt_ids(prompt))

    def count_tokens(self, messages):
        return len(self.format_messages(messages, tokenize=True))

    def load_model(self, progress=None, cancelled=None, context_tokens=None):
        with self._runtime_model_lock:
            self.unload_model()
            self._request_cancelled.clear()
            self.last_error = ""
            try:
                if cancelled and cancelled():
                    raise InterruptedError("EAGLE-4 connection cancelled")
                if context_tokens is not None:
                    if type(context_tokens) is not int or context_tokens <= 0:
                        raise ValueError("EAGLE-4 context must be positive")
                    self.n_ctx = self.context_tokens = context_tokens
                if progress:
                    progress("Checking the selected EAGLE-4 SGLang server")
                self._verify()
                # Probe real server tokenization without using private history or
                # generating text. Missing endpoints must not imply availability.
                tokens = self._tokenize({"messages": [{"role": "user", "content": "x"}],
                                         "add_generation_prompt": True, "add_special_tokens": False})
                self._detokenize(tokens)
                if cancelled and cancelled():
                    raise InterruptedError("EAGLE-4 connection cancelled")
                self.model = self
                self.tokenizer = _ServerTokenizer(self)
                self.is_loaded = True
                return True
            except Exception as exc:
                self.last_error = str(exc).replace(self._api_key, "[redacted]") if self._api_key else str(exc)
                self.model = self.tokenizer = None
                self.is_loaded = False
                return False

    def cancel_current_request(self):
        self._request_cancelled.set()

    cancel_generation = cancel_current_request

    def unload_model(self):
        self.cancel_current_request()
        with self._runtime_model_lock:
            self.model = self.tokenizer = None
            self.is_loaded = False
            self._served_model = ""

    def training_ready(self):
        return False

    def _payload(self, prompt, max_tokens, temperature, top_p, sampling):
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
            raise ValueError("EAGLE-4 max_tokens must be nonnegative or None")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("EAGLE-4 temperature must be finite and nonnegative")
        if type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("EAGLE-4 top_p must be in (0, 1]")
        allowed = set(self.sampling_defaults) | {"seed", "stop"}
        if set(sampling) - allowed:
            raise ValueError("Unsupported EAGLE-4 sampling option: " + ", ".join(sorted(set(sampling) - allowed)))
        payload = {"model": self._served_model, "max_tokens": max_tokens, "temperature": temperature,
                   "top_p": top_p, "stream": True, "stream_options": {"include_usage": True},
                   "skip_special_tokens": False}
        for name, value in sampling.items():
            if name in {"top_k", "seed"}:
                if type(value) is not int or (name == "top_k" and value < -1):
                    raise ValueError(f"Invalid EAGLE-4 sampling {name}")
                payload[name] = (-1 if name == "top_k" and value == 0 else value)
            elif name == "stop":
                if not (isinstance(value, str) or isinstance(value, list) and all(isinstance(s, str) for s in value)):
                    raise ValueError("Invalid EAGLE-4 sampling stop")
                payload[name] = value
            else:
                bounds = {"min_p": (0, 1), "repeat_penalty": (.01, 10),
                          "presence_penalty": (-2, 2), "frequency_penalty": (-2, 2)}
                lo, hi = bounds[name]
                if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                    raise ValueError(f"Invalid EAGLE-4 sampling {name}")
                payload["repetition_penalty" if name == "repeat_penalty" else name] = value
        tokens = self._prompt_ids(prompt)
        context = self.n_ctx
        if type(self.context_budget_tokens) is int and self.context_budget_tokens > 0:
            context = min(context, self.context_budget_tokens)
        maximum = context - len(tokens) if max_tokens in (None, 0) else max_tokens
        if maximum <= 0 or len(tokens) + maximum > context:
            raise ValueError("EAGLE-4 request exceeds the selected context; no prompt or output was truncated")
        payload["max_tokens"] = maximum
        payload["prompt"] = tokens
        return payload

    @staticmethod
    def _events(response):
        data, size = [], 0
        while True:
            raw = response.readline(1024 * 1024 + 1)
            if not raw:
                raise RuntimeError("EAGLE-4 stream ended without a completion marker")
            if len(raw) > 1024 * 1024:
                raise RuntimeError("EAGLE-4 SSE line exceeds 1 MiB")
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                size += len(raw)
                if size > 4 * 1024 * 1024:
                    raise RuntimeError("EAGLE-4 SSE event exceeds 4 MiB")
                data.append(line[5:].removeprefix(" "))
            elif not line and data:
                yield "\n".join(data)
                data, size = [], 0

    def stream_generate_tokens(self, prompt, max_tokens=1536, temperature=.65, top_p=.92,
                               image_bytes=None, cancelled=None, stop_at_tool_boundary=False, **sampling):
        if image_bytes is not None:
            raise ValueError("The EAGLE-4 adapter is text-only")
        with self._runtime_model_lock:
            if not self.is_loaded:
                raise RuntimeError("Connect to the selected EAGLE-4 server before generation")
            self._request_cancelled.clear()
            cancel = _Cancellation(self._request_cancelled, cancelled)
            self._active_cancel = cancel
            self.last_generation = {"status": "running", "usage": None}
            self.last_generation_tokens = self.last_tok_per_sec = None
            self.last_prompt_token_count = self.last_generation_seconds = None
            self.last_generation_metrics = {}
            meter = None
            try:
                if cancel.is_set():
                    return
                self._verify()
                payload = self._payload(prompt, max_tokens, temperature, top_p, sampling)
                if cancel.is_set():
                    return
                meter = TokenMeter(self, "eagle4-server", prompt_tokens=len(payload["prompt"]))
                from core.tool_boundary_stop import ToolBoundaryStopper
                stopper = ToolBoundaryStopper() if stop_at_tool_boundary else None
                usage, finish = None, None
                with self._response("/v1/completions", payload, cancelled=cancel, stream=True) as response:
                    for frame in self._events(response):
                        if cancel.is_set():
                            return
                        if frame == "[DONE]":
                            if finish is None:
                                raise RuntimeError("EAGLE-4 completed without a finish reason")
                            self.last_generation = {"status": "completed", "usage": usage, "stop_type": finish}
                            return
                        event = json.loads(frame)
                        if not isinstance(event, dict) or "error" in event:
                            raise RuntimeError("EAGLE-4 server rejected generation")
                        if event.get("model") != self._served_model or event.get("object") != "text_completion":
                            raise RuntimeError("EAGLE-4 stream changed model identity or completion type")
                        if event.get("usage") is not None:
                            value = event["usage"]
                            if (not isinstance(value, dict) or not all(valid_count(value.get(k)) for k in
                                    ("prompt_tokens", "completion_tokens", "total_tokens"))
                                    or value["prompt_tokens"] != len(payload["prompt"])
                                    or value["total_tokens"] != value["prompt_tokens"] + value["completion_tokens"]):
                                raise RuntimeError("EAGLE-4 server returned inconsistent token usage")
                            usage = {k: value[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
                            meter.observe(count=usage["completion_tokens"])
                        choices = event.get("choices")
                        if choices == [] and finish is not None and event.get("usage") is not None:
                            continue
                        if (finish is not None or not isinstance(choices, list) or len(choices) != 1
                                or not isinstance(choices[0], dict)):
                            raise RuntimeError("Invalid EAGLE-4 completion choices")
                        choice = choices[0]
                        piece, reason = choice.get("text"), choice.get("finish_reason")
                        if (type(choice.get("index")) is not int or choice["index"] != 0
                                or not isinstance(piece, str) or "finish_reason" not in choice
                                or reason not in (None, "stop", "length")):
                            raise RuntimeError("Invalid EAGLE-4 completion chunk")
                        if reason is not None:
                            finish = reason
                        if piece:
                            meter.observe(text=True)
                        stopped = False
                        if stopper:
                            offset = len(stopper.text)
                            stopped = stopper.feed(piece)
                            piece = stopper.text[offset:]
                        if piece:
                            yield piece
                        if stopped:
                            self.last_generation = {"status": "completed", "usage": None, "stop_type": "tool_boundary"}
                            return
            except Exception:
                if not cancel.is_set():
                    self.last_generation = {"status": "failed", "usage": None}
                    raise
            finally:
                if cancel.is_set() or self.last_generation.get("status") == "running":
                    self.last_generation = {"status": "cancelled", "usage": None}
                self._active_cancel = None
                if meter:
                    meter.finish()

    def generate_branches(self, prompt, branch_count=1, max_tokens=1536, temperature=.65, top_p=.92, **kwargs):
        if branch_count != 1:
            raise RuntimeError("EAGLE-4 Best Work branches are not supported")
        if isinstance(temperature, (list, tuple)):
            if len(temperature) != 1:
                raise ValueError("EAGLE-4 expects one temperature")
            temperature = temperature[0]
        return ["".join(self.stream_generate_tokens(prompt, max_tokens, temperature, top_p, **kwargs))]
