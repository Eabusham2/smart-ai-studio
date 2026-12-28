"""Owned, isolated llama-server transport for exact Bonsai draft verification.

The user selects both the native executable and the GGUF.  This backend neither
installs a runtime nor downloads/requantizes/replaces a model.  The executable
must carry the build receipt for the pinned, serial-target verifier.  Full-f16
KV, a single slot and a one-row target graph are held fixed in Off and draft
modes.  This conservative exactness path is not a claim of measured speedup.
"""
from __future__ import annotations

import http.client
from contextlib import contextmanager
from functools import partial
import io
import json
import math
import os
from pathlib import Path
import select
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional

from core.context_memory import ContextOverflow
from core.speculative_runtime import (
    EXACTNESS_CONTRACT,
    SpeculativePlan,
    normalize_speculative_mode,
    plan_speculation,
    sha256_file,
    speculative_arguments,
    validate_runtime_receipt,
)


class NativeContextOverflow(ContextOverflow, ValueError):
    """The native tokenizer rejected the request before completion."""


class _CancellableSocketReader(io.RawIOBase):
    """Poll an owned socket below HTTP buffering, including partial lines.

    Windows does not reliably wake a buffered socket read when another thread
    shuts down its socket. Short readiness polls give cancellation a bounded
    observation time without timing out or discarding a partial HTTP/SSE read.
    The duplicate also survives HTTPConnection's Connection:close handling.
    """

    def __init__(self, sock: socket.socket, cancelled: threading.Event):
        super().__init__()
        self._timeout = sock.gettimeout()
        self._socket = sock.dup()
        self._socket.setblocking(False)
        self._cancelled = cancelled

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            if self._cancelled.is_set():
                raise OSError("Native request cancelled")
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Native response read timed out")
            ready, _, _ = select.select([self._socket], [], [],
                                        0.05 if remaining is None else min(0.05, remaining))
            if ready:
                try:
                    return self._socket.recv_into(buffer)
                except (BlockingIOError, InterruptedError):
                    continue

    def close(self) -> None:
        if not self.closed:
            self._socket.close()
        super().close()


class _CancellableResponseSocket:
    def __init__(self, sock: socket.socket, cancelled: threading.Event):
        self.sock = sock
        self.cancelled = cancelled

    def makefile(self, mode: str):
        if mode != "rb":
            raise ValueError("The native response socket supports binary reads only")
        return io.BufferedReader(_CancellableSocketReader(self.sock, self.cancelled))


class _CancellableHTTPResponse(http.client.HTTPResponse):
    def __init__(self, sock, *args, cancelled, **kwargs):
        super().__init__(_CancellableResponseSocket(sock, cancelled), *args, **kwargs)


class _NativeModelProxy:
    def __init__(self, backend: "PrismSpeculativeReasoningBackend"):
        self.backend = backend

    def tokenize(self, raw: bytes, **_kwargs) -> List[int]:
        result = self.backend._request("/tokenize", {"content": raw.decode("utf-8", errors="strict"),
                                                    "add_special": True, "parse_special": True})
        tokens = result.get("tokens")
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise RuntimeError("The native tokenizer returned invalid token IDs")
        return tokens

    def encode(self, text: str, *_args, **_kwargs) -> List[int]:
        return self.tokenize(text.encode("utf-8"))

    def n_ctx(self) -> int:
        return self.backend.n_ctx


class PrismSpeculativeReasoningBackend:
    """Text-only native backend; generation and cancellation own one sidecar.

    Initialization is model-free.  ``preflight`` reads local checksums and a
    small receipt; ``load_model`` is the sole method which starts inference.
    Existing Python/MLX backends are never silently switched to this runtime.
    """

    supports_learning_modes = True

    runtime = "prism_speculative"
    supports_entropy = False

    def __init__(
        self, model_path: str, server_path: str, *, mode: str = "auto",
        draft_model_path: Optional[str] = None, runtime_source_dir: Optional[str] = None,
        runtime_receipt_path: Optional[str] = None, n_ctx: int = 32768,
        n_gpu_layers: int = -1, n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None, max_draft_tokens: Optional[int] = None,
        mmproj_path: Optional[str] = None, adapter_root: Optional[str] = None,
        sampling_defaults: Optional[Dict[str, Any]] = None, training_base_model_id=None, legacy_adapter_path=None, **_kwargs,
    ):
        self.model_path = str(Path(model_path).expanduser().absolute())
        self.server_path = str(Path(server_path).expanduser().absolute())
        self.draft_model_path = str(Path(draft_model_path).expanduser().absolute()) if draft_model_path else None
        self.runtime_source_dir = runtime_source_dir
        self.runtime_receipt_path = runtime_receipt_path
        self.mode = normalize_speculative_mode(mode)
        self.max_draft_tokens = max_draft_tokens
        self.n_ctx = int(n_ctx)
        if self.n_ctx <= 0:
            raise ValueError("Context must be positive; the runtime will not silently resize it")
        # The awake caller can supply its selected total context budget and
        # pass an output upper bound. Only then do we compute the exact remaining
        # output allowance here, using this same server's tokenizer.
        self.context_budget_tokens: Optional[int] = None
        self.n_gpu_layers = int(n_gpu_layers)
        self._native_loading_args = []
        self.n_threads = n_threads
        self.n_threads_batch = n_threads_batch
        self.mmproj_path = mmproj_path
        from config.paths import get_portable_data_dir
        self.training_base_model_id = str(training_base_model_id or "").strip()
        self.memory_limit_gb = _kwargs.get("memory_limit_gb")
        self.adapter_root = str(adapter_root or os.getenv("SMARTAI_GGUF_ADAPTER_ROOT") or
                                Path(get_portable_data_dir()) / "gguf_lora" / Path(self.model_path).name)
        self._learning_lock = threading.RLock()
        self._candidate_deployment = None
        self._lora_api_verified = False
        self.legacy_adapter_path = legacy_adapter_path
        self.adapter_path = ""
        self.adapters: Dict[str, Any] = {}
        self.model = None
        self.tokenizer = None
        self.chat_handler = None
        self.is_loaded = False
        self.is_gguf_available = True
        self.last_error = ""
        self.memory_placement: Dict[str, Any] = {}
        self.auto_speed_result: Dict[str, Any] = {}
        self._process: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._io_lock = threading.RLock()
        self._runtime_model_lock = self._io_lock
        self._state_lock = threading.Lock()
        self._active_connection: Optional[http.client.HTTPConnection] = None
        self._active_socket: Optional[socket.socket] = None
        self._cancelled = threading.Event()
        self._plan: Optional[SpeculativePlan] = None
        self._runtime_receipt: Dict[str, Any] = {}
        self._last_timings: Dict[str, Any] = {}
        self.last_generation: Dict[str, Any] = {}
        self.last_branch_usage: Optional[Dict[str, int]] = None
        # Match the ordinary llama-cpp-python completion defaults used by the
        # GGUF backend.  The selected temperature/top_p override these per call.
        self.sampling_defaults: Dict[str, Any] = {
            "top_k": 40, "min_p": 0.05, "typical_p": 1.0,
            "repeat_penalty": 1.1, "repeat_last_n": 64,
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
            "samplers": ["penalties", "top_k", "typ_p", "top_p", "min_p", "temperature"],
        }
        if sampling_defaults:
            allowed = set(self.sampling_defaults) | {"seed"}
            unknown = set(sampling_defaults) - allowed
            if unknown:
                raise ValueError("Unsupported sampling defaults: " + ", ".join(sorted(unknown)))
            self.sampling_defaults.update(sampling_defaults)

    def preflight(self, cancelled: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
        """Validate bytes and ownership without loading a model or starting a process."""
        if self.mmproj_path:
            raise ValueError("The exact native speculative path is text-only; retain the standard Prism backend for media")
        receipt = validate_runtime_receipt(self.server_path, self.runtime_receipt_path, cancelled)
        target_hash = sha256_file(self.model_path, cancelled)
        draft_hash = sha256_file(self.draft_model_path, cancelled) if self.draft_model_path else None
        plan = plan_speculation(self.mode, target_sha256=target_hash, draft_sha256=draft_hash,
                                max_draft_tokens=self.max_draft_tokens)
        self._runtime_receipt = receipt
        self._plan = plan
        from core.native_model_loading import probe_native_unmapped_args
        self._native_loading_args = probe_native_unmapped_args(self.server_path, self._runtime_env(), self.n_gpu_layers, cancelled=cancelled)
        return {"status": "ready", "plan": plan.as_dict(), "model_loaded": False,
                "message": "Local artifacts and native verifier receipt match; model output and speed have not been measured."}

    def _build_command(self, port: int) -> List[str]:
        if self._plan is None:
            raise RuntimeError("Run preflight before constructing a native command")
        command = [
            self.server_path, "-m", self.model_path,
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(self.n_ctx), "-np", "1", "-b", "512", "-ub", "512",
            "-ngl", str(self.n_gpu_layers),
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--no-context-shift", "--no-warmup",
        ]
        for flag, value in (("-t", self.n_threads), ("-tb", self.n_threads_batch)):
            if value is not None:
                if int(value) < 1:
                    raise ValueError("Native thread counts must be positive")
                command += [flag, str(int(value))]
        if self.adapter_path:
            command += ["--lora", self.adapter_path]
        command += speculative_arguments(self._plan, self.draft_model_path)
        return command + self._native_loading_args

    def _runtime_env(self) -> Dict[str, str]:
        # llama-server accepts many argument environment variables.  An ambient
        # draft, quantized cache, RoPE override or remote model must not override
        # our selected target and strict verification configuration.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("LLAMA_ARG_", "SMARTAI_EXACT_"))}
        directory = str(Path(self.server_path).parent)
        library_key = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if os.sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[library_key] = os.pathsep.join([directory, env.get(library_key, "")])
        return env

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _external_cancelled(cancelled: Optional[Callable[[], bool]]) -> bool:
        try:
            return bool(cancelled and cancelled())
        except Exception:
            return True

    @contextmanager
    def _monitor_cancellation(self, cancelled):
        stopped = threading.Event()
        watcher = None
        if cancelled is not None:
            def watch():
                while not stopped.is_set():
                    if self._external_cancelled(cancelled):
                        self.cancel_generation()
                        return
                    stopped.wait(0.05)
            watcher = threading.Thread(target=watch, name="prism-native-cancel", daemon=True)
            watcher.start()
        try:
            yield
        finally:
            stopped.set()
            if watcher is not None:
                watcher.join(timeout=1.0)

    def load_model(self, cancelled: Optional[Callable[[], bool]] = None) -> bool:
        with self._learning_lock:
            return self._load_locked(cancelled)

    def _load_locked(self, cancelled):
        self.unload_model()
        self.last_error = ""
        if self._external_cancelled(cancelled):
            self.last_error = "Native model loading cancelled"
            return False
        self._cancelled.clear()
        with self._monitor_cancellation(cancelled):
            return self._load_selected_model(cancelled)

    def _load_selected_model(self, cancelled) -> bool:
        try:
            def cancelled_now():
                return self._cancelled.is_set() or self._external_cancelled(cancelled)
            self.preflight(cancelled=cancelled_now)
            if self.training_base_model_id:
                from core.native_context_learning import select_deployment
                self.adapter_path = select_deployment(
                    self, self.model_path, self.adapter_root, "gguf", Path(self.adapter_root) / "adapter.gguf",
                ) or ""
            if cancelled_now():
                raise RuntimeError("Native model loading cancelled")
            self._start_verified_server(cancelled_now)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.unload_model()
            return False

    def _start_verified_server(self, cancelled_now, *, startup_timeout=180.0):
        """Start one already-verified target. Caller owns cleanup and cancellation."""
        port = self._free_port()
        command = self._build_command(port)
        environment = self._runtime_env()
        if cancelled_now():
            raise RuntimeError("Native model loading cancelled")
        self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         env=environment)
        self._port = port
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline and not cancelled_now():
            if self._process.poll() is not None:
                raise RuntimeError(f"The native server exited before becoming ready (code {self._process.poll()})")
            try:
                result = self._request("/health", timeout=1.0)
                if result.get("status") != "ok":
                    raise RuntimeError("The native server is still loading")
                if cancelled_now():
                    raise RuntimeError("Native model loading cancelled")
                if self.training_base_model_id:
                    self._lora_api_verified = self._verify_served_adapter()
                self.model = self.tokenizer = _NativeModelProxy(self)
                self.is_loaded = True
                return True
            except (OSError, RuntimeError, http.client.HTTPException):
                self._cancelled.wait(0.1)
        raise RuntimeError("Native server startup was cancelled or timed out")

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        if self._port is None or self._cancelled.is_set():
            raise RuntimeError("The native server is stopped or the request was cancelled")
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        connection.response_class = partial(_CancellableHTTPResponse, cancelled=self._cancelled)
        with self._state_lock:
            if self._cancelled.is_set():
                raise RuntimeError("Native request cancelled")
            self._active_connection = connection
        return connection

    def _close_connection(self, connection: http.client.HTTPConnection) -> None:
        with self._state_lock:
            if self._active_connection is connection:
                self._active_connection = None
                self._active_socket = None
        connection.close()

    def _remember_socket(self, connection: http.client.HTTPConnection) -> None:
        # HTTPConnection transfers ownership of a Connection: close socket to
        # HTTPResponse, setting connection.sock to None. Retain its reference
        # before getresponse so cancellation can still interrupt response I/O.
        with self._state_lock:
            if self._active_connection is connection:
                self._active_socket = connection.sock
        if self._cancelled.is_set():
            self.cancel_generation()
            raise RuntimeError("Native request cancelled")

    def _child_http_headers(self):
        return {}

    def _request(self, path: str, payload: Optional[Dict[str, Any]] = None,
                 timeout: float = 120.0) -> Dict[str, Any]:
        with self._io_lock:
            connection = self._connect(timeout)
            response = None
            try:
                raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") if payload is not None else None
                connection.request("POST" if payload is not None else "GET", path, body=raw,
                                   headers={"Content-Type": "application/json", **self._child_http_headers()})
                self._remember_socket(connection)
                response = connection.getresponse()
                body = response.read(16 * 1024 * 1024 + 1)
                if len(body) > 16 * 1024 * 1024:
                    raise RuntimeError("Native JSON response exceeds the allowed size")
                if response.status != 200:
                    raise RuntimeError(f"Native server HTTP {response.status}: {body[:1024].decode('utf-8', errors='replace')}")
                data = json.loads(body)
                if path == "/lora-adapters" and isinstance(data, list):
                    return {"adapters": data}
                if not isinstance(data, dict) or "error" in data:
                    raise RuntimeError("Invalid native JSON response: " + str(data)[:1024])
                return data
            finally:
                if response is not None:
                    response.close()
                self._close_connection(connection)

    def _completion_payload(self, prompt: str, max_tokens: int, temperature: float,
                            top_p: float, **overrides) -> Dict[str, Any]:
        if not isinstance(prompt, str):
            raise ValueError("The raw native prompt must be text")
        if not math.isfinite(float(temperature)) or float(temperature) < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        if not math.isfinite(float(top_p)) or not 0 <= float(top_p) <= 1:
            raise ValueError("top_p must lie between 0 and 1")
        if int(max_tokens) <= 0:
            raise ValueError("Maximum output tokens must be positive")
        # Never shrink or truncate the user's request to make a draft fit.
        payload = dict(self.sampling_defaults)
        payload.update({"prompt": prompt, "n_predict": int(max_tokens),
                        "temperature": float(temperature), "top_p": float(top_p),
                        "stream": True, "cache_prompt": False,
                        "return_tokens": True, "timings_per_token": True,
                        "stop": ["<|im_end|>", "</s>", "\nuser", "\nHuman:"]})
        allowed = set(self.sampling_defaults) | {"seed", "stop"}
        if set(overrides) - allowed:
            raise ValueError("Unsupported native sampling override")
        payload.update(overrides)
        return payload

    def stream_generate_tokens(self, prompt: str, max_tokens: int = 1536,
                               temperature: float = 0.75, top_p: float = 0.92,
                               image_bytes: Optional[bytes] = None,
                               cancelled: Optional[Callable[[], bool]] = None,
                               stop_at_tool_boundary: bool = False,
                               **sampling) -> Generator[str, None, None]:
        if image_bytes is not None:
            raise RuntimeError("This native speculative adapter does not accept images")
        if not self.is_loaded:
            raise RuntimeError("Load the selected native runtime before generation")
        with self._io_lock, self._monitor_cancellation(cancelled):
            self._last_timings = {}
            self.last_generation = {}
            if self._external_cancelled(cancelled):
                self.cancel_generation()
                self.last_generation = {"status": "cancelled", "usage": None}
                return
            self._cancelled.clear()
            if self._external_cancelled(cancelled):
                self.cancel_generation()
                self.last_generation = {"status": "cancelled", "usage": None}
                return
            payload = self._completion_payload(prompt, max_tokens, temperature, top_p, **sampling)
            # Ask this exact runtime's tokenizer.  Refuse overflow instead of
            # allowing native context shifting or a shorter requested answer.
            try:
                prompt_tokens = len(self.tokenizer.encode(prompt))
            except Exception:
                if self._cancelled.is_set():
                    self.last_generation = {"status": "cancelled", "usage": None}
                    return
                raise
            if self._cancelled.is_set() or self._external_cancelled(cancelled):
                self.cancel_generation()
                self.last_generation = {"status": "cancelled", "usage": None}
                return
            budget = self.context_budget_tokens
            effective_context = min(self.n_ctx, budget) if type(budget) is int and budget > 0 else self.n_ctx
            if prompt_tokens >= effective_context:
                raise NativeContextOverflow("Prompt exhausts the selected context; no prompt was truncated")
            if type(budget) is int and budget > 0:
                payload["n_predict"] = min(int(max_tokens), effective_context - prompt_tokens)
            elif prompt_tokens + int(max_tokens) > effective_context:
                raise NativeContextOverflow("Prompt plus requested output exceeds the selected context; no prompt or output budget was truncated")
            try:
                connection = self._connect(1800.0)
            except RuntimeError:
                if not self._cancelled.is_set():
                    raise
                self.last_generation = {"status": "cancelled", "usage": None}
                return
            from core.generation_metrics import TokenMeter, observe_server_event
            from core.tool_boundary_stop import ToolBoundaryStopper
            meter = TokenMeter(self, "native-speculative", prompt_tokens=prompt_tokens)
            boundary = ToolBoundaryStopper() if stop_at_tool_boundary else None
            completed = False
            response = None
            try:
                connection.request("POST", "/completion",
                                   body=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                                   headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                                            **self._child_http_headers()})
                self._remember_socket(connection)
                response = connection.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"Native server HTTP {response.status}: {response.read(1024).decode('utf-8', errors='replace')}")
                event_data: List[str] = []
                event_bytes = 0
                while not self._cancelled.is_set():
                    raw = response.readline(1024 * 1024 + 1)
                    if len(raw) > 1024 * 1024:
                        raise RuntimeError("Native stream line exceeds the allowed size")
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
                    if line.startswith("data:"):
                        event_data.append(line[5:].lstrip(" "))
                        event_bytes += len(raw)
                        if event_bytes > 4 * 1024 * 1024:
                            raise RuntimeError("Native stream event exceeds the allowed size")
                        continue
                    if line or not event_data:
                        continue
                    body = "\n".join(event_data)
                    event_data.clear()
                    event_bytes = 0
                    if body == "[DONE]":
                        completed = True
                        break
                    item = json.loads(body)
                    if not isinstance(item, dict) or "error" in item:
                        raise RuntimeError("Native generation error: " + str(item)[:1024])
                    content = item.get("content", "")
                    if not isinstance(content, str):
                        raise RuntimeError("Native stream returned invalid text")
                    observe_server_event(meter, item)
                    stopped = False
                    if boundary is not None:
                        offset = len(boundary.text)
                        stopped = boundary.feed(content)
                        content = boundary.text[offset:]
                    if stopped:
                        # The outer tool router can close this generator as
                        # soon as it sees the final delimiter. Publish the
                        # boundary before yielding that piece, not after it.
                        usage = ({"prompt_tokens": prompt_tokens, "completion_tokens": meter.tokens,
                                  "total_tokens": prompt_tokens + meter.tokens}
                                 if type(meter.tokens) is int else None)
                        self.last_generation = {"status": "completed", "usage": usage,
                                                "stop_type": "tool_boundary", "timings": dict(item.get("timings") or {})}
                        completed = True
                    if content:
                        yield content
                    if stopped:
                        break
                    if isinstance(item.get("timings"), dict):
                        self._last_timings = dict(item["timings"])
                    if item.get("stop") is True:
                        self._record_generation(item)
                        completed = True
                        break
                if not completed and not self._cancelled.is_set():
                    raise RuntimeError("Native stream ended without a completion marker")
            except (OSError, http.client.HTTPException) as exc:
                if not self._cancelled.is_set():
                    raise RuntimeError(f"Native stream transport failed: {exc}") from exc
            except RuntimeError:
                if not self._cancelled.is_set():
                    raise
            finally:
                if not completed and self._cancelled.is_set():
                    self.last_generation = {"status": "cancelled", "usage": None}
                if response is not None:
                    response.close()
                self._close_connection(connection)
                meter.finish()

    def generate_branches(self, prompt: str, branch_count: int = 1, max_tokens: int = 1536,
                          temperature: Any = 0.75, top_p: float = 0.92,
                          image_bytes: Optional[bytes] = None,
                          cancelled: Optional[Callable[[], bool]] = None,
                          progress_callback=None,
                          stop_at_tool_boundary: bool = False,
                          **sampling) -> List[str]:
        from core.tool_boundary_stop import ToolBoundaryStopper
        output = []
        usage = []
        self.last_branch_usage = None
        self.last_generation = {}
        requested_count = max(1, int(branch_count))
        for index in range(requested_count):
            if self._external_cancelled(cancelled):
                self.cancel_generation()
                self.last_generation = {"status": "cancelled", "usage": None}
                break
            temp = temperature[index % len(temperature)] if isinstance(temperature, (list, tuple)) else temperature
            detector = ToolBoundaryStopper() if stop_at_tool_boundary else None
            chunks = []
            started = time.perf_counter()
            iterator = self.stream_generate_tokens(
                prompt, max_tokens, float(temp), top_p,
                image_bytes=image_bytes, cancelled=cancelled,
                **({"stop_at_tool_boundary": True} if stop_at_tool_boundary else {}), **sampling
            )
            try:
                for part in iterator:
                    chunks.append(str(part))
                    if progress_callback is not None:
                        progress_callback(index, requested_count,
                                          getattr(self, "last_generation_tokens", None),
                                          time.perf_counter() - started, finished=False)
                    if detector is not None:
                        detector.feed(part)
            finally:
                close = getattr(iterator, "close", None)
                if callable(close):
                    close()
            if self._external_cancelled(cancelled) or self._cancelled.is_set():
                self.last_generation = {"status": "cancelled", "usage": None}
                break
            output.append(detector.text.strip() if detector is not None else "".join(chunks).strip())
            recorded = self.last_generation.get("usage")
            usage.append(recorded)
            tokens = recorded.get("completion_tokens") if isinstance(recorded, dict) else None
            if progress_callback is not None:
                progress_callback(index + 1, requested_count,
                                  tokens if type(tokens) is int else None,
                                  time.perf_counter() - started)
        if (len(output) == requested_count and not self._cancelled.is_set()
                and not self._external_cancelled(cancelled) and usage
                and all(isinstance(item, dict)
                        and all(type(item.get(key)) is int
                                for key in ("prompt_tokens", "completion_tokens"))
                        for item in usage)):
            self.last_branch_usage = {
                key: sum(item[key] for item in usage)
                for key in ("prompt_tokens", "completion_tokens")
            }
            self.last_branch_usage["total_tokens"] = sum(self.last_branch_usage.values())
        return output

    def _record_generation(self, item: Dict[str, Any]) -> None:
        timings = item.get("timings") if isinstance(item.get("timings"), dict) else {}
        prompt_tokens = item.get("tokens_evaluated")
        if type(prompt_tokens) is not int:
            evaluated, cached = timings.get("prompt_n"), timings.get("cache_n", 0)
            prompt_tokens = evaluated + cached if type(evaluated) is int and type(cached) is int else None
        completion_tokens = item.get("tokens_predicted", timings.get("predicted_n"))
        usage = None
        if all(type(value) is int and value >= 0 for value in (prompt_tokens, completion_tokens)):
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                     "total_tokens": prompt_tokens + completion_tokens}
        self.last_generation = {"status": "completed", "usage": usage, "timings": dict(timings),
                                "stop_type": item.get("stop_type"), "source": "native_runtime"}

    def owned_process_ids(self) -> List[int]:
        process = self._process
        if process is None or process.poll() is not None:
            return []
        pid = getattr(process, "pid", None)
        return [pid] if type(pid) is int and pid > 0 else []

    def count_tokens(self, messages: List[Dict[str, str]]) -> int:
        if self.tokenizer is None:
            raise RuntimeError("Native token counting requires the selected server")
        return len(self.tokenizer.encode("\n".join(str(message.get("content", "")) for message in messages or [])))

    def cancel_generation(self) -> None:
        self._cancelled.set()
        with self._state_lock:
            connection = self._active_connection
            active_socket = self._active_socket
        if connection is not None:
            # Interrupt a blocked readline/getresponse before waiting for the
            # request lock.  Closing the generator alone cannot interrupt I/O.
            sock = active_socket or connection.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            # The request thread owns response/connection cleanup. Closing its
            # BufferedReader here can wait for that thread's read lock; the
            # polling reader instead observes the event and closes in finally.

    def unload_model(self) -> None:
        with self._learning_lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        self.cancel_generation()
        self._lora_api_verified = False
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)
        # If termination fails, preserve the process handle so callers can retry.
        self._process = None
        self._port = None
        self.is_loaded = False
        self.model = None
        self.tokenizer = None

    def configure_speculation(self, mode: str = "none", max_draft_tokens: Optional[int] = None,
                              draft_model_path: Optional[str] = None) -> Dict[str, Any]:
        selected = normalize_speculative_mode(mode)
        if self.is_loaded:
            return {"status": "reload_required", "message": "Reload this native runtime to change its draft configuration."}
        self.mode = selected
        self.max_draft_tokens = max_draft_tokens
        self.draft_model_path = str(Path(draft_model_path).expanduser().absolute()) if draft_model_path else None
        self._plan = None
        return {"status": "configured", "requested_mode": selected, "model_loaded": False}

    def get_speculative_telemetry(self) -> Dict[str, Any]:
        timings = self.last_generation.get("timings", {}) if self.last_generation.get("status") == "completed" else {}
        proposed = timings.get("draft_n")
        accepted = timings.get("draft_n_accepted")
        valid = type(proposed) is int and type(accepted) is int and 0 <= accepted <= proposed
        measured_tps = timings.get("predicted_per_second")
        if type(measured_tps) not in (int, float) or not math.isfinite(measured_tps) or measured_tps <= 0:
            measured_tps = None
        return {
            "mode": self._plan.active_mode if self.is_loaded and self._plan else "none",
            "requested_mode": self.mode, "runtime_contract": EXACTNESS_CONTRACT,
            "status": "active" if self.is_loaded else "not_loaded",
            "draft_tokens_proposed": proposed if valid else None,
            "draft_tokens_accepted": accepted if valid else None,
            "acceptance_rate_percent": (100.0 * accepted / proposed) if valid and proposed else None,
            "speedup": None, "output_equivalence_measured": False,
            "decode_tokens_per_second": measured_tps,
            "message": "One-row target verification preserves target sampling; draft speedup and hardware parity are unmeasured.",
        }

    def configure_auto_speed(self, *args, **kwargs) -> Dict[str, Any]:
        del args, kwargs
        return {"status": "unsupported", "settings": {},
                "message": "The exact native verifier keeps one-row target execution fixed; automatic batch tuning is disabled."}

    def calculate_token_entropy(self, prompt: str) -> float:
        del prompt
        raise RuntimeError("This native runtime does not expose full-vocabulary entropy")

    def supports_media_input(self, kind: str) -> bool:
        del kind
        return False

    def _verify_served_adapter(self):
        """Bind learning support to this server's real registered adapter API."""
        try:
            rows = self._request("/lora-adapters", timeout=5).get("adapters")
        except (OSError, RuntimeError, http.client.HTTPException):
            if self.adapter_path:
                raise ValueError("The native target cannot confirm that its candidate LoRA is active")
            return False
        if not self.adapter_path:
            return rows == []
        if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                or str(Path(rows[0].get("path") or "").resolve()) != str(Path(self.adapter_path).resolve())
                or type(rows[0].get("scale")) not in (int, float) or rows[0]["scale"] != 1.0):
            raise ValueError("The native target did not confirm the exact selected adapter at unit scale")
        return True

    def training_ready(self) -> bool:
        if not (self.is_loaded and self.training_base_model_id and self._plan and self._lora_api_verified):
            return False
        from core.gguf_lora_trainer import GGUFLoRATrainer
        trainer = GGUFLoRATrainer(model_path=self.model_path, base_model_id=self.training_base_model_id,
                                  adapter_root=self.adapter_root, memory_limit_gb=self.memory_limit_gb)
        if getattr(self, "learning_implementation", None) == "hybrid":
            return trainer.can_prepare(hybrid=True)
        return trainer.can_prepare()

    def can_train(self) -> bool:
        return self.training_ready()

    def train_mini_batch(self, adapters=None, data=None, **kwargs):
        from core.engines.gguf_engine import GGUFReasoningBackend
        with self._learning_lock, self._io_lock:
            if not self.training_ready():
                raise RuntimeError("The pinned native base is immutable. A declared training lineage, "
                                   "working LoRA trainer and verified native adapter API are required.")
            return GGUFReasoningBackend.train_mini_batch(self, adapters, data, **kwargs)

    def _verify_training_parent(self, trainer):
        from core.training_lineage import verify_parent
        def tokens(text):
            return self._request("/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"]
        return verify_parent(self, trainer, self.model_path, tokens, Path(self.adapter_root) / "learned_memory")

    def score_learning_probe(self, prompt, completion):
        from core.native_context_learning import score_server_probe
        with self._io_lock:
            return score_server_probe(self, prompt, completion)
