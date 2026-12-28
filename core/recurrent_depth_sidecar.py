"""Run Pro depth on the selected sidecar's exact checkpoint with a layer-aware engine."""
from __future__ import annotations

from contextlib import closing, contextmanager
import gc
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

from core.generation_metrics import TokenMeter, observe_mlx_response
from core.recurrent_depth import UnsupportedRecurrenceError
from core.tool_boundary_stop import ToolBoundaryStopper


class _MLXCheckpoint:
    """A temporary inference-only MLX-LM decoder for TensorFold's local snapshot."""

    runtime = "mlx_lm"
    input_modalities = {"text"}
    supports_entropy = False
    can_train = False

    def __init__(self, snapshot, tokenizer, context, stage_cancelled, lifetime, request):
        self.model_path = str(snapshot)
        self.tokenizer = tokenizer
        self.model = self.decoder_tokenizer = None
        self.is_loaded = False
        self.n_ctx = self.context_budget_tokens = context
        self._stage_cancelled = stage_cancelled
        self._lifetime = lifetime
        self._request = request
        self.speed_memory_limit_gb = None
        self.last_generation = {}
        self.last_branch_usage = {}

    def load(self, mlx_lm):
        import mlx.core as mx
        from core.mlx_memory_guard import memory_headroom
        headroom = memory_headroom(mx=mx, max_process_gb=self.speed_memory_limit_gb)
        weights = sum(path.stat().st_size for path in Path(self.model_path).glob("model*.safetensors"))
        if self.speed_memory_limit_gb and (headroom.usable_bytes is None or weights > headroom.usable_bytes):
            raise MemoryError("The original packed weights exceed the remaining MLX memory allowance.")
        self.model, self.decoder_tokenizer = mlx_lm.load(
            self.model_path, model_config={"model_file": None}, tokenizer_config={"trust_remote_code": False, "local_files_only": True})
        self.is_loaded = True

    def close(self):
        self.model = self.decoder_tokenizer = None
        self.is_loaded = False
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()

    def unload_model(self):
        # Stop promptly from another thread. The stage owner releases MLX
        # arrays after outstanding model dispatches return.
        self._lifetime.set()
        self.is_loaded = False

    def cancel_current_request(self):
        self._request.set()
        return True

    cancel_generation = cancel_current_request

    def owned_process_ids(self):
        return []  # Native MLX runs inside the monitored Studio process.

    def _ids(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError("The TensorFold checkpoint accepts a rendered text prompt.")
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        if ids != list(self.decoder_tokenizer.encode(prompt, add_special_tokens=False)):
            raise ValueError("The MLX decoder and TensorFold checkpoint tokenizer disagree on the prompt IDs.")
        if not ids:
            raise ValueError("The MLX checkpoint requires at least one prompt token.")
        return ids

    def api_prompt_count(self, prompt, speedups=None):
        return len(self._ids(prompt))

    def count_tokens(self, messages):
        if isinstance(messages, str):
            return self.api_prompt_count(messages)
        return self.api_prompt_count("\n".join(str(m.get("content", "")) for m in messages or []))

    def _cancelled(self, local):
        return self._stage_cancelled() or bool(local and local())

    def stream_generate_tokens(self, prompt, max_tokens=1536, temperature=.65, top_p=.92,
                               stop_at_tool_boundary=False, cancelled=None):
        import mlx_lm
        import mlx.core as mx
        from core.mlx_memory_guard import trim_allocator
        from mlx_lm.sample_utils import make_sampler
        from core.engines.prism_speculative_engine import NativeContextOverflow

        self.last_generation = {"status": "failed", "usage": {}}
        if self._cancelled(cancelled):
            self.last_generation["status"] = "cancelled"
            return
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Maximum output tokens must be a positive integer.")
        temperature, top_p = float(temperature), float(top_p)
        if not math.isfinite(temperature) or temperature < 0 or not 0 <= top_p <= 1:
            raise ValueError("Invalid MLX temperature or top_p.")
        ids = self._ids(prompt)
        remaining = min(self.n_ctx, self.context_budget_tokens) - len(ids)
        if remaining < 1:
            raise NativeContextOverflow("The prompt fills the selected context. No input was truncated.")
        headroom = trim_allocator(mx, max_process_gb=self.speed_memory_limit_gb)
        if self.speed_memory_limit_gb and not headroom.usable_bytes:
            raise MemoryError("The recurrent MLX decoder exceeds the selected memory allowance.")
        meter = TokenMeter(self, "mlx-lm", prompt_tokens=len(ids))
        boundary = ToolBoundaryStopper() if stop_at_tool_boundary else None
        sampler = make_sampler(temp=temperature, top_p=top_p)
        reason = None
        try:
            # No shared prompt cache, speculative draft, implicit BOS or retokenization.
            stream = mlx_lm.stream_generate(self.model, self.decoder_tokenizer, ids,
                                            max_tokens=min(max_tokens, remaining), sampler=sampler,
                                            prefill_step_size=headroom.prefill_tokens)
            with closing(stream):
                for response in stream:
                    if self._cancelled(cancelled):
                        self.last_generation["status"] = "cancelled"
                        return
                    observe_mlx_response(meter, response)
                    piece = response.text
                    reason = response.finish_reason
                    stop = False
                    if boundary:
                        offset = len(boundary.text)
                        stop = boundary.feed(piece)
                        piece = boundary.text[offset:]
                    if stop:
                        reason = "tool_boundary"
                    if reason:
                        used = meter.tokens
                        usage = {} if used is None else {
                            "prompt_tokens": len(ids), "completion_tokens": used, "total_tokens": len(ids) + used}
                        self.last_generation = {"status": "completed", "stop_type": reason, "usage": usage}
                    if piece:
                        yield piece
                    if stop:
                        return
            if reason is None:
                raise RuntimeError("MLX finished the stream without a finish reason.")
        finally:
            meter.finish()

    def generate_branches(self, prompt, branch_count=1, max_tokens=1536, temperature=.65, top_p=.92,
                          progress_callback=None, stop_at_tool_boundary=False, cancelled=None):
        if type(branch_count) is not int or branch_count < 1:
            raise ValueError("branch_count must be a positive integer.")
        ladder = list(temperature) if isinstance(temperature, (list, tuple)) else [temperature]
        if not ladder:
            raise ValueError("Supply at least one temperature.")
        self.last_branch_usage = {}
        outputs, usages = [], []
        for index in range(branch_count):
            started = time.perf_counter()
            pieces = []
            with closing(self.stream_generate_tokens(prompt, max_tokens, ladder[index % len(ladder)], top_p,
                                                     stop_at_tool_boundary, cancelled)) as stream:
                for piece in stream:
                    pieces.append(piece)
                    if progress_callback:
                        progress_callback(index, branch_count, self.last_generation_tokens,
                                          time.perf_counter() - started, finished=False)
            if self.last_generation["status"] == "cancelled":
                break
            outputs.append("".join(pieces))
            usages.append(self.last_generation["usage"])
            if progress_callback:
                progress_callback(index + 1, branch_count, self.last_generation_tokens, time.perf_counter() - started)
        if len(usages) == branch_count and all(usages):
            self.last_branch_usage = {key: sum(row[key] for row in usages) for key in usages[0]}
        return outputs


def _mlx_runtime(snapshot):
    # TensorFold reads weights as data. A switch of runtime must not start
    # executing scripts from the model directory, including MLX's model_file hook.
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("model_file") is not None:
        raise UnsupportedRecurrenceError("The selected TensorFold snapshot requires a custom MLX model loader.")
    try:
        quant = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config")
        if not config.get("quantization") and quant and quant.get("quant_method") not in {"bitnet", "mxfp4"}:
            raise UnsupportedRecurrenceError("This TensorFold checkpoint has no exact native packed MLX loader.")
        from core.cross_platform_mlx import native_mlx_error
        error = native_mlx_error()
        if error:
            raise UnsupportedRecurrenceError(f"TensorFold's checkpoint needs a working native MLX-LM runtime: {error}")
        from mlx_import_compat import load_mlx_lm
        mlx_lm = load_mlx_lm()
        from mlx_lm.generate import generation_stream
        import mlx.core as mx
        if not isinstance(generation_stream, getattr(mx, "ThreadLocalStream", ())):
            raise UnsupportedRecurrenceError("This MLX runtime lacks a thread-local generation stream.")
        return mlx_lm
    except ImportError as error:
        raise UnsupportedRecurrenceError(f"Native MLX-LM is unavailable for the TensorFold checkpoint: {error}") from None


@contextmanager
def _tensorfold_scope(owner, passes, cancelled):
    from core.recurrent_depth_python import python_depth_scope

    with owner._request_lock, owner._runtime_model_lock:
        if not owner.is_loaded or not owner.loaded_snapshot or owner._process is None or owner._process.poll() is not None:
            raise UnsupportedRecurrenceError("The TensorFold model is no longer loaded.")
        if owner.adapter_path or owner.adapters:
            raise UnsupportedRecurrenceError("The TensorFold adapter configuration cannot be reproduced in MLX.")
        snapshot = Path(owner.loaded_snapshot).resolve(strict=True)
        if owner._source() != snapshot:
            raise UnsupportedRecurrenceError("TensorFold's selected checkpoint changed after it loaded.")
        mlx_lm = _mlx_runtime(snapshot)
        context = owner.n_ctx
        # An unload from another thread sets the lifetime flag before waiting
        # for the owner lock. Never restart a model the application just unloaded.
        lifetime = threading.Event()
        request = threading.Event()

        def stopped():
            return lifetime.is_set() or request.is_set() or bool(cancelled and cancelled())

        target = _MLXCheckpoint(snapshot, owner.tokenizer, context, stopped, lifetime, request)
        target.speed_memory_limit_gb = (getattr(owner, "speed_memory_limit_gb", None)
                                        or getattr(owner, "memory_limit_gb", None))
        budget = getattr(owner, "context_budget_tokens", None)
        if type(budget) is int and budget > 0:
            target.context_budget_tokens = min(context, budget)
        if stopped():
            raise InterruptedError("Pro model switch cancelled.")
        try:
            owner.unload_model()
            owner._lifetime, owner._active_request = lifetime, request
            try:
                target.load(mlx_lm)
            except Exception as exc:
                failure = str(exc)
            else:
                failure = None
            if failure is not None:
                raise UnsupportedRecurrenceError(f"MLX cannot load the selected TensorFold checkpoint: {failure}")
            if stopped():
                raise InterruptedError("Pro model switch cancelled.")
            with python_depth_scope(target, passes, cancelled=stopped):
                yield target
        finally:
            owner._active_request = None
            try:
                target.close()
            finally:
                if not lifetime.is_set():
                    if owner._source() != snapshot:
                        raise RuntimeError("The selected TensorFold snapshot changed during Pro generation.")
                    if not owner.load_model(context_tokens=context):
                        raise RuntimeError(f"Could not restore the selected TensorFold model: {owner.last_error}")


@contextmanager
def sidecar_depth_scope(backend, passes, cancelled=None):
    if passes == 1:
        yield backend
    elif backend.runtime == "tensorfold_mlx":
        with _tensorfold_scope(backend, passes, cancelled) as target:
            yield target
    elif backend.runtime == "strata":
        with _strata_scope(backend, passes, cancelled) as target:
            yield target
    else:
        raise UnsupportedRecurrenceError("The selected sidecar has no layer-aware execution path.")


@contextmanager
def _strata_scope(backend, passes, cancelled):
    from config.strata_models import validate_strata_selection
    from core.gguf_metadata import inspect_gguf
    from core.recurrent_depth_native import prepared_native_depth_scope

    with backend._request_lock, TemporaryDirectory(prefix="smartai-depth-") as directory:
        if not backend.is_loaded or backend._manager is None:
            raise UnsupportedRecurrenceError("Strata's selected model is no longer loaded.")
        selected = validate_strata_selection(backend.model_info)
        if selected.get("source_kind") == "strata_local":
            if backend.source_identity.get("id") != selected["strata_source_id"]:
                raise UnsupportedRecurrenceError("Strata's current local GGUF differs from the loaded checkpoint.")
            path = selected["strata_model_path"]
        else:
            path = backend._manager.prepared_gguf(selected, backend.model_id)
        info = inspect_gguf(str(path))
        kind = "strata" if info["architecture"] == "qwen4exp" else "gguf"
        profile = backend._manager.recurrent_source_profile(backend.model_id, Path(directory))
        with prepared_native_depth_scope(backend, path, passes, runtime_kind=kind, cancelled=cancelled,
                                         source_profile=profile) as target:
            target.recurrent_source_runtime = "strata"
            yield target


def strata_depth_memory_metadata(info):
    """Project resident weight bytes for Qwen4Exp's joined, disk-backed PLE table."""
    from core.gguf_metadata import MAX_HEADER_BYTES, _single
    budget = MAX_HEADER_BYTES
    for member in info["files"]:
        shard = _single(Path(member), budget)
        budget -= shard["header_bytes"]
        for tensor in shard["tensors"]:
            if tensor["name"] == "per_layer_token_embd.weight":
                # The pinned publisher worker reserves up to 256 MiB for rows.
                # Leave another 256 MiB for batched row reads and staging.
                evictable = max(0, tensor["bytes"] - 512 * 1024**2)
                return {**info, "non_layer_bytes": info["non_layer_bytes"] - evictable,
                        "tensor_bytes": info["tensor_bytes"] - evictable}
    return info  # Per-head tables remain resident.
