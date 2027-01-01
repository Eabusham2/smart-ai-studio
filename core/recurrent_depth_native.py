"""Isolated, target-only Pro depth on the selected native checkpoint."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
from core.recurrent_depth import UnsupportedRecurrenceError, record_depth_execution, resolve_depth_window
from core.speculative_runtime import SpeculativePlan
from tools.native_depth.build_worker import build_key, validate_worker
from tools.native_depth.patch_runtime import ARCHITECTURES

_CONTRACT = "studio-anchored-depth-v1"
_BUILD_LOCK = threading.Lock()
_CODE = Path(__file__).resolve().parents[1]
_VISION_RECEIPT = ContextVar("native_depth_vision_receipt", default=None)


@contextmanager
def native_media_review_request():
    """Load the active projector only for the request actually consuming pixels."""
    with tempfile.TemporaryDirectory(prefix="studio-vision-depth-") as work:
        token = _VISION_RECEIPT.set(Path(work) / "executed.tsv")
        try:
            yield
        finally:
            _VISION_RECEIPT.reset(token)


def _cancel(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("Native recurrent inference cancelled")


def _device(backend, kind):
    if kind == "bitnet" or getattr(backend, "n_gpu_layers", None) == 0:
        return "cpu"
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return "metal"
    from accelerator_runtime import display_vendors, nvidia_hint
    vendors = display_vendors()
    # Bundled Vulkan workers serve Intel, NVIDIA and AMD without requiring
    # a developer toolchain. Preserve an explicitly built native CUDA/HIP
    # worker as the preferred accelerator when available.
    preferred = "cuda" if nvidia_hint() else "hip" if shutil.which("rocminfo") else None
    from cuda_addon import location
    bundled = location(_CODE) if preferred == "cuda" else _CODE
    if preferred and (bundled / "runtime/native/recurrent-depth" / kind / preferred).is_dir():
        return preferred
    if vendors:
        return "vulkan"
    return preferred or "cpu"


def _server(kind, device, cancelled):
    explicit = os.environ.get("SMARTAI_RECURRENT_" + kind.upper() + "_SERVER")
    filename = "llama-server.exe" if os.name == "nt" else "llama-server"
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise UnsupportedRecurrenceError(f"Configured {kind} recurrent worker is missing: {path}")
        return path, device
    # A compatible bundled CPU worker avoids a toolchain requirement on a
    # GPU-equipped machine. Admission is checked with its actual CPU placement.
    candidates = [device, "vulkan", "cpu"] if device == "cuda" else [device, "cpu"]
    if device == "cpu" and platform.system() == "Darwin":
        # A Metal-enabled binary still has GGML CPU kernels for -ngl 0.
        candidates.append("metal")
    for candidate in dict.fromkeys(candidates):
        from cuda_addon import location
        bundled = location(_CODE) if candidate == "cuda" else _CODE
        for root in (_CODE / "native", bundled / "runtime" / "native"):
            path = root / "recurrent-depth" / kind / candidate / filename
            if path.is_file():
                worker = validate_worker(path.parent, kind, candidate)
                if candidate in {"cuda", "vulkan"}:
                    try:
                        from accelerator_runtime import cuda_runtime_env
                        env = cuda_runtime_env(_CODE) if candidate == "cuda" else None
                        probe = subprocess.run([str(worker), "--list-devices"], cwd=worker.parent, env=env,
                                               capture_output=True, text=True, timeout=30,
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        output = (probe.stdout or "") + (probe.stderr or "")
                        lines = [line for line in output.splitlines() if re.match(r"^\s*" + candidate + r"\d+[:\s]", line, re.I)
                                 and not re.search(r"llvmpipe|lavapipe|swiftshader|software rasterizer", line, re.I)]
                        if probe.returncode or not lines:
                            continue
                    except (OSError, subprocess.SubprocessError):
                        continue
                return worker, ("cpu" if device == "cpu" else candidate)
    from config.paths import get_portable_data_dir
    output = Path(get_portable_data_dir()) / "recurrent-depth" / build_key(kind, device)
    while not _BUILD_LOCK.acquire(timeout=0.1):
        _cancel(cancelled)
    try:
        if (output / filename).is_file():
            return validate_worker(output, kind, device), device
        if not shutil.which("cmake") or not shutil.which("git"):
            raise UnsupportedRecurrenceError(f"No installed {kind}/{device} recurrent worker or Git/CMake toolchain")
        _cancel(cancelled)
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(
                [sys.executable, str(_CODE / "tools/native_depth/build_worker.py"),
                 "--kind", kind, "--device", device, "--output", str(output)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
            )
            try:
                while proc.poll() is None:
                    _cancel(cancelled)
                    try:
                        proc.wait(timeout=0.15)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                    else:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name != "nt":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                        proc.wait(timeout=5)
            if proc.returncode or not (output / filename).is_file():
                log.seek(max(0, log.seek(0, os.SEEK_END) - 1600))
                detail = log.read().decode(errors="replace").strip()
                raise UnsupportedRecurrenceError(f"Could not build {kind}/{device} recurrent worker: {detail}")
        return validate_worker(output, kind, device), device
    finally:
        _BUILD_LOCK.release()


class _DepthTarget(PrismSpeculativeReasoningBackend):
    """Reuse Studio's local HTTP streaming, tokenizer, metrics and cancellation."""

    def __init__(self, owner, info, server, passes, kind, device, lora_path, source_profile=None):
        budget = getattr(owner, "context_budget_tokens", None)
        context = getattr(owner, "n_ctx", None)
        context = int((context() if callable(context) else context) or budget or 32768)
        placement = getattr(owner, "memory_placement", {}) or {}
        gpu = placement.get("n_gpu_layers", getattr(owner, "n_gpu_layers", -1))
        if device == "cpu":
            gpu = 0
        settings = (getattr(owner, "auto_speed_result", {}) or {}).get("settings") or {}
        super().__init__(
            info["model_path"], str(server), mode="none", n_ctx=context, n_gpu_layers=gpu,
            n_threads=settings.get("n_threads", getattr(owner, "n_threads", None) or getattr(owner, "threads", None)),
            n_threads_batch=settings.get("n_threads_batch", getattr(owner, "n_threads_batch", None)),
            sampling_defaults=getattr(owner, "sampling_defaults", None),
        )
        self.context_budget_tokens = budget if type(budget) is int else context
        self.vision_cancelled = None
        self.vision_receipt = _VISION_RECEIPT.get()
        self.projector = None
        if self.vision_receipt is not None:
            selected = getattr(owner, "mmproj_path", None)
            if kind not in {"gguf", "prism"} or not selected or not Path(selected).is_file():
                raise UnsupportedRecurrenceError("The selected native reviewer has no installed vision projector")
            self.projector = Path(selected).resolve(strict=True)
        self.bitnet_tile_layout = info.get("bitnet_tile_layout", "")
        self.passes, self.kind, self.physical_limit = passes, kind, int(info["layer_count"])
        self.adapter_path = str(lora_path or "")
        self.source_profile = dict(source_profile or {})
        if "sampling" in self.source_profile:
            self.sampling_defaults = dict(self.source_profile["sampling"])
        self.device = device
        self.owner = owner
        self.receipt = None
        self.leased = False
        self.owner_unloaded = False
        self._plan = SpeculativePlan("none", "none", "", None, 0, _CONTRACT)

    def unload_model(self):
        if self.leased:
            self.owner_unloaded = True
        super().unload_model()

    def preflight(self, cancelled=None):
        _cancel(cancelled)
        # Strata depends on mapped/SSD experts. CPU and Metal may read mapped
        # weights directly; only a fully offloaded GGUF/Prism target uses it.
        if self.kind in {"gguf", "prism"} and self.device not in {"cpu", "metal"}:
            from core.native_model_loading import probe_native_unmapped_args
            layers = -1 if self.n_gpu_layers >= self.physical_limit + 1 else self.n_gpu_layers
            self._native_loading_args = probe_native_unmapped_args(self.server_path, self._runtime_env(), layers, cancelled=cancelled)

    def _runtime_env(self):
        env = {**super()._runtime_env(), "SMARTAI_TARGET_DEPTH_PASSES": str(self.passes)}
        if Path(self.server_path).parent.name == "cuda":
            from accelerator_runtime import cuda_runtime_env
            env = cuda_runtime_env(_CODE, env)
        env.pop("SMARTAI_DEPTH_VISION_RECEIPT", None)
        if self.vision_receipt is not None:
            env["SMARTAI_DEPTH_VISION_RECEIPT"] = str(self.vision_receipt)
        if self.kind == "bitnet":
            env["SMARTAI_BITNET_TILE_LAYOUT"] = self.bitnet_tile_layout
        return env

    def _build_command(self, port):
        command = super()._build_command(port)
        if self.projector:
            command += ["--mmproj", str(self.projector)]
        template = self.source_profile.get("chat_template_file")
        if template:
            command += ["--chat-template-file", str(Path(template).resolve(strict=True))]
        rope = self.source_profile.get("rope")
        if rope:
            scaling, scale = rope.get("scaling"), rope.get("scale")
            if (scaling not in {"yarn", "linear", "none"}
                    or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0):
                raise UnsupportedRecurrenceError("Unsupported recurrent checkpoint RoPE configuration")
            command += ["--rope-scaling", scaling, "--rope-scale", str(scale)]
        if self.kind == "strata" or self.source_profile:
            config = self.owner.model_info
            mode = config.get("strata_kv_mode", "fp16")
            kv = {"fp16": ("f16", "f16"), "int8": ("q8_0", "q8_0"),
                  "k8v4": ("q8_0", "q4_0"), "q4_0": ("q4_0", "q4_0")}[mode]
            command[command.index("--cache-type-k") + 1] = kv[0]
            command[command.index("--cache-type-v") + 1] = kv[1]
        if self.kind == "strata":
            if self.device == "metal":
                command += ["--cpu-moe"]
            return command + ["--fit", "on", "--ngram-on-disk", "--jinja"]
        return command + ["--fit", "off", "--jinja"]

    def confirm(self):
        props = self._request("/props", timeout=5)
        match = re.search(r" studio-anchored-depth-v1/(\d+)/(\d+)$", str(props.get("build_info", "")))
        served = props.get("model_path")
        context = (props.get("default_generation_settings") or {}).get("n_ctx")
        if (not match or int(match[1]) != self.passes or type(context) is not int or context < self.n_ctx
                or not isinstance(served, str) or not os.path.isfile(served)
                or not os.path.samefile(served, self.model_path)):
            raise UnsupportedRecurrenceError("Native server did not confirm the recurrent target, pass count and checkpoint")
        logical = int(match[2])
        for physical in range(3, self.physical_limit + 1):
            first, last = resolve_depth_window(physical)
            if physical + (last - first) * (self.passes - 1) == logical:
                break
        else:
            raise UnsupportedRecurrenceError("Native target reported an inconsistent logical decoder depth")
        if self.adapter_path:
            self._verify_served_adapter()
        self.receipt = dict(method="anchored-euler", passes=self.passes, window_start=first, window_end=last,
                            physical_depth=physical, logical_depth=logical, runtime_contract=_CONTRACT,
                            native_backend=self.kind, device=self.device, speculative_mode="target-only")

    def supports_media_input(self, kind):
        return bool(self.projector and self.is_loaded and kind in {"image", "video"})

    def review_media_input(self, path, kind, prompt=""):
        if not self.supports_media_input(kind) or not self.receipt:
            raise UnsupportedRecurrenceError("The native recurrent vision target is unavailable")
        from core.engines.bonsai25_engine import _BonsaiModelProxy
        from core.engines.gguf_engine import GGUFReasoningBackend
        from types import SimpleNamespace
        # Ignore any setup-time encoder warmup. Only actual request graph
        # completion and a nonempty decoded response can attest this review.
        self.vision_receipt.unlink(missing_ok=True)
        proxy = SimpleNamespace(model=_BonsaiModelProxy(self), supports_media_input=self.supports_media_input,
                                _image_data_url_from_bytes=GGUFReasoningBackend._image_data_url_from_bytes)
        proxy._video_frame_data_urls = lambda path: GGUFReasoningBackend._video_frame_data_urls(proxy, path)
        finished = threading.Event()
        watcher = None
        if self.vision_cancelled:
            _cancel(self.vision_cancelled)

            def watch_request():
                while not finished.wait(0.05):
                    if self.vision_cancelled():
                        self.cancel_generation()
                        return

            watcher = threading.Thread(target=watch_request, name="native-vision-cancellation", daemon=True)
            watcher.start()
        try:
            result = GGUFReasoningBackend.review_media_input(proxy, path, kind, prompt)
        finally:
            finished.set()
            if watcher:
                watcher.join()
            _cancel(self.vision_cancelled)
        if not result.get("perception_available") or not result.get("description"):
            raise RuntimeError("Native vision target did not return a perception result")
        if not self.vision_receipt.is_file() or not 0 < self.vision_receipt.stat().st_size < 1024 * 1024:
            raise RuntimeError("Native projector did not return an execution receipt")
        rows = self.vision_receipt.read_text(encoding="ascii").splitlines()
        if not rows or len(set(rows)) != 1:
            raise RuntimeError("Native vision projector reported inconsistent graph evidence")
        fields = rows[0].split()
        if len(fields) != 5 or fields[0] not in {"vit", "llava", "qwen2vl", "qwen3vl"}:
            raise RuntimeError("Unsupported native projector graph evidence")
        depth, first, width, passes = map(int, fields[1:])
        if resolve_depth_window(depth) != (first, first + width) or passes != self.passes:
            raise RuntimeError("Native vision projector reported an incorrect recurrent window")
        vision = {"architecture": fields[0], "passes": passes, "actual_passes": passes, "executed": True,
                  "physical_depth": depth, "window_start": first, "window_end": first + width,
                  "graph_evaluations": len(rows), "checkpoint": str(self.projector)}
        record_depth_execution(**self.receipt, executed=True, actual_passes=self.passes, vision=vision)
        return result

    def get_speculative_telemetry(self):
        return {"requested_mode": getattr(self.owner, "mode", "none"), "mode": "none",
                "status": "active" if self.is_loaded else "not_loaded", "speedup": None,
                "output_equivalence_measured": False,
                "runtime_contract": _CONTRACT, "recurrent_passes": self.passes,
                "message": "Pro decodes directly with the shared-weight recurrent target."}

    def format_chat(self, messages):
        result = self._request("/apply-template", {"messages": messages})
        if not isinstance(result.get("prompt"), str):
            raise RuntimeError("Native recurrent target could not render its checkpoint chat template")
        return result["prompt"]

    prepare_chat_prompt = format_chat

    def _completion_payload(self, prompt, max_tokens, temperature, top_p, **overrides):
        if self.source_profile and "stop" in self.sampling_defaults:
            overrides.setdefault("stop", self.sampling_defaults["stop"])
        payload = super()._completion_payload(prompt, max_tokens, temperature, top_p, **overrides)
        if self.kind == "bitnet":
            for field in self.sampling_defaults:
                if field not in overrides:
                    payload.pop(field, None)
            if "stop" not in overrides:
                payload.pop("stop", None)
        elif self.source_profile or self.kind == "strata":
            if "stop" not in self.sampling_defaults and "stop" not in overrides:
                payload.pop("stop", None)
        elif hasattr(self.owner, "_completion_payload"):
            # Preserve Bonsai EOS, selected sampler order/penalties, and seed.
            payload = self.owner._completion_payload(prompt, max_tokens, temperature, top_p, **overrides)
        return payload

    def stream_generate_tokens(self, prompt, *args, **kwargs):
        if hasattr(prompt, "messages"):
            prompt = self.format_chat(prompt.messages)
        if self.receipt is None:
            raise RuntimeError("Recurrent target is missing its native handshake")
        iterator = super().stream_generate_tokens(prompt, *args, **kwargs)
        try:
            for text in iterator:
                record_depth_execution(executed=True, **self.receipt)
                yield text
            usage = self.last_generation.get("usage") or {}
            if usage.get("completion_tokens", 0) > 0:
                record_depth_execution(executed=True, **self.receipt)
        finally:
            iterator.close()


def _memory_check(owner, target, info):
    limit = getattr(owner, "memory_limit_gb", None) or getattr(owner, "speed_memory_limit_gb", None)
    from core.gguf_placement import placement_hardware, plan_gguf_placement
    if target.kind == "strata":
        from core.recurrent_depth_sidecar import strata_depth_memory_metadata
        info = strata_depth_memory_metadata(info)
    first, last = resolve_depth_window(info["layer_count"])
    depth = info["layer_count"]
    heads = max(1, info["head_count_min"] or info["head_count"] or 1)
    key = info["key_length"] or (info["embedding_length"] + heads - 1) // heads
    size = target.n_ctx * (info["head_count_kv"] or heads) * (key + (info["value_length"] or key)) * 2
    gpu_start = 0 if target.n_gpu_layers < 0 else max(0, depth + 1 - target.n_gpu_layers)
    extra_gpu = max(0, last - max(first, gpu_start)) * (target.passes - 1) * size
    extra_cpu = (last - first) * (target.passes - 1) * size - extra_gpu
    if getattr(target, "projector", None):
        projector_bytes = target.projector.stat().st_size
        if target.device == "cpu":
            extra_cpu += projector_bytes
        else:
            extra_gpu += projector_bytes
    hw = placement_hardware()
    host = extra_cpu + (extra_gpu if hw["unified_memory"] else 0)
    hw["ram_available_bytes"] -= host
    hw["process_rss_bytes"] += host
    hw["gpu_free_bytes"] -= extra_gpu
    max_gpu = depth + 1 if target.n_gpu_layers < 0 else min(target.n_gpu_layers, depth + 1)
    plan = plan_gguf_placement(info, context_tokens=target.n_ctx, memory_limit_gb=limit,
                               hardware=hw, max_gpu_layers=max_gpu)
    if target.kind != "strata" and plan["n_gpu_layers"] < max_gpu:
        raise UnsupportedRecurrenceError("Recurrent target does not fit the selected placement and memory limit")


@contextmanager
def prepared_native_depth_scope(backend, model_path, passes, *, runtime_kind="gguf", cancelled=None, lora_path=None, source_profile=None):
    """Suspend one loaded owner, run its exact checkpoint, then restore the owner."""
    if passes == 1:
        yield backend
        return
    from core.gguf_metadata import inspect_gguf
    _cancel(cancelled)
    try:
        info = inspect_gguf(str(model_path))
    except (OSError, ValueError) as exc:
        raise UnsupportedRecurrenceError(f"Cannot verify the active native checkpoint: {exc}") from exc
    supported = {"qwen4exp"} if runtime_kind == "strata" else ARCHITECTURES
    if runtime_kind == "bitnet":
        supported = {"bitnet", "bitnet-b1.58", "llama"}
        if {38, 42}.intersection(info["quantization_types"]):
            from core.recurrent_depth_bitnet import packed_tile_layout
            info["bitnet_tile_layout"] = packed_tile_layout(backend, info)
    if info["architecture"] not in supported:
        raise UnsupportedRecurrenceError(f"No recurrent {runtime_kind} graph for {info['architecture']}")
    resolve_depth_window(info["layer_count"])
    device = _device(backend, runtime_kind)
    server, device = _server(runtime_kind, device, cancelled)
    target = _DepthTarget(backend, info, server, passes, runtime_kind, device, lora_path, source_profile)
    target.vision_cancelled = cancelled
    from core.local_api_memory import RequestMemoryLimit
    memory_guard = getattr(cancelled, "__self__", None)
    if not isinstance(memory_guard, RequestMemoryLimit):
        memory_guard = None
    previous_memory_owner = memory_guard.backend if memory_guard else None
    _cancel(cancelled)
    prior_thread_settings = {}
    for key in ("n_threads", "n_threads_batch"):
        value = (getattr(backend, "auto_speed_result", {}) or {}).get("settings") or {}
        value = value.get(key)
        if type(value) is int and hasattr(backend, key):
            prior_thread_settings[key] = getattr(backend, key), value
    # A Pro inference-cycle lock owns this transition. Close the in-process
    # native context explicitly: outer callers can retain Python model aliases.
    process = getattr(backend, "_process", None) or getattr(backend, "_worker", None)
    model = getattr(backend, "model", None)
    if not getattr(backend, "is_loaded", False) and model is None:
        raise UnsupportedRecurrenceError("The selected native target is not loaded")
    try:
        if runtime_kind == "gguf" and callable(getattr(model, "close", None)):
            model.close()
        del model
        backend.unload_model()
        if process is not None and process.poll() is None:
            raise RuntimeError("Original native worker is still running")
        _cancel(cancelled)
        try:
            _memory_check(backend, target, info)
            if memory_guard is not None:
                memory_guard.bind(target)
            if not target.load_model(cancelled=cancelled):
                _cancel(cancelled)
                raise UnsupportedRecurrenceError("Recurrent target failed to load: " + target.last_error)
            target.confirm()
        except MemoryError as exc:
            raise UnsupportedRecurrenceError(str(exc)) from exc
        _cancel(cancelled)
        target.leased = True
        yield target
    finally:
        target.leased = False
        # A surviving target must never be left resident beside a restored model.
        target.unload_model()
        if memory_guard is not None:
            memory_guard.bind(previous_memory_owner)
        if not target.owner_unloaded:
            if process is not None and process.poll() is None:
                # Recover an interrupted/partially failed suspend before reload.
                # This process belongs exclusively to the original backend.
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for key, (_, active_value) in prior_thread_settings.items():
                setattr(backend, key, active_value)
            try:
                if not backend.load_model():
                    raise RuntimeError("Could not restore original native runtime: " + str(getattr(backend, "last_error", "")))
            finally:
                for key, (original, _) in prior_thread_settings.items():
                    setattr(backend, key, original)



def native_depth_scope(backend, passes, cancelled=None):
    from core.engines.bitnet_cpp_engine import BitNetCppReasoningBackend
    from core.engines.prism_gguf_engine import PrismGGUFReasoningBackend
    if not getattr(backend, "model_path", None):
        raise UnsupportedRecurrenceError("Native backend has no selected GGUF checkpoint")
    bitnet = isinstance(backend, BitNetCppReasoningBackend)
    prism = isinstance(backend, (PrismSpeculativeReasoningBackend, PrismGGUFReasoningBackend))
    return prepared_native_depth_scope(
        backend, backend.model_path, passes, runtime_kind="bitnet" if bitnet else ("prism" if prism else "gguf"),
        lora_path=None if bitnet else getattr(backend, "adapter_path", None), cancelled=cancelled,
    )
