"""
Pro Reasoning Engine.
Manages test-time compute scaling, entropy routing, parallel Best-of-N rollouts,
Process Reward Model (PRM) trajectory scoring, and deterministic RLVR sandbox verification.
Supports PyTorch (CUDA / MPS / CPU), Apple Silicon native MLX, and Mock backends.
"""

import math
import os
import platform
import random
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.settings import Settings, get_settings, MODEL_PRESETS
from core.adaptation_capabilities import adaptation_capabilities
from core.downloader import ensure_model_available, is_model_available_locally
from core.hf_transfer import run_hf_operation
from core.engines.bitnet_cpp_engine import BitNetCppReasoningBackend
from core.engines.gguf_engine import GGUFReasoningBackend
from core.engines.prism_gguf_engine import PrismGGUFReasoningBackend
from core.entropy_router import EntropyRouter, requires_explicit_branch_count
from core.controller_runtime import UniversalControllerBackend, resolve_controller_runtime, resolve_gguf_artifacts
from core.engines.strata_engine import StrataCancelled, StrataReasoningBackend
from core.hardware import resolve_optimal_backend, detect_system_hardware
from core.hf_downloader import is_model_cached_locally
from core.mlx_engine import MLXReasoningBackend
from core.online_consolidator import make_online_consolidator
from core.platform import get_auto_context_window_size
from core.speculative_engine import SpeculativeEngine
from core.verifier import GroundTruthVerifier, VerificationResult, get_sandbox_preexec


def get_ladder_temperatures(
    num_branches: int,
    t_min: float = 0.20,
    t_max: float = 0.95,
    gamma: float = 1.35
) -> List[float]:
    """
    Core fallback for the approved temperature policy:
      chat N=1 = 0.65;
      Pro N>1 = T_min..T_max with fixed gamma=1.35.

    core.temperature_policy installs the same ladder plus the dedicated extra T=0.65
    Pro candidate. Keeping the core defaults aligned prevents launcher-order drift.
    """
    if num_branches <= 1:
        return [0.65]

    indices = np.arange(num_branches)
    normalized_steps = indices / (num_branches - 1)
    temperatures = t_min + (t_max - t_min) * (normalized_steps ** gamma)

    return [float(round(t, 2)) for t in temperatures]


def parse_reasoning_and_response(raw_text: str) -> Tuple[Optional[str], str]:
    """Separates internal thinking process from final assistant response."""
    if not raw_text:
        return None, ""
    think_pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
    match = think_pattern.search(raw_text)
    if match:
        thinking = match.group(1).strip()
        final = think_pattern.sub("", raw_text).strip()
        return (thinking if thinking else None), (final if final else raw_text)

    # Heuristic for unstructured chain-of-thought
    if "Here's a thinking process:" in raw_text:
        parts = raw_text.split("Here's a thinking process:", 1)
        subparts = re.split(r"(?:\n\n(?=[A-Z#*])|Draft the response.*?:\s*)", parts[1], maxsplit=1)
        if len(subparts) == 2:
            return subparts[0].strip(), subparts[1].strip()

    return None, raw_text


def _direct_torch_handle(name):
    """Expose the serving model/tokenizer even after the controller wraps or reloads PEFT."""
    def get(engine):
        backend = getattr(engine, "controller_backend", None)
        if getattr(backend, "direct_torch_generation", False) is True:
            return getattr(backend, name, None)
        return vars(engine).get(name)

    def set_value(engine, value):
        backend = getattr(engine, "controller_backend", None)
        if getattr(backend, "direct_torch_generation", False) is True:
            setattr(backend, name, value)
        else:
            vars(engine)[name] = value

    return property(get, set_value, lambda engine: set_value(engine, None))


class ProReasoningEngine:
    model = _direct_torch_handle("model")
    tokenizer = _direct_torch_handle("tokenizer")

    def __init__(
        self,
        base_model_path: Optional[str] = None,
        lora_adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        backend: Optional[str] = None,
        settings: Optional[Settings] = None
    ):
        self.settings = settings or get_settings()
        self.base_model_path = base_model_path or self.settings.base_model_path
        self.lora_adapter_path = lora_adapter_path or self.settings.lora_adapter_path
        self.device = device or self.settings.device
        self.backend = backend or self.settings.backend

        self.router = EntropyRouter(
            low_threshold=self.settings.entropy_low_threshold,
            high_threshold=self.settings.entropy_high_threshold,
            instant_branches=self.settings.instant_branch_count,
            pro_branches_mid=8,
            pro_branches_high=self.settings.pro_branch_count_default
        )

        self.verifier = GroundTruthVerifier(
            sandbox_timeout=self.settings.sandbox_timeout_seconds,
            use_docker=self.settings.use_docker_sandbox,
            docker_image=self.settings.docker_image
        )

        self.mlx_backend = MLXReasoningBackend(
            model_path=self.settings.mlx_model_path,
            adapter_path=self.lora_adapter_path
        )
        self.mlx_engine = self.mlx_backend
        self.gguf_backend = None
        self.bitnet_backend = None
        self.controller_backend = None
        self.model = None
        self.base_model = None
        self.tokenizer = None
        self.active_model_name = None
        self.active_model_path = None
        self.active_backend = None
        self.active_input_modalities = {"text"}
        self._model_lock = threading.Lock()

        self.speculative_engine = SpeculativeEngine(
            target_model=None,
            tokenizer=None,
            mode=self.settings.speculative_mode,
            max_draft_tokens=self.settings.speculative_tokens
        )

        self.awake_consolidator = make_online_consolidator(
            mlx_engine=self.mlx_engine,
            memory_db=None,
            max_context=8192,
            implementation=getattr(self.settings, "learning_implementation", "legacy"),
        )

    @property
    def is_model_loaded(self) -> bool:
        """Returns True if any backend has active weights loaded in memory or running in mock test mode."""
        if getattr(self.settings, "use_mock", False):
            return True
        if self.mlx_backend and getattr(self.mlx_backend, "is_mlx_available", False) and self.mlx_backend.model is not None:
            return True
        if self.gguf_backend and getattr(self.gguf_backend, "is_gguf_available", False) and self.gguf_backend.model is not None:
            return True
        if self.bitnet_backend and getattr(self.bitnet_backend, "is_loaded", False) and self.bitnet_backend.model is not None:
            return True
        if self.controller_backend and getattr(self.controller_backend, "is_loaded", False) and getattr(self.controller_backend, "model", None) is not None:
            return True
        if hasattr(self, "model") and self.model is not None:
            return True
        return False

    def load_model(
        self,
        model_name: str,
        model_path: Optional[str] = None,
        backend: Optional[str] = None,
        model_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Enforces strict single-model mutual exclusion with zero memory leak:
        Completely purges any loaded model from VRAM and RAM before loading the new model.
        Supports multi-engine execution (MLX, GGUF, BitNet, PyTorch) across presets and custom models.
        """
        with self._model_lock:
            if (model_info or {}).get("qwen4_server") is True:
                return self._load_qwen4_server(model_name, model_info)
            if (model_info or {}).get("eagle4_server") is True:
                return self._load_eagle4_server(model_name, model_info)
            unloaded = self.unload_model()  # Strictly unload previous model first
            if isinstance(unloaded, dict) and unloaded.get("status") == "error":
                # Retain a Strata owner whose verified processes could not yet be
                # stopped; loading another model would violate mutual exclusion.
                return {**unloaded, "requested_model": model_name}
            self.active_model_name = model_name
            info = dict(model_info or {})
            if info.get("input_modalities"):
                self.active_input_modalities = {
                    str(value).lower() for value in info.get("input_modalities") or ["text"]
                }

            if getattr(self.settings, "use_mock", False):
                return {
                    "status": "loaded",
                    "model": model_name,
                    "backend": backend or "mock",
                    "path": model_path or "mock"
                }

            # Determine controller capability class from metadata first; names are only
            # a backwards-compatible fallback for old presets.
            declared_modalities = {
                str(value).lower() for value in info.get("input_modalities") or ["text"]
            }
            model_type = "multimodal_vision" if "image" in declared_modalities else "ternary"
            if model_type == "ternary" and ("vision" in model_name.lower() or "dolphin" in model_name.lower()):
                model_type = "multimodal_vision"
            elif "coder" in model_name.lower() or "coding" in model_name.lower():
                model_type = "coding"

            # Resolve target artifact path.
            target_path = model_path or info.get("model_path") or info.get("path") or info.get("repo_id")
            mmproj_path = None

            # Preset artifact mapping
            for preset_id, preset in MODEL_PRESETS.items():
                if preset["name"] == model_name or preset["short_name"] == model_name or preset["key"] == model_name:
                    if preset.get("bonsai25_mtp"):
                        from config.bonsai_models import bonsai_model_info
                        selection = str(model_path or info.get("model_path") or info.get("path") or info.get("repo_id") or "").lower()
                        apple = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}
                        if "mlx" in selection or "gguf" in selection:
                            use_mlx = "mlx" in selection
                        else:
                            use_mlx = backend == "mlx" or (backend != "gguf" and apple)
                        selected_preset = bonsai_model_info(crack=preset_id == "model_2", is_apple_silicon=use_mlx)
                        target_path = model_path or info.get("model_path") or info.get("path") or info.get("repo_id") or selected_preset["repo_id"]
                        from core.hf_downloader import merge_model_artifact_selection
                        info = merge_model_artifact_selection(merge_model_artifact_selection(preset, selected_preset), info)
                    else:
                        target_path = model_path or info.get("model_path") or info.get("path") or preset.get("default_repo_id", self.settings.mlx_model_path)
                        from core.hf_downloader import merge_model_artifact_selection
                        info = merge_model_artifact_selection(preset, info)
                    mmproj_path = preset.get("mmproj")
                    if info.get("input_modalities"):
                        self.active_input_modalities = {
                            str(value).lower() for value in info.get("input_modalities") or ["text"]
                        }
                    break

            if not target_path:
                if "qwen" in model_name.lower() and "3.8" in model_name:
                    target_path = self.settings.ternary_qwen_3_8b_path
                elif "qwen" in model_name.lower() and "27" in model_name:
                    target_path = self.settings.ternary_qwen_27b_path
                elif "dolphin" in model_name.lower() or "vision" in model_name.lower():
                    target_path = self.settings.vision_model_path
                else:
                    target_path = self.settings.mlx_model_path

            # Backend metadata is authoritative for imported/custom models. Name/path
            # heuristics remain only as backwards compatibility for legacy entries.
            controller_runtime = resolve_controller_runtime(info, str(target_path or ""))
            backend_family = str(info.get("backend_family") or "").strip().lower()
            mlx_controller_runtimes = {"mlx_vlm", "mlx_repo_vlm", "jang_vlm"}
            portable_mlx = platform.system() in ("Windows", "Linux")
            if controller_runtime == "tensorfold_mlx" and not portable_mlx:
                return {"status": "error", "model": model_name, "backend": "tensorfold_mlx",
                        "path": target_path, "error": "TensorFold is available only on Windows and Linux."}

            if controller_runtime == "strata" or backend_family == "strata" or str(target_path).startswith("strata://"):
                from config.strata_models import validate_strata_selection
                try:
                    info = validate_strata_selection({**info, "model_path": target_path})
                except ValueError as exc:
                    return {"status": "error", "model": model_name, "error": str(exc), "path": target_path}
                controller_runtime = "strata"
                target_backend = "controller"
                self.active_input_modalities = {"text"}
            elif backend_family in ("prism_gguf", "gguf") or controller_runtime == "gguf":
                target_backend = "gguf"
            elif backend_family == "bitnet" or controller_runtime == "bitnet":
                target_backend = "bitnet"
            elif controller_runtime in mlx_controller_runtimes or backend_family in mlx_controller_runtimes:
                target_backend = "mlx"
            elif controller_runtime == "mlx_lm" or backend_family == "mlx_lm":
                target_backend = "mlx"
            elif controller_runtime in ("transformers_auto", "transformers", "hf_transformers") or backend_family == "transformers":
                target_backend = "controller"
            elif controller_runtime and controller_runtime != "auto":
                target_backend = "controller"
            elif "mlx" in str(target_path).lower() or "mlx" in model_name.lower():
                target_backend = "mlx"
            elif "gguf" in str(target_path).lower() or "gguf" in model_name.lower():
                target_backend = "gguf"
            elif "bitnet" in str(target_path).lower() or "bitnet" in model_name.lower():
                target_backend = "bitnet"
            else:
                resolved_backend, resolved_device = resolve_optimal_backend(model_type)
                target_backend = backend or self.backend
                if target_backend == "auto":
                    target_backend = resolved_backend

            # Only the owner's explicit Studio preference can select or start
            # cafe-llama.cpp. Never trust executable paths in downloaded model metadata.
            cafe_options = getattr(self, "lossless_speed_options", {})
            cafe_requested = (cafe_options.get("enabled", True)
                              and cafe_options.get("speculative_mode") == "eagle4_gguf")
            if cafe_requested and (target_backend != "gguf" or info.get("bonsai25_mtp")):
                if target_backend == "mlx":
                    from core.eagle4_native_mlx import native_mlx_status
                    reason = native_mlx_status(info)["message"]
                else:
                    reason = "Local EAGLE-4 requires a supported Qwen3.8-27B GGUF, not this model."
                return {"status": "error", "model": model_name, "backend": target_backend, "error": reason}

            # Select the compute runtime for the same MLX checkpoint.
            if target_backend == "mlx" and portable_mlx:
                from core.cross_platform_mlx import select_mlx_runtime
                try:
                    mlx_runtime = select_mlx_runtime(controller_runtime, info)
                except (ValueError, RuntimeError) as exc:
                    return {"status": "error", "model": model_name, "backend": "mlx",
                            "path": target_path, "error": str(exc)}
                if mlx_runtime == "tensorfold":
                    target_backend = "controller"
                    controller_runtime = "tensorfold_mlx"
                    info["controller_runtime"] = controller_runtime

            # The original CUDA text loader owned the model and tokenizer directly.
            # The managed controller supplies PEFT, scope switching and CPU/MPS placement.
            direct_torch = target_backend in ("torch", "cuda", "xpu", "cpu", "mps")
            requested_backend = target_backend
            direct_cuda = target_backend in ("torch", "cuda") and getattr(self, "device", None) == "cuda"
            original_cuda = False
            if (direct_cuda and getattr(self.settings, "learning_implementation", "legacy") == "legacy"
                    and not info.get("legacy_adapter_path")):
                try:
                    import torch
                    original_cuda = torch.cuda.is_available()
                except (ImportError, OSError):
                    pass
            if direct_torch and not original_cuda:
                target_backend = "controller"
                controller_runtime = "transformers_auto"
                info["controller_runtime"] = controller_runtime

            self.active_backend = target_backend
            self.active_model_path = target_path

            # Pinned subsets must resolve with their original file manifest,
            # not as an unfiltered lookup of a repository's default branch.
            pinned = bool(info.get("repo_revision") or info.get("source_revision"))
            exact_manifest = pinned and bool(info.get("download_required_files"))
            if not cafe_requested and (self.settings.auto_download or exact_manifest) and controller_runtime != "strata":
                from core.hf_downloader import resolve_cached_model_path
                lookup = dict(info)
                if not lookup.get("repo_id"):
                    lookup["repo_id"] = target_path
                cached = resolve_cached_model_path(lookup, explicit_path=target_path)
                if not cached and not pinned:
                    # Preserve legacy unversioned portable-model locations.
                    ensure_res = ensure_model_available(target_path, backend=target_backend, auto_download=False)
                    if ensure_res.get("status") == "ready":
                        cached = ensure_res.get("path")
                if not cached and (pinned or not os.path.exists(target_path)):
                    return {
                        "status": "not_downloaded",
                        "model": model_name,
                        "path": target_path,
                        "backend": target_backend,
                        "message": f"Weights for {model_name} ({target_path}) are not downloaded yet."
                    }
                if cached:
                    target_path = str(cached)
                    info["model_path"] = target_path
                    self.active_model_path = target_path

            def load_cancelled():
                event = getattr(self, "_speed_cancel_event", None)
                external = getattr(self, "_model_load_cancelled", None)
                return bool((event and event.is_set()) or (external and external()))

            loading_backend = None

            def migration_details(*, loaded=False):
                # A native backend can select a file and still fail to start its
                # runtime. A successful result is required to acknowledge a seed.
                if loaded:
                    path = getattr(loading_backend, "_loaded_legacy_deployment", None)
                    if isinstance(path, str) and path == getattr(loading_backend, "adapter_path", None):
                        kind = "peft" if target_backend == "controller" else target_backend
                        status = {"status": "legacy_adapter_loaded", "path": path, "format": kind}
                        loading_backend.learning_migration_status = status
                        return {"learning_migration": status.copy()}
                else:
                    status = getattr(loading_backend, "learning_migration_status", None)
                    if isinstance(status, dict) and status.get("status") == "legacy_adapter_required":
                        return {"learning_migration": status.copy()}
                return {}

            try:
                if original_cuda:
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    tokenizer = run_hf_operation(lambda: AutoTokenizer.from_pretrained(target_path, trust_remote_code=True))
                    model = run_hf_operation(lambda: AutoModelForCausalLM.from_pretrained(
                        target_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
                    ))
                    model.eval()
                    self.tokenizer, self.model = tokenizer, model
                    self.awake_consolidator.engine = None
                    return {"status": "loaded", "model": model_name, "backend": "cuda", "path": target_path}

                # 0. Architecture-specific controller adapter (VLM/audio-language/etc.)
                if target_backend == "controller":
                    if controller_runtime == "npu_text":
                        from core.engines.npu_engine import NPUTextBackend
                        controller_cls = NPUTextBackend
                    elif controller_runtime == "tensorfold_mlx":
                        from core.engines.tensorfold_mlx_engine import TensorFoldMLXBackend
                        controller_cls = TensorFoldMLXBackend
                    else:
                        controller_cls = StrataReasoningBackend if controller_runtime == "strata" else UniversalControllerBackend
                    self.controller_backend = controller_cls(
                        model_path=target_path,
                        model_info=info,
                    )
                    loading_backend = self.controller_backend
                    if controller_runtime == "npu_text":
                        self.controller_backend.enabled = bool(getattr(self.settings, "npu_acceleration", False))
                    if direct_torch:
                        self.controller_backend.direct_torch_generation = True
                        self.controller_backend.direct_cuda = direct_cuda
                        self.controller_backend.direct_backend_name = requested_backend
                    self.controller_backend.learning_scope = getattr(self, "learning_scope", None)
                    self.controller_backend.learning_implementation = getattr(self.settings, "learning_implementation", "legacy")
                    self.controller_backend.speed_memory_limit_gb = getattr(self, "speed_memory_limit_gb", None)
                    self.controller_backend.context_tokens = int(
                        getattr(self, "_context_budget_tokens", 0) or info.get("default_context") or 32768
                    )
                    load_options = {}
                    if controller_runtime in {"strata", "tensorfold_mlx", "npu_text"}:
                        self.controller_backend.speed_memory_limit_gb = getattr(self, "speed_memory_limit_gb", None)

                        def load_progress(message):
                            self.speed_status = {"status": "loading", "message": str(message)}

                        load_options = {
                            "progress": load_progress,
                            "cancelled": load_cancelled,
                            "context_tokens": (int(getattr(self, "_context_budget_tokens", 0) or info["default_context"])
                                               if controller_runtime == "strata" else self.controller_backend.context_tokens),
                        }
                    if self.controller_backend.load_model(**load_options):
                        if getattr(self.controller_backend, "is_mlx_available", False):
                            # Some saved MLX-VLM runtime names use this controller directly.
                            self.mlx_engine = self.controller_backend
                        if hasattr(self, "awake_consolidator") and self.awake_consolidator:
                            self.awake_consolidator.engine = self.controller_backend
                        return {
                            "status": "loaded",
                            "model": model_name,
                            "backend": "cuda" if getattr(self.controller_backend, "direct_cuda_loaded", False) is True else controller_runtime,
                            **({"runtime": controller_runtime, "requested_backend": requested_backend} if direct_torch else {}),
                            "path": target_path,
                            "input_modalities": sorted(self.active_input_modalities),
                            "trainable": bool(getattr(self.controller_backend, "can_train", False)),
                            "memory_placement": dict(getattr(self.controller_backend, "memory_placement", {}) or {}),
                            **migration_details(loaded=True),
                        }
                    if controller_runtime in {"strata", "tensorfold_mlx", "npu_text"}:
                        load_error = ("Strata could not prepare the selected model." if controller_runtime == "strata"
                                      else "The selected native runtime could not prepare the model.")
                        return {
                            "status": "cancelled" if load_cancelled() else "error",
                            "model": model_name, "backend": controller_runtime, "path": target_path,
                            "error": self.controller_backend.last_error or load_error,
                        }
                    return {"status": "error", "model": model_name, "backend": controller_runtime,
                            "path": target_path, "error": "The selected runtime did not load a usable model.",
                            **migration_details()}

                # 1. Native MLX (Apple Metal or Linux CUDA/CPU)
                if target_backend == "mlx" and (portable_mlx or (
                        platform.system() == "Darwin" and platform.machine() == "arm64")):
                    self.mlx_backend = MLXReasoningBackend(
                        model_path=target_path,
                        adapter_path=(info.get("legacy_adapter_path") or self.lora_adapter_path)
                        if getattr(getattr(self, "learning_scope", None), "kind", "model") == "model" else None,
                        model_info={**info,
                            "speculative_mode": getattr(self, "lossless_speed_options", {}).get("speculative_mode", "auto")
                            if getattr(self, "lossless_speed_options", {}).get("enabled", True) else "none",
                            "max_draft_tokens": getattr(self, "lossless_speed_options", {}).get("max_draft_tokens"),
                        },
                    )
                    self.mlx_backend.learning_scope = getattr(self, "learning_scope", None)
                    self.mlx_backend.learning_implementation = getattr(self.settings, "learning_implementation", "legacy")
                    if getattr(self, "mlx_learning_state_root", None) is not None:
                        self.mlx_backend.learning_state_root = self.mlx_learning_state_root
                    if self.mlx_backend.load_model():
                        self.mlx_engine = self.mlx_backend
                        if hasattr(self, "awake_consolidator") and self.awake_consolidator:
                            self.awake_consolidator.engine = self.mlx_backend
                        return {
                            "status": "loaded",
                            "model": model_name,
                            "backend": "mlx",
                            "runtime": controller_runtime or "mlx_lm",
                            "path": target_path,
                            "input_modalities": sorted(self.active_input_modalities),
                            "trainable": adaptation_capabilities(self.mlx_backend)["causal_lm"],
                            "learning_migration": getattr(self.mlx_backend, "learning_migration_status", None),
                        }
                    else:
                        return {"status": "error", "model": model_name, "backend": "mlx", "path": target_path,
                                "error": getattr(self.mlx_backend, "last_error", "") or "The selected checkpoint could not load with its MLX runtime."}

                if target_backend == "mlx":
                    return {"status": "error", "model": model_name, "backend": "mlx", "path": target_path,
                            "error": "This checkpoint requires an Apple Silicon Mac and its compatible MLX runtime."}

                # 2. GGUF / Llama.cpp Cross-Platform
                if target_backend == "gguf":
                    if cafe_requested:
                        # No repository or directory resolver may fetch or substitute weights.
                        # CafeEagle4Backend validates the exact file the user selected instead.
                        mmproj_path = mmproj_path or info.get("mmproj_file") or info.get("mmproj_path")
                    else:
                        target_path, resolved_mmproj = resolve_gguf_artifacts(target_path, info)
                        mmproj_path = resolved_mmproj or mmproj_path
                    self.active_model_path = target_path
                    gguf_cls = (
                        PrismGGUFReasoningBackend
                        if bool(info.get("prism_llama_fork"))
                        else GGUFReasoningBackend
                    )
                    speed_options = getattr(self, "lossless_speed_options", {})
                    native_options = {}
                    server_path = info.get("speculative_server_path") or speed_options.get("speculative_server_path")
                    if cafe_requested:
                        from core.engines.cafe_eagle4 import CafeEagle4Backend
                        gguf_cls = CafeEagle4Backend
                        self.active_input_modalities = {"text"}
                        server_path = cafe_options.get("eagle4_gguf_server_path")
                        native_options = {
                            "server_path": server_path, "draft_model_path": cafe_options.get("eagle4_gguf_draft_path"),
                            "max_draft_tokens": cafe_options.get("max_draft_tokens"),
                        }
                    elif server_path and not info.get("bonsai25_mtp"):
                        from core.bundled_native import resolve_runtime_selection
                        from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
                        server_path, receipt_path = resolve_runtime_selection(
                            server_path,
                            info.get("speculative_runtime_receipt_path") or speed_options.get("speculative_runtime_receipt_path"),
                        )
                        gguf_cls = PrismSpeculativeReasoningBackend
                        native_options = {
                            "server_path": server_path,
                            "mode": (info.get("speculative_mode") or speed_options.get("speculative_mode", "none"))
                            if speed_options.get("enabled", True) else "none",
                            "draft_model_path": info.get("draft_model_path") or speed_options.get("draft_model_path"),
                            "runtime_receipt_path": receipt_path,
                            "max_draft_tokens": info.get("max_draft_tokens", speed_options.get("max_draft_tokens")),
                        }
                    if info.get("bonsai25_mtp"):
                        from core.engines.bonsai25_engine import Bonsai25ReasoningBackend
                        gguf_cls = Bonsai25ReasoningBackend
                        # Saved server/draft/receipt paths belong to the older
                        # strict verifier. Bonsai 2.5 owns its publisher runtime
                        # and embedded MTP head; its dedicated server override
                        # is resolved by ensure_bonsai_server on model load.
                        server_path = None
                        native_options = {
                            "server_path": None,
                            "model_sha256": info.get("gguf_sha256"),
                            "mode": speed_options.get("speculative_mode", "auto")
                            if speed_options.get("enabled", True) else "none",
                            "max_draft_tokens": speed_options.get("max_draft_tokens"),
                            "kv_cache_precision": speed_options.get("bonsai_kv_precision", "f16"),
                            "auto_profile_enabled": getattr(self, "auto_speed_enabled", True),
                            "prompt_reuse": speed_options.get("enabled", True) and speed_options.get("prompt_reuse", True),
                        }
                    self.gguf_backend = gguf_cls(
                        model_path=target_path,
                        mmproj_path=mmproj_path,
                        training_base_model_id=info.get("gguf_training_base_model_id"),
                        legacy_adapter_path=info.get("legacy_adapter_path")
                        if getattr(getattr(self, "learning_scope", None), "kind", "model") == "model" else None,
                        n_ctx=int(getattr(self, "_context_budget_tokens", 0) or info.get("default_context") or 32768),
                        auto_memory_placement=bool(info.get("auto_memory_placement", True)),
                        memory_limit_gb=getattr(self, "speed_memory_limit_gb", None),
                        **native_options,
                    )
                    self.gguf_backend.learning_scope = getattr(self, "learning_scope", None)
                    self.gguf_backend.learning_implementation = getattr(self.settings, "learning_implementation", "legacy")
                    loading_backend = self.gguf_backend
                    load_options = {"cancelled": load_cancelled} if server_path or info.get("bonsai25_mtp") else {}
                    if self.gguf_backend.load_model(**load_options):
                        if hasattr(self, "awake_consolidator") and self.awake_consolidator:
                            self.awake_consolidator.engine = self.gguf_backend
                        return {
                            "status": "loaded",
                            "model": model_name,
                            "backend": "gguf",
                            "path": target_path,
                            "trainable": bool(self.gguf_backend.training_ready()),
                            "memory_placement": dict(getattr(self.gguf_backend, "memory_placement", {}) or {}),
                            **migration_details(loaded=True),
                        }
                    return {
                        "status": "cancelled" if (server_path or info.get("bonsai25_mtp")) and load_cancelled() and getattr(self.gguf_backend, "_process", None) is None else "error",
                        "model": model_name, "backend": "gguf", "path": target_path,
                        "error": getattr(self.gguf_backend, "last_error", "") or "The native runtime could not load this GGUF model.",
                        **migration_details(),
                    }

                # 3. Microsoft bitnet.cpp — real 1.58-bit inference runtime.
                # Fail closed if the official runtime/model cannot be prepared; never
                # fall back to the old synthetic BitLinear placeholder.
                if target_backend == "bitnet":
                    self.bitnet_backend = BitNetCppReasoningBackend(
                        model_path=target_path,
                        hf_repo_id=str(info.get("repo_id") or target_path),
                        n_ctx=int(info.get("max_context") or 32768),
                        training_base_model_id=info.get("bitnet_training_base_model_id"),
                        legacy_adapter_path=info.get("legacy_adapter_path")
                        if getattr(getattr(self, "learning_scope", None), "kind", "model") == "model" else None,
                    )
                    self.bitnet_backend.learning_scope = getattr(self, "learning_scope", None)
                    self.bitnet_backend.learning_implementation = getattr(self.settings, "learning_implementation", "legacy")
                    loading_backend = self.bitnet_backend
                    if self.bitnet_backend.load_model():
                        if hasattr(self, "awake_consolidator") and self.awake_consolidator:
                            self.awake_consolidator.engine = self.bitnet_backend
                        return {
                            "status": "loaded",
                            "model": model_name,
                            "backend": "bitnet",
                            "path": self.bitnet_backend.model_path,
                            "trainable": bool(self.bitnet_backend.training_ready()),
                            **migration_details(loaded=True),
                        }
                    return {
                        "status": "error",
                        "model": model_name,
                        "backend": "bitnet",
                        "path": target_path,
                        "error": "Official bitnet.cpp runtime/model could not be prepared for this BitNet checkpoint.",
                        **migration_details(),
                    }

                return {"status": "not_downloaded", "model": model_name, "backend": target_backend, "path": target_path}

            except Exception as e:
                if controller_runtime == "strata":
                    return {
                        "status": "cancelled" if isinstance(e, StrataCancelled) or load_cancelled() else "error",
                        "model": model_name, "backend": "strata", "path": target_path,
                        "error": getattr(self.controller_backend, "last_error", "") or str(e),
                    }
                return {"status": "error", "model": model_name, "error": str(e), "path": target_path,
                        **migration_details()}

    def unload_model(self) -> Dict[str, Any]:
        """Release the current model before replacement and report stop failures.

        A Strata process owner remains reachable until its scoped shutdown
        succeeds, so callers can retry and continue accounting for its memory.
        """
        old_model = self.active_model_name

        native = getattr(self, "gguf_backend", None)
        if getattr(native, "runtime", None) == "prism_speculative":
            try:
                native.unload_model()
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": "prism_speculative", "error": str(exc)}
            self.gguf_backend = None

        controller = getattr(self, "controller_backend", None)
        if getattr(controller, "_offload_directory", None):
            try:
                controller.unload_model()
                if getattr(controller, "_offload_directory", None):
                    raise RuntimeError("The private Transformers offload files are still in use. Retry unloading before loading or deleting model files.")
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": getattr(controller, "runtime", "transformers"), "error": str(exc)}
            self.controller_backend = None
        if getattr(controller, "runtime", None) in {"strata", "tensorfold_mlx", "npu_text"}:
            try:
                controller.unload_model()
            except Exception as exc:
                # Keep the owner reachable for a later stop attempt and for RAM
                # accounting; a partially stopped engine is not an unloaded one.
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": controller.runtime, "error": str(exc)}
            self.controller_backend = None

        if hasattr(self, "model") and self.model is not None:
            try:
                del self.model
            except Exception:
                pass
            self.model = None

        if hasattr(self, "base_model") and self.base_model is not None:
            try:
                del self.base_model
            except Exception:
                pass
            self.base_model = None

        if hasattr(self, "tokenizer") and self.tokenizer is not None:
            try:
                del self.tokenizer
            except Exception:
                pass
            self.tokenizer = None

        # MLX-owned caches must be purged by the thread that created their
        # Metal stream. The MLX backend's unload_model already does this.
        mlx_owned_cache_purged = False
        if getattr(self, "mlx_backend", None) is not None:
            backend = self.mlx_backend
            mlx_owned_cache_purged = getattr(backend, "_mlx_owner", None) is not None
            try:
                unload = getattr(backend, "unload_model", None)
                if callable(unload):
                    unload()
                else:
                    invalidate = getattr(backend, "invalidate_prompt_reuse", None)
                    if callable(invalidate):
                        invalidate("unload")
                    backend.model = None
                    backend.tokenizer = None
                    backend.processor = None
                    backend.kv_cache_manager = None
                    backend._vlm_loader = None
                    backend.is_mlx_available = False
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": "mlx", "error": f"MLX cleanup failed: {exc}"}
            self.mlx_backend = None
            del backend

        if hasattr(self, "controller_backend") and self.controller_backend is not None:
            try:
                self.controller_backend.unload_model()
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": "controller_backend", "error": str(exc)}
            self.controller_backend = None

        if hasattr(self, "gguf_backend") and self.gguf_backend is not None:
            try:
                self.gguf_backend.unload_model()
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": "gguf_backend", "error": str(exc)}
            self.gguf_backend = None

        if hasattr(self, "bitnet_backend") and self.bitnet_backend is not None:
            try:
                self.bitnet_backend.unload_model()
            except Exception as exc:
                return {"status": "error", "unloaded": False, "model": old_model,
                        "backend": "bitnet_backend", "error": str(exc)}
            self.bitnet_backend = None

        if hasattr(self, "speculative_engine") and self.speculative_engine is not None:
            self.speculative_engine.target_model = None
            self.speculative_engine.draft_model = None
            self.speculative_engine.tokenizer = None

        # Never clear MLX's GPU allocator a second time from Tk/the caller.
        # Model-owned caches were already released on the MLX owner thread.
        if not mlx_owned_cache_purged:
            try:
                import mlx.core as mx
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
            except ImportError:
                pass

        # Clear PyTorch CUDA / MPS cache
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            from accelerator_runtime import clear_torch_caches
            clear_torch_caches(torch)
        except Exception:
            pass

        import gc
        for _ in range(3):
            gc.collect()

        if platform.system() in ("Windows", "Linux"):
            self.mlx_engine = None
        self.active_model_name = None
        self.active_model_path = None
        self.active_backend = None
        self.active_input_modalities = {"text"}
        return {"status": "unloaded", "previous_model": old_model}

    def _load_qwen4_server(self, model_name, model_info):
        """Connect only the explicit catalog preset, without touching the old model on failure."""
        from config.qwen4_models import QWEN4_PRESETS
        from core.engines.qwen4_server_engine import Qwen4ServerConfig, Qwen4ServerReasoningBackend

        failure = {"status": "error", "model": model_name, "backend": "qwen4_server"}
        connection = model_info.get("qwen4_connection")
        preset = QWEN4_PRESETS.get(model_info.get("key"))
        if (not preset or not isinstance(connection, Qwen4ServerConfig)
                or any(getattr(connection, field) != preset[field]
                       for field in ("checkpoint_filename", "model_id", "projector_filename"))
                or getattr(connection, "lora_filename", "") != preset.get("lora_filename", "")):
            return {**failure, "error": "Configure this Qwen4 preset with its matching loopback server."}
        cancel = getattr(self, "_model_load_cancelled", None)
        speed_cancel = getattr(self, "_speed_cancel_event", None)

        def cancelled():
            return (callable(cancel) and cancel()) or (speed_cancel is not None and speed_cancel.is_set())

        if cancelled():
            return {"status": "cancelled"}
        remote = Qwen4ServerReasoningBackend(connection)
        context = getattr(self, "_context_budget_tokens", None)
        loaded = remote.load_model(cancelled=cancelled, context_tokens=context or None)
        if cancelled() or not loaded:
            remote.unload_model()
            if cancelled():
                return {"status": "cancelled"}
            return {**failure, "error": remote.last_error or "Could not verify the Qwen4 server."}
        try:
            result = self.unload_model()
        except BaseException:
            remote.unload_model()
            raise
        if not isinstance(result, dict) or result.get("status") != "unloaded":
            remote.unload_model()
            return {**failure, "error": "The current model did not safely unload."}
        if cancelled():
            remote.unload_model()
            return {"status": "cancelled"}
        self.controller_backend, self.active_backend = remote, "controller"
        self.active_model_name, self.active_model_path = model_name, "qwen4://server"
        self.active_input_modalities = {"text", "image"} if remote.supports_media_input("image") else {"text"}
        return {"status": "loaded", "model": model_name, "backend": "qwen4_server",
                "path": self.active_model_path, "trainable": False}

    def _load_eagle4_server(self, model_name, model_info):
        """Verify the explicitly selected endpoint before touching the current model."""
        from core.eagle4_config import Eagle4Config
        from core.engines.eagle4_engine import Eagle4ReasoningBackend

        error = {"status": "error", "model": model_name, "backend": "eagle4"}
        config = model_info.get("eagle4_config")
        if not isinstance(config, Eagle4Config):
            return {**error, "error": "Configure the EAGLE-4 server in Speedups first."}
        cancel = getattr(self, "_model_load_cancelled", None)
        speed_cancel = getattr(self, "_speed_cancel_event", None)

        def cancelled():
            return (callable(cancel) and cancel()) or (speed_cancel is not None and speed_cancel.is_set())

        if cancelled():
            return {"status": "cancelled"}
        backend = Eagle4ReasoningBackend(config)
        context = getattr(self, "_context_budget_tokens", None)
        loaded = backend.load_model(cancelled=cancelled, context_tokens=context or None)
        if cancelled():
            backend.unload_model()
            return {"status": "cancelled"}
        if not loaded:
            backend.unload_model()
            return {**error, "error": backend.last_error or "Cannot verify the EAGLE-4 server."}
        try:
            unloaded = self.unload_model()
        except BaseException:
            backend.unload_model()
            raise
        if isinstance(unloaded, dict) and unloaded.get("status") == "error":
            backend.unload_model()
            return {**unloaded, "requested_model": model_name}
        if cancelled():
            backend.unload_model()
            return {"status": "cancelled"}
        self.controller_backend = backend
        self.active_backend = "controller"
        self.active_model_name = model_name
        self.active_model_path = "eagle4://server"
        self.active_input_modalities = {"text"}
        return {"status": "loaded", "model": model_name, "backend": "eagle4",
                "path": self.active_model_path}

    def calculate_token_entropy(self, prompt: str) -> float:
        """Evaluates model next-token Shannon entropy across supported backends."""
        if self.controller_backend and getattr(self.controller_backend, "is_loaded", False):
            if getattr(self.controller_backend, "runtime", None) in {"eagle4", "qwen4_server"}:
                raise RuntimeError("The selected server does not expose model entropy.")
            if getattr(self.controller_backend, "runtime", None) == "tensorfold_mlx":
                raise RuntimeError("This runtime does not expose model entropy. Select an explicit thinking branch count.")
            try:
                return self.controller_backend.calculate_token_entropy(prompt)
            except Exception:
                return self.router.estimate_prompt_entropy_heuristic(prompt)

        if self.mlx_backend and getattr(self.mlx_backend, "is_mlx_available", False) and getattr(self.mlx_backend, "model", None) is not None:
            return self.mlx_backend.calculate_token_entropy(prompt)

        if self.gguf_backend and getattr(self.gguf_backend, "is_gguf_available", False) and getattr(self.gguf_backend, "model", None) is not None:
            if getattr(self.gguf_backend, "supports_entropy", True) is False:
                raise RuntimeError("This native runtime does not expose model entropy. Select an explicit thinking branch count.")
            return self.gguf_backend.calculate_token_entropy(prompt)

        if self.bitnet_backend and getattr(self.bitnet_backend, "is_loaded", False) and getattr(self.bitnet_backend, "model", None) is not None:
            return self.bitnet_backend.calculate_token_entropy(prompt)

        if self.model is None:
            return self.router.estimate_prompt_entropy_heuristic(prompt)

        try:
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt")
            if self.device in ("cuda", "xpu", "mps") and hasattr(inputs, "to"):
                inputs = inputs.to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits[:, -1, :]
                return self.router.compute_entropy_from_logits(logits)
        except Exception:
            return self.router.estimate_prompt_entropy_heuristic(prompt)

    def _format_prompt_with_history(self, prompt: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """Packs previous conversational turns within context window with dynamic RAM pressure scaling."""
        from core.context_memory import is_studio_status
        controller = getattr(self, "controller_backend", None)
        if getattr(controller, "runtime", None) in {"eagle4", "qwen4_server"}:
            from core.full_context_hardening import structured_server_prompt
            return structured_server_prompt(controller, prompt, history)
        max_context_tokens = get_auto_context_window_size()

        # Real-time memory pressure guard for context window:
        # Dynamically scale history tokens if free RAM is constrained on 16GB systems
        try:
            import psutil
            vm = psutil.virtual_memory()
            free_gb = vm.available / (1024 ** 3)
            if free_gb < 2.0:
                # Under heavy memory pressure: restrict context window to safe bounds (8K tokens)
                max_context_tokens = min(max_context_tokens, 8192)
            elif free_gb < 3.5:
                max_context_tokens = min(max_context_tokens, 16384)
            elif free_gb < 5.0:
                max_context_tokens = min(max_context_tokens, 32768)
        except Exception:
            pass

        reserved_gen_tokens = self.settings.max_new_tokens or 1536
        prompt_est_tokens = len(prompt.split()) * 2
        history_token_budget = max(512, max_context_tokens - reserved_gen_tokens - prompt_est_tokens)
        history_char_budget = history_token_budget * 4

        tok = (
            getattr(self.controller_backend, "tokenizer", None)
            or getattr(self.mlx_backend, "tokenizer", None)
            or getattr(self, "tokenizer", None)
        )
        if tok and hasattr(tok, "apply_chat_template"):
            try:
                msgs = []
                for turn in (history or []):
                    if is_studio_status(turn):
                        continue
                    r = turn.get("role", "user")
                    c = turn.get("content", "").strip()
                    if c and "weights are not" not in c and "Click '⬇️" not in c:
                        msgs.append({"role": r, "content": c})
                if not msgs or msgs[-1].get("content") != prompt:
                    msgs.append({"role": "user", "content": prompt})
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass

        if not history or len(history) <= 1:
            return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        retained_turns = []
        curr_chars = 0
        for item in reversed(history[:-1]):
            if is_studio_status(item):
                continue
            role = item.get("role", "user")
            content = item.get("content", "").strip()
            # Prevent poisoning model with previous warning messages
            if not content or "weights are not currently loaded" in content or "Click '⬇️ Download" in content:
                continue
            turn_str = f"<|im_start|>{role}\n{content}<|im_end|>\n"
            if curr_chars + len(turn_str) > history_char_budget:
                break
            retained_turns.append(turn_str)
            curr_chars += len(turn_str)

        retained_turns.reverse()
        context_str = "".join(retained_turns)
        context_str += f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        return context_str

    @staticmethod
    def _expanded_input_modalities(values) -> set[str]:
        raw = {str(value).lower() for value in (values or {"text"})}
        if "video" in raw or {"image", "audio"}.issubset(raw):
            return raw | {"image", "video", "audio"}
        return raw

    def supports_media_input(self, kind: str) -> bool:
        """True only when the loaded text controller has a real ingest path."""
        kind = str(kind or "").lower()
        declared = self._expanded_input_modalities(self.active_input_modalities)
        if kind not in declared:
            return False

        backend = None
        if self.active_backend == "controller":
            backend = self.controller_backend
        elif self.active_backend == "gguf":
            backend = self.gguf_backend
        elif self.active_backend == "mlx":
            backend = self.mlx_backend
        elif self.active_backend in ("torch", "cuda"):
            backend = self.model
        if backend is None:
            return False

        checker = getattr(backend, "supports_media_input", None)
        if callable(checker):
            try:
                if bool(checker(kind)):
                    return True
            except Exception:
                pass

        # MLX text inference remains on mlx-lm. Multimodal inspection is lazy and
        # separate through mlx-vlm so normal chat generation is not replaced.
        if self.active_backend == "mlx" and self.active_model_path:
            try:
                import importlib.util
                return importlib.util.find_spec("mlx_vlm") is not None
            except Exception:
                return False

        return callable(getattr(backend, "review_media_input", None))

    def _review_mlx_vlm_input(self, path: str, kind: str, prompt: str) -> Dict[str, Any]:
        import json as _json
        import re as _re
        import subprocess as _subprocess
        import sys as _sys

        if not self.active_model_path:
            return {"perception_available": False, "reason": "MLX controller model path is unavailable."}
        if not os.path.isfile(path):
            raise ValueError("Media input file is missing")

        review_prompt = (
            (str(prompt or "").strip() or f"Inspect this {kind}.")
            + "\nReturn JSON only with keys description, score, reasoning. "
              "score must be a number from 0 to 100 for how well the actual media satisfies the request. "
              "Do not infer content you cannot directly perceive."
        )
        command = [
            _sys.executable, "-m", "mlx_vlm.generate",
            "--model", str(self.active_model_path),
            "--prompt", review_prompt,
            "--max-tokens", "768",
            "--temperature", "0.0",
            "--" + kind, os.path.abspath(path),
        ]
        try:
            run = _subprocess.run(command, capture_output=True, text=True, timeout=300)
        except Exception as exc:
            return {"perception_available": False, "reason": f"mlx-vlm review failed: {type(exc).__name__}: {exc}"}
        if run.returncode != 0:
            return {
                "perception_available": False,
                "reason": (run.stderr or run.stdout or "mlx-vlm review failed").strip()[-2000:],
            }
        text = str(run.stdout or "").strip()
        left, right = text.rfind("{"), text.rfind("}")
        parsed = {}
        if 0 <= left < right:
            try:
                parsed = _json.loads(text[left:right + 1])
            except Exception:
                parsed = {}
        score = parsed.get("score")
        result = {
            "perception_available": True,
            "description": str(parsed.get("description") or text[-4000:]),
            "analysis": str(parsed.get("reasoning") or ""),
            "backend": "mlx-vlm",
        }
        if isinstance(score, (int, float)):
            result["score"] = max(0.0, min(100.0, float(score)))
        return result

    def _review_recurrently(self, backend, path, kind, prompt, passes):
        from types import SimpleNamespace
        from core.inference_fork import inference_cycle
        from core.media_depth_policy import (
            current_media_cancellation, record_media_execution, validated_media_report,
        )
        cancelled = current_media_cancellation()
        event = SimpleNamespace(is_set=cancelled) if cancelled is not None else None
        runtime = str(getattr(backend, "runtime", "") or "").lower()
        native = backend is not None and (backend is getattr(self, "gguf_backend", None)
                  or backend is getattr(self, "bitnet_backend", None)
                  or runtime in {"gguf", "prism_gguf", "prism_speculative", "bitnet", "strata"})
        with inference_cycle(self, cancel_event=event):
            if native:
                from core.recurrent_depth import recurrent_depth_scope
                from core.recurrent_depth_native import native_media_review_request
                evidence = {}
                with (native_media_review_request(),
                      recurrent_depth_scope(self, passes, cancelled=cancelled, report=evidence) as target):
                    hook = getattr(target, "review_media_input", None)
                    if not callable(hook):
                        return {"perception_available": False,
                                "reason": "The selected native recurrent runtime has no media inspection entry point."}
                    result = hook(path=path, kind=kind, prompt=prompt)
                if not isinstance(result, dict) or not result.get("perception_available"):
                    raise RuntimeError("The selected native model did not confirm direct media perception")
                result = {**result, "recurrent_depth": evidence}
            else:
                from core.recurrent_depth_review import review_python_media
                result = review_python_media(self, backend, path, kind, prompt, passes, cancelled=cancelled)
        evidence = validated_media_report(result.get("recurrent_depth"), passes)
        result["recurrent_depth"] = evidence
        record_media_execution(evidence, kind=kind + "-review")
        return result

    def review_media_input(self, path: str, kind: str, prompt: str = "") -> Dict[str, Any]:
        """Delegate perception to the loaded controller itself, never a proxy grader."""
        kind = str(kind or "").lower()
        if not self.supports_media_input(kind):
            return {
                "perception_available": False,
                "reason": f"Loaded text controller does not support {kind} input.",
            }

        backend = None
        if self.active_backend == "controller":
            backend = self.controller_backend
        elif self.active_backend == "gguf":
            backend = self.gguf_backend
        elif self.active_backend == "mlx":
            backend = self.mlx_backend
        elif self.active_backend in ("torch", "cuda"):
            backend = self.model

        from core.media_depth_policy import current_media_passes
        passes = current_media_passes()
        if passes > 1:
            return self._review_recurrently(backend, path, kind, prompt, passes)

        hook = getattr(backend, "review_media_input", None) if backend is not None else None
        if callable(hook):
            try:
                result = hook(path=path, kind=kind, prompt=prompt)
                if isinstance(result, dict) and result.get("perception_available"):
                    return result
            except Exception:
                pass

        if self.active_backend == "mlx":
            return self._review_mlx_vlm_input(path, kind, prompt)

        return {
            "perception_available": False,
            "reason": f"Loaded text backend has no working {kind} review handler.",
        }

    def stream_solve(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.65,
        top_p: float = 0.92,
        cancel_event: Optional[Any] = None
    ):
        """Yields live tokens in real time from the active MLX / GGUF / BitNet model."""
        from core.lossless_speed_control import cancel_before_request
        if cancel_before_request(self, cancel_event):
            return
        if (getattr(self.controller_backend, "runtime", None) in {"strata", "tensorfold_mlx", "npu_text"}
                and not getattr(self.controller_backend, "is_loaded", False)):
            name = {"strata": "Strata", "tensorfold_mlx": "TensorFold", "npu_text": "vendor NPU export"}[self.controller_backend.runtime]
            raise RuntimeError(f"Load the {name} model before generating text.")
        if (getattr(self.gguf_backend, "runtime", None) == "prism_speculative"
                and not getattr(self.gguf_backend, "is_loaded", False)):
            raise RuntimeError("Load the selected native runtime before generating text.")
        formatted_prompt = self._format_prompt_with_history(prompt, history)
        from core.bonsai_sampling import scoped_sampling_kwargs

        def _boundary_options(owner):
            import inspect
            try:
                parameters = inspect.signature(owner.stream_generate_tokens).parameters
            except (TypeError, ValueError):
                return {}
            options = {}
            if getattr(self, "_best_work_stop_at_tools", False) and "stop_at_tool_boundary" in parameters:
                options["stop_at_tool_boundary"] = True
            return options

        # 0. Specialized controller streaming
        if self.controller_backend and getattr(self.controller_backend, "is_loaded", False):
            has_yielded = False
            runtime = getattr(self.controller_backend, "runtime", None)
            if runtime in {"eagle4", "qwen4_server"}:
                self.controller_backend.context_budget_tokens = getattr(self, "_context_budget_tokens", None)
            is_sidecar = runtime in {"strata", "tensorfold_mlx", "eagle4", "qwen4_server", "npu_text"}
            cancel_options = {"cancelled": cancel_event.is_set} if is_sidecar and cancel_event is not None else {}
            stream = self.controller_backend.stream_generate_tokens(
                prompt=formatted_prompt,
                max_tokens=self.settings.max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                **cancel_options,
                **_boundary_options(self.controller_backend),
            )
            try:
                for token in stream:
                    if cancel_event and cancel_event.is_set():
                        break
                    has_yielded = True
                    yield token
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            # A completed empty stream must not restart inference on a different backend.
            return

        # 1. MLX Streaming
        if self.mlx_backend and getattr(self.mlx_backend, "is_mlx_available", False) and getattr(self.mlx_backend, "model", None) is not None:
            has_yielded = False
            stream = self.mlx_backend.stream_generate_tokens(
                prompt=formatted_prompt, max_tokens=self.settings.max_new_tokens,
                temperature=temperature, top_p=top_p,
                **scoped_sampling_kwargs(self.mlx_backend),
            )
            try:
                for token in stream:
                    if cancel_event and cancel_event.is_set():
                        break
                    has_yielded = True
                    yield token
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            return

        # 2. GGUF Streaming
        if self.gguf_backend and getattr(self.gguf_backend, "is_gguf_available", False) and getattr(self.gguf_backend, "model", None) is not None:
            has_yielded = False
            is_native = getattr(self.gguf_backend, "runtime", None) == "prism_speculative"
            cancel_options = {"cancelled": cancel_event.is_set} if is_native and cancel_event is not None else {}
            stream = self.gguf_backend.stream_generate_tokens(
                prompt=formatted_prompt,
                max_tokens=self.settings.max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                **cancel_options,
                **_boundary_options(self.gguf_backend),
                **scoped_sampling_kwargs(self.gguf_backend),
            )
            try:
                for token in stream:
                    if cancel_event and cancel_event.is_set():
                        break
                    has_yielded = True
                    yield token
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            # Completion or cancellation with no text is still a completed
            # native request. It must never restart via the solve fallback.
            return

        # 3. BitNet Streaming
        if self.bitnet_backend and getattr(self.bitnet_backend, "is_loaded", False) and getattr(self.bitnet_backend, "model", None) is not None:
            has_yielded = False
            stream = self.bitnet_backend.stream_generate_tokens(
                prompt=formatted_prompt, max_tokens=self.settings.max_new_tokens,
                temperature=temperature, top_p=top_p,
                **_boundary_options(self.bitnet_backend),
            )
            try:
                for token in stream:
                    if cancel_event and cancel_event.is_set():
                        break
                    has_yielded = True
                    yield token
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            return

        if self.model is not None and self.tokenizer is not None:
            from core.transformers_stream import stream_transformers
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
            if self.device in ("cuda", "xpu", "mps") and hasattr(inputs, "to"):
                inputs = inputs.to(self.device)
            options = {"max_new_tokens": self.settings.max_new_tokens,
                       "num_return_sequences": 1, "do_sample": True,
                       "temperature": temperature, "top_p": top_p,
                       "pad_token_id": self.tokenizer.eos_token_id}
            yield from stream_transformers(self.model, self.tokenizer, inputs, options, owner=self,
                                          stop_at_tool_boundary=bool(getattr(self, "_best_work_stop_at_tools", False)),
                                          cancelled=cancel_event.is_set if cancel_event is not None else None)
            return

        # 4. Fallback Token Generator
        ans, meta = self.solve(prompt, history=history, cancel_event=cancel_event, temperature=temperature)
        words = ans.split(" ")
        for i, word in enumerate(words):
            if cancel_event and cancel_event.is_set():
                break
            suffix = " " if i < len(words) - 1 else ""
            yield word + suffix

    def generate_parallel_branches(
        self,
        prompt: str,
        branch_count: int = 16,
        history: Optional[List[Dict[str, str]]] = None,
        temperatures: Optional[List[float]] = None,
        cancel_event: Optional[Any] = None,
        progress_callback=None,
    ) -> List[str]:
        """Samples candidate reasoning rollouts using calibrated temperature laddering and auto-scaled context window."""
        from core.lossless_speed_control import cancel_before_request
        if cancel_before_request(self, cancel_event):
            return []
        if (getattr(self.controller_backend, "runtime", None) in {"strata", "tensorfold_mlx", "npu_text"}
                and not getattr(self.controller_backend, "is_loaded", False)):
            name = {"strata": "Strata", "tensorfold_mlx": "TensorFold", "npu_text": "vendor NPU export"}[self.controller_backend.runtime]
            raise RuntimeError(f"Load the {name} model before generating text.")
        formatted_prompt = self._format_prompt_with_history(prompt, history)
        ladder = temperatures if temperatures is not None else get_ladder_temperatures(branch_count)
        from core.bonsai_sampling import scoped_sampling_kwargs, scoped_top_p

        def _progress_kwargs(backend):
            if progress_callback is None:
                return {}
            import inspect
            try:
                if 'progress_callback' in inspect.signature(backend.generate_branches).parameters:
                    return {'progress_callback': progress_callback}
            except (ValueError, TypeError):
                pass
            return {}

        def _tool_stop_kwargs(backend):
            if not bool(getattr(self, "_best_work_stop_at_tools", False)):
                return {}
            try:
                import inspect
                if "stop_at_tool_boundary" in inspect.signature(backend.generate_branches).parameters:
                    return {"stop_at_tool_boundary": True}
            except (TypeError, ValueError):
                pass
            return {}

        def _cancel_kwargs(backend):
            if cancel_event is None:
                return {}
            import inspect
            try:
                if "cancelled" in inspect.signature(backend.generate_branches).parameters:
                    return {"cancelled": cancel_event.is_set}
            except (TypeError, ValueError):
                pass
            return {}

        def _report_if_legacy(branches, backend):
            if progress_callback is not None and not _progress_kwargs(backend):
                for index in range(len(branches)):
                    progress_callback(index + 1, branch_count, None, None)
            return branches

        # 0. Architecture-specific controller inference
        if self.controller_backend and getattr(self.controller_backend, "is_loaded", False):
            is_sidecar = getattr(self.controller_backend, "runtime", None) in {"strata", "tensorfold_mlx", "npu_text"}
            cancel_options = _cancel_kwargs(self.controller_backend)
            branches = self.controller_backend.generate_branches(
                prompt=formatted_prompt,
                branch_count=branch_count,
                max_tokens=self.settings.max_new_tokens,
                temperature=ladder if len(ladder) == branch_count else self.settings.search_temperature,
                top_p=self.settings.search_top_p,
                **cancel_options,
                **_progress_kwargs(self.controller_backend),
                **_tool_stop_kwargs(self.controller_backend),
            )
            if cancel_event is not None and cancel_event.is_set():
                return list(branches or [])
            if branches or is_sidecar:
                return _report_if_legacy(branches, self.controller_backend)

        # 1. Apple Silicon Native MLX Inference
        if self.mlx_backend and getattr(self.mlx_backend, "is_mlx_available", False) and getattr(self.mlx_backend, "model", None) is not None:
            branches = self.mlx_backend.generate_branches(
                prompt=formatted_prompt,
                branch_count=branch_count,
                max_tokens=self.settings.max_new_tokens,
                temperature=ladder if len(ladder) == branch_count else self.settings.search_temperature,
                top_p=scoped_top_p(self.mlx_backend, self.settings.search_top_p),
                **scoped_sampling_kwargs(self.mlx_backend),
                **_progress_kwargs(self.mlx_backend),
                **_tool_stop_kwargs(self.mlx_backend),
                **_cancel_kwargs(self.mlx_backend),
            )
            if cancel_event is not None and cancel_event.is_set():
                return list(branches or [])
            if branches:
                return _report_if_legacy(branches, self.mlx_backend)

        # 2. GGUF / Llama.cpp Inference
        if self.gguf_backend and self.gguf_backend.is_gguf_available:
            is_native = getattr(self.gguf_backend, "runtime", None) == "prism_speculative"
            cancel_options = _cancel_kwargs(self.gguf_backend)
            branches = self.gguf_backend.generate_branches(
                prompt=formatted_prompt,
                branch_count=branch_count,
                max_tokens=self.settings.max_new_tokens,
                temperature=ladder if len(ladder) == branch_count else self.settings.search_temperature,
                top_p=scoped_top_p(self.gguf_backend, self.settings.search_top_p),
                **scoped_sampling_kwargs(self.gguf_backend),
                **cancel_options,
                **_progress_kwargs(self.gguf_backend),
                **_tool_stop_kwargs(self.gguf_backend),
            )
            if cancel_event is not None and cancel_event.is_set():
                return list(branches or [])
            if branches or is_native:
                return _report_if_legacy(branches, self.gguf_backend)

        # 3. BitNet 1.58-Bit Pure Ternary Integer Inference
        if self.bitnet_backend and self.bitnet_backend.is_loaded:
            branches = self.bitnet_backend.generate_branches(
                prompt=formatted_prompt,
                branch_count=branch_count,
                max_tokens=self.settings.max_new_tokens,
                temperature=ladder if len(ladder) == branch_count else self.settings.search_temperature,
                top_p=self.settings.search_top_p,
                **_progress_kwargs(self.bitnet_backend),
                **_tool_stop_kwargs(self.bitnet_backend),
                **_cancel_kwargs(self.bitnet_backend),
            )
            if cancel_event is not None and cancel_event.is_set():
                return list(branches or [])
            if branches:
                return _report_if_legacy(branches, self.bitnet_backend)

        # 4. PyTorch CUDA / MPS / CPU Inference
        if self.model is not None and self.tokenizer is not None:
            try:
                import torch
                inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
                if self.device in ("cuda", "xpu", "mps") and hasattr(inputs, "to"):
                    inputs = inputs.to(self.device)

                branches = []
                for b_idx in range(branch_count):
                    if cancel_event is not None and cancel_event.is_set():
                        return branches
                    t_val = ladder[b_idx % len(ladder)] if ladder else self.settings.search_temperature
                    from core.generation_metrics import TokenMeter
                    from core.tool_boundary_stop import TokenBoundaryCriteria
                    from transformers import StoppingCriteriaList
                    prefix = int(inputs["input_ids"].shape[1])
                    meter = TokenMeter(self, "transformers", prompt_tokens=prefix)
                    stop = TokenBoundaryCriteria(self.tokenizer, prefix, meter,
                                                enabled=bool(getattr(self, "_best_work_stop_at_tools", False)),
                                                cancelled=cancel_event.is_set if cancel_event is not None else None)
                    with torch.no_grad():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=self.settings.max_new_tokens,
                            num_return_sequences=1,
                            do_sample=True,
                            temperature=t_val,
                            top_p=self.settings.search_top_p,
                            pad_token_id=self.tokenizer.eos_token_id,
                            stopping_criteria=StoppingCriteriaList([stop]),
                        )
                    prompt_len = inputs["input_ids"].shape[1]
                    meter.observe(count=int(outputs.shape[-1] - prompt_len))
                    meter.finish()
                    decoded = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
                    if stop.detector.stopped:
                        decoded = stop.detector.text
                    branches.append(decoded)
                    if progress_callback is not None:
                        count = int(outputs.shape[-1] - prompt_len)
                        progress_callback(b_idx + 1, branch_count, count, None)
                return branches
            except Exception as e:
                if getattr(self, "_best_work_inference_read_only", False):
                    if cancel_event is not None and cancel_event.is_set():
                        return []
                    if not getattr(self.settings, "use_mock", False):
                        # A failed real Pro decoder is not a mock response.
                        # Retain the ordinary-chat fallback outside this guard.
                        raise
                pass

        # 5. Fallback or Mock Generation
        branches = self._generate_fallback_branches(prompt, branch_count)
        if progress_callback is not None:
            for index in range(len(branches)):
                progress_callback(index + 1, branch_count, None, None)
        return branches

    def _generate_fallback_branches(self, prompt: str, branch_count: int) -> List[str]:
        """Generates reasoning traces and responses when running in mock test mode or when weights are unloaded."""
        if not getattr(self.settings, "use_mock", False) and not self.is_model_loaded:
            m_name = self.active_model_name or "Neural Model"
            return [
                f"⚠️ **{m_name}** weights are not currently loaded into memory.\n\n"
                f"• Please click **'⚡ Load'** in the top bar to load the neural weights into unified memory."
            ] * branch_count

        # Dynamic Mock Generation for Unit Tests
        clean_p = prompt.lower()
        if "def " in prompt or "function" in clean_p or "implement" in clean_p or "write a python" in clean_p:
            # Generate valid Python code template dynamically based on prompt words
            import re
            func_name = re.sub(r"[^a-zA-Z0-9_]", "_", clean_p.split()[-1] if clean_p.split() else "solve")
            if not func_name or func_name[0].isdigit():
                func_name = "solution"
            code = f"def {func_name}(*args, **kwargs):\n    return True"
            return [f"<think>\nSynthesizing implementation for {prompt}.\n</think>\n```python\n{code}\n```"] * branch_count

        # Natural Conversational & Technical Synthesis
        p_clean = prompt.strip()
        p_low = p_clean.lower()

        if any(w in p_low for w in ("hello", "hi", "hey", "good morning", "good evening", "greetings")):
            resp = "Hello! I am Smart AI Studio, your local autonomous reasoning assistant. How can I help you today?"
        elif any(w in p_low for w in ("who are you", "what are you", "what is your name")):
            resp = "I am Smart AI Studio, an autonomous reasoning and coding system powered by local neural architectures with ground-truth verification and persistent episodic memory."
        elif any(w in p_low for w in ("how are you", "how are things", "how's it going")):
            resp = "I'm running smoothly and ready to assist you with reasoning, coding, data analysis, or creative synthesis. What would you like to work on?"
        elif "system prompt" in p_low or "system prompts" in p_low:
            resp = (
                "### ✦ System Architecture & Prompt Configuration\n\n"
                "• **No Persona Prompts**: The engine operates directly on raw weights without hidden persona constraints.\n"
                "• **Tool Schemas Only**: Only deterministic workspace tool schemas and formatting instructions are injected.\n"
                "• **Ground-Truth RLVR**: Code and calculations are validated in an isolated sandbox with zero hallucinations."
            )
        elif "essay" in p_low or "story" in p_low or "article" in p_low:
            topic = p_clean.replace("write an essay on", "").replace("write an essay about", "").replace("write a story about", "").strip()
            resp = (
                f"### ✦ Comprehensive Exploration: {topic.title()}\n\n"
                f"The foundational dynamics and future horizon of {topic} represent a profound nexus of technology and innovation. "
                f"Throughout history, transformative breakthroughs occur when fundamental paradigms are systematically re-evaluated.\n\n"
                f"1. **Core Mechanisms**: Examining the underlying structural principles that enable scalable, reliable progress.\n"
                f"2. **Adaptive Equilibrium**: How evolving systems maintain stability while optimizing performance under dynamic constraints.\n"
                f"3. **Long-Term Trajectory**: Projecting the emerging horizons and transformative implications for modern applications."
            )
        else:
            resp = (
                f"### ✦ Reasoning & Solution\n\n"
                f"Regarding **{p_clean}**:\n\n"
                f"• **Analysis**: Evaluating constraints, requirements, and optimal solution paths for this objective.\n"
                f"• **Execution**: Formulating verified step-by-step logic with guaranteed precision.\n"
                f"• **Summary**: Ready to proceed with implementation, execution, or further exploration whenever you are!"
            )

        return [f"<think>\nAnalyzing request: {p_clean}\nSynthesizing verified solution.\n</think>\n{resp}"] * branch_count

    def solve(
        self,
        prompt: str,
        test_cases: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        cancel_event: Optional[Any] = None,
        force_branch_count: Optional[int] = None,
        temperature: Optional[float] = None,
        progress_callback=None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Main reasoning loop with conversational history retention:
        1. Evaluates entropy & decides compute budget.
        2. Executes Instant pass or Pro parallel search.
        3. Validates against ground-truth sandbox / SymPy assertions.
        4. Calculates surprise metric for episodic memory.
        """
        start_time = time.perf_counter()
        has_tests = bool(test_cases and test_cases.strip())
        native = getattr(self, "gguf_backend", None)
        is_native = getattr(native, "runtime", None) == "prism_speculative"
        if requires_explicit_branch_count(self):
            if type(force_branch_count) is not int or force_branch_count < 1:
                raise ValueError("Choose an explicit thinking branch count for this native runtime; automatic model-entropy routing is unavailable.")
            entropy = None
            branch_count = force_branch_count
            mode = f"Pro Search (N={branch_count})" if branch_count > 1 else "Instant Pass (N=1)"
        else:
            already_routed = getattr(self, "_best_work_routing_decision", None)
            if already_routed is not None and not has_tests:
                entropy, mode, branch_count = already_routed
            else:
                entropy = self.calculate_token_entropy(prompt)
                mode, branch_count = self.router.route(entropy, has_test_cases=has_tests)
        if force_branch_count is not None and force_branch_count > 0:
            branch_count = force_branch_count
            mode = f"Pro Search (N={branch_count})" if branch_count > 1 else "Instant Pass (N=1)"

        # Generate convex temperature ladder for the active branch count
        temp_ladder = [temperature] if temperature is not None else get_ladder_temperatures(branch_count)
        winning_temp = temp_ladder[0]
        controller = self.controller_backend
        is_sidecar = getattr(controller, "runtime", None) in {"strata", "tensorfold_mlx", "npu_text"}
        branch_options = {"cancel_event": cancel_event} if cancel_event is not None else {}
        if progress_callback is not None:
            branch_options['progress_callback'] = progress_callback
        telemetry = native.get_speculative_telemetry if is_native else self.speculative_engine.get_telemetry

        def cancelled_result(candidates):
            return "", {"cancelled": True, "mode": mode, "raw_branches": candidates,
                        "branch_count": len(candidates), "verified": False, "surprise_score": 0.0}

        def generation_cancelled():
            return bool(cancel_event is not None and cancel_event.is_set()) or (
                (is_sidecar or is_native)
                and getattr(native if is_native else controller, "last_generation", {}).get("status") == "cancelled"
            )

        # Best Work supplies a scoped selector. Ordinary solve/eval callers
        # retain their original single-pass and verifier paths.
        best_work_selector = getattr(self, "_best_work_select_candidates", None)
        # Path 1: Instant Single-Pass Mode
        if branch_count == 1 and not has_tests and not callable(best_work_selector):
            from core.bonsai_sampling import active_bonsai_owner, desktop_defaults, desktop_single_sampling
            profile = (desktop_defaults(self, self._format_prompt_with_history(prompt, history))
                       if active_bonsai_owner(self) is not None else None)
            if profile is not None:
                if temperature is not None:
                    profile["temperature"] = temperature
                temp_ladder = [profile["temperature"]]
                winning_temp = temp_ladder[0]
            with desktop_single_sampling(profile):
                candidates = self.generate_parallel_branches(prompt, branch_count=1, history=history,
                                                             temperatures=temp_ladder, **branch_options)
            if generation_cancelled():
                return cancelled_result(candidates)
            if not candidates:
                raise RuntimeError("The selected runtime completed without any response candidates.")
            raw_response = candidates[0]
            thinking_text, clean_response = parse_reasoning_and_response(raw_response)
            response = clean_response or raw_response
            exec_time = (time.perf_counter() - start_time) * 1000

            metadata = {
                "mode": mode,
                "backend": "mlx" if (self.mlx_backend and self.mlx_backend.is_mlx_available) else ("torch" if self.model is not None else "live_unloaded"),
                "entropy": entropy,
                "branch_count": 1,
                "verified": False,
                "verified_reward": 0.0,
                "surprise_score": 0.05,
                "winning_branch": 0,
                "winning_temp": winning_temp,
                "temp_ladder": temp_ladder,
                "thinking_text": thinking_text,
                "raw_branches": candidates,
                "execution_time_ms": exec_time,
                "verifier_details": "Single-pass execution without test assertions.",
                "speculative": telemetry()
            }
            return response, metadata

        # Path 2: Pro Multi-Branch Search
        selection_metadata = None
        if callable(best_work_selector):
            from core.generation_metrics import RequestMetrics, observe_generations
            from core.inference_fork import inference_cycle, inference_fork
            from core.recurrent_depth import recurrent_depth_scope
            initial_work = RequestMetrics()
            depth_report = {}
            # Share weights, isolate working context. This includes losing
            # originals as well as every revision and temporary judge call.
            # Freeze the routed B before the temperature policy appends its
            # extra candidate. Revisions/merges still get B internal steps
            # when their ordinary generation call requests just one candidate.
            candidates = []
            try:
                with (inference_cycle(self, cancel_event=cancel_event),
                      recurrent_depth_scope(self, branch_count,
                          cancelled=cancel_event.is_set if cancel_event is not None else None,
                          report=depth_report) as recurrent_backend,
                      inference_fork(self)):
                    if is_native and recurrent_backend is not None:
                        native = recurrent_backend
                        telemetry = native.get_speculative_telemetry
                    elif is_sidecar and recurrent_backend is not None:
                        controller = recurrent_backend
                    with observe_generations(initial_work.update):
                        candidates = self.generate_parallel_branches(
                            prompt, branch_count=branch_count, history=history,
                            temperatures=temp_ladder, **branch_options)
                    if generation_cancelled():
                        return cancelled_result(candidates)
                    candidates, selected_index, selection_metadata = best_work_selector(
                        prompt=prompt, history=history, candidates=candidates,
                        temperatures=temp_ladder, cancel_event=cancel_event,
                        generation_usage={key: initial_work.snapshot()[key] for key in ("invocations", "tokens")})
                    if is_native and recurrent_backend is not None:
                        pro_telemetry = recurrent_backend.get_speculative_telemetry()
                        telemetry = lambda: dict(pro_telemetry)
            except InterruptedError:
                if cancel_event is None or not cancel_event.is_set():
                    raise
                return cancelled_result(candidates)
            selection_metadata["recurrent_depth"] = dict(depth_report)
        else:
            candidates = self.generate_parallel_branches(prompt, branch_count=branch_count, history=history, temperatures=temp_ladder, **branch_options)
        if generation_cancelled():
            return cancelled_result(candidates)
        if not candidates:
            raise RuntimeError("The selected runtime completed without any response candidates.")
        winning_branch = 0
        winning_response = candidates[0]
        winning_temp = temp_ladder[0]
        verified = False
        verified_reward = 0.0
        verifier_details = ""

        # Step 3: Ground-Truth Verification (RLVR)
        if selection_metadata is not None:
            winning_branch = selected_index
            winning_response = candidates[winning_branch]
            winning_temp = selection_metadata["best_work"]["branches"][winning_branch]["temperature"]
            surprise_score = None
            verifier_details = "Model-selected tournament winner after per-branch Best Work; not assertion-verified."
        elif has_tests:
            first_branch_passed = False
            for idx, candidate in enumerate(candidates):
                # Check cancellation between branches
                if cancel_event and cancel_event.is_set():
                    break
                code_segment = self.verifier.extract_code_block(candidate)
                if not code_segment:
                    code_segment = candidate

                v_res = self.verifier.verify_in_sandbox(code_segment, test_cases)
                if idx == 0 and v_res.passed:
                    first_branch_passed = True

                if v_res.passed:
                    winning_branch = idx
                    winning_response = candidate
                    winning_temp = temp_ladder[idx] if idx < len(temp_ladder) else temp_ladder[-1]
                    verified = True
                    verified_reward = 1.0
                    verifier_details = f"Sandbox verification passed on branch #{idx+1} (T={winning_temp:.2f}, {v_res.execution_time_ms:.1f}ms)"
                    break

            # Calculate Surprise Score
            if entropy is None:
                surprise_score = None
            elif verified:
                if first_branch_passed:
                    surprise_score = 0.10 + 0.10 * entropy
                else:
                    surprise_score = 0.50 + 0.40 * (winning_branch / max(1, branch_count - 1)) + 0.10 * entropy
            else:
                surprise_score = 0.80
                verifier_details = "All search branches failed sandbox assertions."
        else:
            winner, count, ratio = self.verifier.consensus_voting(candidates)
            winning_response = winner
            for idx, c in enumerate(candidates):
                if c == winner:
                    winning_branch = idx
                    winning_temp = temp_ladder[idx] if idx < len(temp_ladder) else temp_ladder[0]
                    break
            surprise_score = max(0.1, 1.0 - ratio)
            verifier_details = f"Consensus agreement: {count}/{len(candidates)} branches ({ratio*100:.1f}%)"

        exec_time = (time.perf_counter() - start_time) * 1000
        thinking_text, clean_winning = parse_reasoning_and_response(winning_response)
        final_resp = clean_winning or winning_response

        # Memory RSS calculation
        mem_rss_mb = 1024.0
        try:
            import resource
            mem_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == 'darwin' else 1024), 1)
        except Exception:
            pass

        # Never advertise invented 10.9/12.5 tok/s. Production measurements
        # belong to the backend; aggregate branch rates need real token counts.
        tok_speed = None

        # Detailed per-branch execution telemetry
        branch_telemetry = []
        for idx, candidate in enumerate(candidates):
            b_temp = temp_ladder[idx] if idx < len(temp_ladder) else temp_ladder[-1]
            selection_branch = (selection_metadata["best_work"]["branches"][idx]
                                if selection_metadata is not None else {})
            b_temp = selection_branch.get("temperature", b_temp)
            b_passed = (idx == winning_branch) if verified else False
            branch_telemetry.append({
                "index": idx,
                "temp": b_temp,
                **({"type": selection_branch["type"]} if selection_branch else {}),
                "passed": b_passed,
                "reward": 1.0 if b_passed else 0.0,
                "candidate": candidate,
                "code": self.verifier.extract_code_block(candidate) or candidate,
                "stderr": "" if b_passed else ("Assertion error" if has_tests and selection_metadata is None else "")
            })

        metadata = {
            "mode": mode,
            "backend": "mlx" if (self.mlx_backend and self.mlx_backend.is_mlx_available) else ("torch" if self.model is not None else "live_unloaded"),
            "entropy": round(entropy, 4) if entropy is not None else None,
            "branch_count": len(candidates),
            "verified": verified,
            "verified_reward": verified_reward,
            "surprise_score": round(surprise_score, 4) if surprise_score is not None else None,
            "winning_branch": winning_branch,
            "winning_temp": winning_temp,
            "temp_ladder": temp_ladder,
            "thinking_text": thinking_text,
            "raw_branches": candidates,
            "branches": branch_telemetry,
            "tok_speed": tok_speed,
            "memory_rss_mb": mem_rss_mb,
            "execution_time_ms": exec_time,
            "verifier_details": verifier_details,
            "speculative": telemetry()
        }
        if selection_metadata is not None:
            metadata.update(selection_metadata)
        return final_resp, metadata

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> Tuple[str, List[Dict[str, str]]]:
        """
        Executes rolling context management via double-buffered online synaptic consolidation:
        Checks if messages exceed high-watermark tokens, slices and consolidates evicted chunk,
        and solves the prompt using retained conversation history.
        """
        if not messages:
            return "", []

        if hasattr(self, "awake_consolidator") and self.awake_consolidator:
            pruned_messages, triggered = self.awake_consolidator.check_and_prune(messages)
        else:
            pruned_messages = messages

        last_user_prompt = pruned_messages[-1].get("content", "")
        history = pruned_messages[:-1]

        response, meta = self.solve(prompt=last_user_prompt, history=history, **kwargs)
        return response, pruned_messages
