"""Conservative native Diffusers placement, based on available device memory.

No precision, weight, scheduler, frame, or guidance changes. Training and
unrecognized models continue on their established placement. Keep the
publisher's native attention processors instead of replacing SDPA with sliced
attention when an accelerator has sufficient workspace.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re


_GIB = 1024 ** 3
_SUPPORTED = frozenset({
    "StableDiffusionXLPipeline", "Flux2KleinPipeline",
    "WanPipeline", "CogVideoXPipeline",
})
_SDPA = frozenset({
    "AttnProcessor2_0", "FusedAttnProcessor2_0", "AttnAddedKVProcessor2_0",
    "CogVideoXAttnProcessor2_0", "FusedCogVideoXAttnProcessor2_0",
    "WanAttnProcessor", "WanAttnProcessor2_0",
    "Flux2AttnProcessor", "Flux2ParallelSelfAttnProcessor",
})


def available_device_bytes(torch, device):
    try:
        if device in {"cuda", "xpu"}:  # CUDA includes AMD ROCm's torch.cuda API.
            return max(0, int(getattr(torch, device).mem_get_info()[0]))
        if device == "mps":
            import psutil
            return max(0, min(int(psutil.virtual_memory().available),
                              int(torch.mps.recommended_max_memory()) -
                              int(torch.mps.current_allocated_memory())))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return 0


def component_bytes(pipe):
    """Conservative total/largest component sizes; don't count unknowns as zero."""
    try:
        components = pipe.components.values()
        sizes = []
        for component in components:
            if not hasattr(component, "parameters"):
                continue
            size = 0
            from itertools import chain
            for tensor in chain(component.parameters(), component.buffers()):
                if getattr(tensor, "is_meta", False):
                    return 0, 0
                size += int(tensor.numel()) * int(tensor.element_size())
            if size:
                sizes.append(size)
        return (sum(sizes), max(sizes)) if sizes else (0, 0)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return 0, 0


def workspace_bytes(class_name, options):
    """Budget for live activations, attention and VAE decode, not a peak claim."""
    video = class_name in {"WanPipeline", "CogVideoXPipeline"}
    try:
        width = max(1, int(options.get("width") or (832 if video else 1024)))
        height = max(1, int(options.get("height") or (480 if video else 1024)))
        frames = max(1, int(options.get("frames") or 49)) if video else 1
        ratio = width * height * frames / ((832 * 480 * 49) if video else 1024 ** 2)
        # Large video attention is potentially superlinear. Never reduce the
        # reserve below the baseline for short/small clips.
        return math.ceil((8 if video else 4) * max(1, ratio, ratio ** 2) * _GIB)
    except (OverflowError, TypeError, ValueError):
        return math.inf


def _native_attention(pipe, torch):
    try:
        if not callable(torch.nn.functional.scaled_dot_product_attention):
            return False
        component = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        processors = component.attn_processors.values()
        names = [type(processor).__name__ for processor in processors]
        return bool(names) and all(name in _SDPA for name in names)
    except (AttributeError, RuntimeError, TypeError):
        return False


def choose_placement(pipe, torch, device, class_name, options=None):
    """Pick an optimization only when an actual runtime query proves headroom."""
    if (options is None or class_name not in _SUPPORTED or device not in {"cuda", "xpu", "mps"}
            or os.getenv("SMARTAI_DIFFUSERS_CONSERVATIVE", "").strip().lower() in {"1", "true", "always"}):
        return False, False
    free = available_device_bytes(torch, device)
    total, largest = component_bytes(pipe)
    workspace = workspace_bytes(class_name, options)
    if not free or not total or not largest:
        return False, False
    # Keep 20% allocation headroom. Full placement is a win on large dedicated
    # GPUs; a small discrete/Arc GPU continues with model CPU offload.
    resident = device in {"cuda", "xpu"} and total * 1.2 + workspace <= free
    # On MPS all components were already resident in the existing path. The
    # memory estimate must include every selected component there too.
    working = total if resident or device == "mps" else largest
    native_attention = working * 1.2 + workspace <= free and _native_attention(pipe, torch)
    return resident, native_attention


def _allocation_failure(error):
    return isinstance(error, MemoryError) or (
        isinstance(error, RuntimeError) and any(
            message in str(error).lower() for message in
            ("out of memory", "not enough memory", "cannot allocate memory", "failed to allocate")))


def configure_pipeline(pipe, torch, device, class_name, options=None):
    """Return optimized placement state; fall back to the previous exact route."""
    resident, native_attention = choose_placement(pipe, torch, device, class_name, options)
    if resident:
        try:
            pipe.to(device)
        except Exception as error:
            if not _allocation_failure(error):
                raise
            resident, native_attention = False, False
            pipe.to("cpu")
            import gc
            from accelerator_runtime import clear_torch_caches
            gc.collect()
            clear_torch_caches(torch)
    if not resident:
        if device in {"cuda", "xpu"} and hasattr(pipe, "enable_model_cpu_offload"):
            if device == "xpu":
                pipe.enable_model_cpu_offload(device=device)
            else:
                pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
    if not native_attention and hasattr(pipe, "enable_attention_slicing"):
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
    if hasattr(pipe, "enable_vae_slicing"):
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass
    return resident or native_attention


def pinned_complete_snapshot(options, required):
    """Resolve an immutable Hub snapshot through the shared shard-aware cache."""
    revision = str(options.get("revision") or "")
    repo_id = str(options.get("repo_id") or "")
    if (not re.fullmatch(r"[0-9a-fA-F]{40}", revision)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", repo_id)):
        return None
    from core.hf_downloader import resolve_cached_snapshot
    cached = resolve_cached_snapshot(repo_id, revision=revision,
                                     allow_patterns=options.get("allow_patterns"),
                                     required_files=required)
    if cached:
        root = Path(cached)
        # This route is specifically a Hub cache lookup. Ordinary local
        # directories are admitted separately when explicitly selected.
        if (root.name.lower() == revision.lower() and root.parent.name == "snapshots"
                and root.parent.parent.name.casefold() == ("models--" + repo_id.replace("/", "--")).casefold()):
            return root
    return None
