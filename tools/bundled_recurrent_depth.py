"""Ship the validated Pro workers alongside every native release package."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

from tools.native_depth.build_worker import validate_worker


KINDS = ("gguf", "prism", "bitnet", "strata")
TARGETS = {"Linux-x86_64": "cpu", "Windows-x86_64": "cpu", "macOS-arm64": "metal"}


def embed_recurrent_depth(code, target, *, source=None):
    """Fail packaging if any required family is missing, stale or corrupt.

    Each worker is built from pinned source and carries a receipt for every
    binary/library/license. No model is loaded or fetched during packaging.
    """
    if target not in TARGETS:
        raise ValueError("No Pro worker bundle configured for " + target)
    source = source if source is not None else os.environ.get("SMARTAI_RECURRENT_RUNTIME_DIR")
    if not source:
        raise RuntimeError("SMARTAI_RECURRENT_RUNTIME_DIR must identify the compiled Pro workers")
    source, code = Path(source), Path(code)
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Pro worker source must be a real directory")
    if {path.name for path in source.iterdir()} != set(KINDS):
        raise ValueError("Pro worker bundle must contain all four runtime families")
    expected = []
    for kind in KINDS:
        device = "cpu" if kind == "bitnet" else TARGETS[target]
        parent = source / kind
        variants = {device}
        if kind != "bitnet" and device == "cpu" and os.getenv("SMARTAI_REQUIRE_GPU_BUILD") == "1":
            variants.add("vulkan")
            if os.getenv("SMARTAI_REQUIRE_CUDA_BUILD") == "1":
                variants.add("cuda")
        if parent.is_symlink() or not parent.is_dir() or {p.name for p in parent.iterdir()} != variants:
            raise ValueError("Unexpected Pro worker layout for " + kind)
        for variant in sorted(variants):
            worker = parent / variant
            validate_worker(worker, kind, variant)
            expected.append((kind, variant))
    destination = code / "runtime/native/recurrent-depth"
    if destination.exists():
        raise RuntimeError("The Pro worker destination must be new")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    for kind, device in expected:
        binary = validate_worker(destination / kind / device, kind, device)
        if not target.startswith("Windows"):
            binary.chmod(0o755)
    return destination
