"""Embed the independent Pro media graph without altering ordinary sd-cli."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

from tools.native_depth.build_media_worker import validate_worker


def embed_recurrent_media(code, target, *, source=None, gpu=False, cuda=False):
    if target not in {"Linux-x86_64", "Windows-x86_64", "macOS-arm64"}:
        raise ValueError("No recurrent media worker configured for " + target)
    source = source if source is not None else os.environ.get("SMARTAI_RECURRENT_MEDIA_CUDA_DIR" if cuda else "SMARTAI_RECURRENT_MEDIA_GPU_DIR" if gpu else "SMARTAI_RECURRENT_MEDIA_DIR")
    if not source:
        raise RuntimeError("SMARTAI_RECURRENT_MEDIA_DIR must identify the compiled Pro media worker")
    source, code = Path(source), Path(code)
    if not source.is_dir() or source.is_symlink():
        raise ValueError("The Pro media worker must be a real directory")
    # Actions artifacts retain file bytes but drop POSIX executable modes.
    # Verify the downloaded bytes first, then probe the restored copy.
    validate_worker(source, probe=False)
    destination = code / ("runtime/native/recurrent-media-cuda" if cuda else "runtime/native/recurrent-media-gpu" if gpu else "runtime/native/recurrent-media")
    if destination.exists():
        raise RuntimeError("The Pro media worker destination must be new")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    binary = Path(validate_worker(destination, probe=False))
    if not target.startswith("Windows"):
        binary.chmod(0o755)
    validate_worker(destination, probe=not cuda)
    return destination
