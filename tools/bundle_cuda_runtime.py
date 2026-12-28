"""Bundle a single shared copy of NVIDIA redistributable CUDA libraries.

Driver libraries and compiler tools intentionally never ship. The runtime
selects this bundle only for an actual NVIDIA kernel route.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil


def _sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def bundle_cuda_runtime(code, toolkit=None):
    root = Path(toolkit or os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME") or
                (Path(shutil.which("nvcc")).parent.parent if shutil.which("nvcc") else ""))
    if not root.is_dir() or not (root / "bin").is_dir():
        raise RuntimeError("The release CUDA toolkit is missing")
    win = platform.system() == "Windows"
    source_dirs = [root / "bin"] if win else [root / "lib64", root / "targets/x86_64-linux/lib",
                                                            root / "targets/aarch64-linux/lib"]
    required = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll") if win else (
        "libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
    dest = Path(code) / "runtime/cuda"
    library_dir = dest / ("bin" if win else "lib64")
    library_dir.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in required:
        source = next((d / name for d in source_dirs if (d / name).is_file()), None)
        if source is None:
            raise RuntimeError("Missing redistributable CUDA library: " + name)
        target = library_dir / name
        shutil.copy2(source, target, follow_symlinks=True)
        files[target.relative_to(dest).as_posix()] = _sha(target)
    for name in ("EULA.txt", "LICENSE", "LICENSE.txt"):
        source = root / name
        if source.is_file():
            target = dest / name
            shutil.copy2(source, target)
            files[name] = _sha(target)
    (dest / "manifest.json").write_text(json.dumps({"schema": 1, "files": files,
        "license": "https://docs.nvidia.com/cuda/eula/index.html"}, indent=2), encoding="utf-8")
    return dest
