"""Avoid stale file-backed weight copies for independently offloaded GPU weights.

On Arc 140V the compact SYCL loader with --load-mode none saved 5.46 GiB
resident worker RAM in both orders of a paired test. Other GPU backends are
capability-gated, not claimed benchmarked. CPU/partial offload and Metal's
potential direct host-mapping path keep mapping, as do disk-resident models.
"""
from __future__ import annotations

import re
import subprocess

_GPU = re.compile(r"^(?:cuda|hip|rocm|vulkan|sycl|opencl|xpu)(?:\d+)?(?:\s|:|$)", re.I)
_SOFTWARE = re.compile(r"llvmpipe|lavapipe|swiftshader|software rasterizer|basic render", re.I)


def unmapped_gpu_backend(label):
    return bool(isinstance(label, str) and _GPU.match(label.strip()) and not _SOFTWARE.search(label))


def _available_flag(help_text):
    if re.search(r"(?<![\w-])--load-mode(?![\w-])", help_text) and re.search(r"\bnone\s*:\s*no special loading", help_text, re.I):
        return ["--load-mode", "none"]
    if re.search(r"(?<![\w-])--no-mmap(?![\w-])", help_text):
        return ["--no-mmap"]
    return []


def native_unmapped_args(help_text, devices, gpu_layers):
    if gpu_layers != -1:
        return []
    hardware = [str(row).strip() for row in devices
                if not re.match(r"^(?:CPU|BLAS)(?:\d+)?\s*:", str(row).strip(), re.I)]
    if not hardware or not all(unmapped_gpu_backend(row) for row in hardware):
        return []
    return _available_flag(help_text)


def probe_native_unmapped_args(server, env, gpu_layers, *, help_text=None, cancelled=None):
    """Use only model-free native capability queries; unavailable means default."""
    if gpu_layers != -1 or (cancelled and cancelled()):
        return []
    def query(flag):
        result = subprocess.run([str(server), flag], capture_output=True, text=True,
                                timeout=8, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            return ""
        return (result.stdout or "") + "\n" + (result.stderr or "")
    try:
        if help_text is None:
            help_text = query("--help")
        if not _available_flag(help_text) or (cancelled and cancelled()):
            return []
        rows = [line.strip() for line in query("--list-devices").splitlines()
                if re.match(r"^\s*(?:CUDA|HIP|ROCm|Vulkan|SYCL|OpenCL|XPU|Metal|CPU|BLAS|RPC|CANN)[\w.-]*\s*:", line, re.I)]
        return native_unmapped_args(help_text, rows, gpu_layers)
    except (OSError, subprocess.SubprocessError, TypeError, AttributeError):
        return []
