"""Shared compute-device selection and model-free hardware inventory.

A display adapter is an installation hint, not proof of an executable kernel.
Every tensor route uses its own runtime's availability, and native engines
must still prove their own device support. Never substitute model weights.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import platform
import subprocess
import sys


def _available(backend):
    try:
        return bool(backend is not None and backend.is_available())
    except (AttributeError, RuntimeError, OSError):
        return False


def torch_device(torch, requested="auto"):
    """Return a real Torch device, preserving explicit overrides."""
    requested = str(requested or "auto").lower()
    candidates = {
        "cuda": getattr(torch, "cuda", None),  # includes ROCm
        "xpu": getattr(torch, "xpu", None),
        "mps": getattr(getattr(torch, "backends", None), "mps", None),
    }
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return next((name for name, backend in candidates.items() if _available(backend)), "cpu")
    if requested not in candidates:
        raise ValueError("Compute device must be auto, cpu, cuda, xpu, or mps")
    if not _available(candidates[requested]):
        raise RuntimeError(f"The explicitly selected compute device {requested} is unavailable")
    return requested


def clear_torch_caches(torch):
    for name in ("cuda", "xpu", "mps"):
        backend = getattr(torch, name, None)
        available = getattr(getattr(torch, "backends", None), "mps", None) if name == "mps" else backend
        if _available(available):
            try:
                backend.empty_cache()
            except (AttributeError, RuntimeError, OSError):
                pass


@lru_cache(maxsize=1)
def display_vendors():
    """Hardware hints for native GPU distributions, without loading Torch."""
    vendors = set()
    pci = {"8086": "intel", "1002": "amd", "10de": "nvidia"}
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty PNPDeviceID"],
                text=True, capture_output=True, check=True, timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            output = result.stdout if isinstance(result.stdout, str) else ""
            for key, vendor in pci.items():
                if "VEN_" + key.upper() in output.upper():
                    vendors.add(vendor)
        except (OSError, subprocess.SubprocessError):
            pass
    elif platform.system() == "Linux":
        for path in Path("/sys/class/drm").glob("renderD*/device/vendor"):
            try:
                vendor = pci.get(path.read_text().strip().lower().removeprefix("0x"))
                if vendor:
                    vendors.add(vendor)
            except OSError:
                pass
    return vendors


def torch_install_channel(*, system=None, machine=None):
    """Intel XPU wheels are a separate official x86-64 distribution."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    requested = os.getenv("SMARTAI_TORCH_CHANNEL", "auto").strip().lower()
    if requested not in {"auto", "default", "xpu", "cu126", "rocm7.2"}:
        raise ValueError("SMARTAI_TORCH_CHANNEL must be auto, default, xpu, cu126, or rocm7.2")
    supported = system in {"Windows", "Linux"} and machine in {"amd64", "x86_64"}
    if requested in {"xpu", "cu126", "rocm7.2"} and not supported:
        raise RuntimeError("The selected official Torch accelerator wheel is not available for this platform")
    if requested == "rocm7.2" and system != "Linux":
        raise RuntimeError("The application's Python version supports official ROCm wheels on Linux only")
    if requested != "auto":
        return requested
    vendors = display_vendors() if supported else set()
    if "nvidia" in vendors:
        return "cu126"
    if system == "Linux" and "amd" in vendors and Path("/dev/kfd").exists():
        return "rocm7.2"
    return "xpu" if "intel" in vendors else "default"


def gui_child_options(options=None, *, redirect=True):
    """Keep console-subsystem children hidden during a normal GUI launch.

    Explicit terminal/CI launch keeps its existing interactive diagnostics.
    """
    options = dict(options or {})
    if os.name == "nt" and os.getenv("SMARTAI_GUI_LAUNCH") == "1":
        options["creationflags"] = options.get("creationflags", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if redirect and not options.get("capture_output") and "stdout" not in options:
            try:
                sys.stdout.fileno()
                options["stdout"] = sys.stdout
                options.setdefault("stderr", subprocess.STDOUT)
            except (AttributeError, OSError, ValueError):
                pass
    return options
