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
import shutil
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


def nvidia_hint():
    """Detection hint, including compute-only/headless NVIDIA systems."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in {"", "-1"}:
        return False
    return "nvidia" in display_vendors() or bool(shutil.which("nvidia-smi"))


def native_gpu_candidates(cuda, vulkan, cpu):
    """Prefer NVIDIA's native backend, leaving other vendors unchanged."""
    paths = []
    if nvidia_hint() and cuda.is_dir():
        paths.append(cuda)
    if vulkan.is_dir():
        paths.append(vulkan)
    return [*paths, cpu]


def cuda_driver_available():
    """Do not confuse a display adapter or CUDA toolkit with a usable driver."""
    if not nvidia_hint():
        return False
    try:
        import ctypes
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def torch_install_channel(*, system=None, machine=None):
    """Intel XPU wheels are a separate official x86-64 distribution."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    requested = os.getenv("SMARTAI_TORCH_CHANNEL", "auto").strip().lower()
    if requested not in {"auto", "default", "xpu", "cu126", "cu128", "rocm7.2"}:
        raise ValueError("SMARTAI_TORCH_CHANNEL must be auto, default, xpu, cu126, cu128, or rocm7.2")
    supported = system in {"Windows", "Linux"} and machine in {"amd64", "x86_64"}
    if requested in {"xpu", "cu126", "cu128", "rocm7.2"} and not supported:
        raise RuntimeError("The selected official Torch accelerator wheel is not available for this platform")
    if requested == "rocm7.2" and system != "Linux":
        raise RuntimeError("The application's Python version supports official ROCm wheels on Linux only")
    if requested != "auto":
        return requested
    vendors = display_vendors() if supported else set()
    if supported and nvidia_hint() and ("nvidia" in vendors or cuda_driver_available()):
        # CUDA 12.8 is required for Blackwell-native PyTorch kernels. Prefer
        # it on driver versions that can execute the 12.8 workload; keep
        # the older supported channel for older cards/drivers.
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True, timeout=8,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            versions = [tuple(int(part) for part in line.strip().split("."))
                        for line in result.stdout.splitlines() if line.strip()]
            if result.returncode == 0 and versions and min(versions) >= ((572, 61) if system == "Windows" else (570, 26)):
                return "cu128"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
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


@lru_cache(maxsize=8)
def _verified_cuda_library_dir(code_root):
    """Validate the shared redistributables before adding their loader path."""
    import hashlib
    import json
    root = Path(code_root) / "runtime/cuda"
    manifest = root / "manifest.json"
    if not manifest.is_file():
        if (Path(code_root) / ".smartai-build.json").is_file():
            raise RuntimeError("The packaged CUDA redistributables are missing")
        return None  # a normal source install may use its own SDK/runtime
    data = json.loads(manifest.read_text(encoding="utf-8"))
    directory = "bin" if os.name == "nt" else "lib64"
    required = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll") if os.name == "nt" else (
        "libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
    files = data.get("files", {})
    if data.get("schema") != 1 or not isinstance(files, dict) or not all(directory + "/" + n in files for n in required):
        raise RuntimeError("Incomplete CUDA runtime manifest")
    for name, expected in files.items():
        relative = Path(name)
        path = root / relative
        if (relative.is_absolute() or ".." in relative.parts or path.is_symlink() or
                not path.is_file() or not path.resolve().is_relative_to(root.resolve())):
            raise RuntimeError("Invalid CUDA runtime path")
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            digest = digest.hexdigest()
        if digest != expected:
            raise RuntimeError("CUDA runtime checksum mismatch: " + name)
    return root / directory


def cuda_runtime_env(code_root, env=None):
    """Child-process loader env; never modifies the caller's global PATH."""
    env = dict(os.environ if env is None else env)
    directory = _verified_cuda_library_dir(str(Path(code_root).resolve()))
    if directory is None:
        return env
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join(filter(None, [str(directory), env.get(key, "")]))
    if os.name == "nt":
        env["CUDA_PATH"] = str(directory.parent)
    return env
