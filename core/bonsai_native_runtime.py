"""Install a pinned Prism llama-server on first use, without compiling or fetching models."""
from __future__ import annotations

import ctypes.util
import hashlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path
import platform
import shutil
import tempfile
import zipfile
import threading
from urllib.request import Request, urlopen

from config.paths import get_portable_data_dir
from core.speculative_runtime import sha256_file

RELEASE = "prism-b12220-41c86f7"
RELEASE_URL = f"https://github.com/PrismML-Eng/llama.cpp/releases/download/{RELEASE}"
ARTIFACTS = {
    "bin-linux-cuda-12.4-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-linux-cuda-12.4-x64.tar.gz",
        "size": 361385770,
        "sha256": "cc59206cea97c807684cda94f8001af0ad697e35f0e4e1485e754c2b00516069"
    },
    "bin-macos-arm64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-macos-arm64.tar.gz",
        "size": 13216851,
        "sha256": "0281adb71a1d4000181aa3e9a0acbfec4189b1dc67dfb8091847b1c42aa0b10d"
    },
    "bin-macos-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-macos-x64.tar.gz",
        "size": 12636048,
        "sha256": "97f2f1b4237d02c02602102e01a2acfed8d5347c4df34e255ec0857380d11275"
    },
    "bin-ubuntu-arm64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-arm64.tar.gz",
        "size": 15093542,
        "sha256": "97d1b5f06b87f8c4ffaf9a0b69acf9bb46c49b4f5912df644629999d0eb33716"
    },
    "bin-ubuntu-rocm-7.2-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-rocm-7.2-x64.tar.gz",
        "size": 206404615,
        "sha256": "f857f0aa96e9651fc97c2c2b68847ffbeb864b393345f170be25298d702123f9"
    },
    "bin-ubuntu-vulkan-arm64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-vulkan-arm64.tar.gz",
        "size": 26238469,
        "sha256": "006d0e79974162e1f52c4b62078ab37afbcb3f692e79cace0a9df08eb2e37f20"
    },
    "bin-ubuntu-vulkan-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-vulkan-x64.tar.gz",
        "size": 34014604,
        "sha256": "63c4f59cd1c6055f49e58488b1d89b5ac0a6f4d9a3cbfa17597d9e6c0a13714b"
    },
    "bin-ubuntu-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-x64.tar.gz",
        "size": 19834862,
        "sha256": "daa1b6e0ddc169fed0dcccdde7499ef5e10f0533b76554d6e26e3bb2db5a7a9b"
    },
    "bin-win-cpu-arm64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-cpu-arm64.zip",
        "size": 13517085,
        "sha256": "803dc50c193c66b0da514219f0d08e4ff3eb35b9ecab0f2685bc7d657bd73c90"
    },
    "bin-win-cpu-x64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-cpu-x64.zip",
        "size": 21709815,
        "sha256": "babbc9ea87e788373d293704582d8360e5f9167e16324cb0bc85c946c58eeb4d"
    },
    "bin-win-cuda-12.4-x64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-cuda-12.4-x64.zip",
        "size": 345013520,
        "sha256": "96d851b80992df6edf72e41e59b117529360eba4365c5665625587b68cb4de56"
    },
    "bin-win-hip-radeon-x64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-hip-radeon-x64.zip",
        "size": 387894326,
        "sha256": "8ae03cf6a02b0966300e3475ade521a5fa06a74a87bfa2156469e01e64c2aa19"
    },
    "bin-ubuntu-sycl-fp16-x64.tar.gz": {
        "file": "llama-prism-b12220-41c86f7-bin-ubuntu-sycl-fp16-x64.tar.gz",
        "size": 52447032,
        "sha256": "daab875760c67238f79c5e02d84490ecb38c66079e43699dc4f1f5ecf1c0dafa"
    },
    "bin-win-sycl-x64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-sycl-x64.zip",
        "size": 106974642,
        "sha256": "63583ed2233c4a7af34fe08706d40845eb89e5cb7e9c83584ddbcc4821a703b1"
    },
    "bin-win-vulkan-x64.zip": {
        "file": "llama-prism-b12220-41c86f7-bin-win-vulkan-x64.zip",
        "size": 28904089,
        "sha256": "fe9bb194abcd7ac9cbaed7e2c35154fa481af5fedd022ecfbf23fc6bb1291009"
    },
    "cudart-win-cuda": {
        "file": "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "size": 391443627,
        "sha256": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"
    }
}
_INSTALL_LOCK = threading.Lock()
COMPACT_SYCL_DLL_SHA256 = "190b07a8df924fcd68b321396c6bbaa0a319320b20f2db5290d4b75652ad3ba7"
COMPACT_SYCL_DIR = "bin-win-sycl-compact-x64"
COMPACT_SYCL_ARCHIVE = {
    "file": "compact-sycl-pinned-candidate.zip",
    "url": "https://github.com/Eabusham2/smart-ai-studio/releases/download/native-prism-compact-sycl-41c86f7/compact-sycl-pinned-candidate.zip",
    "size": 21080217,
    "sha256": "777d714126e263d88912624aa1f632071af50a9ea1f275d0cadff6ef1b33baac",
}
COMPACT_SYCL_RECEIPT = {
    "base": "41c86f7d6d0ab27c5d0529958d7ee7aa3091309f",
    "pr_head": "a40a5028e29e8c1e1233edbade8e38b333b32fe9",
    "patch": "0fc768e2af1e41d22669dc2f942e2b02a0dcd96ad87f0de90114fee67dbc595d",
}


def _install_compact_overlay(original, cancelled=None):
    """Install only the pinned overlay; retained original runtime is byte-identical."""
    original = Path(original).resolve()
    destination = original.parent.with_name(COMPACT_SYCL_DIR)
    with _INSTALL_LOCK:
        _check_cancelled(cancelled)
        if destination.exists():
            return  # caller verifies; never overwrite a damaged existing runtime
        with tempfile.TemporaryDirectory(prefix=".compact-install-", dir=destination.parent) as temp:
            temp = Path(temp)
            archive = temp / COMPACT_SYCL_ARCHIVE["file"]
            _download(COMPACT_SYCL_ARCHIVE, archive, cancelled)
            stage = temp / "overlay"
            stage.mkdir()
            with zipfile.ZipFile(archive) as package:
                names = package.namelist()
                if len(names) != 4 or set(names) != {"receipt.json", "LICENSE", "ggml-sycl.dll", "test-backend-ops.exe"}:
                    raise ValueError("Compact SYCL archive has unexpected entries")
                receipt = json.loads(package.read("receipt.json"))
                if any(receipt.get(key) != value for key, value in COMPACT_SYCL_RECEIPT.items()):
                    raise ValueError("Compact SYCL provenance receipt mismatch")
                with package.open("ggml-sycl.dll") as source, (stage / "ggml-sycl.dll").open("xb") as out:
                    while chunk := source.read(1024 * 1024):
                        _check_cancelled(cancelled)
                        out.write(chunk)
                if sha256_file(str(stage / "ggml-sycl.dll"), cancelled) != COMPACT_SYCL_DLL_SHA256:
                    raise ValueError("Compact SYCL DLL checksum mismatch")
                (stage / "compact-receipt.json").write_bytes(package.read("receipt.json"))
                (stage / "LICENSE-compact.txt").write_bytes(package.read("LICENSE"))
            # Original native dependencies are required for ABI compatibility.
            # Hardlink when supported to avoid duplicating unchanged files.
            for file in original.parent.iterdir():
                _check_cancelled(cancelled)
                if not file.is_file() or file.suffix.lower() not in {".dll", ".exe", ".spv"} or file.name == "ggml-sycl.dll":
                    continue
                target = stage / file.name
                try:
                    os.link(file, target)
                except OSError:
                    shutil.copy2(file, target)
            _check_cancelled(cancelled)
            os.replace(stage, destination)



def available_ram_gib():
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except (ImportError, OSError, AttributeError):
        return 0.0


def compact_sycl_device_supported(original, cancelled=None):
    """Identify the measured device even when the compact overlay is absent."""
    if (platform.system() != "Windows" or platform.machine().lower() not in {"x86_64", "amd64"}
            or not is_managed_auto_sycl_server(original)):
        return False
    try:
        output = _probe_sycl(str(original), cancelled)
        devices = re.findall(r"(?im)^\s*SYCL[\w.-]*:\s*([^\n]+)", output)
        return len(devices) == 1 and bool(re.match(r"Intel\(R\) Arc\(TM\) 140V GPU(?:\s|$)", devices[0], re.I))
    except (OSError, RuntimeError, ValueError):
        _check_cancelled(cancelled)
        return False


def verified_compact_sycl_server(original, cancelled=None):
    """Optional local overlay; only the measured single Arc 140V is admitted."""
    if (platform.system() != "Windows" or platform.machine().lower() not in {"x86_64", "amd64"}
            or not is_managed_auto_sycl_server(original)):
        return None
    original = Path(original).resolve()
    candidate = original.parent.with_name(COMPACT_SYCL_DIR) / original.name
    try:
        if not candidate.is_file() or not candidate.with_name("ggml-sycl.dll").is_file():
            if not compact_sycl_device_supported(original, cancelled):
                return None
            _install_compact_overlay(original, cancelled)
            if not candidate.is_file() or not candidate.with_name("ggml-sycl.dll").is_file():
                return None
        _check_cancelled(cancelled)
        if sha256_file(str(candidate.with_name("ggml-sycl.dll")), cancelled) != COMPACT_SYCL_DLL_SHA256:
            raise ValueError("Compact SYCL DLL checksum mismatch")
        # The experiment changes exactly one DLL; require the original server
        # and every co-located native dependency to have identical bytes.
        for original_file in original.parent.iterdir():
            if original_file.is_file() and original_file.suffix.lower() in {".dll", ".exe", ".spv"} and original_file.name != "ggml-sycl.dll":
                candidate_file = candidate.parent / original_file.name
                if (not candidate_file.is_file()
                        or sha256_file(str(candidate_file), cancelled) != sha256_file(str(original_file), cancelled)):
                    raise ValueError("Compact SYCL base runtime mismatch: " + original_file.name)
        output = _probe_sycl(str(candidate), cancelled)
        devices = re.findall(r"(?im)^\s*SYCL[\w.-]*:\s*([^\n]+)", output)
        if len(devices) != 1 or not re.match(r"Intel\(R\) Arc\(TM\) 140V GPU(?:\s|$)", devices[0], re.I):
            return None
        return str(candidate)
    except (OSError, ValueError, RuntimeError) as exc:
        _check_cancelled(cancelled)
        logging.getLogger(__name__).warning("Optional compact SYCL unavailable: %s", exc)
        return None



def _requested_variant():
    return os.getenv("SMARTAI_BONSAI_NATIVE_VARIANT", "auto").strip().lower()


def _sycl_auto_preferred():
    # Publisher SYCL is the preferred path on supported Intel-only devices.
    # Linux requires externally installed oneAPI libraries; the actual device
    # probe remains authoritative on both platforms.
    if platform.system() == "Linux":
        for directory in os.getenv("LD_LIBRARY_PATH", "").split(os.pathsep):
            if directory and any(Path(directory).glob("libsycl.so*")):
                return True
        return ctypes.util.find_library("sycl") is not None
    return platform.system() == "Windows"


def _sycl_key(key):
    return "-sycl-" in key


def runtime_variant(*, prefer_sycl=None):
    """Use a matching published binary; an explicit variant never silently falls back."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in {"aarch64", "arm64"} else "x64" if machine in {"x86_64", "amd64"} else None
    if not arch:
        raise RuntimeError("No pinned Bonsai runtime is available for this processor")
    system = platform.system()
    variant = _requested_variant()
    if variant not in {"auto", "cpu", "cuda", "vulkan", "rocm", "sycl"}:
        raise ValueError("SMARTAI_BONSAI_NATIVE_VARIANT must be auto/cpu/cuda/vulkan/rocm/sycl")
    if system == "Darwin":
        if variant == "sycl":
            raise RuntimeError("The pinned Bonsai SYCL runtime requires Windows/Linux Intel x64")
        return f"bin-macos-{arch}.tar.gz"
    if variant == "auto":
        from accelerator_runtime import display_vendors, nvidia_hint
        vendors = display_vendors()
        variant = "cuda" if arch == "x64" and nvidia_hint() else "cpu"
        if (variant == "cpu" and arch == "x64" and system in {"Windows", "Linux"}
                and vendors == {"intel"}
                and (prefer_sycl if prefer_sycl is not None else _sycl_auto_preferred())):
            variant = "sycl"
        if variant == "cpu" and vendors.intersection({"intel", "amd", "nvidia"}):
            key = (f"bin-win-vulkan-{arch}.zip" if system == "Windows"
                   else f"bin-ubuntu-vulkan-{arch}.tar.gz")
            if key in ARTIFACTS:
                variant = "vulkan"
    if system == "Windows":
        kind = "hip-radeon" if variant == "rocm" else "cuda-12.4" if variant == "cuda" else variant
        selected = f"bin-win-{kind}-{arch}.zip"
    elif system == "Linux":
        kind = {"rocm": "rocm-7.2-", "vulkan": "vulkan-", "sycl": "sycl-fp16-"}.get(variant, "")
        selected = f"bin-linux-cuda-12.4-{arch}.tar.gz" if variant == "cuda" else f"bin-ubuntu-{kind}{arch}.tar.gz"
    else:
        raise RuntimeError("No pinned Bonsai runtime is available for this operating system")
    if selected not in ARTIFACTS:
        raise RuntimeError(f"The pinned Bonsai runtime has no {variant} build for {system} {arch}; select CPU or a compatible executable")
    return selected


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise RuntimeError("Bonsai runtime installation cancelled")


def _download(artifact, path, cancelled):
    digest = hashlib.sha256()
    size = 0
    request = Request(artifact.get("url") or RELEASE_URL + "/" + artifact["file"], headers={"User-Agent": "Smart-AI-Studio"})
    with urlopen(request, timeout=30) as source, path.open("xb") as output:
        while chunk := source.read(1024 * 1024):
            _check_cancelled(cancelled)
            size += len(chunk)
            if size > artifact["size"]:
                raise ValueError("Bonsai runtime download exceeds its pinned size")
            digest.update(chunk)
            output.write(chunk)
    if size != artifact["size"] or digest.hexdigest() != artifact["sha256"]:
        raise ValueError("Bonsai runtime download checksum mismatch")


def ensure_bonsai_server(cancelled=None, *, prefer_sycl=None):
    """Return a verified cached executable, installing a publisher release if missing."""
    explicit = os.getenv("SMARTAI_BONSAI_SERVER", "").strip()
    if explicit:
        server = Path(explicit).expanduser().resolve(strict=True)
        if not server.is_file():
            raise ValueError("SMARTAI_BONSAI_SERVER must name a llama-server executable")
        # The backend checks this explicitly selected binary's supported flags.
        return str(server)
    key = runtime_variant(prefer_sycl=prefer_sycl)
    accelerated = _sycl_key(key) or "-cuda-" in key
    if not accelerated:
        return _ensure_pinned_server(key, cancelled)
    check_device = _probe_sycl if _sycl_key(key) else _probe_cuda
    try:
        server = _ensure_pinned_server(key, cancelled)
        check_device(server, cancelled)
        return server
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        _check_cancelled(cancelled)
        if _requested_variant() != "auto":
            raise
        logging.getLogger(__name__).warning("Bonsai AUTO %s unavailable; using Vulkan: %s", "SYCL" if _sycl_key(key) else "CUDA", exc)
        # AUTO only: a missing oneAPI loader, failed device enumeration or
        # corrupt SYCL cache must never prevent ordinary Vulkan operation.
        fallback = ("bin-win-vulkan-x64.zip" if platform.system() == "Windows"
                    else "bin-ubuntu-vulkan-x64.tar.gz")
        return _ensure_pinned_server(fallback, cancelled)


def is_managed_auto_sycl_server(server):
    """Allow one explicit alternate launch only for app-selected SYCL."""
    if _requested_variant() != "auto" or os.getenv("SMARTAI_BONSAI_SERVER", "").strip():
        return False
    base = Path(get_portable_data_dir()) / "bonsai_native" / RELEASE
    return any(Path(server).resolve().is_relative_to(
        (base / key.replace(".tar.gz", "").replace(".zip", "")).resolve())
        for key in ARTIFACTS if _sycl_key(key))


def _probe_sycl(server, cancelled):
    _check_cancelled(cancelled)
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LLAMA_ARG_", "SMARTAI_EXACT_"))}
    library_key = "PATH" if platform.system() == "Windows" else "LD_LIBRARY_PATH"
    env[library_key] = os.pathsep.join([str(Path(server).parent), env.get(library_key, "")])
    try:
        result = subprocess.run([str(server), "--list-devices"], text=True, capture_output=True,
                                timeout=30, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Bonsai SYCL device probe could not run; check Intel GPU driver and matching oneAPI runtime prerequisites") from exc
    _check_cancelled(cancelled)
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode or not re.search(r"(?im)^\s*SYCL[\w.-]*:\s*[^\n]*Intel[^\n]*(?:GPU|Arc|Graphics)", output):
        raise RuntimeError("Bonsai SYCL has no verified Intel GPU device; install Intel GPU drivers and matching oneAPI runtime prerequisites, then retry or choose Vulkan")
    return output


def _probe_cuda(server, cancelled):
    _check_cancelled(cancelled)
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LLAMA_ARG_", "SMARTAI_EXACT_"))}
    library_key = "PATH" if platform.system() == "Windows" else "LD_LIBRARY_PATH"
    env[library_key] = os.pathsep.join(filter(None, [str(Path(server).parent), env.get(library_key, "")]))
    result = subprocess.run([str(server), "--list-devices"], text=True, capture_output=True,
                            timeout=30, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
    _check_cancelled(cancelled)
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode or not re.search(r"(?im)^\s*CUDA[\w.-]*:\s*[^\n]+", output):
        raise RuntimeError("Bonsai CUDA has no verified NVIDIA GPU; check the driver or select Vulkan")


def _ensure_pinned_server(key, cancelled):
    artifact = ARTIFACTS[key]
    base = Path(get_portable_data_dir()) / "bonsai_native" / RELEASE
    destination = base / key.replace(".tar.gz", "").replace(".zip", "")
    receipt_path = destination / "studio-runtime.json"
    with _INSTALL_LOCK:
        _check_cancelled(cancelled)
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            server = destination / receipt.get("executable", "")
            if (receipt.get("release") == RELEASE and receipt.get("archive_sha256") == artifact["sha256"] and server.is_file()
                    and server.resolve().is_relative_to(destination.resolve())
                    and sha256_file(str(server), cancelled) == receipt.get("binary_sha256")):
                if _sycl_key(key):
                    _verify_sycl_receipt(content=destination, key=key, receipt=receipt,
                                         cancelled=cancelled)
                return str(server)
            raise RuntimeError("Cached Bonsai runtime verification failed; remove its runtime cache and reload")
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".install-", dir=base) as temporary:
            stage = Path(temporary)
            archive = stage / artifact["file"]
            _download(artifact, archive, cancelled)
            content = stage / "runtime"
            # Reuse Studio's already-tested bounded, path-checked native archive
            # extractor (regular files first; internal links checked afterwards).
            from core.strata_runtime import extract_terminal
            overlay = None
            if key == "bin-win-sycl-x64.zip":
                base_artifact = ARTIFACTS["bin-win-cpu-x64.zip"]
                base_archive = stage / base_artifact["file"]
                _download(base_artifact, base_archive, cancelled)
                extract_terminal(base_archive, content, lambda: _check_cancelled(cancelled))
                overlay = stage / "sycl"
                extract_terminal(archive, overlay, lambda: _check_cancelled(cancelled))
                base_server = _one_server(content, "llama-server.exe")
                _overlay_sycl(overlay, base_server.parent, cancelled)
            else:
                extract_terminal(archive, content, lambda: _check_cancelled(cancelled))
            filename = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
            server = _one_server(content, filename)
            if key == "bin-win-cuda-12.4-x64.zip":
                runtime = ARTIFACTS["cudart-win-cuda"]
                cuda_archive = stage / runtime["file"]
                _download(runtime, cuda_archive, cancelled)
                cuda_root = stage / "cuda"
                extract_terminal(cuda_archive, cuda_root, lambda: _check_cancelled(cancelled))
                for library in cuda_root.rglob("*.dll"):
                    target = server.parent / library.name
                    if not target.exists():
                        shutil.copy2(library, target)
            if os.name != "nt":
                server.chmod(server.stat().st_mode | 0o700)
            receipt = {"release": RELEASE, "archive_sha256": artifact["sha256"],
                       "executable": str(server.relative_to(content)),
                       "binary_sha256": sha256_file(str(server), cancelled)}
            if _sycl_key(key):
                backend = _sycl_library(server.parent)
                receipt["sycl_backend"] = str(backend.relative_to(content))
                receipt["sycl_backend_sha256"] = sha256_file(str(backend), cancelled)
                if overlay is not None:
                    receipt["overlay_base_release"] = RELEASE
                    receipt["overlay_base_sha256"] = ARTIFACTS["bin-win-cpu-x64.zip"]["sha256"]
                _verify_sycl_receipt(content=content, key=key, receipt=receipt,
                                     cancelled=cancelled)
            (content / "studio-runtime.json").write_text(json.dumps(receipt), encoding="utf-8")
            _check_cancelled(cancelled)
            if destination.exists():
                raise RuntimeError("Bonsai runtime destination already exists without a verified receipt")
            os.replace(content, destination)
        return str(destination / receipt["executable"])



def _one_server(content, filename):
    candidates = list(content.rglob(filename))
    if len(candidates) != 1:
        raise RuntimeError("Pinned Bonsai archive did not contain one llama-server")
    return candidates[0]


def _sycl_library(directory):
    # Linux releases may provide a SONAME symlink and a versioned real file.
    name = "ggml-sycl.dll" if platform.system() == "Windows" else "libggml-sycl.so"
    library = directory / name
    if not library.is_file():
        raise RuntimeError("Pinned Bonsai SYCL archive did not contain its backend library")
    return library


def _overlay_sycl(overlay, server_directory, cancelled):
    # Windows publisher distributes an incremental SYCL overlay: base CPU
    # tools/llama-server plus the matching SYCL DLLs. Both archives are pinned.
    backend = list(overlay.rglob("ggml-sycl.dll"))
    if len(backend) != 1:
        raise RuntimeError("Pinned Bonsai SYCL overlay did not contain one backend library")
    root = backend[0].parent
    for source in root.rglob("*"):
        _check_cancelled(cancelled)
        target = server_directory / source.relative_to(root)
        if source.is_symlink() or target.is_symlink() or not target.resolve().is_relative_to(server_directory.resolve()):
            raise RuntimeError("Pinned Bonsai SYCL overlay contains an unsafe path")
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def _verify_sycl_receipt(content, key, receipt, cancelled):
    server = content / receipt["executable"]
    backend = _sycl_library(server.parent)
    if (not backend.resolve().is_relative_to(content.resolve())
            or receipt.get("sycl_backend") != str(backend.relative_to(content))
            or receipt.get("sycl_backend_sha256") != sha256_file(str(backend), cancelled)
            or (key == "bin-win-sycl-x64.zip" and
                (receipt.get("overlay_base_release") != RELEASE
                 or receipt.get("overlay_base_sha256") != ARTIFACTS["bin-win-cpu-x64.zip"]["sha256"]))):
        raise RuntimeError("Cached Bonsai SYCL runtime backend/overlay verification failed")
