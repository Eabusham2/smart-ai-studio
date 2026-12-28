"""Build an isolated, pinned target-only worker. Never opens a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .patch_runtime import BITNET, BITNET_PARENT, PRISM, STOCK, STRATA, apply_patch
else:
    from patch_runtime import BITNET, BITNET_PARENT, PRISM, STOCK, STRATA, apply_patch

SOURCES = {
    "strata": ("https://github.com/agentionai/llama.cpp.git", STRATA),
    "gguf": ("https://github.com/ggml-org/llama.cpp.git", STOCK),
    "prism": ("https://github.com/PrismML-Eng/llama.cpp.git", PRISM),
    "bitnet": ("https://github.com/microsoft/BitNet.git", BITNET_PARENT),
}


def build_key(kind, device):
    digest = hashlib.sha256()
    for name in ("build_worker.py", "patch_runtime.py", "recurrent-depth.h"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    if kind in {"gguf", "prism"}:
        for name in ("patch_vision.py", "vision-depth.h"):
            digest.update(Path(__file__).with_name(name).read_bytes())
    if kind == "bitnet":
        digest.update(Path(__file__).with_name("bitnet-tile.h").read_bytes())
    if kind == "strata":
        digest.update(Path(__file__).with_name("patch_strata.py").read_bytes())
    return f"{kind}-{device}-{digest.hexdigest()[:16]}"


_RECEIPT = "studio-depth-worker.json"
_MACOS_TARGET = "15.0"


def _sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _files(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unsupported symbolic link in recurrent runtime")
        if path.is_file() and path != directory / _RECEIPT:
            files[path.relative_to(directory).as_posix()] = _sha256(path)
    return files


def _inputs(kind, device):
    return {"schema": 1, "build_key": build_key(kind, device), "source": SOURCES[kind][1],
            "llama_revision": BITNET if kind == "bitnet" else SOURCES[kind][1],
            "system": platform.system(), "machine": platform.machine().lower()}


def validate_worker(directory, kind, device):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Recurrent runtime must be a directory")
    receipt = directory / _RECEIPT
    if receipt.is_symlink() or receipt.stat().st_size > 1024 * 1024:
        raise ValueError("Invalid native recurrent runtime receipt")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(data.get(key) != val for key, val in _inputs(kind, device).items()):
        raise ValueError("Recurrent runtime source, patch or platform mismatch")
    files = _files(directory)
    filename = "llama-server.exe" if os.name == "nt" else "llama-server"
    if filename not in files or "upstream-LICENSE" not in files or data.get("files") != files:
        raise ValueError("Recurrent runtime artifact integrity mismatch")
    return directory / filename


def _checkout(kind, source):
    url, revision = SOURCES[kind]
    git = ["git", "-C", str(source)]
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    # The pinned UI tree has long filenames even with UI compilation disabled.
    # Retain the setting for subsequent clean-tree verification on Git for Windows.
    subprocess.run([*git, "config", "--local", "core.longpaths", "true"], check=True)
    subprocess.run([*git, "fetch", "--depth=1", url, revision], check=True)
    subprocess.run([*git, "checkout", "--detach", "-q", revision], check=True)
    if kind == "bitnet":
        # A parent's local config does not transfer to the child clone. -c is
        # inherited by Git subprocesses executing the first submodule checkout.
        submodule = source / "3rdparty/llama.cpp"
        subprocess.run([*git, "-c", "core.longpaths=true", "submodule", "update", "--init",
                        "--depth=1", "3rdparty/llama.cpp"], check=True)
        subprocess.run(["git", "-C", str(submodule), "config", "--local", "core.longpaths", "true"],
                       check=True)
        apply_patch(submodule, BITNET)
    else:
        apply_patch(source, revision)


def _verify_windows_crt(directory):
    """Reject release workers that rely on an unbundled Visual C++ redist."""
    dumpbin = shutil.which("dumpbin")
    if not dumpbin:
        return  # Source builds can use LLVM without installing the MSVC SDK tools.
    binaries = [file for file in directory.iterdir() if file.suffix.lower() in {".exe", ".dll"}]
    shipped = {path.name.casefold() for path in binaries}
    for binary in binaries:
        imports = subprocess.check_output([dumpbin, "/nologo", "/dependents", str(binary)],
                                          text=True, errors="replace")
        for line in imports.splitlines():
            name = line.strip().casefold()
            if re.fullmatch(r"(vcruntime|msvcp|msvcr|concrt|vcomp)[0-9][a-z0-9_]*\.dll", name) and name not in shipped:
                raise ValueError(f"{binary.name} needs an unbundled Visual C++ runtime: {name}")


def _verify_macos_deployment(directory):
    """Check the linked deployment target of every shipped Mach-O and architecture."""
    # Include thin, universal and 64-bit universal binaries in either byte order.
    magics = {bytes.fromhex(magic) for magic in ("feedface", "feedfacf", "cafebabe", "cafebabf")}
    magics.update({value[::-1] for value in magics})
    maximum = tuple(map(int, (_MACOS_TARGET + ".0").split(".")))
    for binary in directory.rglob("*"):
        if not binary.is_file():
            continue
        with binary.open("rb") as stream:
            if stream.read(4) not in magics and binary.name != "llama-server":
                continue
        architectures = subprocess.check_output(["xcrun", "lipo", "-archs", str(binary)], text=True).split()
        if not architectures:
            raise ValueError(f"{binary.name} has no Mach-O architecture")
        for arch in architectures:
            output = subprocess.check_output(["xcrun", "otool", "-arch", arch, "-l", str(binary)], text=True)
            minima = []
            for block in re.split(r"(?m)^Load command \d+\s*$", output):
                if re.search(r"(?m)^\s*cmd LC_BUILD_VERSION\s*$", block):
                    if not re.search(r"(?im)^\s*platform (?:1|macos)\s*$", block):
                        raise ValueError(f"{binary.name} ({arch}) was linked for a different Apple platform")
                    minima.extend(re.findall(r"(?m)^\s*minos ([\d.]+)\s*$", block))
                elif re.search(r"(?m)^\s*cmd LC_VERSION_MIN_MACOSX\s*$", block):
                    minima.extend(re.findall(r"(?m)^\s*version ([\d.]+)\s*$", block))
            if len(minima) != 1:
                raise ValueError(f"{binary.name} ({arch}) has no unique macOS deployment target")
            if tuple(map(int, minima[0].split("."))) > maximum:
                raise ValueError(f"{binary.name} ({arch}) requires macOS {minima[0]}, above {_MACOS_TARGET}")
            print(f"Verified {binary.name} ({arch}) macOS deployment target {minima[0]}", flush=True)


def build(kind, device, destination, jobs):
    destination = Path(destination).resolve()
    filename = "llama-server.exe" if os.name == "nt" else "llama-server"
    target = destination / filename
    if target.is_file():
        return validate_worker(destination, kind, device)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep Windows compiler/object paths short even when output is under a
    # deep release directory. Publication stays atomic across different drives.
    build_parent = None if os.name == "nt" else destination.parent
    with (tempfile.TemporaryDirectory(prefix="sd-", dir=build_parent) as temporary,
          tempfile.TemporaryDirectory(prefix=".sd-", dir=destination.parent) as staging):
        root = Path(temporary)
        source = root / "src"
        _checkout(kind, source)
        directory = root / "b"
        command = ["cmake", "-S", str(source), "-B", str(directory), "-DCMAKE_BUILD_TYPE=Release",
                   "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", "-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF",
                   "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_COMMON=ON", "-DLLAMA_BUILD_SERVER=ON",
                   "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF",
                   "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DGGML_OPENMP=OFF"]
        environment = None
        if platform.system() == "Darwin":
            environment = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": _MACOS_TARGET}
            command.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={_MACOS_TARGET}")
            if device == "metal":
                command.append(f"-DGGML_METAL_MACOSX_VERSION_MIN={_MACOS_TARGET}")
        if os.name == "nt":
            # BitNet's outer project declares CMake 3.14; CMP0091 arrived in 3.15.
            # Set it before the first project() selects a runtime for the entire build.
            command += ["-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"]
        if os.name == "nt" and kind == "bitnet" and not os.environ.get("CMAKE_GENERATOR"):
            # Microsoft BitNet requires Clang/GCC; the default VS toolset is MSVC.
            command += ["-T", "ClangCL"]
        for backend in ("cuda", "hip", "metal", "vulkan"):
            command.append(f"-DGGML_{backend.upper()}=" + ("ON" if device == backend else "OFF"))
        subprocess.run(command, check=True, env=environment)
        subprocess.run(["cmake", "--build", str(directory), "--config", "Release", "--target",
                        "llama-server", "--parallel", str(jobs)], check=True, env=environment)
        binary = next(directory.rglob(filename))
        publish = Path(staging) / "bin"
        # Some platforms need GPU libraries/Metal shaders alongside the executable.
        shutil.copytree(binary.parent, publish)
        if os.name == "nt":
            _verify_windows_crt(publish)
        if platform.system() == "Darwin":
            _verify_macos_deployment(publish)
        shutil.copyfile(source / "LICENSE", publish / "upstream-LICENSE")
        if kind == "bitnet":
            shutil.copyfile(source / "3rdparty/llama.cpp/LICENSE", publish / "llama-LICENSE")
        if device != "cuda":
            subprocess.run([str(publish / filename), "--version"], cwd=publish, capture_output=True,
                           check=True, timeout=60)
        receipt = {**_inputs(kind, device), "files": _files(publish),
                   "native_probe": "compiled" if device == "cuda" else "passed"}
        (publish / _RECEIPT).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        try:
            publish.rename(destination)
        except OSError:
            if not target.is_file():
                raise
    return validate_worker(destination, kind, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=SOURCES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "hip", "metal", "vulkan"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print(build(args.kind, args.device, args.output, args.jobs))
