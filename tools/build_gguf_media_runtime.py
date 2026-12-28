"""Build the pinned, model-free sd-cli bundle inside each native package job."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Packaging starts on a bare host interpreter. Load this stdlib-only module
# directly so core/__init__.py does not initialize app engines and their NumPy
# dependencies before the bundled application environment has been installed.
_spec = importlib.util.spec_from_file_location("_smartai_gguf_media_runtime", ROOT / "core/gguf_image_runtime.py")
_runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runtime)
GGML_COMMIT = _runtime.GGML_COMMIT
RECEIPT_NAME = _runtime.RECEIPT_NAME
SD_CPP_COMMIT = _runtime.SD_CPP_COMMIT
SOURCE_ARCHIVES = _runtime.SOURCE_ARCHIVES
media_source_archives = _runtime.media_source_archives
_machine = _runtime._machine
_sha256 = _runtime._sha256
probe_sd_cpp_runtime = _runtime.probe_sd_cpp_runtime
validate_runtime_bundle = _runtime.validate_runtime_bundle


def _download_source(url, destination, expected):
    if destination.is_file():
        if _sha256(destination) != expected:
            raise RuntimeError(f"Cached publisher source failed SHA-256 verification: {destination}")
        return
    partial = destination.with_suffix(".download")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SmartAIStudio/native-media-builder"})
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > 512 * 1024 * 1024:
                    raise RuntimeError("The publisher source archive exceeds its expected size.")
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("Publisher source archive failed SHA-256 verification.")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def _extract_source(archive, destination):
    """Strip the codeload root safely; example images are not build inputs."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        roots = {PurePosixPath(entry.filename).parts[0] for entry in source.infolist() if entry.filename}
        if len(roots) != 1:
            raise RuntimeError("Unexpected publisher source archive layout.")
        for entry in source.infolist():
            name = PurePosixPath(entry.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename or
                    ":" in entry.filename or stat.S_ISLNK(entry.external_attr >> 16)):
                raise RuntimeError("Unsafe path in publisher source archive.")
            relative = name.parts[1:]
            if not relative or relative[0] in {"assets", ".github"}:
                continue
            target = destination.joinpath(*relative)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def _materialize_media_sources(work, source, backend):
    """Fetch only required pinned archives and route submodule sources."""
    for name, url, digest in media_source_archives(backend):
        archive = work / (name + "-" + digest[:16] + ".zip")
        _download_source(url, archive, digest)
        destination = {"stable-diffusion": source, "ggml": source / "ggml",
                       "cutlass": source / "thirdparty" / "cutlass"}[name]
        _extract_source(archive, destination)


_XE_MASK_ID = "xe-neutral-mask-v1"
_XE_MASK_ORIGINAL_SHA = "1976457880b59162b9e48a1095585143691dcd8a24ca56fba75b574c7114e8a9"
_XE_MASK_PATCHED_SHA = "dc9c22361d5bb81d327e259e3b612ee78f9a7c9ee88b6430f84637b2230adfef"
_XE_MASK_ANCHOR = b"    return ggml_flash_attn_ext_impl(ctx, q, k, v, mask, NULL, scale, max_bias, logit_softcap);"
_XE_MASK_INSERT = br'''    // Enable only the mathematically neutral attention pattern measured on Xe2.
    const char * xe_mask = getenv("SMARTAI_XE_UNMASKED_ATTENTION");
    if (!mask && xe_mask && strcmp(xe_mask, "1") == 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 &&
        q->ne[2] == 32 && k->ne[2] == 32 && v->ne[2] == 32 &&
        q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        q->ne[1] >= 1024 && q->ne[1] <= 4096 && k->ne[1] >= q->ne[1] &&
        k->ne[1] <= 8192 && k->ne[1] == v->ne[1]) {
        struct ggml_tensor * zero = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k->ne[1], q->ne[1]);
        mask = ggml_fill_inplace(ctx, zero, 0.0f);
        ggml_set_name(mask, "smartai_xe_neutral_mask");
    }
'''

_IDENTITY_SCALE_ID = "identity-scale-v1"
_IDENTITY_SCALE_ANCHOR = b"    return ggml_scale_impl(ctx, a, s, 0.0, true);"
_IDENTITY_SCALE_INSERT = br'''    const char * identity_scale = getenv("SMARTAI_MEDIA_IDENTITY_SCALE");
    if (identity_scale && strcmp(identity_scale, "1") == 0 && s == 1.0f &&
        a->op == GGML_OP_MUL_MAT && a->type == GGML_TYPE_F32 &&
        a->src[0] && a->src[0]->type == GGML_TYPE_F32 &&
        a->src[0]->ne[0] <= 256 && a->src[0]->ne[0] > 0 &&
        a->ne[1] >= 32 && ggml_is_contiguous_rows(a)) {
        // A no-op in-place scale can retain the dependency through a view.
        // Never change other scale factors or an out-of-place allocation.
        struct ggml_tensor * result = ggml_view_tensor(ctx, a);
        result->op = GGML_OP_VIEW;
        result->src[0] = a;
        return result;
    }
'''


def _apply_xe_mask_patch(source):
    """Patch only the exact pinned input; never treat an unverified cache as source."""
    path = source / "ggml/src/ggml.c"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _XE_MASK_ORIGINAL_SHA or data.count(_XE_MASK_ANCHOR) != 1:
        raise RuntimeError("Unexpected pinned GGML input for Intel Xe attention patch")
    if data.count(_IDENTITY_SCALE_ANCHOR) != 1:
        raise RuntimeError("Unexpected pinned identity-scale input")
    patched = data.replace(_XE_MASK_ANCHOR, _XE_MASK_INSERT + _XE_MASK_ANCHOR)
    patched = patched.replace(_IDENTITY_SCALE_ANCHOR, _IDENTITY_SCALE_INSERT + _IDENTITY_SCALE_ANCHOR)
    if hashlib.sha256(patched).hexdigest() != _XE_MASK_PATCHED_SHA:
        raise RuntimeError("Unexpected patched GGML source digest")
    path.write_bytes(patched)


_XE_QUANT_TILE_ID = "xe2-quant-wide-v1"
_XE_QUANT_TILE_ORIGINAL_SHA = "0bf4f073d1cee726e37eec7c8031fa1ea95524634197ef7858a29abccd291e97"
_XE_QUANT_TILE_PATCHED_SHA = "c289647032a3259c40cf762264745e5e9b093fcdc7f42b34d17d3c2381323c83"
_XE_QUANT_TILE_ANCHOR = br'''            spec_fn_t qs = [&, type_a=key.type_a](const std::vector<uint32_t>& wt, bool a) { return ggml_vk_mul_mm_spec_quant(wt, a, (uint32_t)type_a); };
            auto tc = filter_tc(tc_base, key.type_a, key.mul_mat_id);
'''
_XE_QUANT_TILE_INSERT = br'''            if (device->architecture == INTEL_XE2 && device->uma && !key.mul_mat_id &&
                (key.type_a == GGML_TYPE_Q4_K || key.type_a == GGML_TYPE_Q6_K) &&
                getenv("SMARTAI_XE_FP16_TILE_EXPERIMENT") &&
                std::string(getenv("SMARTAI_XE_FP16_TILE_EXPERIMENT")) == "256x128" && !tc.empty() &&
                tc.back().wg_denoms[0] == 128 && tc.back().wg_denoms[1] == 256) {
                auto wide = tc.back();
                wide.warptile[1] = 256;
                wide.warptile[2] = 128;
                wide.wg_denoms = {256, 128, 1};
                if (ggml_vk_matmul_shmem_support(device, wide.warptile, false, key.type_a)) {
                    tc.push_back(wide);
                    std::cerr << "XE_FP16_NARROW_TILE_REGISTERED" << std::endl;
                }
            }
'''
_XE_TILE_SELECT_ANCHOR = br'''        device->matmul_tile_selector = [](uint32_t m, uint32_t n, uint32_t /*k*/, uint32_t /*shader_core_count*/,
                                          const std::vector<vk_matmul_pipeline_pair>& configs) -> uint32_t {
            if (configs.size() <= 1) return 0;
            for (uint32_t i = 0; i < configs.size(); ++i) {
                if (configs[i].narrow_n_max != 0 && n <= configs[i].narrow_n_max) return i;
            }
            uint32_t last = (uint32_t)configs.size() - 1;
            while (last > 0 && configs[last].narrow_n_max != 0) --last;
'''
_XE_TILE_SELECT_INSERT = br'''        device->matmul_tile_selector = [xe2 = device->architecture == INTEL_XE2 && device->uma](uint32_t m, uint32_t n, uint32_t /*k*/, uint32_t /*shader_core_count*/,
                                          const std::vector<vk_matmul_pipeline_pair>& configs) -> uint32_t {
            if (configs.size() <= 1) return 0;
            for (uint32_t i = 0; i < configs.size(); ++i) {
                if (configs[i].narrow_n_max != 0 && n <= configs[i].narrow_n_max) return i;
            }
            const auto is_wide = [&](uint32_t i) {
                return xe2 && configs[i].narrow_n_max == 0 &&
                    configs[i].unaligned->wg_denoms[0] == 256 && configs[i].unaligned->wg_denoms[1] == 128;
            };
            if ((m == 4096 || m == 12288) && (n == 4096 || n == 4119)) {
                for (uint32_t i = 0; i < configs.size(); ++i) {
                    if (is_wide(i)) return i;
                }
            }
            uint32_t last = (uint32_t)configs.size() - 1;
            while (last > 0 && (configs[last].narrow_n_max != 0 || is_wide(last))) --last;
'''


def _apply_xe_quant_tile_patch(source):
    path = source / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    data = path.read_bytes()
    if (hashlib.sha256(data).hexdigest() != _XE_QUANT_TILE_ORIGINAL_SHA
            or data.count(_XE_QUANT_TILE_ANCHOR) != 1 or data.count(_XE_TILE_SELECT_ANCHOR) != 1):
        raise RuntimeError("Unexpected pinned Vulkan input for Xe2 quantized tiles")
    patched = data.replace(_XE_QUANT_TILE_ANCHOR, _XE_QUANT_TILE_ANCHOR + _XE_QUANT_TILE_INSERT)
    patched = patched.replace(_XE_TILE_SELECT_ANCHOR, _XE_TILE_SELECT_INSERT)
    if hashlib.sha256(patched).hexdigest() != _XE_QUANT_TILE_PATCHED_SHA:
        raise RuntimeError("Unexpected Xe2 quantized tile source digest")
    path.write_bytes(patched)


def _vulkan_sdk_available():
    # This GGML revision uses these Vulkan extension structures without header
    # guards. In particular Ubuntu 22.04's 1.3.204 headers cannot compile it.
    # A shader compiler alone is therefore not evidence of a usable SDK.
    required_types = ("VkPhysicalDevicePipelineRobustnessFeaturesEXT", "VkPhysicalDeviceFaultFeaturesEXT")

    def complete(prefix, shader):
        if not shader:
            return False
        include = next((prefix / name for name in ("Include", "include")
                        if (prefix / name / "vulkan/vulkan_core.h").is_file()), None)
        if include is None or not (include / "vulkan/vulkan.hpp").is_file():
            return False
        header = (include / "vulkan/vulkan_core.h").read_text(encoding="utf-8", errors="replace")
        if not all(name in header for name in required_types):
            return False
        return any((prefix / part / "SPIRV-HeadersConfig.cmake").is_file() for part in (
            "Lib/cmake/SPIRV-Headers", "lib/cmake/SPIRV-Headers",
            "lib64/cmake/SPIRV-Headers", "share/cmake/SPIRV-Headers"))

    sdk = os.getenv("VULKAN_SDK") or os.getenv("VulkanSDK")
    if sdk:
        root = Path(sdk)
        shader = any((root / part).is_file() for part in ("Bin/glslc.exe", "bin/glslc", "bin/glslc.exe"))
        if complete(root, shader):
            return True
    return any(complete(Path(prefix), shutil.which("glslc")) for prefix in ("/usr", "/usr/local"))


def select_backend(requested="auto"):
    if requested == "auto":
        from accelerator_runtime import nvidia_hint
        selected = "metal" if platform.system() == "Darwin" else "cuda" if shutil.which("nvcc") and nvidia_hint() else "vulkan" if _vulkan_sdk_available() else "cpu"
        if selected == "cpu":
            print("GGUF media: compatible Vulkan SDK/compiler not available; building the portable CPU backend.", flush=True)
        return selected
    if requested == "metal" and platform.system() != "Darwin":
        raise RuntimeError("The Metal native media backend must be built on macOS.")
    if requested == "vulkan" and not _vulkan_sdk_available():
        raise RuntimeError("A Vulkan SDK with headers and glslc is required for this requested build.")
    if requested == "cuda" and (platform.system() == "Darwin" or not shutil.which("nvcc")):
        raise RuntimeError("A supported NVIDIA CUDA Toolkit is required for this requested build.")
    if requested not in {"cpu", "metal", "vulkan", "cuda"}:
        raise ValueError("Choose auto, cpu, metal, cuda, or vulkan for the native media backend.")
    return requested


def _configure_command(cmake, source, build, backend):
    shared_backends = platform.system() != "Darwin"
    args = [cmake, "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
            "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF",
            "-DSD_WEBP=OFF", "-DSD_WEBM=OFF", "-DSD_BUILD_SHARED_LIBS=ON",
            "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF",
            "-DSD_BUILD_SHARED_GGML_LIB=" + ("ON" if shared_backends else "OFF"),
            "-DGGML_BACKEND_DL=" + ("ON" if shared_backends else "OFF"),
            "-DGGML_CPU_ALL_VARIANTS=" + ("ON" if shared_backends else "OFF"),
            "-DSD_METAL=" + ("ON" if backend == "metal" else "OFF"),
            "-DSD_VULKAN=" + ("ON" if backend == "vulkan" else "OFF"),
            "-DSD_CUDA=" + ("ON" if backend == "cuda" else "OFF"),
            # Source archives have no .git directory. Supply the exact source
            # identity without accidentally reading a parent checkout's HEAD.
            "-DGIT_EXE=OFF", f"-DSDCPP_BUILD_COMMIT={SD_CPP_COMMIT}",
            "-DSDCPP_BUILD_VERSION=smartai-pinned",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    if platform.system() == "Darwin":
        args.extend(["-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0", "-DCMAKE_OSX_ARCHITECTURES=" + _machine(),
                     "-DGGML_METAL_EMBED_LIBRARY=ON"])
    elif platform.system() == "Windows":
        # A user should not need a separate Visual C++ Redistributable install.
        args.extend(["-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded", "-DSD_MSVC_MP_COUNT=2"])
    else:
        args.extend(["-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_RPATH=$ORIGIN",
                     "-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc",
                     "-DCMAKE_SHARED_LINKER_FLAGS=-static-libstdc++ -static-libgcc",
                     "-DCMAKE_MODULE_LINKER_FLAGS=-static-libstdc++ -static-libgcc"])
    return args


def _bundle_build_outputs(source, build, destination, backend):
    executable_name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    binaries = build / "bin"
    if (binaries / "Release" / executable_name).is_file():
        binaries /= "Release"
    if not (binaries / executable_name).is_file():
        raise RuntimeError("The native build did not produce sd-cli.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gguf-media-stage-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "runtime"
        stage.mkdir()
        for path in binaries.iterdir():
            if path.is_file() and (path.name == executable_name or ".so" in path.name or
                                   path.suffix.lower() in {".dll", ".dylib", ".metal", ".metallib"}):
                # Dereference CMake's relative library symlinks so all three
                # archive extractors receive the same self-contained files.
                shutil.copy2(path, stage / path.name, follow_symlinks=True)
        licenses = {
            "stable-diffusion.cpp-LICENSE.txt": source / "LICENSE",
            "ggml-LICENSE.txt": source / "ggml" / "LICENSE",
            "oniguruma-LICENSE.txt": source / "thirdparty" / "oniguruma" / "COPYING",
            "utf8proc-LICENSE.txt": source / "thirdparty" / "utf8proc" / "LICENSE.md",
        }
        if backend == "cuda":
            licenses["CUTLASS-LICENSE.txt"] = source / "thirdparty" / "cutlass" / "LICENSE.txt"
        for name, path in licenses.items():
            shutil.copy2(path, stage / name)
        # A CUDA-linked binary can depend on a real NVIDIA driver even for
        # --version. Hosted build runners have no driver; defer the actual
        # device probe to the first user invocation, never claim it passed.
        devices = "" if backend == "cuda" else probe_sd_cpp_runtime(stage / executable_name)
        receipt = {
            "schema": 1, "source_commit": SD_CPP_COMMIT, "ggml_commit": GGML_COMMIT,
            "source_archives": [list(item) for item in media_source_archives(backend)],
            "platform": platform.system(), "machine": _machine(), "backend": backend,
            "native_probe": "compiled" if backend == "cuda" else "passed", "devices": devices,
            "files": {path.name: _sha256(path) for path in sorted(stage.iterdir()) if path.is_file()},
        }
        if backend == "vulkan" and _sha256(source / "ggml/src/ggml.c") == _XE_MASK_PATCHED_SHA:
            receipt["xe_unmasked_attention"] = _XE_MASK_ID
            receipt["identity_scale"] = _IDENTITY_SCALE_ID
            if _sha256(source / "ggml/src/ggml-vulkan/ggml-vulkan.cpp") == _XE_QUANT_TILE_PATCHED_SHA:
                receipt["xe_quant_tile"] = _XE_QUANT_TILE_ID
        (stage / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        validate_runtime_bundle(stage)
        if destination.exists():
            raise RuntimeError(f"Native media output already exists; refusing to overwrite it: {destination}")
        stage.replace(destination)
    print("GGUF_MEDIA_RUNTIME_BUILT", backend, SD_CPP_COMMIT, destination, flush=True)
    return destination / executable_name


def build_runtime(destination, *, backend="auto", work_dir=None, jobs=2, cmake=None):
    destination = Path(destination).absolute()
    selected = select_backend(backend)
    if destination.exists():
        executable, receipt = validate_runtime_bundle(destination)
        if receipt.get("backend") != selected:
            raise RuntimeError("The existing native media bundle uses a different build backend.")
        if selected == "vulkan" and (receipt.get("xe_unmasked_attention") != _XE_MASK_ID
                                      or receipt.get("identity_scale") != _IDENTITY_SCALE_ID
                                      or receipt.get("xe_quant_tile") != _XE_QUANT_TILE_ID):
            raise RuntimeError("Existing Vulkan bundle predates the Xe attention patch.")
        if selected != "cuda":
            probe_sd_cpp_runtime(executable)
        return executable
    cmake = cmake or shutil.which("cmake")
    if not cmake:
        raise RuntimeError("Native packaging requires CMake and a C/C++ compiler; users receive the finished runtime.")
    if jobs < 1:
        raise ValueError("Build parallelism must be positive.")

    def compile_in(work):
        work.mkdir(parents=True, exist_ok=True)
        source = work / ("source-cuda" if selected == "cuda" else
                         "source-vulkan-xe-v3" if selected == "vulkan" else "source")
        source_marker = source / ".smartai-source.json"
        contract = [list(item) for item in media_source_archives(selected)]
        if selected == "vulkan":
            contract.append(["patch", _XE_MASK_ID, hashlib.sha256(_XE_MASK_INSERT).hexdigest()])
            contract.append(["patch", _IDENTITY_SCALE_ID, hashlib.sha256(_IDENTITY_SCALE_INSERT).hexdigest()])
            contract.append(["patch", _XE_QUANT_TILE_ID, _XE_QUANT_TILE_PATCHED_SHA])
        if source.exists():
            if not source_marker.is_file() or json.loads(source_marker.read_text()) != contract:
                raise RuntimeError("The build source directory contains an unrecognized checkout.")
        else:
            _materialize_media_sources(work, source, selected)
            if selected == "vulkan":
                _apply_xe_mask_patch(source)
                _apply_xe_quant_tile_patch(source)
            source_marker.write_text(json.dumps(contract), encoding="utf-8")
        if selected == "vulkan" and (_sha256(source / "ggml/src/ggml.c") != _XE_MASK_PATCHED_SHA
                                      or _sha256(source / "ggml/src/ggml-vulkan/ggml-vulkan.cpp") != _XE_QUANT_TILE_PATCHED_SHA):
            raise RuntimeError("Cached patched Vulkan source failed SHA-256 verification.")
        build = work / ("build-vulkan-xe-v3" if selected == "vulkan" else "build-" + selected)
        command = _configure_command(str(cmake), source, build, selected)
        print("Configuring pinned native media runtime:", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        subprocess.run([str(cmake), "--build", str(build), "--config", "Release", "--target", "sd-cli",
                        "--parallel", str(jobs)], check=True)
        return _bundle_build_outputs(source, build, destination, selected)

    if work_dir is not None:
        return compile_in(Path(work_dir).absolute())
    with tempfile.TemporaryDirectory(prefix="smartai-gguf-build-", dir=os.getenv("RUNNER_TEMP") or None) as temporary:
        return compile_in(Path(temporary))


build_gguf_media_runtime = build_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--backend", choices=("auto", "cpu", "metal", "vulkan", "cuda"), default="auto")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cmake")
    args = parser.parse_args()
    build_runtime(args.destination, backend=args.backend, work_dir=args.work_dir,
                  jobs=args.jobs, cmake=args.cmake)


if __name__ == "__main__":
    main()
