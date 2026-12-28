"""Build and verify the independent Pro sd-cli from the same pinned source archives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from tools import build_gguf_media_runtime as ordinary
from tools.native_depth.patch_media_runtime import ABI, apply_patch
from tools.native_depth.build_worker import _verify_macos_deployment, _verify_windows_crt

HERE = Path(__file__).parent


def build_key():
    identity = hashlib.sha256()
    for path in (HERE / "patch_media_runtime.py", HERE / "media-depth.hpp", Path(__file__), Path(ordinary.__file__)):
        # Git for Windows may check text out with CRLF. Archive bytes and
        # installed Python files retain the same source-level contract.
        identity.update(path.read_text(encoding="utf-8").encode("utf-8"))
    return identity.hexdigest()


# BEGIN exact historical Pro-media compiler equivalence
# The ordinary Vulkan-only patch never enters the separate Pro graph builder.
# Keep the older receipt valid ONLY for the reviewed compiler inputs.  The
# ordinary bundle validator still checks the pinned archives and every file.
def _legacy_pro_media_key():
    source = Path(__file__).read_text(encoding="utf-8")
    start = source.index("# BEGIN exact historical Pro-media compiler equivalence\n")
    end = source.index("# END exact historical Pro-media compiler equivalence\n", start)
    restored = source[:start] + source[end + len("# END exact historical Pro-media compiler equivalence\n"):]
    restored = restored.replace(
        '    legacy = _legacy_pro_media_key()\n'
        '    compatible = {build_key()} | ({legacy} if legacy else set())\n'
        '    if receipt.get("studio_depth") not in [{"abi": ABI, "build_key": key} for key in compatible]:\n',
        '    if receipt.get("studio_depth") != {"abi": ABI, "build_key": build_key()}:\n',
    )
    if hashlib.sha256(restored.encode()).hexdigest() != "7ab6a3ee496d0dd4a86982a736f8d480c51eef8ddf6af2901c945dfc6911c26b":
        return None
    inputs = {
        HERE / "patch_media_runtime.py": "2fb5d0042a4059400b7801ce8f6a3f36cca028aa708ccb839cbe158b252a3d9e",
        HERE / "media-depth.hpp": "aaf02457be5c862e562c33195cef346d49bc11cae090a561a2d842fa1e51711b",
        Path(ordinary.__file__): "89cfb0601c27212495e86e3c7b8d455d3ee60bdc158e623fe28b5567ba6c700e",
    }
    if any(hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != digest for path, digest in inputs.items()):
        return None
    return "7aca71e180fa56dec4ee3b72c3d096f9277dfd922e30e41e75040c4d0a941667"
# END exact historical Pro-media compiler equivalence
def validate_worker(directory, *, probe=True):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid native recurrent media bundle directory")
    if any(path.is_symlink() or not path.is_file() for path in directory.iterdir()):
        raise ValueError("Expected only regular files in the native recurrent media bundle")
    executable, receipt = ordinary.validate_runtime_bundle(directory)
    legacy = _legacy_pro_media_key()
    compatible = {build_key()} | ({legacy} if legacy else set())
    if receipt.get("studio_depth") not in [{"abi": ABI, "build_key": key} for key in compatible]:
        raise ValueError("Native recurrent media build does not match this Studio version")
    if probe:
        value = ordinary._runtime.run_gguf_media_command(
            [executable, "--studio-depth-probe"], timeout=30, label="Recurrent media ABI")
        if ABI not in value.splitlines():
            raise ValueError("Native media runtime lacks the expected denoiser graph")
        ordinary.probe_sd_cpp_runtime(executable)
    return executable


def build_runtime(destination, *, backend="auto", work_dir=None, jobs=2, cmake=None):
    destination = Path(destination).resolve()
    selected = ordinary.select_backend(backend)
    if destination.exists():
        executable = validate_worker(destination, probe=selected != "cuda")
        if ordinary.validate_runtime_bundle(destination)[1]["backend"] != selected:
            raise ValueError("Existing Pro media worker uses another device backend")
        return executable
    cmake = cmake or shutil.which("cmake")
    if not cmake or jobs < 1:
        raise ValueError("Pro media packaging requires CMake and positive build parallelism")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep compiler paths short on Windows and publish only the completed worker.
    with (tempfile.TemporaryDirectory(prefix="sdg-", dir=os.environ.get("RUNNER_TEMP") or None) as tmp,
          tempfile.TemporaryDirectory(prefix=".sdg-", dir=destination.parent) as staging):
        work = Path(work_dir or tmp).resolve()
        work.mkdir(parents=True, exist_ok=True)
        source = work / ("source-cuda" if selected == "cuda" else "source")
        build = work / ("build-cuda" if selected == "cuda" else "build")
        key = build_key()
        marker = source / ".studio-depth-patch"
        if source.exists() and (not marker.is_file() or marker.read_text(encoding="utf-8") != key):
            raise ValueError("Choose a clean build directory for the pinned Pro media graph")
        if not source.exists():
            ordinary._materialize_media_sources(work, source, selected)
            apply_patch(source)
            marker.write_text(key, encoding="utf-8")
        config = ordinary._configure_command(cmake, source, build, selected)
        env = dict(os.environ)
        if platform.system() == "Darwin":
            env["MACOSX_DEPLOYMENT_TARGET"] = "14.0"
        elif platform.system() == "Windows":
            # Upstream declares CMake 3.12. Select CMP0091 before project() so
            # its targets and GGML honor the configured MultiThreaded CRT.
            config.append("-DCMAKE_POLICY_DEFAULT_CMP0091=NEW")
        subprocess.run(config, check=True, env=env)
        subprocess.run([cmake, "--build", str(build), "--config", "Release", "--target", "sd-cli",
                        "--parallel", str(jobs)], check=True, env=env)
        stage = Path(staging) / "bundle"
        ordinary._bundle_build_outputs(source, build, stage, selected)
        if platform.system() == "Darwin":
            _verify_macos_deployment(stage)
        elif os.name == "nt":
            _verify_windows_crt(stage)
        path = stage / ordinary.RECEIPT_NAME
        receipt = json.loads(path.read_text(encoding="utf-8"))
        receipt["studio_depth"] = {"abi": ABI, "build_key": key}
        path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        validate_worker(stage, probe=selected != "cuda")
        stage.rename(destination)
    return validate_worker(destination, probe=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "vulkan", "metal", "cuda"), default="auto")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--cmake")
    args = parser.parse_args()
    print(build_runtime(args.destination, backend=args.backend, work_dir=args.work_dir, jobs=args.jobs, cmake=args.cmake))
