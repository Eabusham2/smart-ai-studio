"""Install the official, SDK-matched missing SPIRV-Headers CMake export on CI.

The Windows Vulkan SDK action supplies glslc and the Vulkan libraries, but
does not supply the CMake package required by the pinned GGML Vulkan builds.
No binary GPU runtime or driver is downloaded here.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

SPIRV_HEADERS_REVISION = "09913f088a1197aba4aefd300a876b2ebbaa3391"  # vulkan-sdk-1.4.309.0


def install() -> Path:
    raw_sdk = os.environ.get("VULKAN_SDK") or os.environ.get("VulkanSDK")
    if not raw_sdk:
        raise RuntimeError("Vulkan SDK was not provisioned")
    sdk = Path(raw_sdk).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="smartai-spirv-headers-") as work:
        source = Path(work) / "source"
        build = Path(work) / "build"
        subprocess.run(["git", "init", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "fetch", "--depth=1",
                        "https://github.com/KhronosGroup/SPIRV-Headers.git",
                        SPIRV_HEADERS_REVISION], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"], check=True)
        actual = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if actual != SPIRV_HEADERS_REVISION:
            raise RuntimeError("SPIRV-Headers revision mismatch")
        subprocess.run(["cmake", "-G", "Ninja", "-S", str(source), "-B", str(build),
                        "-DSPIRV_HEADERS_ENABLE_TESTS=OFF", "-DSPIRV_HEADERS_ENABLE_INSTALL=ON",
                        f"-DCMAKE_INSTALL_PREFIX={sdk}", "-DCMAKE_INSTALL_DATADIR=share"], check=True)
        subprocess.run(["cmake", "--install", str(build)], check=True)
    package = sdk / "share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake"
    if not package.is_file():
        raise RuntimeError("SPIRV-Headers CMake export was not installed")
    if os.getenv("GITHUB_ENV"):
        prefix = os.pathsep.join(filter(None, (str(sdk), os.getenv("CMAKE_PREFIX_PATH", ""))))
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            env.write(f"CMAKE_PREFIX_PATH={prefix}\n")
    return package


if __name__ == "__main__":
    print(install())
