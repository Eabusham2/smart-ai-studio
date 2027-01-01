# NVIDIA acceleration

Studio's Windows x86-64 and Linux x86-64 packages build independent CUDA 12.8.1
variants rather than replacing the Intel/AMD Vulkan, Intel SYCL, Apple Metal
or CPU builds. Only NVIDIA-compatible machines choose the CUDA variants.
The current application does not require users to install a compiler for
these packaged routes. The NVIDIA graphics/compute driver remains a prerequisite.

## How the components are installed

The app packages contain no CUDA files. Each one names a single add-on,
`SmartAI-<platform>-NVIDIA.tar.xz`, from its own release by size and SHA-256. On
the first launch with a working NVIDIA driver, the app:

1. downloads that add-on, which holds the CUDA workers and the CUDA text runtime;
2. downloads CUDA 12.8.1's `cublas`, `cublasLt` and `cudart` libraries from
   NVIDIA's own packages on PyPI;
3. installs the CUDA build of PyTorch;
4. verifies every file and keeps the result in the app's private data folder,
   under `accelerators`.

An interrupted download resumes. The folder appears only once it is complete, and
an app update that leaves the components unchanged reuses it. If the download
fails, the app starts on Vulkan or the CPU and tries again on the next launch.

## Coverage

| Path | NVIDIA route |
| --- | --- |
| Stock llama-cpp-python GGUF text, vision, prompt, API | verified CUDA wheel first, then Vulkan, then CPU |
| Bonsai 2.5 PTQ1_0 and embedded MTP | pinned publisher CUDA runtime; same weights, context and MTP behavior |
| Other Prism private GGUF | source-built Prism library enables CUDA when the local CUDA compiler is available; original strict verifier has an explicit CUDA source build option |
| Native stable-diffusion.cpp GGUF image generation/editing and Wan video | separate CUDA build, hardware-probed at runtime, Vulkan/CPU fallback |
| Pro recurrent-depth text (GGUF/Prism/Strata) | separate CUDA workers; Vulkan/CPU fallback |
| Pro recurrent-depth native diffusion | separate CUDA denoiser worker, same recurrent graph |
| Torch inference (text/image/video/audio), context/fast-weight/adapter learning | official CUDA Torch distribution, real forward/backward probe; CUDA 13.2 on driver 580 or newer |
| MLX/TensorFold | platform-supported CUDA implementation and existing native hardware checks |
| Stable Audio isolated runtime | existing CUDA wheel/device probe |

A single SHA-256-verified library directory supports the
compiled native routes. It contains no NVIDIA driver, compiler or
model weights. CUDA device selection respects a hidden CUDA device list.
For an explicit wheel or runtime supplied by the user, that choice takes
precedence. NVIDIA detection does not alter Intel SYCL Bonsai defaults or
Apple Metal.

The package release gate compiles and verifies hashes/layout for CUDA
artifacts on hosted GPU-less build runners; it does not establish real
NVIDIA inference performance or correctness. The native media and Pro
language workers enumerate actual devices before use, and the stock wheel
requires a real CUDA driver and an initialized GPU-offload backend at first
launch. Independent NVIDIA hardware inference testing remains necessary.

Linux ARM64 can use appropriate locally built native CUDA/MLX/Torch
runtimes where available; no ARM64 CUDA installer is part of the current
x64/macOS package matrix. Windows ARM64 CUDA and current macOS CUDA are
outside the supported release target. The pinned Microsoft bitnet.cpp
CPU kernel and strict verifier's default reference backend are retained;
external EAGLE/Qwen model servers must provide their own CUDA execution.
No CPU-only or model-incompatible operation is labelled CUDA.

CUDA toolkit and driver compatibility:
https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html
Redistributable license: https://docs.nvidia.com/cuda/eula/index.html
