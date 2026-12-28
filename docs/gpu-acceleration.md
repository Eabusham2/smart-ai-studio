# Cross-platform GPU acceleration

Studio keeps the requested checkpoint, quantization, context length, and
learning objective unchanged. Hardware availability is not a speed benchmark.

| Route | Apple Silicon | Windows/Linux |
| --- | --- | --- |
| GGUF text (including vision projector) | Native Metal | Vulkan wheel on validated devices; NVIDIA CUDA or ROCm through an already working matching backend |
| Bonsai 2.5 embedded MTP | Published Metal runtime | Matching pinned CUDA or Vulkan publisher build |
| Transformers text, multimodal, persistent LoRA, hybrid/fast weights, EWC | PyTorch MPS | PyTorch CUDA, Intel XPU, Linux ROCm; CPU fallback |
| Diffusers image/video | MPS | CUDA, ROCm, XPU (component CPU offload keeps activations on the selected device) |
| Native GGUF image/video and recurrent denoising | Metal | Separate Vulkan bundle, verified real-device selection and CPU fallback |
| Native recurrent text (GGUF, Prism, Strata) | Metal | Bundled Vulkan workers with verified CPU fallback |
| Stable Audio 3 generation | Existing private MLX or MPS runtime | Publisher private Torch CUDA, XPU, Linux ROCm |
| Other Torch audio generation | MPS | CUDA, ROCm, XPU where the model's operators support it |

On Windows/Linux, automatic private runtime setup uses official matching Torch
wheel families and checks a real forward and backward matrix operation before
marking the runtime ready. The packaged native GGUF CUDA/Metal/Vulkan libraries
report available devices; GPU memory placement is conservative when the CPU and
GPU share physical RAM. A genuine Vulkan device, not a software rasterizer, is
required for the GPU media bundle. Model-specific unsupported kernels are
reported as errors rather than substituting weights.

Advanced overrides:
- `SMARTAI_TORCH_CHANNEL=default|xpu|cu126|rocm7.2` (default automatic; ROCm
  7.2 only on supported Linux installations).
- `SMARTAI_BONSAI_NATIVE_VARIANT=auto|cpu|cuda|vulkan|rocm|sycl` for the exact
  published runtime. AUTO prefers SYCL on Intel-only Windows x64 GPUs and
  Linux x64 where the matching oneAPI runtime libraries are visible. Both
  require a real Intel GPU from native device enumeration. AUTO retries Vulkan
  if SYCL cannot initialize or start loading the selected model; an explicit
  SYCL choice reports failure. Linux requires compatible Intel GPU drivers
  and oneAPI runtime (publisher SDK 2025.3.3); Studio does not install them.
- `SMARTAI_AUDIO_DEVICE=auto|cpu|cuda|xpu|mps` for the isolated audio worker.
- `SMARTAI_GGUF_MEDIA_DIR` or `SMARTAI_RECURRENT_MEDIA_DIR` selects an
  explicitly supplied compatible, verified native runtime.

An explicit request for a missing Torch accelerator fails rather than silently
switching to CPU. Automatic setup can restore the same-version CPU wheel on
unsupported drivers. CUDA and ROCm share Torch's CUDA API. CPU tokenization,
checkpoint/disk I/O, rollback snapshots, encoding, and unsupported kernels are
not promised GPU execution. MLX's exact publisher checkpoints still require an
MLX-supported backend (Metal or its existing CUDA/CPU distributions); Intel XPU
does not implement arbitrary MLX graphs. BitNet's strict I2_S CPU worker and
external server-specific EAGLE-4/TensorFold/Strata implementations retain their
existing capabilities and exactness contracts. AMD's Windows ROCm wheels are
not interchangeable with the app's Python 3.11 runtime. Third-party media
trainers use their own supported devices and must be independently qualified.

For Windows desktop shortcuts, SmartAI.exe launches the bundled Python
bootstrap directly with CREATE_NO_WINDOW rather than invoking CMD. Initial
setup and errors are recorded in the private startup log; a native dialog
reports launch failure. SmartAI.bat remains a visible diagnostic entry point.

### Stable Audio private accelerator selection

The native Stable Audio worker uses its own pinned Torch 2.7.1 environment.
On Windows/Linux x86-64 it can select the official Intel XPU distribution
even if the main application has CPU-only Torch. On Linux x86-64, AMD display
hardware plus the ROCm kernel device (`/dev/kfd`) can select the pinned ROCm
6.3 distribution. Hardware presence is a candidate, not proof of acceleration:
the private worker validates its wheel identity and executes linear and FP16
convolution operations on the selected device before marking the environment
ready. Automatic mode reports an unavailable accelerator and falls back to
a separate CPU generation environment; explicitly requested device errors
remain errors. The checkpoint, sampling and output settings remain unchanged.
No audio-generation speed claim is implied by the model-free capability probe.
