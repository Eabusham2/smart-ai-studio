# Local media presets

All 15 original built-in model slots remain in the catalog, alongside the new
Qwen Image 2.1 Omni Turbo preset. Install downloads
the selected model and its required companions; Load prepares its compatible
runtime. Image/video weights are allocated for generation and released after
the request. Install, Cancel, Load and Unload share the same primary button.

## Restored presets

Sizes below are decimal GB of selected model files, including companions.
Runtime dependencies and temporary generation files need additional disk space.

| Preset | Selected backend and components | Model download |
| --- | --- | ---: |
| Z-Image Turbo NSFW v2 | Original Q8 GGUF transformer, Qwen3-4B Q4 encoder and Z-Image VAE; bundled native GGUF runtime | 10.1 GB |
| Qwen Image Edit Rapid v9 | Q4 GGUF transformer, publisher's Q4 abliterated Qwen2.5-VL encoder, Q8 vision projector and Qwen VAE; bundled native GGUF runtime | 19.1 GB |
| Qwen Image 2.1 Omni Turbo | ChatR Q4_K_M transformer, Qwen3-VL-8B Q4_K_M encoder, FP16 vision projector, Qwen 2.1 BF16 VAE and exact FP32 8-step Turbo LoRA; bundled native GGUF runtime | 12.01 GB |
| Ideogram Instant | The original preset's **RealVisXL V5.0** local SDXL FP16 pipeline | 6.9 GB |
| Wan 2.2 Remix v2 | Original T2V Q4 high/low-noise expert pair, Q4 UMT5 encoder and Wan VAE; bundled native GGUF runtime | 23.2 GB |
| LTX-Video 2.5 | Publisher's Q4 MLX distilled pipeline, text encoder, connector, audio/video VAEs, vocoder and upscaler | 28.8 GB |
| MiniMax-H3 + AfterMidnight | Publisher's Q4 MLX transformer, original Ref2VA text encoder and audio/video VAEs, plus AfterMidnight v1.2 rank64 LoRA | 104.2 GB |

**Ideogram Instant is a preset name, not an integration with the Ideogram
service or proprietary weights.** It retains the same RealVisXL repository
selected by the original app. Its two catalog entries reuse the same cache;
they do not download duplicate copies. The old 4-step and universal 16 GB claims
are not retained.

The two MLX video presets require an **Apple Silicon Mac**. For the selected
LTX pack/default settings, the working-memory estimate is 20 GiB and a 32 GB
Mac is recommended. MiniMax's working-memory estimate is 64 GiB and a 96 GB
Mac is recommended. These estimates account for the separate text encoder and
decoders; they are not measurements of a full pretrained generation in CI.
The runtime checks available memory before allocating these models. LTX's
publisher repository also requires Hugging Face access approval.

## Qwen Image 2.1 Omni: 8-step Turbo

The selected [ChatR Labs checkpoint](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)
is `qwen-image-2.1-step90000-Q4_K_M.gguf` (4.47 GB). The publisher does not
provide a ternary build. Install also selects the
[8-step Turbo LoRA](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/blob/main/chatrlabs-omni-turbo-8step-fp32.safetensors)
at strength 1.0 and all three required companion models. The complete 12.01 GB
download is not a peak-memory estimate.

Generation defaults to eight Euler steps, CFG 1.0 and 1024 × 1024 pixels. The
adapter is applied at runtime, keeping the GGUF weights unchanged. Studio
computes the publisher's resolution-dependent flow schedule with
`shift_terminal=None`; the upstream Qwen Turbo schedule belongs to a different
checkpoint. Dimensions must be divisible by 32. The native runtime's Qwen 2.1
prefix cache remains enabled, and VAE tiling remains off.

This preset supports attached-image editing and transparent images. PNG and
WebP exports preserve alpha; JPEG uses RGB. The Qwen Research License applies;
see the publisher's model card for its terms.

## Stable Audio 3 on Mac

Music and SFX use MLX Audio 0.6.10 in a private environment on Apple Silicon,
with macOS 14+ and Python 3.11+. The app's chat dependencies stay unchanged.
The older bundled MLX Audio version does not implement these models. First
Load installs and probes the music runtime; subsequent loads reuse it. The
Small models default to eight steps and CFG 1.0. Existing trained adapters
continue to use the publisher's native audio checkpoint and runtime.

## Image editing, progress and saved output

Select **Qwen Image Edit** or **Qwen 2.1 Omni · 8-step Turbo**, install/load it, attach a local image and send an
editing instruction. The reference image is passed to the native pipeline as
an image; its binary bytes are never flattened into the text prompt. The
`edit_image_rapid` tool accepts `prompt` and a local `image_path`.

Generation reports actual sampling steps. Wan can show a latent-projection
preview and LTX can show decoded intermediate frames; these are labelled as
previews. The final image or video must decode successfully before completion
is reported. Videos are MP4 files with playable frames, and LTX/MiniMax preserve
their generated audio. Use the large preview, expand/play controls, **Save As**,
or **Open original**. The embedded video preview is silent; Open original uses
the system player for audio.

Stopping generation cancels the owned worker/process group and keeps existing
output files intact. Runtime setup uses private environments for conflicting
MLX dependencies, preserving the main chat environment.

## Installation and cache recovery

Each built-in selection records immutable repository revisions and exact
filenames in [the media catalog](../config/media_models.py) and
[component inventories](../config/media_components.py). The app downloads one
selected quantization/version and checks every companion. A transformer on its
own cannot mark a multi-component model installed.

The installer and restart checks use the same selected files and revisions.
Completed cache files are reused even when the Hub cache has no `refs/main`.
If a selected file is missing or zero bytes, retry repairs only that file;
completed model files retain their bytes and timestamps. Interrupted Xet/CAS
transfers use the shared bounded HTTP recovery path.

The GGUF executable is built from pinned
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/400a53052b71177602590abfb33f8a39829d7d0a)
sources during native packaging and ships inside both package formats. Users
do not need a compiler. The LTX and MiniMax private workers use the pinned
[LTX MLX publisher](https://github.com/dgrauet/ltx-2-mlx/tree/e5db9dd6935d3a2ff00108853d3ccc0f919154f6)
and [MiniMax MLX publisher](https://github.com/PipeNetwork/minimax-h3-mlx/tree/b2f7e4d2b7861cefe68b75e4b59ab81cc4e7c318)
implementations. Generation workers use already selected local files offline.

The bundled GGUF runtime uses Metal on Mac. This release builds its Linux
runtime for CPU to retain Ubuntu 22 compatibility; Windows uses Vulkan when a
compatible SDK was available at build time, otherwise CPU. Other existing
Diffusers pipelines retain their usual device selection.

Release checks exercise native executable startup, publisher APIs, tiny native
operators, LoRA application and media codecs. They do not download the large
pretrained models or certify generation quality across every GPU/RAM setup.

### Hardware-specific media acceleration

Studio preserves the installed model revision, quantization, adapter, scheduler,
seed, dimensions, frame count and sampling steps when selecting a faster route.
GPU computations may differ slightly in floating-point rounding.

- Native GGUF image and Wan video: the existing Metal, CUDA, Vulkan and CPU
  runtimes remain available. Compatible Windows/Linux AMD hardware can prepare
  the exact pinned publisher ROCm runtime on demand; the archive and every
  executable dependency are verified and an actual GPU device must initialize.
  Linux requires a compatible ROCm driver and glibc at least 2.39. If unavailable
  or generation fails, Studio retries the original verified runtime with the
  same generation inputs. The optional runtime is not downloaded to other GPUs.
- Intel Lunar Lake Arc 130V/140V running the pinned Vulkan Qwen Image 2.1
  pipeline uses explicit flash attention at 1024×1024-equivalent resolution or above instead of the small automatic probe
  that can mispredict high-resolution performance. Smaller images and other GPU families retain
  automatic kernel selection. On the matching native Vulkan path on Windows and
  Linux, large Qwen Image 2.1 images (at least 1024×1024-equivalent area, both
  sides at least 640 pixels) also use direct VAE convolution with overlapping
  640-pixel spatial tiles when the selected GPU's capabilities are unknown
  or limited. For the tested 1024×1024 shape, a runtime reporting real BF16
  plus an unambiguous Vulkan capability report (BF16 cooperative matrix,
  at least 4 GiB minus four bytes of storage-buffer binding range) selects
  full-frame VAE first, then tiled decode, then the original route on failure.
  Larger or differently shaped outputs keep the tiled profile. The final
  image dimensions, model, precision and sampling settings are unchanged;
  tiled decoding may have slight numerical differences. Across matched
  Arc 140V Windows tests of pinned 400a530, old-driver full/tiled took
  296.93/268.56 s and 50.61/21.54 s to decode; on driver 101.9261 the
  warm full/tiled runs took 254.69/262.35 s and 15.53/21.27 s to decode,
  with 1/0 MiB reported CPU VAE workspace (57.51 dB full/tiled PSNR).
  Native Vulkan BF16 remains automatic for every supported model and GPU.
  These measurements are specific to the tested hardware/model; Wan GGUF
  video keeps its existing VAE tiling, and other media paths remain unchanged.
  A separately built exact-revision SYCL media bundle can be tested by setting
  `SMARTAI_MEDIA_SYCL_DIR` to its verified runtime directory; this release does
  not claim a measured or bundled SYCL image backend.
- Diffusers image/video paths retain publisher attention processors and can
  use resident CUDA/ROCm/XPU memory or native MPS SDPA when actual available
  memory and model/workspace estimates support it. CPU-offload and attention
  slicing are retained on small/unknown devices and used on allocation retry.
- Apple Silicon LTX video can use resident execution on sufficiently roomy
  devices; streaming is preserved for low memory. Stable Audio accelerators
  retain the original half-precision weights while avoiding a redundant FP32
  GPU transfer; waveform validation avoids repeated full host-array copies.
- Complete immutable local media snapshots are resolved directly, validating
  all selected files and index shards. Explicit model selection no longer scans
  unrelated catalog entries before starting the media task.

These routes are capability-gated; performance on a particular device depends
on its driver and supported operators. Studio does not substitute a different
model, lower the requested resolution, or skip requested sampling steps.

### Model-selected output size and duration

The installed-model tool lists `output_options` for each callable generator,
including its configured maximum resolution, pixel alignment, video frame
bounds and frame-rate options, or supported audio duration. For instance:

- `media_generate(kind="image", prompt="...", width=768, height=512)`
- `media_generate(kind="video", prompt="...", duration_seconds=2, fps=16)`
- `media_generate(kind="audio", prompt="...", duration_seconds=5)`

Omitted dimensions and lengths use the model's configured maximum output
envelope; this is not an artificial RAM budget or a guarantee of fitting on
all devices. Explicit model metadata (`max_width`, `max_height`,
`max_frames`, `max_duration_seconds`) is honored, subject to actual native
backend bounds; otherwise the published/Studio preset envelope is used rather
than assuming a CLI's parser ceiling is a working model maximum. Video
duration selects the nearest valid temporal frame count; frame rate defaults
to the preset. Stable Audio Small supports up to 120 seconds. Speech generators
that determine their own length do not accept a duration override. Invalid
options are rejected before a model is loaded; the real output is validated
and requested settings are reported in the tool result. These controls also
apply to legacy generation aliases, Pro media and media RSI.
