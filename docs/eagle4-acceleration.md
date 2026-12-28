# EAGLE-4 acceleration

EAGLE-4 adds two **explicitly selected paths**, not a replacement for
Studio's MLX, GGUF, MTP, DFlash2, prompt-cache, NPU, learning or Pro settings.
Those choices keep their current defaults and saved values. Merely opening or
saving settings does not download a model, install an engine or generate text.

- **Local GGUF:** an optional adapter for a separately supplied, compatible
  `cafe-llama.cpp` executable and the pinned Qwen3.8 target/draft pair.
- **EAGLE-4 server:** connects to an already running, separately managed SGLang
  service. Selecting the model-picker entry alone does not connect.

## Platforms and native backends

| Studio client | EAGLE-4 server connection | Native acceleration in Studio |
| --- | --- | --- |
| macOS, Apple Silicon or Intel | Loopback connection to a user-managed server or an explicitly configured local tunnel | Optional GGUF adapter requires a compatible native executable. This does not add EAGLE-4 to MLX. |
| Windows | Loopback connection; a compatible Linux server may run in WSL2 if its GPU/toolchain requirements are met | Optional GGUF adapter requires a compatible Windows executable. WSL2 is a separate Linux deployment, not that native adapter. |
| Linux | Loopback connection to a separately managed compatible server | Optional GGUF adapter requires a compatible Linux executable. The published SGLang GPU engine can run separately on qualifying hardware. |

The official [installation requirements](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/install.md)
currently specify Linux x86-64 with Python 3.12 and CUDA 13 for the NVIDIA route;
the AMD MI355X recipe uses a different ROCm/Python 3.10 environment. The released
engine packages have EAGLE-specific hooks. A stock `sglang`, `vllm` or PyTorch
installation, or merely having a GPU, does not establish support. Keep that
server environment separate from Studio's runtime.

## Local GGUF path (experimental)

This uses the third-party
[cafe-llama.cpp port](https://github.com/quimmedes/cafe-llama.cpp), not an MLX
implementation or the SGLang plugin. Select an absolute path to a trusted,
platform-compatible `llama-server` from that fork, with its EAGLE-4 support. A
stock llama.cpp executable or a file renamed to `llama-server` is not sufficient.
Studio does not ship or install the fork's binary. The
[cafe-llama.cpp 0.78 release](https://github.com/quimmedes/cafe-llama.cpp/releases/tag/0.78)
lists macOS arm64, Windows and Linux binaries; an Intel Mac requires a compatible
build of its own. These assets are not evidence of throughput on your machine.

Prepare the exact target/draft files yourself:

- Target: [Unsloth Qwen3.8-27B GGUF revision
  `1cff334a`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/1cff334a4a228324d4ee1f76d55d372588f0d556),
  using one of the supported UD-Q2_K_XL, Q3_K_M, Q4_K_M or Q5_K_M variants.
- Draft: [quimmedes EAGLE-4 GGUF revision
  `cd65ebc8`](https://huggingface.co/quimmedes/Qwen3.8-27B-EAGLE4-GGUF/tree/cd65ebc8a7a576801bec47382bd6bfa39a8a233e),
  Q2_0, Q3_0, Q4_0 or Q8_0. This is the drafter, not a standalone target.

The publisher's [authored model-card instructions](https://huggingface.co/quimmedes/Qwen3.8-27B-EAGLE4-GGUF#usage)
require cafe-llama.cpp 0.78 or later and `draft-eagle4`. The generic “Use this
model” snippets on model-hosting pages do not establish this pairing. Respect
the draft's source-available license as well as the target's license.

In **Speedups…**, choose **Drafting mode → eagle4_gguf**, set **EAGLE-4 GGUF server
executable** and **EAGLE-4 GGUF draft file**, and save. Import/select the
matching target GGUF, then load it. The new mode starts an owned loopback native
process only on that explicit load, rather than changing the currently loaded
local engine. A runtime receipt for the older Bonsai path is not required here.
The two EAGLE-4 file fields are separate from the older native server/draft
fields, so the earlier selections are preserved. This path is text-only and
does not turn a Bonsai/MTP, vision or MLX model into an EAGLE-4 target.

The adapter is cross-platform Python orchestration; native compatibility still
depends on the supplied binary, its compiled backend and available memory.
The publisher's NVIDIA benchmark is not a Studio benchmark and does not
establish Metal, CPU, Windows or WSL2 throughput. Existing native modes and their
separate receipts remain available and unchanged.

## Set up a SGLang server without changing Studio's existing runtimes

1. Review the [upstream license](https://github.com/eagle-hq/EAGLE-4/blob/main/LICENSE),
   the chosen target/draft licenses, hardware requirements and available storage.
   EAGLE-4 is source-available, not OSI-approved open source. Its terms distinguish
   commercial competing offerings; this integration does not grant additional
   rights or bundle the EAGLE runtime or weights.
2. In a separate environment on your inference host, follow the official
   [SGLang setup](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/quickstart-sglang.md)
   and its exact engine pins. Do not install those server dependencies over
   Studio's environment.
3. Start the server with the matching target and EAGLE-4 draft. For the official
   Qwen example, the relevant launch settings are:

   ```sh
   sglang serve --host 127.0.0.1 --port 30000 \
     --model-path Qwen/Qwen3.8-27B \
     --speculative-algorithm EAGLE_HARNESS \
     --speculative-draft-model-path EAGLE-Corp/Qwen3.8-27B-EAGLE4
   ```

   This is a command **you run explicitly** after setup. The server's first start
   may download the target and draft and compile kernels. Studio does not run it
   for you. Do not replace the bind address with a public interface just to make
   the connection work.
4. If the inference host is elsewhere, establish an authenticated local tunnel
   yourself and point Studio to its loopback endpoint. Prompts then leave your
   device through that tunnel. Studio does not create tunnels or route your
   existing local model to a remote host automatically.

The example identifies a real supported checkpoint pair; it is not a speed or
memory guarantee for a particular desktop GPU. The exact release's
[compatibility checks](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/compatibility.md)
should pass before connecting. Other upstream engines are not interchangeable
with the adapter merely because they expose an OpenAI-compatible URL.

## Connect from Studio

1. Open **Speedups… → Configure EAGLE-4 server…**.
2. Enter the **Server URL**, **Target model** and **Draft model** for that server,
   then **Save settings**. Keep the target and draft identities exact.
3. Select **EAGLE-4 server** in the model picker and choose **Connect**.
4. The SGLang adapter checks `/server_info` for `EAGLE_HARNESS` and the exact
   target/draft, then `/model_info` for the currently served target before
   accepting the connection. It also checks exact server tokenization without
   generating text. A reachable `/v1/models` endpoint alone is not proof that
   EAGLE-4 is running. The connected model is text-only, single-stream, and
   inference-only; Studio does not run Best Work or learning on this server path.

Use a loopback URL such as `http://127.0.0.1:30000/v1`. Ordinary remote/LAN URLs
are not a substitute for the explicit local endpoint. Disconnecting detaches
Studio; it does not shut down your separately managed server. Select your
previous local model to return to its unchanged engine and acceleration modes.

## Model and feature boundaries

The [official Qwen drafter](https://huggingface.co/EAGLE-Corp/Qwen3.8-27B-EAGLE4)
is trained for Qwen3.8-27B and is not a standalone language model. Matching the
parameter count, family name or filename is not sufficient. In particular,
Studio's Bonsai 2.5 and CRACK quantizations, their MTP heads, and the original
Bonsai 2 DFlash2 draft are **not** validated EAGLE-4 pairs. Selecting EAGLE-4 does
not convert those models or replace them with Qwen.

EAGLE-4 drafting occurs inside the selected native or SGLang engine, using the
target model to verify draft tokens. It is not a second optimization layered
over a currently loaded MLX/MTP engine. A separately managed SGLang server owns
its model memory and KV cache; Studio's process-memory meter is not a measurement
of that external process or machine. Native learning
and weight mutation must not be assumed to work through an inference endpoint.

## What a successful check does and does not prove

Connection checks establish the configured server and model identities, not a
benchmark. Published performance is specific to the tested hardware, target,
draft, precision, context length and request concurrency. The upstream
[measured support matrix](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/support-matrix.md)
includes numerical differences and workload-dependent results; do not equate
successful loading with bit-for-bit equality or a fixed speedup.

Measure against the same engine and target without speculation, with the same
sampling settings and workload, after warmup. Do not compare a server's Qwen
rate against an unrelated local Bonsai run and attribute the difference entirely
to EAGLE-4. Studio's offline transport and configuration tests do not run a
pretrained model or establish native hardware throughput.

For unsupported modes, high-load behavior and first-run compilation costs, see
[upstream known limits](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/known-limits.md).
An unavailable or incompatible server should remain an explicit connection
failure, not a silent switch to a different model or ordinary decoding labeled
as EAGLE-4.
