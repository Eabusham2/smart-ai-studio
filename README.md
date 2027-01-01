<div align="center">

> **Current defaults — Hybrid + Pro branches + 2 Best Work passes:** The third learning choice, **hybrid**, combines original update behavior with persistent memory, validation and context retirement. **Pro branches** starts enabled, and **Best Work** starts at **two sequential passes per branch** on first launch. Your selected model, Pro toggle, Best Work passes, agent limit and subagent preferences are restored on subsequent launches; models remain unloaded until normal load actions. The **legacy** and **managed** choices remain available with their separate saved states; selecting **1** pass skips refinement. These defaults supersede the earlier restoration defaults. See [Hybrid learning](docs/hybrid-learning.md).

> **Earlier restoration update:** The original learning algorithms and one-pass Best Work remain available through **Learning & saved memory… → Learning implementation → legacy** and **Branches → Best Work passes → 1**. The current defaults are Hybrid learning, enabled Pro branches and two Best Work passes. See [Original and managed implementations](docs/original-and-managed-learning.md) for the behavior and checkpoint separation.

# 🧠 Smart AI Studio
### Autonomous 1.58-Bit Local AI & Multi-Agent Reasoning Desktop Engine

[![Version: 2.3.9](https://img.shields.io/badge/Release-v2.3.9-blue.svg)](https://github.com/Eabusham2/smart-ai-studio/releases)
[![CI & Multi-Platform Release](https://github.com/Eabusham2/smart-ai-studio/actions/workflows/ci-build-release.yml/badge.svg)](https://github.com/Eabusham2/smart-ai-studio/actions)
[![License: Commercial Source-Available](https://img.shields.io/badge/License-Commercial_Source--Available-red.svg)](LICENSE)
[![Platform: macOS | Windows | Linux](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-brightgreen.svg)](#-installation--quickstart)
[![Precision: 1.58-Bit Ternary BitLinear](https://img.shields.io/badge/Precision-1.58--Bit%20Ternary%20BitLinear-purple.svg)](#-model-matrix--architectures)
[![Context Window: Auto-Scaled up to 256K](https://img.shields.io/badge/Context%20Window-Dynamic%20up%20to%20256K-cyan.svg)](#-hardware-adaptive-context-scaling)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-yellow.svg)](https://www.python.org/)
[![M8ven Score](https://m8ven.ai/badge/mcp/eabusham2/smart-ai-studio)](https://m8ven.ai/mcp/eabusham2/smart-ai-studio?s=readme)

**Smart AI Studio** is a high-performance, low-memory local AI reasoning and coding studio designed for Apple Silicon (native MLX) and multi-platform environments (CUDA / CPU). Featuring real-time token streaming, a ChatGPT-style side-by-side AI Canvas, conversation history sidebar, reinforcement learning with ground-truth verification (RLVR), interactive thinking dropdowns, and checkpoint-backed learning from chat.

### NVIDIA CUDA acceleration

On compatible Windows and Linux x64 NVIDIA systems, Studio prefers its native
CUDA GGUF wheel, publisher Bonsai CUDA/MTP runtime, CUDA native image and video
workers (including Pro recurrent depth), and compatible CUDA Torch/MLX paths.
The app downloads its NVIDIA components by itself on first launch, only on
computers that can use them. A usable NVIDIA driver and actual backend probe are
required; Vulkan and CPU remain available. See [CUDA coverage and limitations](docs/cuda-acceleration.md).


---

[Documentation](#-project-documentation) • [Key Features](#-key-features) • [Model Architectures](#-model-matrix--architectures) • [Hardware Context Scaling](#-hardware-adaptive-context-scaling) • [Agent Tools & MCP](#-agent-tool-suite--mcp) • [Installation](#-installation--quickstart) • [Packaging](#-multi-platform-packaging) • [Licensing](#-commercial-licensing)

---

</div>

## 📚 Project Documentation

For detailed architecture, backend behavior, Eval, learning, media tools, packaging, and platform notes, see **[docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)**.

Media commands documented there include:

```text
/media image <prompt>
/media video <prompt>
/media audio <prompt>
/learn media MODEL_ID SOURCE
/rsi media MODEL_ID <prompt>
```

The project document is the authoritative reference for implementation details; this README remains the quick-start/project overview.

### Local image, video and audio presets

All original preset slots are available, including the native GGUF Z-Image,
Qwen Image Edit and Wan Remix pipelines, plus the Apple Silicon LTX-2.5 and
MiniMax-H3/AfterMidnight pipelines. Install includes each selected encoder,
VAE and adapter. The restored **Ideogram Instant** preset clearly identifies
its original **RealVisXL V5.0** backend. See the
[media preset guide](docs/media-presets.md) for complete download sizes,
hardware requirements, image attachments, previews and cache repair.

**Qwen Image 2.1 Uncensored Omni Turbo** adds the publisher's 4.47 GB Q4_K_M
transformer with its exact 8-step Turbo LoRA. It supports text-to-image and
attached-image editing, uses eight Euler steps at CFG 1.0, and preserves alpha
in PNG/WebP output. Its complete model download is 12.01 GB with companions.
The two Mac Stable Audio 3 presets now use a compatible private MLX music
runtime while keeping the chat runtime unchanged.

### Bonsai 2.5 with MTP

The main **Bonsai** and **CRACK** tabs now select Bonsai 2.5 27B. Apple Silicon
uses the MLX 2-bit artifacts with the separate official MTP v2 head; Windows and
Linux use the combined PTQ1_0-MTP GGUF files. CRACK uses the standalone
AtomicChat-derived uncensored weights, with the same original MTP head retained.
Downloads use pinned publisher revisions, and native GGUF/projector and MLX MTP
head identities are checked before use. See the
[model sources and runtime guide](docs/bonsai25-models.md).

Release packages include the app and runtime dependencies. **Model weights are
downloaded only when you choose Download in the app.** CI and release packaging
no longer predownload either preset.

### Use the loaded model in other programs

Load a text model, then open **API Server → Start**. The default address is
`http://127.0.0.1:1234/v1` and the model ID is `smart-ai-studio`. The server exposes
OpenAI Chat Completions and Responses, plus Anthropic Messages, including live
streaming and client tool calls. It uses the resident model and reserves it until
you stop serving. Configure Codex, Claude Code, Hermes or another compatible
client using the [local API setup guide](docs/local-model-api.md).

### Lossless execution speedups

Open **Speedups…** for exact prompt-state reuse, shared branch prefill, tokenizer
memoization, opt-in persistent caching and GPU runtime warmup. Bonsai 2.5 defaults
to its publisher's target-verified MTP on MLX and GGUF. MLX prompt-state reuse and
shared branch prefill pause while MTP is active because their snapshots do not
include draft state; tokenizer memoization remains available. Turning MTP off
restores the ordinary compatible cache paths.
The **Bonsai GGUF KV cache precision** selector defaults to FP16 (f16); Q8
(q8_0) is opt-in for the target and embedded MTP draft cache, preserving the
selected context capacity. Q8 requires compatible Flash Attention, may change
output or performance, and takes effect on the next model load. Other runtimes
and strict native verifier contracts are unchanged.
GPU-full-offload native GGUF and Prism loading also avoids redundant file-backed
weight mappings when the actual accelerator and native CLI support unmapped
loading (including compact and full SYCL). On the tested Intel Arc 140V compact
Bonsai run, this saved 5.46 GiB resident worker RAM at 65K context with MTP4;
four seeded sampled generations matched byte-for-byte. CPU/partial offload,
Metal direct mapping, managed disk-expert Strata, and externally hosted engines
retain their own loading strategy. Native image/video diffusion mmap is already
off by default. Other devices are capability-gated, not hardware benchmarked.

The original Bonsai 2 PQ2_0 artifacts retain their separate patched native
lookup/MTP/DFlash2 path and TensorFold-inspired target-row policy. Its matching
draft heads are not applied to Bonsai 2.5. Unsupported paths report incompatibility.

See **[the nine speedups and compatibility guide](docs/ternary-speedups.md)** for
defaults, exactness boundaries, released native runtimes and source-only build
instructions. The tests and native compile gates run without a model; they do
not claim measured hardware output parity or a throughput gain.

### EAGLE-4 (additional acceleration paths)

The opt-in **eagle4_gguf** mode uses a separately supplied native EAGLE-4 runtime
and a verified Qwen3.8 target/draft pair. The separate **EAGLE-4 server** entry
connects to a compatible user-managed SGLang server. Both preserve existing
model and acceleration defaults; neither attaches an arbitrary drafter to Bonsai
or adds EAGLE-4 to MLX. See the
[EAGLE-4 setup and platform boundaries](docs/eagle4-acceleration.md).
- [Optional Qwen4 35B A3B presets](docs/qwen4-presets.md): stock and abliterated profiles on a shared ternary backbone.

### Desktop controls, chat and model memory

The **Eval**, **Context Limit**, **Auto speed**, **Speedups…** and **API Server** controls are
installed when the desktop starts, including the packaged Mac launcher. **Eval**
is visible for normal Bonsai 2.5 before and after loading. Starting an evaluation
first unloads chat; a failed unload shows **Retry unload** and prevents a second
model from starting. A control that fails to initialize produces a visible
notice and a diagnostic in the app data folder's `logs/gui-extensions.log`.

Exact prompt reuse, shared branch prefill and tokenizer memoization stay enabled
on compatible backends when calibration reports insufficient headroom. Native
drafting defaults to **auto** for a verified compatible native runtime; an
explicitly saved **none** (off) choice is preserved. Enabling an optimization does not
claim a measured speed increase for every prompt.

Chats, episodic recall and learning queues follow their selected model. Each
learning implementation has its own episodic database and saved state. Earlier
unscoped records remain available under **Memory → Earlier shared history…** as
read-only history. Standalone Legacy Sleep requires an unloaded chat model and a
compatible Transformers training base; use Managed or Hybrid Sleep for the
compatible packed models' native training path.

Thinking sections expand while reasoning arrives, can be collapsed immediately,
and collapse once reasoning finishes. Their toggle remains available to reopen
them. Scrolling away from the bottom suspends automatic following until you
return to the bottom. A message sent after Stop waits for the previous worker's
cleanup before starting, preserving its cancellation and model ownership.
Theme changes update existing dialogs and chat widgets as
well as the main window. **AI RAM** reports the app and its owned workers in GiB;
MLX active tensors, peak and cache are shown separately because they overlap the
process footprint.

The **Context** meter uses the active invocation's actual input IDs or native
usage record, including system text, chat-template markers, tool messages and
processor-expanded input. It advances with observed generated tokens. Best Work
candidate costs remain separate from that invocation's context occupancy. A
backend that has not reported an exact count displays **unknown** until it can
measure one; old model/request counters are never reused as a live reading.

Python **Canvas → Run** preserves editor line numbers and reports both printed
output and the exception traceback. Printing before an error no longer hides the
reason it failed; long Python output keeps its final diagnostics visible in a
bounded preview. The existing interpreter, workspace and six-second execution
limit still apply.

MLX checks memory headroom before every request, including when optional tuning
or the user-selected RAM watchdog is off. It limits prefill batches and optional
cache copies, releases failed inference state, and retries a memory failure once
only if no response has been delivered. Recovery preserves the selected model
and full conversation. The background memory monitor cannot raise a stricter
request cache limit, and unchanged monitor ticks leave the allocator alone.
The entropy prepass requests only the final vocabulary projection on compatible
MLX models while still evaluating the full prompt; its routing formula stays the
same. A failed prepass releases its temporary tensors before generation starts.
A model and context still need to fit available memory;
repeated small native CPU/Metal regressions do not certify every 27B workload.

### Your chosen model: automatic placement and speed configuration

Import a local model or fetch an exact Hugging Face artifact. Studio preserves
**your model, selected files and quantization**, including nonternary models;
multiple GGUF choices require an explicit filename. Downloads are revision
pinned and complete shard groups are inspected before registration. Choose
**Automatic**, **Native** or **Strata** as the runtime preference.

Compatible large GGUFs can use native GPU/CPU placement and memory-mapped
weights. Supported Transformers checkpoints can dispatch across GPU, CPU and
disk for inference. Supported MoE GGUF layouts can use the actual
[Strata](https://github.com/Niko1221/Strata) engine's GPU/RAM/SSD expert placement.
**Gyro-S and Q2_0 are optional examples, not a model whitelist or an automatic
replacement for a model that fails to load.** The existing default is unchanged.

Managed Strata uses a private, verified **v0.2.8 / Terminal Control 0.1.54**,
checks the exact selected source with the official planner, prepares it in a
source-specific directory, and starts an authenticated local service owned by
Studio. Unsupported architecture/encoding combinations fail with an explanation.
A model larger than VRAM can run through a compatible offload path, but this does
not guarantee that every model fits RAM, runs quickly, or has a supported loader.

For a **Qwen3.8-Flash-Next ternary model on a Mac**, inspect the actual format.
Strata Metal's Gyro APR trellis support is **nonternary** and does not establish
support for true `TQ1_0`, `TQ2_0` or `PTQ1_0`. Jakevin's custom ternary export and
the Qwen48 T5 export require their publisher-specific MLX/oMLX runtimes, which
this integration does not add. Studio does not replace them with Gyro or Q2.
See the [exact format and Mac limits](docs/STRATA_AUTO_SPEED.md#qwen38-flash-next-ternary-on-a-mac).

An **8 GB GPU + 32 GB RAM + fast SSD** is a relevant configuration for some
supported Strata packs. The
[RTX 5060 Laptop report](https://www.reddit.com/r/LocalLLaMA/comments/1xft2ae/have_8_gb_of_vram_and_32_gb_of_ram_you_can_run/)
is an upstream community result, not a Studio benchmark or a speed guarantee.
The example downloads are **58.5 GB for Gyro-S** and **66.4 GB for Q2_0**, with
rough free-SSD planning estimates of **94.3 GB** and **116.4 GB** respectively,
plus runtime/app data. Custom models have their own preparation requirements.

**Auto speed** and **Retune** separately compare conservative execution settings
on supported loaded MLX and llama.cpp models, accepting repeatable gains only
with the same calibration tokens. Bonsai 2.5 uses an explicit bounded **Retune**
for native MTP length, batch and attention flags; matching measured profiles are
restored without repeated startup benchmarks. Retune uses actual load/sample times
to stop before a comparison cannot be completed, showing the measured coverage. Its exact-prefix reuse setting
and chat TTFT/draft-acceptance counters report native behavior. Strata's **Check placement** reports its
configuration; it does not run the upstream quick/thorough tuner or claim a
measured gain. Strata and unsupported offloaded Transformers placements remain
inference only. Supported resident CPU, MPS and CUDA placements can use the
validated online learning workflows.

See **[Chosen-model placement, Strata, and native auto speed](docs/STRATA_AUTO_SPEED.md)**
for import behavior, exact sources, quality defaults, storage, cancellation,
platform limits and verification.

---

## 🏷️ Repository Tags & Topics

```
ai • llm • local-ai • mlx • apple-silicon • 1-58bit • bitlinear • bitnet • ternary-bonsai • qwen • dolphin-vision • reasoning-model • rlvr • reinforcement-learning • sleep-consolidation • ewc • code-generation • ai-canvas • desktop-app • tkinter • model-context-protocol • mcp
```

---

## 🌟 Key Features

* **⚡ Native 1.58-Bit BitLinear & Apple Silicon MLX Acceleration**:
  Executes massive **27.4B foundation matrices** on standard 16GB Apple Silicon Macs with **~5.8 GB VRAM footprint** and sub-second generation latencies.
* **💬 Real-Time Token Streaming**:
  Token-by-token real-time streaming directly into the Obsidian high-contrast desktop interface with live token-per-second (`tok/s`) telemetry.
* **📂 Conversation History Sidebar**:
  Collapsible left sidebar with `+ New Chat`, past conversation history indexing, and instant thread switching.
* **🎨 Side-by-Side ChatGPT-Style AI Canvas**:
  Split-pane workspace for editing, inspecting, formatting, sandboxing (`▶ Run`), and exporting documents and multi-language code generated by the AI.
* **🎯 Live Steer & Prompt Task Queue**:
  - **Live Steer (`⌘+Enter` / `Ctrl+Enter`)**: Steer and guide the model live while it is actively typing.
  - **Sequential Task Queue (`Enter`)**: Enqueue prompts while generation is running with automatic sequential runner.
* **💭 Interactive Thinking Dropdowns**:
  Collapsible reasoning pill cards (`[▶ 💭 Reasoning Process (153 tokens)]`) keeping chat clean while preserving complete chain-of-thought traces.
* **🧪 RLVR & Sandbox Verification**:
  Supports deterministic AST validation, unit-test execution, and resource-limited sandbox checks before eligible results are used by learning and memory workflows.
* **🛡️ System RAM & VRAM Memory Watchdog**:
  Continuous background telemetry monitoring host memory pressure and auto-unloading models when thresholds exceed 90% RAM to prevent system freezing.
* **📈 Dynamic Metric Scaling**:
  Human-readable dynamic units for learned synapses ($100 \rightarrow \text{K} \rightarrow \text{M} \rightarrow \text{B}$) and model parameters ($\text{M} \rightarrow \text{B} \rightarrow \text{T}$).

---

## Persistent chat memory

At 80% of Context, eligible text backends start learning from old, complete exchanges. Sleep offers the original verified-episode/EWC queue and a separate current-chat update on the loaded model. Validated, saved parameter updates permit retirement from model input without automatic recall quizzes; the complete transcript stays in a paged archive. Memory Explorer shows checkpoints, scoped memory, and online learning controls. [Backend support, storage and recall evaluation](docs/parametric-memory.md)

**Online learning** adds resumable document ingestion, evidence selection, few-shot practice, fixed-KV query adaptation on supported models, verifier/consensus reward updates, entropic discovery with PUCT candidate reuse, and a searchable bank of document adapters. Learning persists in the selected model, session or project scope by default. Select **Temporary practice** to use a request copy and restore the prior learned state afterwards. Hardware and runtime capabilities are checked before updates. [Workflows and CLI](docs/test-time-learning.md) · [Research coverage and exclusions](docs/ttt-research-coverage.md)

### New learning and Best Work controls

Start with **[Persistent learning and Best Work: a practical guide](docs/persistent-learning-update.md)**
for the features merged in [PR #17](https://github.com/Eabusham2/smart-ai-studio/pull/17).
The guide connects the desktop controls, reusable learned memory and online tasks.

| Goal | Where to start | Result |
| --- | --- | --- |
| Keep learning for one project | **Memory DB → Learning & saved memory…**; choose `project`, enter a key and select **Apply memory** | Opens a separate transcript and learned-state location for that project and model. Accepted updates create checkpoints; reuse the key to resume. |
| Check the selected model's learning support | Choose **Check model support**, then **Run learning task** | Reports the actual loaded backend's capabilities and missing prerequisites. |
| Study a long document or source directory | Use the panel's ingestion task, or the [online-learning CLI](docs/test-time-learning.md#read-a-complete-source) | Reads bounded segments, validates updates and saves resumable progress. |
| Build reusable document memories | Use the [document adapter bank](docs/test-time-learning.md#save-and-retrieve-document-parameters) | Pins learned document generations and recalls relevant answers during solving. |
| Practice without retaining that task's updates | Select **Temporary practice** | Uses a temporary request copy and restores the previous learned state afterwards. |
| Refine an answer through multiple passes | Enable **Pro branches**; open **Branches → Best Work passes → Apply passes** | Best Work defaults to two sequential passes inside each branch. Set **1** to skip refinement. |

Best Work keeps the existing router and branch temperatures. Each branch completes
its refinement passes first; the same model then compares that branch's original
and final revised answers in a temporary context. With multiple branches, their
winners also feed one synthesized candidate, which receives the same Best Work
passes and original-versus-final comparison. A pairwise tournament selects one
winner from the normal and synthesis branches. Only that exact winner and its
original thinking continue; revision thinking and comparison text are discarded.
Only the overall winner can dispatch
an authorized tool, whose real result starts a fresh routed stage. If a refinement
cannot fit, the last completed draft remains eligible against the original. A
comparison that cannot fit reports an error. Progress and token counts reflect the
passes, merges and comparisons that actually ran.
See [Best Work, tool handoffs and telemetry](docs/best-work-handoffs.md).

**Pro recurrent depth:** Supported language decoders now reuse a middle layer
window for **B neural passes when B branches are routed**, including revisions
and synthesis. This is separate from the Best Work text-pass setting. Pro off
keeps ordinary execution. Selected Pro media tools carry the same B into
compatible image/video/audio denoisers and perceptual reviews, with verified
shared-cache, beam and packed BitNet adapters. Diffusion steps and the ordinary
media runtimes stay unchanged. See [runtime support, exact pass semantics and
validation limits](docs/pro-recurrent-depth.md).

The new workflows coexist with ordinary streaming, Learn, RSI and both **Sleep EWC**
sources: **Verified episodes (original Sleep/EWC)** and **Current chat exchanges**.
Older adapter formats have explicit restore/import paths, and evaluation runs keep
their learned checkpoints separate from desktop memory. [Compatibility and storage](docs/PROJECT_DOCUMENTATION.md#23-persistent-learning-and-sequential-best-work-pr-17)

**Memory beyond the working window:** accepted learning updates can remain in saved
parameters after learned source text leaves the active prompt. The transcript stays
archived. A rejected parameter update, protected or unfinished content, an oversized
request, or unavailable training can still reach the model's finite context limit.
Strata remains inference-only; native GGUF/Prism/BitNet learning needs a compatible
parent and deployment toolchain. [Backend and recall conditions](docs/parametric-memory.md)

The merged revision passed all six platform/Python CI lanes and real MLX CPU and
Metal learning tests. These include smaller packed Bonsai/CRACK layouts; full 27B
recall, throughput and peak memory have not been measured in these runs.
[Completed validation and release record](docs/validation/test-time-learning.md#merged-revision-and-published-release-pr-17)
· [Downloads](https://github.com/Eabusham2/smart-ai-studio/releases/latest)
· [Research coverage and offline-training exclusions](docs/ttt-research-coverage.md)

## 🤖 Model Matrix & Architectures

Smart AI Studio switches between its existing local model backends and the
optional, separately managed Strata engine:

| Model Tab | Parameter Scale | Quantization / Precision | VRAM Footprint | Primary Specialization |
| :--- | :---: | :---: | :---: | :--- |
| **✦ Ternary Bonsai 2.5** | `27.36B` | `Ternary MLX 2-bit / PTQ1_0 GGUF + MTP v2` | `~8.6 GB MLX + 0.27 GB head; ~6.23 GB GGUF; runtime/KV/vision extra` | Reasoning, coding and desktop vision |
| **🔓 Bonsai 2.5 CRACK** | `27.36B` | `Standalone uncensored ternary weights + original MTP v2` | `Same artifact class; runtime and context add memory` | Uncensored reasoning and coding |
| **⚡ Qwen 3.8 Flash Next** | `3.8B Base` | `1.58-Bit / 4-bit KV Cache` | `~1.8 GB` | High-throughput sub-second coding and concise query answering |
| **🔓 Dolphin Vision 2.9** | `7.0B Base` | `Abliterated Multimodal Vision` | `~4.8 GB` | Uncensored multimodal comprehension, image analysis, and vector art |
| **Strata Gyro-S** | `~125B MoE + 51B n-gram` | `Gyro APR trellis; nonternary` | `Automatic GPU / RAM / SSD placement` | Large text-model inference; no weight training |
| **Strata Q2_0** | `~125B MoE + 51B n-gram` | `ISTA GSQ-RCO Q2_0; nonternary` | `Automatic GPU / RAM / SSD placement` | Large text-model inference; no weight training |

The last two rows are examples. Imported models retain their own inspected
format, context and source identity. These large Qwen packs are separate from
the smaller existing Qwen preset; their publisher links and storage estimates
are in the [Strata guide](docs/STRATA_AUTO_SPEED.md#example-strata-presets).

---

## 📊 Hardware-Adaptive Context Scaling

The studio auto-detects physical host RAM via `core.platform` to maximize context retention without risking Out-of-Memory (OOM) paging:

| Host Physical RAM | Auto Context Ceiling | Profile Target |
| :--- | :---: | :--- |
| **$\ge$ 64 GB RAM** (M-Max / M-Ultra / Studio) | **262,144 Tokens (256K)** | Full repository context, book-length synthesis, large codebases |
| **$\ge$ 32 GB RAM** (M-Pro / 32GB GPUs) | **131,072 Tokens (128K)** | Multi-file refactoring, deep dependency mapping |
| **$\ge$ 15 GB RAM** (16GB Baseline) | **65,536 Tokens (64K)** | Standard multi-turn coding and continuous reasoning |
| **$<$ 15 GB RAM** (8GB Lean) | **32,768 Tokens (32K)** | Portable laptop execution with minimal memory usage |

The two Strata examples start at **32K context**; custom entries retain their
inspected limits and selected context. The table above is not a fit guarantee
for an imported model. More context reserves additional runtime memory and can
reduce available model residency. Placement does not silently shrink context.

---

## 🛠️ Agent Tool Suite & MCP

Smart AI Studio integrates 15+ built-in autonomous workspace tools and native **Model Context Protocol (MCP)** discovery:

* **🌐 Web Search & Crawling**: Real-time web retrieval via `web_search <query>`, `web_fetch <url>`, and `web_crawler <query>`.
* **💻 System Terminal**: Isolated command execution via `run_terminal <cmd>`.
* **📁 Filesystem I/O**: `read_file`, `write_file`, `edit_file`, `file_search`, and `list_dir` for direct codebase development.
* **📐 SymPy Math & Calculus**: Exact symbolic differentiation, integration, and algebraic equations.
* **🐍 Python Sandbox**: Resource-constrained execution sandbox with AST lint validation.
* **💾 Episodic Memory Database**: SQLite-backed interaction logging, semantic recall, and EWC synaptic parameter consolidation.
* **🎨 Bezier Vector Art & Image Generator**: Parametric cubic spline rendering and SVG vector generation.
* **🔌 Model Context Protocol (MCP)**: Dynamic tool discovery and execution across external MCP servers via `mcp_list_tools`.

---

## 🚀 Installation & Quickstart

### Prerequisites
* **macOS** (Apple Silicon M1/M2/M3/M4 recommended for native MLX acceleration), **Linux**, or **Windows**.
* **Python 3.10** or higher.

### 1. Clone Repository
```bash
git clone https://github.com/Eabusham2/smart-ai-studio.git
cd smart-ai-studio
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Published **Portable** packages include their private Python and runtime dependencies.
**Setup** packages install dependencies into a private user directory on first
launch. Neither format requires a separate native-runtime ZIP. The main Bonsai
2.5 runtime and selected model weights are managed inside Studio; they are
fetched only when needed. Source checkouts still need their own matching Python
and build dependencies.

### 3. Launch Desktop Studio (GUI)
```bash
python3 app_gui.py
```

### 4. Interactive CLI Mode
```bash
python3 main.py --live
```

### Optional: load a large model through Strata

Import your selected compatible GGUF (or fetch its exact Hugging Face file) and
choose **Automatic** or explicitly **Strata**. The official preflight checks
whether that artifact has a usable native preparation path. Alternatively,
select the optional **Strata Gyro-S** or **Strata Q2_0** example.

First load installs a verified private Terminal and compatible engine, then
prepares the selected files. Built-in examples download their pinned weights;
custom local preparation does not fetch replacement model weights. Follow the
loading progress. **Cancel** retains reusable downloads/preparation files, and
closing or unloading stops only Studio's owned service. No global Strata install
or manual local server is required.

Use the [platform and memory guide](docs/STRATA_AUTO_SPEED.md#platforms-and-memory)
for the exact backend requirements. Apple Silicon requires **macOS 15+** for
managed Strata. A Mac being able to run a small MLX model does not establish
memory fit or format support for a larger custom ternary checkpoint.

---

## 🧪 Testing

Run the compact release regression gate with a working desktop display
(`xvfb-run -a` on a headless Linux machine):

```bash
python3 -m pip install -r tools/requirements-ci.txt
python3 tools/run_ci_tests.py regression --report desktop-tests.xml
```

Normal CI runs this focused gate, small real MLX CPU/Metal fixtures, and all
three platform packaging checks. The full six-lane regression matrix and extended
MLX tests remain available through Actions → Run workflow → **full_tests**.
No CI job downloads the Bonsai model weights. To run the full repository suite
in an environment with the development dependencies installed:
```bash
python3 -m pytest tests/ -v
```

Test coverage and platform-specific verification may vary by branch and environment; see the project documentation and CI results for technical details.

---

## 📦 Multi-Platform Packaging

**Best Work** runs two sequential inference passes inside each branch by default. After all refinements finish, the same model compares each original with its final revised answer, then selects one branch winner through a pairwise tournament. It continues with the exact chosen answer and that branch's original thinking, discarding revision and judging context. Only the overall winner displays or executes its tool. If refinement cannot fit, the last completed draft remains eligible against the original; comparison capacity errors are reported explicitly. Set **Best Work passes** in **Branches…** to change the count; **1** skips refinement, and a single branch still streams live. Pro routing and temperatures are preserved.

Release packages and Best Work behavior are documented in
[Best Work handoffs and packaging](docs/best-work-handoffs.md). Portable packages
bundle Python and dependencies; setup packages install dependencies into a private
user directory on first launch. No pretrained model is executed by the package
smoke check.

### Choose your download

[Open the current release](https://github.com/Eabusham2/smart-ai-studio/releases/latest).

| Computer | Full app with dependencies | Smaller Setup download |
| --- | --- | --- |
| Apple Silicon Mac | [Mac installer](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/Install-SmartAI-macOS-Full.zip), or [portable ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-macOS-arm64-portable.zip) | [Mac Setup ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-macOS-arm64-Setup.zip) |
| Windows x64 | [Windows portable ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-Windows-x86_64-portable.zip) | [Windows Setup ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-Windows-x86_64-Setup.zip) |
| Linux x64 | [Linux portable ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-Linux-x86_64-portable.zip) | [Linux Setup ZIP](https://github.com/Eabusham2/smart-ai-studio/releases/latest/download/SmartAI-Linux-x86_64-Setup.zip) |

**Mac:** Quit SmartAI, download the installer ZIP, extract it, then double-click
the included `Install-SmartAI-macOS-Full.command`. The ZIP preserves the permission
needed to run the installer. It downloads and verifies the same
complete portable ZIP linked above and opens the installed app. Fresh installs
use `~/Applications/SmartAI.app` without administrator credentials, Homebrew,
Xcode or system Python. Existing copies are updated in their original location
so saved data stays visible; if several copies exist, choose which to update.
The existing app is backed up and chat/learning data is preserved.
The portable ZIP can also be extracted and opened directly. See the
[Mac installation guide](docs/macos-noadmin-portable.md) for another destination
and offline installation.

**Windows:** Extract the ZIP and run `SmartAI.exe`.

**Linux:** Extract the ZIP with `unzip SmartAI-Linux-x86_64-portable.zip`, then run
`SmartAI-Linux/SmartAI.sh`. Use **↑ Update** for upgrades.

**NVIDIA cards:** Use the same downloads. On first launch the app fetches the
NVIDIA add-on from its own release, NVIDIA's CUDA libraries from PyPI and the
CUDA build of PyTorch, verifies them and keeps them for later launches and
updates. Without a connection it starts on Vulkan or the CPU and tries again on
the next launch.

Every download is one complete file. The original Bonsai 2 CPU/Metal runtime, its license and verification receipt are
included in the matching Linux/Mac app package. Select it through
**Speedups… → Use included Bonsai 2 runtime** when using that older model path;
Bonsai 2.5 retains its own managed runtime. No release package includes model
weights. Choose the model to download inside Studio.

### In-app updates

**↑ Update** is the first button at the top left of the desktop. Packaged releases
check GitHub Releases quietly after startup and every six hours. The button changes
to **↑ Update available** when a newer stable build is ready. Open it to see the
installed build, release notes and download size, then choose **Update & Restart**.
Downloads and verification run in the background; restart waits until generation,
model operations, learning and queued prompts are finished.

Updates keep the current platform and portable/Setup format. They verify the
release's source commit, package receipt, file sizes and SHA-256 checksums before
installing. This also detects new builds published under the same `latest` tag
and avoids downgrading a newer installed build. Partially published releases are
not installed.

The app stays at its existing location. Chat and learning data, bundled models,
custom user files and external data paths are preserved; model weights are moved
locally rather than downloaded again. The old package is temporarily moved for
rollback, never copied. If the updated app fails to start, the helper restores
the previous version. After verified startup it removes the old package and
unused scaffolding, so successful updates retain no previous-version backup.
Updates require temporary space for the download and unpacked app.

Install a release containing this updater once to enable it in an older app.
Source checkouts continue to use Git for updates. A read-only app, including one
running directly from a mounted disk image, must first be moved to a writable
folder.


Generate standalone release distribution bundles for macOS, Windows, and Linux:
```bash
python3 build_app.py
```

Output packages created in `dist/`:
* **macOS**: `dist/SmartAI.app` and `dist/SmartAI-macOS-arm64.zip`
* **Windows**: `dist/SmartAI-Windows.zip` (with `SmartAI.bat` standalone launcher; release builds add `SmartAI.exe`)
* **Linux**: `dist/SmartAI-Linux-x86_64.tar.gz`

---

## 🔒 Privacy

Chats, memories and learned data stay on your computer. The [privacy policy](PRIVACY.md) lists what is stored and when the app goes online.

---

## 📜 Commercial Licensing

Smart AI Studio is distributed under the **Commercial Source-Available & Business Use License (Version 1.0)**.

* **Personal, Educational & Research Use**: **FREE**. Individual developers, students, researchers, and hobbyists may inspect, run, test, and evaluate the software free of charge for non-commercial purposes.
* **Business, Commercial & Enterprise Use**: **MANDATORY PAID LICENSE REQUIRED**. Any use, deployment, integration, or internal utilization of this software by, on behalf of, or for the benefit of any company, business, enterprise, or revenue-generating entity requires a valid commercial license.
* **No Unauthorized Commercial Redistribution or SaaS Hosting**: You may not host, sublicense, resell, or distribute this software or derivative works as a commercial cloud service without explicit written permission.

For commercial licensing agreements and enterprise pricing, contact: `licensing@smart-ai-studio.local`.

---

<div align="center">
<sub>Copyright © 2026 Smart AI Studio Contributors. All Rights Reserved.</sub>
</div>

## Search keywords (ignore)

`local-llm`, `gguf`, `llama-cpp`, `hugging-face`, `model-import`, `model-offloading`,
`mixture-of-experts`, `cpu-inference`, `cuda`, `metal`, `transformers`, `prompt-caching`,
`token-streaming`, `conversation-history`, `persistent-memory`, `online-learning`, `test-time-learning`, `model-checkpoints`,
`document-ingestion`, `document-adapters`, `model-evaluation`, `memory-monitoring`, `python`, `macos`,
`windows`, `linux`, `portable-app`, `model-placement`, `speculative-decoding`, `context-management`

### Vendor NPU inference (optional)

The NPU checkbox enables explicit vendor execution for compatible local exports. See [NPU compatibility, setup and verification](docs/npu-acceleration.md). Existing native GGUF/MTP and media routes remain unchanged unless the exact model has an implemented compatible NPU graph.

### OpenVINO visual-language exports (Intel NPU)
Import a complete local LFM3-VL OpenVINO export directory (language, text embeddings, vision embeddings, tokenizer/detokenizer IRs and original configuration/chat template). This is the exact selected model, never downloaded, requantized or substituted by Studio. The Speedups NPU checkbox controls the language core; the measured faster strict Intel GPU vision encoder is preferred where compatible, while text embeddings retain GenAI’s default placement; MTP is not claimed. If that GPU role cannot compile, the original NPU-language pipeline with default encoder routing is retained. Turning NPU off prefers the same export on a detected Intel GPU, with CPU fallback if that GPU cannot load the export. Local image attachments and archived generated images are supplied as actual RGB tensors to the full structured conversation, including subsequent turns. Missing images, unsupported attachment types, incompatible exports and context overflow are explicit errors, not silent text substitutions. The weightless NPU cache fingerprints this separate VLM format and its model/config files. Only LFM3-VL's verified processor geometry is admitted; other OpenVINO multimodal architectures need their own compatibility validation.
