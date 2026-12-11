# Recurrent depth in Pro Branch

Pro Branch can evaluate a middle window of the selected language decoder
repeatedly, with the same weights and independent working state for each pass.
The stage's routed branch count **B is also the neural pass count**. This runs
inside every original candidate, revision, synthesis and model comparison.
Best Work's existing text revision count remains a separate setting.

Turning Pro off bypasses the recurrence scope. It retains the ordinary model,
sampling, streaming, tool handoffs, learning controls, UI and speedup paths.
There is no new checkbox or change to the existing Pro default. A stage routed
to B=1 also uses the original neural graph without installing a hook.

## Passes and selection

The budget is captured after routing and before the extra fixed-temperature
candidate is appended. For B=8, all nine original candidates, each of their
text revisions, the synthesis candidate and its revisions use eight neural
passes. Internal one-candidate calls do not reduce that budget to one. A real
tool result starts another stage and may receive a different routed B.

The final tournament still returns an existing candidate verbatim. It does not
regenerate the winner. Only that winner can execute a permitted tool, and all
temporary candidates, comparisons and recurrent caches are discarded. The
learning/update guard freezes weights and adapters for the entire stage.

## Neural operation

For decoder depth D, the repeated window is a contiguous middle quarter, with
width `min(D - 2, max(1, D // 4))`. The first and last physical layers remain
outside the window. A decoder with fewer than three layers has no supported
middle window. The range is computed from the currently loaded decoder at
scope entry, not from a stored model-name lookup.

Let F be the original computation of this window, h0 its input and B the
routed budget. The implementation evaluates F exactly B times using:

```text
h = h0
for each of B passes:
    h = h + (F(h) - h) / B
output = 0.5 * F(h0) + 0.5 * h
```

`F(h0)` is saved from the first evaluation, so it is not an extra pass. Each
pass has its own attention KV and hybrid recurrent state for the same token
positions. Physical weights and active adapters are shared. B=1 bypasses this
arithmetic to preserve the exact ordinary graph and rounding behavior.

This is an experimental inference-time computation. Hidden vectors feed the
next pass without being converted into intermediate text. The implementation
does not train the checkpoint to reason in a latent space, and more passes do
not guarantee better answers. Numerical/cache tests establish that the intended
operation executes; they are not an answer-quality benchmark.

## Runtime paths

| Selected backend | Pro execution |
| --- | --- |
| Transformers / Torch | Scoped hooks on supported language blocks; original weights and PEFT/dispatch hooks remain in use. Additional passes have separate dynamic/static and hybrid sliding caches. Beam reordering and verified cross-layer shared-KV families retain their native position and conditioning contracts. |
| MLX-LM / MLX-VLM, including Bonsai's supported Qwen3.5 language decoder | Scoped block wrappers with separate attention/GDN state and verified shared-KV adapters. Persistent MLX owners install wrappers only during this request's calls. Quantized projection objects stay shared. Compatible vision towers receive their own repeated encoder window when pixels are actually processed. |
| GGUF / llama.cpp | A pinned native worker expands logical layer/cache slots after loading weights. Repeated slots point to the original tensors. |
| Prism / Bonsai GGUF | The same native method in the pinned Prism fork, including hybrid attention/GDN graphs. Embedded MTP prediction layers are excluded from language depth. |
| BitNet | The pinned BitNet fork executes supported I2_S and verified TL1/TL2 packed weights with independent repeated-layer caches. TL decoding uses the matching publisher tile layout and bounded per-thread row buffers, without expanding a full weight matrix. Ambiguous custom packing is rejected. |
| TensorFold | Its owned worker pauses; a local MLX-LM decoder opens the same compatible safetensors snapshot. Every prompt's token IDs are checked against the original tokenizer. The ordinary worker is restored afterward. |
| Strata | The exact local or prepared catalog GGUF shards are resolved. The publisher's Qwen4Exp fork preserves packed Q2_0/trellis tensors, PLE, hyperconnections, GDN and attention layout while expanding logical state. |

Native and TensorFold transitions unload the ordinary weights before loading
the recurrent target and restore the original runtime after cleanup. They do
not keep two full models resident. Cancellation restores a previously loaded
model; an explicit unload is respected. Active native LoRA adapters must be
confirmed by the target before generation.

The native stock/Prism graph adapters also cover the supported OLMo/OLMo2/OLMoE,
Cohere2, Mistral3, Granite, Phi2, GPT-2/GPT-OSS, StarCoder2, Falcon/Falcon-H1,
DeepSeek2/DeepSeek32 and Qwen2-VL/Qwen3-VL/Qwen3-VL-MoE/Qwen3Next families.
Their physical layer metadata and model-specific auxiliary state remain tied
to the original checkpoint. Native visual review adds verified LLaVA/ViT,
Qwen2/2.5-VL and Qwen3-VL projector windows; Qwen3 deepstack taps retain their
physical layer positions. A projector is loaded only for an actual visual review.

Speculative decoding and ordinary prefix-cache reuse cannot roll back or
restore the additional latent state. The recurrent scope therefore uses the
target decoder directly and fresh scoped caches. Normal requests retain their
original settings. Memory admission includes the additional native cache
slots, and the existing request memory limiter remains active.

Unknown architectures, unsupported cache formats and irreproducible
checkpoint/adapter configurations receive an
explicit unsupported result. Best Work's text branching/refinement remains
available in that case. A failure after recurrent generation begins propagates;
it is never labeled successful recurrence or replaced by mock text.

## Image, video, audio and vision

The chosen Pro tool inherits its stage's frozen B after the language decoder
scope has closed. Each generated media candidate uses B internal block passes,
including later candidates and revisions requested by that tool. Media reviews
use the same budget for supported perceptual encoders and language decoders.
The next text stage may route to a new B. No unselected tool call is executed.

Media recurrence repeats a same-shape middle block window within each native
network forward. Diffusion timesteps, scheduler, CFG, seed, resolution, frame
count, LoRA, audio duration and output codecs remain the selected pipeline's
existing values. Increasing diffusion sampling steps is a different operation
and is not used as evidence of recurrent depth.

| Media network | Scoped Pro operation |
| --- | --- |
| Diffusers FLUX.2, Wan, CogVideoX and SDXL | Repeats the compatible denoiser's transformer window; joint image/text hidden streams are refined together. SDXL keeps its UNet skip connections and repeats transformer blocks inside the middle attention stage. |
| MFLUX / Bonsai image | The publisher's exact MLX pipeline and packed projections run through a private scoped worker. Quantized layers, active adapters and existing scheduler options are retained. |
| GGUF Z-Image, Qwen Image/Edit, Qwen Image 2.1 and Wan 2.2 | A separate pinned native `sd-cli` executes shared-weight denoiser windows, including Qwen's joint streams and Wan's high/low experts. The ordinary executable remains in its original directory. |
| MLX LTX / MiniMax video | Compatible audio/video transformer blocks repeat inside the publisher's existing generation flow. Streaming layers are reloaded by physical block ID as needed. |
| Stable Audio 3 / stable-audio-tools / MOSS SoundEffect v2 | Repeats the supported continuous-audio denoiser's internal transformer window with its original conditioning. |
| Compatible HF / MLX autoregressive audio | Repeats supported audio-token or spectrogram predictor blocks with independent recurrent cache state. EnCodec residual units, SpeechT5 HiFi-GAN and the Qwen3-TTS decoder have specific waveform adapters. Unsupported predictor or codec layouts are identified explicitly. |
| Compatible Torch / MLX vision towers | Repeats a same-shape encoder window while preserving patch positions, masks, merger and projection. Vision evidence is recorded only when actual visual blocks run. |

The media networks have architecture-specific adapters. This does not make
every possible imported generator or opaque cache compatible. Codec and VAE
decoding outside the selected repeated window retain their existing graph.
Direct single-output media requests have one branch and keep one pass; this
change does not invent an entropy decision for a media model or add new UI
controls. Multi-pass media execution is reached through the selected Pro tool
with its actual routed B, or an explicit backend `recurrent_passes` invocation.

Media execution evidence is returned as `recurrent_depth` on the artifact or
review and retained in the desktop `media_recurrent_depth` stage summaries.
A flag, output file or successful subprocess exit alone does not prove that
the requested neural blocks ran. Missing or mismatched execution evidence
fails the Pro handoff. A known unsupported in-process layout can retain its
ordinary media route with an explicit `executed=false` capability result;
failure after recurrent work begins never reruns generation silently.

## API and audit

The local API remains ordinary by default. Requests with
`smartai.pro.enabled=true` use the same stage budget and lifecycle rules.
`smartai.pro.branch_count` selects B with fixed routing; automatic routing uses
its returned B. `smartai.pro.best_work_passes` selects text passes independently.
All existing sampling, client tool schemas and complete-context rules remain.

Desktop Best Work metadata and the API Pro `last_result` contain
`recurrent_depth`. It records the requested budget, runtime and outcome, with
`executed=true` only after a backend confirms actual neural execution. The
`single_pass`, `unsupported`, `mock`, `cancelled` and `failed` states never imply
successful extra neural passes. Successful adapters include their executed
window/pass details; native workers also report physical/logical depth and the
actual device.

## Builds and validation

Portable and Setup releases include validated workers for GGUF, Prism, BitNet,
Strata and a separate recurrent-media runtime. Linux/Windows ship CPU workers;
Apple Silicon language workers target macOS
15 or newer and use Metal except BitNet, which uses CPU. Their compiled minimum
OS is checked before publication. A supported preinstalled GPU worker can be used
instead. CPU fallback is subject to memory admission and can be much slower
than the selected ordinary GPU runtime. Strata's trellis experts use the fork's
CPU offload when Metal lacks their exact operation.

The minimum OS of those native workers is distinct from the whole application.
The current Apple Silicon packages contain MLX and llama-cpp Python wheels
built for macOS 26, so the complete Portable and Setup packages require macOS
26 or newer. This extension does not change those ordinary app dependencies.

Language workers are pinned and patched by `tools/native_depth/build_worker.py`;
`build_media_worker.py` does the same for the independent denoiser executable.
Receipts bind the exact source, patch, platform, executable and adjacent
dependencies. A stale or incomplete worker fails validation. GitHub compiles
workers and checks their model-free startup; it does not fetch checkpoints or
run the new real-model generation tests.

Local tiny-model checks cover independent reference arithmetic, physical layer
call counts, cached-versus-full-prefix decoding, packed MLX/BitNet weights,
hybrid Qwen3.5 and Qwen4Exp state, owner-thread isolation, cancellation and
ordinary-logit restoration. Production Best Work/API tests exercise budget
propagation, selection, tools, errors and cleanup. Full publisher checkpoints,
answer quality and every GPU/driver combination require separate validation.

The media extension was checked locally with small actual Torch, MLX and native
networks, including independent denoiser graph execution, Qwen Image 2.1 prefix
KV reuse, native Qwen3-VL deepstack, shared-cache/beam restoration and actual
waveform decoding. Reproducible native checks are in `tests/native`; the runners
refuse inference inside GitHub Actions. The packed Bonsai image CPU check used
its real 2-bit projections with the publisher's reference normalization/RoPE.
The unchanged fused Metal primitive cannot execute on the Linux validation
host, so its committed native-Metal numerical test remains a separate Mac
check. The full Bonsai 2.5 27B checkpoint has not been benchmarked on the user's
MacBook by these tests.
