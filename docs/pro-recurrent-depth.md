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
| Transformers / Torch | Scoped hooks on supported language blocks; original weights and PEFT/dispatch hooks remain in use. Additional passes have separate dynamic caches. |
| MLX-LM / MLX-VLM, including Bonsai's supported Qwen3.5 language decoder | Scoped language-block wrappers with separate attention and GDN cache state. Persistent MLX owners install the wrappers only during this request's calls. Quantized projection objects stay shared. |
| GGUF / llama.cpp | A pinned native worker expands logical layer/cache slots after loading weights. Repeated slots point to the original tensors. |
| Prism / Bonsai GGUF | The same native method in the pinned Prism fork, including hybrid attention/GDN graphs. Embedded MTP prediction layers are excluded from language depth. |
| BitNet | The pinned BitNet fork executes supported I2_S packed weights with independent repeated-layer caches. Model-specific TL packing is explicitly unsupported. |
| TensorFold | Its owned worker pauses; a local MLX-LM decoder opens the same compatible safetensors snapshot. Every prompt's token IDs are checked against the original tokenizer. The ordinary worker is restored afterward. |
| Strata | The exact local or prepared catalog GGUF shards are resolved. The publisher's Qwen4Exp fork preserves packed Q2_0/trellis tensors, PLE, hyperconnections, GDN and attention layout while expanding logical state. |

Native and TensorFold transitions unload the ordinary weights before loading
the recurrent target and restore the original runtime after cleanup. They do
not keep two full models resident. Cancellation restores a previously loaded
model; an explicit unload is respected. Active native LoRA adapters must be
confirmed by the target before generation.

Speculative decoding and ordinary prefix-cache reuse cannot roll back or
restore the additional latent state. The recurrent scope therefore uses the
target decoder directly and fresh scoped caches. Normal requests retain their
original settings. Memory admission includes the additional native cache
slots, and the existing request memory limiter remains active.

All ordinary text interfaces cannot be made recurrent automatically. Unknown
architectures, inaccessible remote model internals, unsupported cache formats,
beam reordering and irreproducible checkpoint/adapter configurations receive an
explicit unsupported result. Best Work's text branching/refinement remains
available in that case. A failure after recurrent generation begins propagates;
it is never labeled successful recurrence or replaced by mock text.

The mechanism applies to supported language decoders. It does not modify an
image diffusion model, audio codec, vision encoder or external service's private
network. A language model with media input may use its supported language
decoder while retaining its original media processing.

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

Portable and Setup releases include validated workers for GGUF, Prism, BitNet
and Strata. Linux/Windows ship CPU workers; Apple Silicon workers target macOS
15 or newer and use Metal except BitNet, which uses CPU. Their compiled minimum
OS is checked before publication. A supported preinstalled GPU worker can be used
instead. CPU fallback is subject to memory admission and can be much slower
than the selected ordinary GPU runtime. Strata's trellis experts use the fork's
CPU offload when Metal lacks their exact operation.

Workers are pinned and patched by `tools/native_depth/build_worker.py`.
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
