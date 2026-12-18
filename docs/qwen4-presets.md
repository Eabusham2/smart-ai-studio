# Optional Qwen4 35B A3B presets

Neither model is selected by default. Studio connects to a compatible,
already-running local server; it does not install it or download its weights.
Use the model picker's **Configure** button to enter a loopback URL, and
**Connect** to use that server. For a different machine, use a private local
tunnel you manage. An explicit tunnel lets your prompts and images reach that
machine; Studio never switches from a local model to a server automatically.

Qwen4 is a vision-language model, not a text-to-image generator. The presets
can use image input only when the connected server reports a live vision
projector. Studio checks the server's reported target filename and model
alias. Supported llama.cpp versions do not expose the projector's hash or
the speculation method through public metadata. Use the pinned artifacts
below and check the server's own startup logs for MTP. Qwen4's MTP is not
EAGLE-4, and these presets do not load into Studio's native MLX runtime.

## Qwen4 35B A3B Ternary

The [TernaryNet revision](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF/tree/be9dcde2fb7c91a2a181b2941013ddaba4a19f9e)
uses real ternary codes for most routed weights, with higher-precision
components and a separate Engram. Keep both GGUF shards. It requires the
[TernaryNet 7e92780 llama.cpp fork](https://github.com/TernaryNet/llama.cpp/releases/tag/t-qwen4-v1.1-7e92780),
not a stock binary. For images, use the matching stock
[Qwen4 Q8 vision projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf).
The fork implements the text, image, Engram, and MTP paths; the combination
still needs a live model/image check on your server.

| File | SHA-256 |
| --- | --- |
| `T-Qwen4-35B-A3B-00001-of-00002.gguf` | `14bb9f07d171db6ae2983e81f4b262194f87594a486b5092d62fbcb2ec6a60bc` |
| `T-Qwen4-35B-A3B-00002-of-00002.gguf` | `01c2943116acf0c179a65b781fd56832534a88a1e9333120d0d8e4fda12a3719` |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491` |

Example for a server with its own compatible build; adjust device placement
and context to its memory:

```sh
llama-server --host 127.0.0.1 --port 8081 --alias smartai-qwen4-ternary \
  -m T-Qwen4-35B-A3B-00001-of-00002.gguf \
  --ple T-Qwen4-35B-A3B-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
  --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf \
  --load-mode mmap --lazy-mode on --spec-type draft-mtp --spec-draft-n-max 1 -c 8192 --jinja
```

Together the files require about **32.5 GB** of disk before working space.
The [publisher's evaluation](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF)
reports stronger results than its similarly sized comparison, but lower
aggregate accuracy than stock Qwen4. Choose this variant for the ternary
trade-off, not as a claim of lossless quality. Do not drop the Engram to fit.

## Qwen4 35B A3B Ternary Abliterated

This entry uses the **same ternary backbone**, Engram and vision projector.
The only extra file is the
[Heretic v3 GGUF LoRA](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/blob/a31d2884817f3a887bf3df014d9ac4106a287b18/lora/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf).
Its **199,645,536-byte** `Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf`
has SHA-256 `35a5ae686ce240d640224303de36ca54d1343358c65aa39574553d4e518a1c7c`.
The adapter operates on dense tensors, not the ternary routed experts.
This is not a four-bit replacement or a separately quantized merged checkpoint.

For this preset, use the same server command above but change to
`--port 8082 --alias smartai-qwen4-ternary-abliterated` and add
`--lora Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf`.
Studio checks that the server reports just the expected active adapter at
scale 1 before sending chat or images. The stock preset refuses an active
adapter. To use both at once, configure separate server instances only if
your inference host has enough resources.

The released adapter's 44 A/B pairs match the exact ternary GGUF's target
tensor names and dimensions. That is a compatibility check, not a model
quality test. The adapter publisher reports similar MMLU on its own base
and modified model, plus a small multi-turn check. That is not a benchmark
of this ternary-plus-adapter combination. No promise of zero knowledge loss,
no repetition or a particular MTP speed is made.
