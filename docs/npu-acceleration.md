# Verified-device NPU integration

A single **NPU** checkbox controls the selection, and is persisted. Change it with the model unloaded. It is **off by default**: detection is not proof of generation speed or correctness. When enabled, Studio probes OpenVINO devices and registered ONNX Runtime execution providers. An unsupported existing model stays on its current native backend. Imported vendor text exports require explicit successful device loading; an unavailable NPU fails with an error rather than disguising a CPU run.

| Vendor & OS | Required runtime and artifact | Verification |
|---|---|---|
| Intel Windows x64 / Linux x64 | OpenVINO GenAI 2026.5.1.0 (Python 3.11+), Intel NPU driver, compatible decoder-only OpenVINO IR with model and tokenizer/detokenizer XML/BIN | Explicit NPU, no AUTO/HETERO routing. Successful generation required. |
| AMD Ryzen AI, vendor-supported OS / architecture (primarily Windows x64) | Vendor Ryzen AI ONNX Runtime GenAI build with VitisAI provider plus its matching NPU-only optimized local export | Strict provider config, CPU fallback disabled and NPU device report required. |
| Qualcomm Snapdragon, vendor-supported Windows ARM64 / Linux target | Vendor ONNX Runtime GenAI distribution with QNN HTP and matching quantized local export | HTP only, no CPU/GPU provider masquerading as NPU. CPU fallback disabled and NPU device report required. |
| Other OS/architecture | No supported Intel/AMD/Qualcomm NPU combination assumed | Existing backend unchanged. Apple Neural Engine is not an Intel/AMD/Qualcomm NPU. |

Runtime availability depends on the vendor driver, SDK distribution and exact exported model/operator support. AMD and Qualcomm paths are implemented with strict admission and runtime checks, not verified on physical AMD/Qualcomm hardware. The same selected graph is used when the checkbox is off; if its format cannot execute on CPU, the CPU run fails rather than substituting weights.

Install Intel's optional runtime into Studio's Python environment: `python -m pip install "openvino-genai==2026.5.1.0"`. For a source installation use `pip install '.[npu-intel]'` on supported Intel hosts. For AMD and Qualcomm install their matching official SDK and GenAI distribution, not a generic CPU wheel. No automatic driver installs, model conversions or duplicate downloads.

Import the local model export directory using Custom Model > Browse Folder and Automatic or Native. For Intel the directory must include `openvino_model.xml/bin`, `openvino_tokenizer.xml/bin` and `openvino_detokenizer.xml/bin`. For AMD and Qualcomm use single-decoder `genai_config.json`, ONNX weights and original tokenizer JSON/config; the export must declare exactly VitisAI or QNN HTP and set `disable_cpu_ep_fallback` true. Dedicated runtime worker preserves text chat roles, uses the export's actual tokenizer, reports measured token counts and guards available memory. It never downloads replacement weights.

**Limits:** this integration does not convert Bonsai 2.5 PTQ1_0 GGUF/MTP, MLX, arbitrary GGUF, current image/video/audio models, learning/training kernels, or speculative heads into NPU programs. Existing GPU/CPU paths are unchanged. Vendor exports are text-only inference, without Studio MTP/learning/media support. A registered EP or successful hardware micro-test alone is not evidence of end-to-end model acceleration. No comparable NPU-vs-SYCL MTP result exists for Bonsai 2.5, so its normal four-draft defaults remain unmodified.

References: [OpenVINO NPU GenAI](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html), [OpenVINO release notes](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino.html), [AMD Ryzen AI LLM](https://ryzenai.docs.amd.com/en/latest/llm/overview.html), [ONNX Runtime QNN EP](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html).


## Intel physical-device verification and default

On an ASUS Zenbook S14 (Core Ultra 7 258V, 32 GB, Windows 11, Intel AI Boost driver 32.0.100.4512) with OpenVINO 2026.5.1, a FP16 16x16 MatMul returned correct output and reported `NPU.0` as the execution device. Then Studio's actual worker generated 32 tokens, on both CPU and explicit NPU, using the exact same pinned [official Qwen2.5-Coder-0.5B-Instruct INT4-GQ export](https://huggingface.co/OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-gq-ov/tree/132e31ee58690156c26849be98d07f491c7ccb89). Prompt 45 tokens, context 1024, temperature 0.7, top-p 0.8, no Pro search or MTP.

| Device/config | Load, s | Cold TPS | Warm TPS | Warm first streamed text, s |
|---|---:|---:|---:|---:|
| CPU | 1.95 | 77.55 | 83.37 | 0.081 |
| NPU FAST_COMPILE + DYNAMIC | 21.27 | 66.99 | 76.08 | 0.144 |
| NPU BEST_PERF + DYNAMIC | 36.69 | 94.57 | 101.92, 98.55 (mean 100.23) | 0.135, 0.135 |

BEST_PERF is now the Intel NPU export default (+31.7% warm generation compared to FAST_COMPILE and +20.2% compared to CPU for this test; slower compilation and warm first text than CPU). Runs are short, sampled, and do not establish a universal speedup or compare to Bonsai MTP. The temporary test export was removed and all test processes unloaded. The NPU selection remains off by default for existing desktops; native SYCL four-draft MTP settings stay unchanged. Upstream [llama.cpp NPU limitations](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md#npu) and [speculative decoding cookbook](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#qwen-mtp-on-the-cpu-and-the-gpu) explicitly report MTP compute errors on NPU. A genuine hybrid PTQ1_0/MTP route would need new native graph operators, scheduling and exact-output validation; no generation gain is claimed for that unsupported path.
