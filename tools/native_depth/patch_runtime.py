"""Apply the Pro-only graph patch to an exact upstream source checkout."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

PRISM = "41c86f7d6d0ab27c5d0529958d7ee7aa3091309f"
STOCK = "56354d960f6da37d0de1d52f3cc5254b24298423"
BITNET = "390c307752ab78fd8189f359d6954c9ba1be74af"
STRATA = "dc255f2a4b6e4211b555b0c05260b2523281f314"
BITNET_PARENT = "0b341e582afbf9e1011f24744b554c96a3477eb5"
ARCHITECTURES = (
    "llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen35", "qwen35moe",
    "gemma", "gemma2", "gemma3", "phi3", "bitnet",
    "olmo", "olmo2", "olmoe", "cohere2", "mistral3", "granite", "phi2", "gpt2",
    "gpt-oss", "qwen2vl", "qwen3vl", "qwen3vlmoe", "qwen3next", "starcoder2",
    "falcon", "falcon-h1", "deepseek2", "deepseek32",
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected native source at {old[:65]!r}")
    return text.replace(old, new, 1)


def apply_patch(root: Path, revision: str):
    if revision not in {STOCK, PRISM, BITNET, STRATA}:
        raise ValueError("Unreviewed native worker revision")
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("Recurrent worker source revision mismatch")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("Refusing to patch modified runtime source")
    output = {}
    if revision in {STOCK, PRISM}:
        if __package__:
            from .patch_vision import patch_vision
        else:
            from patch_vision import patch_vision
        output.update(patch_vision(root, revision == STOCK))
    architectures = ("llama", "bitnet") if revision == BITNET else ARCHITECTURES
    if revision == STRATA:
        architectures = ("qwen4exp",)
    for architecture in architectures:
        source_name = "openai-moe" if architecture == "gpt-oss" else architecture
        path = root / "src" / "models" / (source_name + ".cpp")
        source = '#include "../studio-recurrent-depth.h"\n' + path.read_text(encoding="utf-8")
        if revision == STRATA:
            if __package__:
                from .patch_strata import patch_graph, patch_ple_reader
            else:
                from patch_strata import patch_graph, patch_ple_reader
            output[path] = patch_graph(source)
            reader = root / "src/llama-ple-disk.cpp"
            output[reader] = patch_ple_reader(reader.read_text())
            continue
        loop = "    for (int il = 0; il < n_layer; ++il) {\n"
        source = replace_once(source, loop, "    studio_depth::graph depth(n_layer);\n" + loop +
                              "        depth.enter(il, inpL);\n")
        if architecture in {"qwen3vl", "qwen3vlmoe"}:
            # The external vision embedding axis is indexed by physical layer.
            source = replace_once(source, "if (il < (int) n_deepstack_layers)",
                                  "if (depth.w.source(il) < (int) n_deepstack_layers)")
            source = replace_once(source, "(il + 1) * n_embd * sizeof(float)",
                                  "(depth.w.source(il) + 1) * n_embd * sizeof(float)")
        if architecture == "granite":
            source = replace_once(source, "hparams.deepstack_mapping_arr[il];",
                                  "hparams.deepstack_mapping_arr[depth.w.source(il)];")
        if architecture in {"deepseek2", "deepseek32"}:
            source = replace_once(source, "if ((uint32_t) il < hparams.n_layer_dense_lead)",
                                  "if ((uint32_t) depth.w.source(il) < hparams.n_layer_dense_lead)")
        output[path] = replace_once(source, "        inpL = cur;\n",
                                    "        inpL = depth.leave(ctx0, il, cur);\n")

    path = root / "src" / "llama-model.cpp"
    source = '#include "studio-recurrent-depth.h"\n' + path.read_text(encoding="utf-8")
    arches = list(architectures) + (["bitnet_b158"] if revision == BITNET else [])
    checks = " && ".join("arch != LLM_ARCH_" + ("OPENAI_MOE" if name == "gpt-oss" else name.upper().replace("-", "_")) for name in arches)
    # Read only fields used by the supported architectures (some members were
    # added after the BitNet fork). Do not copy entire uninitialised arrays.
    hparams = (root / "src/llama-hparams.h").read_text(encoding="utf-8")
    # Native layers include the independent KV/state slot for every pass.
    # The packaged Pro worker can admit a 64-branch route at common depths.
    output[root / "src/llama-hparams.h"] = replace_once(
        hparams, "#define LLAMA_MAX_LAYERS  512", "#define LLAMA_MAX_LAYERS  2048")
    # Upstream explicitly instantiates its array readers at literal sizes.
    # Keep original instantiations for other callers and add the new capacity.
    loader_path = root / "src/llama-model-loader.cpp"
    loader_source = loader_path.read_text(encoding="utf-8")
    templates = [line for line in loader_source.splitlines()
                 if "template bool llama_model_loader::" in line and re.search(r"std::array<[^>]+,\s*512>", line)]
    if not templates:
        raise ValueError("Missing native per-layer array reader instantiations")
    for template in templates:
        loader_source = replace_once(loader_source, template,
                                     template + "\n" + re.sub(r"\b512\b", "2048", template))
    output[loader_path] = loader_source
    fields = ("n_head_arr", "n_head_kv_arr", "n_ff_arr", "n_ff_exp_arr", "n_expert_used_arr",
              "is_swa_impl", "is_recr_impl")
    if revision == STRATA:
        fields += ("is_ple_impl", "dsv4_compress_ratios")
    copies = "".join(f"            hparams.{f}[il] = hparams.{f}[source];\n"
                     for f in fields if f + ";" in hparams)
    if revision in {STOCK, PRISM}:
        copies += "            if (arch == LLM_ARCH_GRANITE) hparams.rope_pattern[il] = hparams.rope_pattern[source];\n"
    expand = """    auto expand_depth = [&]() {
        if (studio_depth::passes() == 1) return;
        if (ARCH_CHECK) throw std::invalid_argument("unsupported recurrent graph architecture");
        const studio_depth::window window(hparams.n_layer());
        const int count = hparams.n_layer_all + window.extra();
        if (count > LLAMA_MAX_LAYERS) throw std::invalid_argument("recurrent decoder exceeds LLAMA_MAX_LAYERS");
        if (layers.size() != hparams.n_layer_all || pimpl->dev_layer.size() != layers.size()) {
            throw std::logic_error("unexpected recurrent layer table");
        }
        layers.resize(count);
        pimpl->dev_layer.resize(count);
        // Each source index is <= its destination. Walk backwards to preserve
        // the original layer records, including any trailing embedded MTP head.
        for (int il = count - 1; il >= window.first; --il) {
            const int source = window.source(il);
            layers[il] = layers[source];
            pimpl->dev_layer[il] = pimpl->dev_layer[source];
COPIES        }
        hparams.n_layer_all = count;
    };
""".replace("ARCH_CHECK", checks).replace("COPIES", copies)
    start = source.index("bool llama_model_base::load_tensors(")
    tail = source.index("\n}\n", start)
    loader = source[start:tail]
    early = "    if (ml.no_alloc) {\n        return true;"
    loader = replace_once(loader, early, expand + "\n    if (ml.no_alloc) {\n        expand_depth();\n        return true;")
    if not loader.endswith("\n    return true;"):
        raise ValueError("Unexpected model loader epilogue")
    output[path] = source[:start] + loader[:-len("return true;")] + "expand_depth();\n    return true;" + source[tail:]

    path = root / "src/llama-context.cpp"
    source = '#include "studio-recurrent-depth.h"\n' + path.read_text(encoding="utf-8")
    start = source.index("uint32_t llama_context::graph_max_nodes(")
    stop = source.index("\n}", start)
    # The upstream tensor-count estimate counts physical weights. Scale only
    # its graph arena, never the tensor buffers, to cover repeated operations.
    estimate = source[start:stop]
    match = re.search(r"\{\n", estimate)
    estimate = estimate[:match.end()] + "    auto base_estimate = [&]() -> uint32_t {\n" + estimate[match.end():]
    estimate += """
    };
    const auto base = base_estimate();
    if (studio_depth::passes() == 1) return base;
    const int logical = model.hparams.n_layer();
    const auto plan = studio_depth::window::from_logical(logical);
    const int physical = logical - plan.extra();
    return static_cast<uint32_t>((uint64_t(base) * logical + physical - 1) / physical + 8 * plan.steps);
"""
    output[path] = source[:start] + estimate + source[stop:]

    path = root / "tools/server/server-context.cpp"
    source = '#include "../../src/studio-recurrent-depth.h"\n' + path.read_text(encoding="utf-8")
    old = "std::string(llama_build_info()),"
    suffix = ' + " studio-anchored-depth-v1/" + std::to_string(studio_depth::passes())'
    suffix += ' + "/" + std::to_string(llama_model_n_layer(impl->model_tgt)),'
    output[path] = replace_once(source, old, "std::string(llama_build_info())" + suffix)
    output[root / "src/studio-recurrent-depth.h"] = Path(__file__).with_name("recurrent-depth.h").read_text(encoding="utf-8")
    if revision == BITNET:
        cpu = root / "ggml/src/ggml-cpu"
        path = cpu / "ggml-cpu.c"
        source = path.read_text(encoding="utf-8")
        source = replace_once(source, '#include "ggml-cpu-i2s.h"', '#include "ggml-cpu-i2s.h"\n#include "studio-bitnet-tile.h"')
        marker = "    // BitNet T-MAC fast path:"
        source = replace_once(source, marker, """    if (src0->type == GGML_TYPE_TL1 || src0->type == GGML_TYPE_TL2) {
        studio_tl_matmul(params, dst);
        return;
    }
""" + marker)
        output[path] = source
        output[cpu / "studio-bitnet-tile.h"] = Path(__file__).with_name("bitnet-tile.h").read_text(encoding="utf-8")
    for path, source in output.items():
        path.write_text(source, encoding="utf-8")
