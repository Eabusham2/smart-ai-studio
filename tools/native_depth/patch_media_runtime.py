"""Patch only the pinned, separately built Pro denoiser library and CLI."""
from pathlib import Path
import hashlib

HERE = Path(__file__).parent
ABI = "studio-denoiser-depth-v1"
# Physical parameters stay in the publisher's blocks map. Only the evaluation
# order changes. Each entry names the recurrent residuals at that boundary.
GRAPHS = {
    "qwen_image": ('auto block = std::dynamic_pointer_cast<QwenImageTransformerBlock>', ("img", "txt")),
    "qwen_image_2_1": ('const std::string layer = "transformer_blocks."', ("joint",)),
    "z_image": ('auto block = std::dynamic_pointer_cast<JointTransformerBlock>(blocks["layers."', ("txt_img",)),
    "wan": ('auto block = std::dynamic_pointer_cast<WanAttentionBlock>(blocks["blocks."', ("x", "c")),
}


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unsupported pinned media runtime source near " + old[:85])
    return text.replace(old, new, 1)


def _graph(text, family, anchor, streams):
    statement = text.index(anchor)
    start = text.rindex("            for (int i = 0; i < config.num_layers;", 0, statement)
    opening = text.index("{", start)
    end = text.index("\n            }", statement)
    body = text[opening + 1:end]
    # Physical indexes select the same weights, conditioning and control hints
    # each time. Logical indexes distinguish cache entries and offload cuts.
    for line in body.splitlines():
        if "mark_graph_cut(" in line or "layer_cache.name " in line:
            body = body.replace(line, line.replace("std::to_string(i)", "std::to_string(slot)"))
    if family == "qwen_image_2_1":
        body = _once(body, '"qwen_image_2_1." + layer;', '"qwen_image_2_1.transformer_blocks." + std::to_string(slot);')
    # Mark the refined tensors at the offload boundary, after the anchored mix.
    boundary = body.index("                sd::ggml_graph_cut::mark_graph_cut(")
    before, after = body[:boundary], body[boundary:]
    for index, stream in enumerate(streams):
        marker = ', "' + family + '"' if index == 0 else ''
        before += f"                {stream} = depth_{stream}.leave(ctx->ggml_ctx, depth, slot, {stream}{marker});\n"
    changes = "            const studio_media::window depth(config.num_layers);\n"
    changes += "".join(f"            studio_media::stream depth_{name};\n" for name in streams)
    changes += "            for (int slot = 0; slot < depth.size(); ++slot) {\n"
    changes += "                const int i = depth.physical(slot);\n"
    changes += "".join(f"                depth_{name}.enter(depth, slot, {name});\n" for name in streams)
    text = text[:start] + changes + before + after + text[end:]
    if family == "qwen_image_2_1":
        # Every visit in the repeated window owns independent prefix K/V.
        old = "bool has_prefix_cache(const QwenImage21PrefixCache& cache) {\n            for (int i = 0; i < config.num_layers; ++i)"
        text = _once(text, old, old.replace("i < config.num_layers", "i < studio_media::window(config.num_layers).size()"))
    return '#include "core/studio-media-depth.hpp"\n' + text


def apply_patch(source):
    source = Path(source)
    files = {}
    for family, (anchor, streams) in GRAPHS.items():
        path = source / "src/model/diffusion" / (family + ".hpp")
        files[path] = _graph(path.read_text(encoding="utf-8"), family, anchor, streams)
    path = source / "include/stable-diffusion.h"
    files[path] = _once(path.read_text(encoding="utf-8"), "// Opaque handles",
                        "SD_API const char* sd_studio_depth_abi(void);\n"
                        "SD_API void sd_studio_depth_configure(int passes, const char* receipt);\n\n// Opaque handles")
    path = source / "src/core/ggml_runner.cpp"
    text = _once(path.read_text(encoding="utf-8"), "using namespace sd;", '''
#include "stable-diffusion.h"
#include "core/studio-media-depth.hpp"
extern "C" SD_API const char* sd_studio_depth_abi(void) { return "STUDIO_ABI"; }
extern "C" SD_API void sd_studio_depth_configure(int passes, const char* receipt) {
    studio_media::config() = {passes, receipt};
}

using namespace sd;'''.replace("STUDIO_ABI", ABI))
    text = _once(text, "    return ggml_new_graph_custom(compute_ctx, graph_size, false);",
                 "    if (studio_media::config().passes > 1 && studio_media::is_denoiser(get_desc()))\n"
                 "        graph_size = studio_media::graph_capacity(graph_size);\n"
                 "    return ggml_new_graph_custom(compute_ctx, graph_size, false);")
    text = _once(text, "    if (compute_ctx_buffer_ == nullptr) {",
                 "    if (studio_media::config().passes > 1 && studio_media::is_denoiser(get_desc())) {\n"
                 "        // Reserve per-node metadata and graph tables for repeated LoRA and denoiser operations.\n"
                 "        const size_t size = studio_media::graph_capacity(MAX_GRAPH_SIZE);\n"
                 "        params.mem_size = ggml_tensor_overhead() * size + ggml_graph_overhead_custom(size, false);\n"
                 "    }\n    if (compute_ctx_buffer_ == nullptr) {")
    files[path] = _once(text, "        if (success) {\n            return std::move(result.output);",
                        "        if (success) {\n            if (studio_media::is_denoiser(get_desc())) studio_media::record(graph);\n"
                        "            return std::move(result.output);")
    path = source / "examples/cli/main.cpp"
    main = "int main(int argc, const char* argv[]) {"
    files[path] = _once(path.read_text(encoding="utf-8"), main, main + '''
    if (argc == 2 && std::string(argv[1]) == "--studio-depth-probe") {
        std::cout << sd_studio_depth_abi() << "\\n";
        return EXIT_SUCCESS;
    }
    if (argc > 1 && std::string(argv[1]) == "--studio-recurrent-depth") {
        if (argc < 6 || std::string(argv[3]) != "--studio-depth-receipt") return EXIT_FAILURE;
        char* end = nullptr;
        const long passes = std::strtol(argv[2], &end, 10);
        if (*end != '\\0' || passes < 2 || passes > 64 || !*argv[4]) return EXIT_FAILURE;
        sd_studio_depth_configure(static_cast<int>(passes), argv[4]);
        for (int i = 1; i + 4 <= argc; ++i) argv[i] = argv[i + 4];
        argc -= 4;
    }''')
    for path, data in files.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != INPUTS[path.relative_to(source).as_posix()]:
            raise ValueError("Unexpected pinned media source digest for " + path.name)
    for path, data in files.items():
        path.write_text(data, encoding="utf-8")
    (source / "src/core/studio-media-depth.hpp").write_bytes((HERE / "media-depth.hpp").read_bytes())


INPUTS = {
    "src/model/diffusion/qwen_image.hpp": "5ff4e701fd024cb56edc344e9701187296f707ccc2085c9ceba0b5a4ec119d12",
    "src/model/diffusion/qwen_image_2_1.hpp": "3217e2a0d1874d6fe91ccb5955e16005324bcef1c48a7d42f69b02b12725727b",
    "src/model/diffusion/z_image.hpp": "e7bfaeeb9b9ff419165b823151d7f3292188a38256ab471ba46372f22d5296f9",
    "src/model/diffusion/wan.hpp": "57c1f79578d0b53506f392c4b909cdd91a64658bbe53e84afb4626c43f7a498c",
    "include/stable-diffusion.h": "83dd550bd6382185fa18b82f2a9be4de063b80d2f6ae2162e6359b36aeb2cb7b",
    "src/core/ggml_runner.cpp": "4856b77e55fb948ef709a33270c0cb2342396bd96fbac92bf73f6ffa63703b77",
    "examples/cli/main.cpp": "40e869947e9169721406a8048ffb6e25ea2e3b9bf28443dd1888bd1df54cfdea",
}
