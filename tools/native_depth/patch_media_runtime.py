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


# Exact unmodified inputs from stable-diffusion.cpp 400a530.
INPUTS = {
    "src/model/diffusion/qwen_image.hpp": "5141baa485a559b572fd75e99eed4717a2ebf9ef2bc6f31a983efe519f7b809f",
    "src/model/diffusion/qwen_image_2_1.hpp": "090812acbee73617cf95b3e32d67c3c6c0d8e8306cd259e4fe5342ede77ff926",
    "src/model/diffusion/z_image.hpp": "24667bb3338e727e3e11f389ffc30b4c57f95fd87f3522f54156f421545a86d8",
    "src/model/diffusion/wan.hpp": "e2a7351aee2b42f3b8285d79b64fc631e46d15133c83f812204a861e099af317",
    "include/stable-diffusion.h": "2db1f06240c595dc989be83cc422f9cecd4a4a871bdd5bf948d39dafdcf59575",
    "src/core/ggml_runner.cpp": "78d9c16ef48e34c7c463838415a1675550c9a431ac1632d9c8dfe17a1510bd30",
    "examples/cli/main.cpp": "677df99feb5cb65e5d7fdf77e8b29fbaa0cf3b77753844e41252b499c43b519b",
}
