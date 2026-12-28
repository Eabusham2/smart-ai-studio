#pragma once

#include "ggml.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace studio_media {
struct settings {
    int passes = 1;
    std::string receipt;
};

// All graph construction and the exported setter live in the same shared library.
inline settings & config() {
    static settings value;
    return value;
}

struct window {
    int depth, passes, width, first;
    explicit window(int depth)
        : depth(depth), passes(config().passes), width(std::max(1, depth / 4)), first((depth - width) / 2) {
        if (passes > 1 && depth < 3) throw std::invalid_argument("no interior denoiser window");
    }
    int size() const { return depth + width * (passes - 1); }
    int physical(int slot) const {
        if (slot < first) return slot;
        if (slot < first + width * passes) return first + (slot - first) % width;
        return slot - width * (passes - 1);
    }
};

struct stream {
    ggml_tensor * start = nullptr;
    ggml_tensor * anchor = nullptr;

    void enter(const window & w, int slot, ggml_tensor * value) {
        const int offset = slot - w.first;
        if (w.passes > 1 && offset >= 0 && offset < w.width * w.passes && offset % w.width == 0)
            start = value;
    }

    ggml_tensor * leave(ggml_context * ctx, const window & w, int slot, ggml_tensor * value, const char * family = nullptr) {
        const int offset = slot - w.first + 1;
        if (!value || w.passes == 1 || offset <= 0 || offset > w.width * w.passes || offset % w.width)
            return value;
        if (!start) throw std::runtime_error("denoiser changed its recurrent residual shape");
        if (offset == w.width) anchor = value;
        auto * delta = ggml_sub(ctx, value, start);
        if (family) {
            ggml_format_name(delta, "studio-depth/%s/%d/%d/%d", family, w.depth, w.passes, offset / w.width);
        }
        auto * next = ggml_add(ctx, start, ggml_scale(ctx, delta, 1.0f / w.passes));
        if (offset == w.width * w.passes)
            next = ggml_scale(ctx, ggml_add(ctx, anchor, next), 0.5f);
        return next;
    }
};

inline bool is_denoiser(const std::string & desc) {
    return desc == "z_image" || desc == "qwen_image" || desc == "qwen_image_2_1" ||
           desc == "wan" || desc.rfind("Wan", 0) == 0;
}

// The graph arena holds operation metadata. Physical tensors remain shared.
inline size_t graph_capacity(size_t base) {
    return base + (base / 4 + 1) * (config().passes - 1) + 8 * config().passes;
}

inline void record(ggml_cgraph * graph) {
    if (config().passes == 1) return;
    int count = 0, physical = 0;
    std::string architecture;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        const std::string name = ggml_get_name(node);
        if (name.rfind("studio-depth/", 0) != 0) continue;
        char family[24] = {};
        int depth, passes, pass;
        if (node->op != GGML_OP_SUB || std::sscanf(name.c_str(), "studio-depth/%23[a-z0-9_]/%d/%d/%d",
                family, &depth, &passes, &pass) != 4 || passes != config().passes || pass != count + 1 ||
                (count && (architecture != family || physical != depth)))
            throw std::runtime_error("invalid recurrent denoiser graph evidence");
        ++count;
        architecture = family;
        physical = depth;
    }
    if (count != config().passes)
        throw std::runtime_error("successful denoiser did not execute every recurrent pass");
    const window w(physical);
    std::ofstream receipt(std::filesystem::u8path(config().receipt), std::ios::app);
    receipt << architecture << ' ' << physical << ' ' << w.first << ' ' << w.width << ' ' << count << '\n';
    receipt.close();
    if (!receipt) throw std::runtime_error("could not write recurrent denoiser evidence");
}
} // namespace studio_media
