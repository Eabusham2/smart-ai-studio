#pragma once
#include "../../src/studio-recurrent-depth.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace studio_vision {
inline const char * receipt() { return std::getenv("SMARTAI_DEPTH_VISION_RECEIPT"); }
inline bool active() { return receipt() && *receipt() && studio_depth::passes() > 1; }
inline int capacity(int base) { return active() ? base + (base / 4 + 1) * (studio_depth::passes() - 1) : base; }

struct graph {
    int physical, count;
    studio_depth::window w;
    studio_depth::graph kernel;

    explicit graph(int depth) : physical(depth), count(active() ? depth + studio_depth::window(depth).extra() : depth),
        w(depth), kernel(depth + w.extra()) {}
    int source(int slot) const { return active() ? w.source(slot) : slot; }
    bool last_visit(int slot) const {
        if (!active()) return true;
        return slot < w.first || slot >= w.first + w.width * (w.steps - 1);
    }
    void enter(int slot, ggml_tensor * input) { if (active()) kernel.enter(slot, input); }
    ggml_tensor * leave(ggml_context * ctx, int slot, ggml_tensor * out, const char * family) {
        if (!active()) return out;
        out = kernel.leave(ctx, slot, out);
        if (kernel.last_delta) {
            ggml_format_name(kernel.last_delta, "studio-vision/%s/%d/%d/%d", family, physical,
                             w.steps, (slot - w.first + 1) / w.width);
        }
        return out;
    }
};

inline bool record(ggml_cgraph * gf) {
    if (!active()) return true;
    int count = 0, physical = 0;
    std::string family;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (std::string(node->name).rfind("studio-vision/", 0) != 0) continue;
        char name[24] = {};
        int d, b, n;
        if (node->op != GGML_OP_SUB || std::sscanf(node->name, "studio-vision/%23[a-z0-9_]/%d/%d/%d",
            name, &d, &b, &n) != 4 || b != studio_depth::passes() || n != count + 1 ||
            (count && (family != name || physical != d))) return false;
        family = name;
        physical = d;
        ++count;
    }
    if (count != studio_depth::passes()) return false;
    const studio_depth::window w(physical);
    std::ofstream out(std::filesystem::u8path(receipt()), std::ios::app);
    out << family << ' ' << physical << ' ' << w.first << ' ' << w.width << ' ' << count << '\n';
    out.close();
    return bool(out);
}
} // namespace studio_vision
