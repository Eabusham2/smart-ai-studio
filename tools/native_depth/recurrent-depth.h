// Studio's target-only worker loads one physical model. Logical layers own
// separate KV/state entries and point at the original GGML weight tensors.
#pragma once

#include "ggml.h"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace studio_depth {

inline int passes() {
    static const int value = []() {
        const char * raw = std::getenv("SMARTAI_TARGET_DEPTH_PASSES");
        if (!raw) return 1;
        char * end = nullptr;
        const long n = std::strtol(raw, &end, 10);
        if (end == raw || *end || n < 1 || n > 512) {
            throw std::invalid_argument("invalid SMARTAI_TARGET_DEPTH_PASSES");
        }
        return static_cast<int>(n);
    }();
    return value;
}

struct window {
    int first, width, steps;
    explicit window(int physical) : width(std::max(1, physical / 4)), steps(passes()) {
        first = (physical - width) / 2;
        if (physical < 3 && steps > 1) throw std::invalid_argument("no middle decoder window");
    }
    int extra() const { return (steps - 1) * width; }
    int source(int layer) const {
        if (layer < first) return layer;
        if (layer < first + width * steps) return first + (layer - first) % width;
        return layer - extra();
    }
    static window from_logical(int logical) {
        if (passes() == 1) return window(logical);
        for (int depth = 3; depth <= logical; ++depth) {
            window w(depth);
            if (depth + w.extra() == logical) return w;
        }
        throw std::logic_error("inconsistent recurrent decoder depth");
    }
};

struct graph {
    window w;
    ggml_tensor * start = nullptr;
    ggml_tensor * anchor = nullptr;
    ggml_tensor * last_delta = nullptr;
    explicit graph(int logical) : w(window::from_logical(logical)) {}

    void enter(int layer, ggml_tensor * hidden) {
        const int offset = layer - w.first;
        if (w.steps > 1 && offset >= 0 && offset < w.width * w.steps && offset % w.width == 0) {
            start = hidden;
        }
    }

    ggml_tensor * leave(ggml_context * ctx, int layer, ggml_tensor * hidden) {
        last_delta = nullptr;
        const int offset = layer - w.first + 1;
        if (w.steps == 1 || offset <= 0 || offset > w.width * w.steps || offset % w.width != 0) {
            return hidden;
        }
        if (offset == w.width) anchor = hidden;
        last_delta = ggml_sub(ctx, hidden, start);
        auto * change = ggml_scale(ctx, last_delta, 1.0f / w.steps);
        auto * next = ggml_add(ctx, start, change);
        if (offset == w.width * w.steps) {
            next = ggml_scale(ctx, ggml_add(ctx, anchor, next), 0.5f);
        }
        return next;
    }
};

} // namespace studio_depth
