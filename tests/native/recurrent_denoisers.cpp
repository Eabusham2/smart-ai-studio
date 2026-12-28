// Local-only native inference test. Link against Studio's patched stable-diffusion.cpp build.
#include "ggml-cpu.h"
#include "model/diffusion/qwen_image.hpp"
#include "model/diffusion/qwen_image_2_1.hpp"
#include "model/diffusion/wan.hpp"
#include "model/diffusion/z_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int depth = 8;

struct Fixture {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena{ggml_init({256u << 20, nullptr, false}),
                                                              ggml_free};
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{ggml_backend_cpu_init(),
                                                                        ggml_backend_free};
    std::mt19937 weights{73171};
    GGMLRunnerContext run{};

    Fixture() {
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
        run.backend = backend.get();
        run.ggml_ctx = arena.get();
        run.graph = ggml_new_graph_custom(run.ggml_ctx, 16384, false);
        auto *one = ggml_new_tensor_1d(run.ggml_ctx, GGML_TYPE_F32, 1);
        ggml_set_name(one, "ggml_runner_build_in_tensor:one");
        ggml_set_f32_1d(one, 0, 1.f);
        auto *zero = ggml_new_tensor_1d(run.ggml_ctx, GGML_TYPE_I32, 1);
        ggml_set_name(zero, "ggml_runner_build_in_tensor:zero_int");
        ggml_set_i32_1d(zero, 0, 0);
        run.set_backend_tensor_data = [](ggml_tensor *t, const void *p) {
            memcpy(t->data, p, ggml_nbytes(t));
        };
    }

    void init(GGMLBlock &model) {
        model.init(run.ggml_ctx);
        std::map<std::string, ggml_tensor *> params;
        model.get_param_tensors(params);
        std::uniform_real_distribution<float> random(-0.17f, 0.17f);
        for (auto &entry : params) {
            auto *t = entry.second;
            const bool norm = entry.first.find("norm") != std::string::npos &&
                              entry.first.find("weight") != std::string::npos && ggml_is_vector(t);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                ggml_set_f32_1d(t, i, (norm ? 1.f : 0.f) + random(weights));
            }
        }
    }

    ggml_tensor *input(int a, int b = 1, int c = 1, int d = 1) {
        auto *t = ggml_new_tensor_4d(run.ggml_ctx, GGML_TYPE_F32, a, b, c, d);
        for (int i = 0; i < ggml_nelements(t); ++i)
            ggml_set_f32_1d(t, i, .3f * std::sin(.19f * (i + 1)));
        return t;
    }

    ggml_tensor *rope(int tokens, int offset = 0) {
        constexpr int head = 16;
        auto *t = input(2, 2, head / 2, tokens);
        for (int i = 0; i < ggml_nelements(t); i += 4) {
            const float angle = .013f * (i / (head * 2) + offset + 1) * ((i / 4) % (head / 2) + 1);
            for (int j = 0; j < 4; ++j) {
                const float value = j == 1 ? -std::sin(angle) : j == 2 ? std::sin(angle) : std::cos(angle);
                ggml_set_f32_1d(t, i + j, value);
            }
        }
        return t;
    }

    std::vector<float> compute(ggml_tensor *y) {
        ggml_build_forward_expand(run.graph, y);
        if (ggml_backend_graph_compute(run.backend, run.graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("native CPU graph execution failed");
        studio_media::record(run.graph);
        std::vector<float> out(ggml_nelements(y));
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = ggml_get_f32_1d(y, static_cast<int>(i));
            if (!std::isfinite(out[i]))
                throw std::runtime_error("non-finite graph output");
        }
        return out;
    }
};

std::vector<float> evaluate(const std::string &family) {
    Fixture f;
    if (family == "qwen_image") {
        Qwen::QwenImageConfig c;
        c.num_layers = depth;
        c.in_channels = 8;
        c.out_channels = 2;
        c.num_attention_heads = 2;
        c.attention_head_dim = 16;
        c.joint_attention_dim = 12;
        Qwen::QwenImageModel m(c);
        f.init(m);
        return f.compute(
            m.forward_orig(&f.run, f.input(8, 4), f.input(1), nullptr, f.input(12, 2), f.rope(6)));
    }
    if (family == "qwen_image_2_1") {
        Qwen::QwenImage21Config c;
        c.num_layers = depth;
        c.in_channels = 8;
        c.out_channels = 8;
        c.hidden_size = 32;
        c.head_dim = 16;
        c.context_dim = 12;
        c.intermediate_size = 48;
        Qwen::QwenImage21Model m(c);
        f.init(m);
        auto layout = Qwen::QwenImage21Layout::build(2, {}, {{2, 2}});
        std::vector<ggml_tensor *> masks;
        for (const auto &segment : layout.segments) {
            ggml_tensor *mask = nullptr;
            if (segment.image_index < 0) {
                mask = f.input(segment.end, segment.end - segment.start);
                for (int q = 0; q < mask->ne[1]; ++q)
                    for (int k = 0; k < mask->ne[0]; ++k)
                        ggml_set_f32_1d(mask, q * mask->ne[0] + k,
                                        k <= segment.start + q ? 0.f : -INFINITY);
            }
            masks.push_back(mask);
        }
        std::map<std::string, ggml_tensor *> pending, retained;
        f.run.cache_tensor = [&](const std::string &name, ggml_tensor *value) {
            pending.emplace(name, value);
            f.run.expand_graph(value);
        };
        Qwen::QwenImage21PrefixCache prefix;
        prefix.mode = Qwen::QwenImage21PrefixCache::Mode::STORE;
        prefix.prefix_length = layout.prefix_length;
        prefix.name = "tiny";
        auto *x = f.input(2, 2, 8);
        auto *step = f.input(1);
        auto *context = f.input(12, 2);
        auto full = f.compute(m.forward(&f.run, x, step, context, {}, f.rope(6), layout, masks, prefix));
        if (pending.size() != size_t(2 * studio_media::window(depth).size()))
            throw std::runtime_error("shared physical layers aliased their logical prefix K/V");
        for (const auto &entry : pending) {
            auto *leaf = ggml_dup_tensor(f.run.ggml_ctx, entry.second);
            memcpy(leaf->data, entry.second->data, ggml_nbytes(leaf));
            retained.emplace(entry.first, leaf);
        }
        f.run.graph = ggml_new_graph_custom(f.run.ggml_ctx, 16384, false);
        f.run.get_cache_tensor = [&](const std::string &name) { return retained.at(name); };
        prefix.mode = Qwen::QwenImage21PrefixCache::Mode::REUSE;
        auto reuse =
            f.compute(m.forward(&f.run, x, step, context, {}, f.rope(4, 2), layout, masks, prefix));
        if (full.size() != reuse.size())
            throw std::runtime_error("prefix reuse changed tensor shape");
        float maximum = 0.f;
        for (size_t i = 0; i < full.size(); ++i)
            maximum = std::max(maximum, std::fabs(full[i] - reuse[i]));
        if (maximum > 2e-4f)
            throw std::runtime_error("prefix cache/full mismatch: " + std::to_string(maximum));
        return full;
    }
    if (family == "z_image") {
        ZImage::ZImageConfig c;
        c.num_layers = depth;
        c.num_refiner_layers = 1;
        c.in_channels = 2;
        c.out_channels = 2;
        c.hidden_size = 256;
        c.head_dim = 16;
        c.num_heads = 16;
        c.num_kv_heads = 16;
        c.multiple_of = 16;
        c.cap_feat_dim = 12;
        ZImage::ZImageModel m(c);
        f.init(m);
        return f.compute(m.forward_core(&f.run, f.input(8, 4), f.input(1), f.input(12, 2), f.rope(64), {}));
    }
    if (family == "wan") {
        WAN::WanConfig c;
        c.num_layers = depth;
        c.dim = 32;
        c.ffn_dim = 48;
        c.freq_dim = 16;
        c.text_dim = 12;
        c.text_len = 2;
        c.num_heads = 2;
        c.in_dim = 2;
        c.out_dim = 2;
        WAN::Wan m(c);
        f.init(m);
        return f.compute(
            m.forward_orig(&f.run, f.input(4, 4, 1, 2), f.input(1), f.input(12, 2), f.rope(4)));
    }
    throw std::runtime_error("unknown denoiser family");
}

} // namespace

int main(int argc, char **argv) {
    if (std::getenv("GITHUB_ACTIONS"))
        return 77;
    if (argc != 3)
        return 2;
    const std::string family = argv[1], receipt = argv[2];
    std::filesystem::remove(receipt);
    studio_media::config() = {1, receipt};
    auto original = evaluate(family);
    if (std::filesystem::exists(receipt))
        throw std::runtime_error("B=1 incorrectly recorded recurrence");
    studio_media::config().passes = 3;
    auto recurrent = evaluate(family);
    if (original.size() != recurrent.size() || original.empty())
        throw std::runtime_error("output shape changed");
    float delta = 0;
    for (size_t i = 0; i < original.size(); ++i)
        delta = std::max(delta, std::fabs(recurrent[i] - original[i]));
    if (delta < 1e-7f)
        throw std::runtime_error("recurrent graph had ordinary outputs");
    std::ifstream stream(receipt);
    std::string arch;
    int physical = 0, start = 0, width = 0, passes = 0;
    if (!(stream >> arch >> physical >> start >> width >> passes) || arch != family || physical != depth ||
        start != 3 || width != 2 || passes != 3)
        throw std::runtime_error("invalid neural execution receipt");
    studio_media::config().passes = 1;
    if (original != evaluate(family))
        throw std::runtime_error("B=1 output changed after recurrent invocation");
    std::cout << family << " depth=" << physical << " window=" << start << "+" << width
              << " passes=" << passes << " values=" << original.size() << " max_delta=" << delta
              << std::endl;
}
