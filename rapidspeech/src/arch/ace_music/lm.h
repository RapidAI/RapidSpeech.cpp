#pragma once

// Flash's Qwen3.5 loop, adapted from ACE-Music/ACE-Music-V1-Flash
// src/cpp/llama.patch (Apache-2.0). Uses RapidSpeech ggml directly.
#include "dit.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>

namespace ace_music
{
constexpr int music_start = 248077;
constexpr int music_count = 32768;
constexpr int end_text = 248044;
constexpr int end_message = 248046;
constexpr int end_plan = 248069;

class LanguageModel
{
public:
    explicit LanguageModel(const ModelFile &file, int capacity)
        : weights_(file), sched_(file.sched), capacity_(capacity),
          cache_ctx_(ggml_init({ggml_tensor_overhead() * 80, nullptr, true}), ggml_free),
          arena_(ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false))
    {
        if (!cache_ctx_)
            throw std::bad_alloc();
        load_tower(file, weights_, &tower_, "lm");
        embed_ = weights_.get("lm.embed");
        projection_ = weights_.get("lm.projection");
        scale_ = weights_.get("lm.scale");
        decay_ = weights_.get("lm.decay");
        initial_ = weights_.get("lm.initial");
        epsilon_ = file.real("lm.ortho_eps");
        if (capacity > initial_->ne[1] || embed_->ne[1] != music_start + music_count ||
            embed_->ne[0] != tower_.hidden || !(epsilon_ > 0)) {
            throw std::runtime_error("ACE prompt exceeds context or invalid LM weights");
        }
        weights_.upload();

        // Layers 8..15 run twice. Their weights are tied, their histories are independent.
        for (int i = 0; i < 32; ++i) {
            auto &entry = cache_[i];
            if ((i + 1) % 4 == 0) {
                entry.key = ggml_new_tensor_3d(cache_ctx_.get(), GGML_TYPE_F16, 256, 2, capacity);
                entry.value = ggml_dup_tensor(cache_ctx_.get(), entry.key);
            } else {
                entry.conv = ggml_new_tensor_2d(cache_ctx_.get(), GGML_TYPE_F32, 6144, 3);
                entry.state = ggml_new_tensor_4d(cache_ctx_.get(), GGML_TYPE_F32, 128, 128, 16, 1);
            }
        }
        cache_buffer_.reset(ggml_backend_alloc_ctx_tensors(cache_ctx_.get(), file.backend));
        if (!cache_buffer_)
            throw std::runtime_error("Cannot allocate ACE language model cache");
        reset();
    }

    void reset()
    {
        past_ = 0;
        ggml_backend_buffer_clear(cache_buffer_.get(), 0);
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, bool music)
    {
        if (ids.empty() || ids.size() > size_t(capacity_ - past_)) {
            throw std::runtime_error("Invalid ACE language model input length");
        }
        // Bound prefill scratch for long lyrics.
        std::vector<float> logits;
        for (size_t i = 0; i < ids.size(); i += 256) {
            int n = std::min<size_t>(256, ids.size() - i);
            logits = batch(ids.data() + i, n, music);
        }
        return logits;
    }

private:
    std::vector<float> batch(const int32_t *ids, int n, bool music)
    {
        ggml_backend_sched_reset(sched_);
        Context context(ggml_init({arena_.size(), arena_.data(), true}), ggml_free);
        auto *ctx = context.get();
        auto *graph = ggml_new_graph_custom(ctx, 8192, false);
        auto *tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto *positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto *mask = n > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, past_ + n, n) : nullptr;
        ggml_set_input(tokens);
        ggml_set_input(positions);
        if (mask)
            ggml_set_input(mask);

        auto *x = ggml_get_rows(ctx, embed_, tokens);
        ggml_tensor *write = nullptr;
        Dit ops{};
        for (int i = 0; i < 32; ++i) {
            if (i == 8 || i == 16) {
                if (i == 8) {
                    write = ggml_mul(ctx, ggml_mul_mat(ctx, projection_, x), scale_);
                    x = ggml_get_rows(ctx, initial_, positions);
                }
                auto *retained = ggml_mul(ctx, x, decay_);
                auto *dot = ggml_sum_rows(ctx, ggml_mul(ctx, retained, write));
                auto *norm = ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, write)), 1, epsilon_);
                auto *parallel = ggml_mul(ctx, write, ggml_div(ctx, dot, norm));
                x = ggml_add(ctx, ggml_sub(ctx, retained, parallel), write);
            }

            auto &cache = cache_[i];
            cache.graph = graph;
            cache.past = past_;
            const auto &layer = tower_.layers[i < 16 ? i : i - 8];
            auto *h = dit_norm(ctx, x, layer.norm1, tower_.eps);
            auto *update = layer.q ? dit_attention(ctx, &ops, tower_, layer, h, positions, mask, nullptr, &cache)
                                   : dit_gdn(ctx, &ops, tower_, layer, h, nullptr, &cache);
            x = ggml_add(ctx, x, update);
            h = dit_norm(ctx, x, layer.norm2, tower_.eps);
            auto *inner = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, layer.gate, h), ggml_mul_mat(ctx, layer.up, h));
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.down, inner));
        }

        x = ggml_view_1d(ctx, x, tower_.hidden, (n - 1) * x->nb[1]);
        x = dit_norm(ctx, x, tower_.norm, tower_.eps);
        // Include the stop IDs alongside the music vocabulary.
        int first = music ? end_text : 0;
        int count = music ? music_start + music_count - first : music_start;
        auto *head = ggml_view_2d(ctx, embed_, tower_.hidden, count, embed_->nb[1], first * embed_->nb[1]);
        auto *out = ggml_mul_mat(ctx, head, x);
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        if (!ggml_backend_sched_alloc_graph(sched_, graph)) {
            throw std::runtime_error("Cannot allocate ACE LM graph");
        }
        std::vector<int32_t> order(n);
        std::iota(order.begin(), order.end(), past_);
        ggml_backend_tensor_set(tokens, ids, 0, ggml_nbytes(tokens));
        ggml_backend_tensor_set(positions, order.data(), 0, ggml_nbytes(positions));
        if (mask) {
            std::vector<ggml_fp16_t> causal(ggml_nelements(mask), ggml_fp32_to_fp16(0));
            for (int i = 0; i < n; ++i) {
                auto row_end = causal.begin() + (i + 1) * (past_ + n);
                std::fill(row_end - (n - 1 - i), row_end, ggml_fp32_to_fp16(-INFINITY));
            }
            ggml_backend_tensor_set(mask, causal.data(), 0, ggml_nbytes(mask));
        }
        compute(sched_, graph);
        std::vector<float> logits(count);
        ggml_backend_tensor_get(out, logits.data(), 0, ggml_nbytes(out));
        ggml_backend_sched_reset(sched_);
        past_ += n;
        return logits;
    }

    Weights weights_;
    ggml_backend_sched_t sched_;
    int capacity_, past_ = 0;
    Context cache_ctx_;
    Buffer cache_buffer_{nullptr, ggml_backend_buffer_free};
    std::array<LayerCache, 32> cache_{};
    std::vector<uint8_t> arena_;
    DitTower tower_{};
    ggml_tensor *embed_, *projection_, *scale_, *decay_, *initial_;
    float epsilon_;
};

static int sample(std::vector<float> &logits, std::mt19937 &rng, float temperature, int top_k, float top_p,
                  const std::vector<int32_t> *codes = nullptr, float penalty = 1)
{
    if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("Non-finite ACE language model logits");
    }
    std::vector<int> ids;
    int offset = codes ? end_text : 0;
    if (codes) {
        if (codes->size() >= 2)
            ids = {0, end_message - offset};
        for (size_t i = codes->size() > 50 ? codes->size() - 50 : 0; i < codes->size(); ++i) {
            auto &v = logits[music_start - offset + (*codes)[i]];
            v = v < 0 ? v * penalty : v / penalty;
        }
    }
    for (int i = codes ? music_start - offset : 0; i < int(logits.size()); ++i)
        ids.push_back(i);
    int k = top_k > 0 ? std::min(top_k, int(ids.size())) : int(ids.size());
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::vector<double> weights(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        weights[i] = std::exp((logits[ids[i]] - logits[ids.front()]) / temperature);
        sum += weights[i];
    }
    double mass = 0;
    for (int i = 0; i < k; ++i) {
        mass += weights[i];
        if (mass >= top_p * sum) {
            weights.resize(i + 1);
            break;
        }
    }
    return ids[std::discrete_distribution<int>(weights.begin(), weights.end())(rng)] + offset;
}
} // namespace ace_music
