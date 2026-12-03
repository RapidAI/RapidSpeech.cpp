#include "audio_jev.h"

#include "frontend/tiktoken_bpe.h"
#include "frontend/whisper_mel.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rs {
namespace {

constexpr size_t graph_size = 4096;
constexpr int mel_bins = 128;
constexpr int fft_bins = 201;
constexpr int hop_samples = 160;
constexpr int audio_stride = 16;

using Tensor = ggml_tensor;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

struct TransformerConfig
{
    int width;
    int ffn;
    int heads;
    int kv_heads;
    int head_dim;
    int rotary_dim;
    float eps;
    float theta;
};

struct AttentionWeights
{
    Tensor *q, *k, *v, *out, *q_norm, *k_norm;
};

struct LinearAttentionWeights
{
    Tensor *qkv, *z, *alpha, *beta, *conv, *dt, *a_log, *norm, *out;
};

struct LayerWeights
{
    Tensor *input_norm, *post_norm, *gate, *up, *down;
    AttentionWeights attention{};
    LinearAttentionWeights linear{};
};

struct LayerCache
{
    Tensor *keys = nullptr;
    Tensor *values = nullptr;
    Tensor *convolution = nullptr;
    Tensor *recurrent = nullptr;
};

struct Linear
{
    Tensor *weight, *bias;
};

Context new_context(size_t size, bool graph = false)
{
    size_t bytes = size * ggml_tensor_overhead();
    if (graph) bytes += ggml_graph_overhead_custom(size, false);
    Context ctx(ggml_init({bytes, nullptr, true}), ggml_free);
    if (!ctx) throw std::runtime_error("Unable to allocate Jev tensor metadata");
    return ctx;
}

class Graph
{
public:
    explicit Graph(ggml_backend_sched_t scheduler)
        : ctx_(new_context(graph_size, true)), scheduler_(scheduler),
          graph_(ggml_new_graph_custom(ctx_.get(), graph_size, false))
    {
    }

    ~Graph()
    {
        ggml_backend_sched_reset(scheduler_);
    }

    ggml_context *context() const
    {
        return ctx_.get();
    }

    void run(Tensor *output, const std::vector<Tensor *> &updates)
    {
        ggml_set_output(output);
        ggml_build_forward_expand(graph_, output);
        for (auto *update : updates) ggml_build_forward_expand(graph_, update);
        if (!ggml_backend_sched_alloc_graph(scheduler_, graph_)) {
            throw std::runtime_error("Unable to allocate the Jev inference graph");
        }
        for (const auto &input : inputs) {
            ggml_backend_tensor_set(input.first, input.second, 0, ggml_nbytes(input.first));
        }
        if (ggml_backend_sched_graph_compute(scheduler_, graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Jev graph computation failed");
        }
    }

    std::vector<std::pair<Tensor *, const void *>> inputs;

private:
    Context ctx_;
    ggml_backend_sched_t scheduler_;
    ggml_cgraph *graph_;
};

int read_int(gguf_context *gguf, const std::string &key)
{
    const auto id = gguf_find_key(gguf, key.c_str());
    if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_UINT32 ||
        gguf_get_val_u32(gguf, id) == 0 || gguf_get_val_u32(gguf, id) > 1000000) {
        throw std::runtime_error("Invalid Jev GGUF field " + key);
    }
    return static_cast<int>(gguf_get_val_u32(gguf, id));
}

float read_float(gguf_context *gguf, const std::string &key)
{
    const auto id = gguf_find_key(gguf, key.c_str());
    if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_FLOAT32) {
        throw std::runtime_error("Invalid Jev GGUF field " + key);
    }
    const float value = gguf_get_val_f32(gguf, id);
    if (!(value > 0) || !std::isfinite(value)) {
        throw std::runtime_error("Invalid Jev GGUF field " + key);
    }
    return value;
}

Tensor *rms(ggml_context *ctx, Tensor *x, Tensor *weight, float eps, bool offset = false)
{
    if (offset) weight = ggml_scale_bias(ctx, weight, 1.0f, 1.0f);
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}

Tensor *project(ggml_context *ctx, const Linear &weights, Tensor *x)
{
    return ggml_add(ctx, ggml_mul_mat(ctx, weights.weight, x), weights.bias);
}

Tensor *conv_stride_two(ggml_context *ctx, const Linear &weights, Tensor *x)
{
    auto *columns = ggml_im2col(ctx, weights.weight, x, 2, 0, 1, 0, 1, 0, false, GGML_TYPE_F16);
    auto *matrix = ggml_reshape_2d(ctx, weights.weight, weights.weight->ne[0] * weights.weight->ne[1],
                                  weights.weight->ne[2]);
    return ggml_gelu_erf(ctx, project(ctx, {matrix, weights.bias}, columns));
}

Tensor *scaled_attention(ggml_context *ctx, Tensor *q, Tensor *k, Tensor *v, Tensor *mask)
{
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    auto *scores = ggml_mul_mat(ctx, k, q);
    auto *probabilities = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(float(q->ne[0])), 0);
    auto *out = ggml_permute(ctx, ggml_mul_mat(ctx, v, probabilities), 0, 2, 1, 3);
    return ggml_cont_2d(ctx, out, q->ne[0] * q->ne[2], q->ne[1]);
}

Tensor *full_attention(ggml_context *ctx, const TransformerConfig &config,
                       const AttentionWeights &weights, Tensor *x, Tensor *positions,
                       Tensor *mask, const LayerCache *cache, int past, std::vector<Tensor *> &updates)
{
    const auto tokens = x->ne[1];
    const int dim = config.head_dim;
    const bool gated = cache != nullptr;
    auto *q = ggml_mul_mat(ctx, weights.q, x);
    Tensor *gate = nullptr;
    if (gated) {
        // Qwen3.5 packs [query, gate] per head in the Q projection.
        const auto stride = 2 * dim * sizeof(float);
        gate = ggml_cont(ctx, ggml_view_3d(ctx, q, dim, config.heads, tokens, stride, q->nb[1],
                                            dim * sizeof(float)));
        gate = ggml_reshape_2d(ctx, gate, dim * config.heads, tokens);
        q = ggml_cont(ctx, ggml_view_3d(ctx, q, dim, config.heads, tokens, stride, q->nb[1], 0));
    } else {
        q = ggml_reshape_3d(ctx, q, dim, config.heads, tokens);
    }
    auto *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weights.k, x), dim, config.kv_heads, tokens);
    auto *v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weights.v, x), dim, config.kv_heads, tokens);
    q = rms(ctx, q, weights.q_norm, config.eps, gated);
    k = rms(ctx, k, weights.k_norm, config.eps, gated);
    // All three Qwen3.5 mRoPE position axes coincide for Jev's 1D prompt.
    q = ggml_rope_ext(ctx, q, positions, nullptr, config.rotary_dim, GGML_ROPE_TYPE_NEOX,
                     0, config.theta, 1, 0, 1, 0, 0);
    k = ggml_rope_ext(ctx, k, positions, nullptr, config.rotary_dim, GGML_ROPE_TYPE_NEOX,
                     0, config.theta, 1, 0, 1, 0, 0);

    if (cache && cache->keys) {
        const auto stride = cache->keys->nb[2];
        auto *key_slot = ggml_view_3d(ctx, cache->keys, dim, config.kv_heads, tokens,
                                     cache->keys->nb[1], stride, past * stride);
        auto *value_slot = ggml_view_3d(ctx, cache->values, dim, config.kv_heads, tokens,
                                       cache->values->nb[1], stride, past * stride);
        updates.push_back(ggml_cpy(ctx, k, key_slot));
        updates.push_back(ggml_cpy(ctx, v, value_slot));
        if (past) {
            auto *old_k = ggml_view_3d(ctx, cache->keys, dim, config.kv_heads, past,
                                       cache->keys->nb[1], stride, 0);
            auto *old_v = ggml_view_3d(ctx, cache->values, dim, config.kv_heads, past,
                                       cache->values->nb[1], stride, 0);
            k = ggml_concat(ctx, old_k, k, 2);
            v = ggml_concat(ctx, old_v, v, 2);
        }
    }

    auto *out = scaled_attention(ctx, q, k, v, mask);
    if (gate) out = ggml_mul(ctx, out, ggml_sigmoid(ctx, gate));
    return ggml_mul_mat(ctx, weights.out, out);
}

} // namespace

struct JevSequence::Impl
{
    const void *model = nullptr;
    Context context{nullptr, ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    std::vector<LayerCache> layers;
    int position = 0;
    bool failed = false;
};

struct JevModel::Impl
{
    Backend cpu{nullptr, ggml_backend_free};
    Backend gpu{nullptr, ggml_backend_free};
    Context weights{nullptr, ggml_free};
    Buffer weight_buffer{nullptr, ggml_backend_buffer_free};
    Scheduler scheduler{nullptr, ggml_backend_sched_free};
    rstk::TiktokenTokenizer tokenizer;
    std::unique_ptr<WhisperMelExtractor> mel;

    TransformerConfig audio_config{}, text_config{};
    int audio_block = 0;
    int audio_window = 0;
    int adaptor_stride = 0;
    int linear_head_dim = 0;
    int linear_heads = 0;
    int linear_kernel = 0;
    std::vector<LayerWeights> audio_layers, text_layers;
    Linear conv1{}, conv2{}, adaptor1{}, adaptor2{};
    Tensor *audio_norm = nullptr;
    Tensor *embedding = nullptr;
    Tensor *text_norm = nullptr;
    std::array<Linear, 3> heads{};

    ggml_backend_t primary() const
    {
        return gpu ? gpu.get() : cpu.get();
    }

    // Matrix weights are consumed by MUL_MAT or GET_ROWS in their stored
    // format. Convolutions and other parameter tensors require exact types.
    Tensor *tensor(const std::string &name, std::initializer_list<int> shape,
                   ggml_type exact_type = GGML_TYPE_COUNT) const
    {
        auto *result = ggml_get_tensor(weights.get(), name.c_str());
        if (!result || ggml_n_dims(result) > static_cast<int>(shape.size()) ||
            !std::equal(shape.begin(), shape.end(), result->ne)) {
            throw std::runtime_error("Missing or incompatible Jev tensor " + name);
        }
        const auto type = result->type;
        const bool supported = exact_type == GGML_TYPE_COUNT
            ? (type == GGML_TYPE_F16 || type == GGML_TYPE_F32 ||
               (ggml_is_quantized(type) && ggml_get_type_traits(type)->to_float &&
                ggml_get_type_traits_cpu(type)->vec_dot))
            : type == exact_type;
        if (!supported) {
            throw std::runtime_error("Unsupported Jev tensor type for " + name + ": " + ggml_type_name(type));
        }
        return result;
    }

    LayerWeights layer(const std::string &prefix, const TransformerConfig &config, bool gated, bool linear) const;
    Tensor *linear_attention(ggml_context *ctx, const LinearAttentionWeights &w, Tensor *x,
                             const LayerCache &cache, std::vector<Tensor *> &updates) const;
    int extract_mel(const std::vector<float> &pcm, std::vector<float> &features) const;
    std::vector<float> encode_window(const std::vector<float> &features, int total, int first,
                                     int frames, int padded_frames);
};

LayerWeights JevModel::Impl::layer(const std::string &prefix, const TransformerConfig &c,
                                   bool gated, bool linear) const
{
    LayerWeights weights{
        tensor(prefix + "input_layernorm.weight", {c.width}, GGML_TYPE_F32),
        tensor(prefix + "post_attention_layernorm.weight", {c.width}, GGML_TYPE_F32),
        tensor(prefix + "mlp.gate_proj.weight", {c.width, c.ffn}),
        tensor(prefix + "mlp.up_proj.weight", {c.width, c.ffn}),
        tensor(prefix + "mlp.down_proj.weight", {c.ffn, c.width})
    };
    if (linear) {
        const auto name = prefix + "linear_attn.";
        const int channels = linear_head_dim * linear_heads;
        weights.linear = {
            tensor(name + "in_proj_qkv.weight", {c.width, 3 * channels}),
            tensor(name + "in_proj_z.weight", {c.width, channels}),
            tensor(name + "in_proj_a.weight", {c.width, linear_heads}),
            tensor(name + "in_proj_b.weight", {c.width, linear_heads}),
            tensor(name + "conv1d.weight", {linear_kernel, 3 * channels}, GGML_TYPE_F32),
            tensor(name + "dt_bias", {linear_heads}, GGML_TYPE_F32),
            tensor(name + "A_log", {linear_heads}, GGML_TYPE_F32),
            tensor(name + "norm.weight", {linear_head_dim}, GGML_TYPE_F32),
            tensor(name + "out_proj.weight", {channels, c.width})
        };
    } else {
        const auto name = prefix + "self_attn.";
        const int q = c.head_dim * c.heads;
        const int kv = c.head_dim * c.kv_heads;
        weights.attention = {
            tensor(name + "q_proj.weight", {c.width, gated ? 2 * q : q}),
            tensor(name + "k_proj.weight", {c.width, kv}),
            tensor(name + "v_proj.weight", {c.width, kv}),
            tensor(name + "o_proj.weight", {q, c.width}),
            tensor(name + "q_norm.weight", {c.head_dim}, GGML_TYPE_F32),
            tensor(name + "k_norm.weight", {c.head_dim}, GGML_TYPE_F32)
        };
    }
    return weights;
}

Tensor *JevModel::Impl::linear_attention(ggml_context *ctx, const LinearAttentionWeights &w, Tensor *x,
                                        const LayerCache &cache, std::vector<Tensor *> &updates) const
{
    const int dim = linear_head_dim;
    const int channels = dim * linear_heads;
    const auto tokens = x->ne[1];
    const int history = linear_kernel - 1;
    auto *qkv = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, w.qkv, x)));
    auto *conv_input = ggml_concat(ctx, cache.convolution, qkv, 0);
    auto *tail = ggml_view_2d(ctx, conv_input, history, 3 * channels, conv_input->nb[1],
                              tokens * sizeof(float));
    updates.push_back(ggml_cpy(ctx, tail, cache.convolution));
    auto *conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_input, w.conv));

    auto view_heads = [&](int index) {
        return ggml_view_3d(ctx, conv, dim, linear_heads, tokens, dim * sizeof(float), conv->nb[1],
                             index * channels * sizeof(float));
    };
    auto l2_norm = [&](Tensor *value) {
        // The HF kernel computes sqrt(sum(x²) + eps), including for near-zero rows.
        auto *squares = ggml_sum_rows(ctx, ggml_sqr(ctx, value));
        return ggml_div(ctx, value, ggml_sqrt(ctx, ggml_scale_bias(ctx, squares, 1, 1e-6f)));
    };
    auto *q = l2_norm(view_heads(0));
    auto *k = l2_norm(view_heads(1));
    auto *v = view_heads(2);
    auto *alpha = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w.alpha, x), w.dt));
    auto *decay = ggml_mul(ctx, alpha, ggml_scale(ctx, ggml_exp(ctx, w.a_log), -1));
    auto *beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.beta, x));
    decay = ggml_reshape_3d(ctx, decay, 1, linear_heads, tokens);
    beta = ggml_reshape_3d(ctx, beta, 1, linear_heads, tokens);

    auto *result = ggml_gated_delta_net_ext(ctx, q, k, v, decay, beta, cache.recurrent,
                                          nullptr, nullptr, nullptr, nullptr, false);
    auto *state = ggml_view_3d(ctx, result, dim, dim, linear_heads,
                              cache.recurrent->nb[1], cache.recurrent->nb[2], tokens * result->nb[1]);
    updates.push_back(ggml_cpy(ctx, state, cache.recurrent));
    auto *out = ggml_view_2d(ctx, result, dim, linear_heads * tokens, dim * sizeof(float), 0);
    auto *z = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, w.z, x), dim, linear_heads * tokens);
    out = ggml_mul(ctx, rms(ctx, out, w.norm, text_config.eps), ggml_silu(ctx, z));
    return ggml_mul_mat(ctx, w.out, ggml_reshape_2d(ctx, out, channels, tokens));
}

namespace {

Tensor *feed_forward(ggml_context *ctx, const LayerWeights &w, Tensor *residual, float eps, bool offset)
{
    auto *x = rms(ctx, residual, w.post_norm, eps, offset);
    auto *gate = ggml_silu(ctx, ggml_mul_mat(ctx, w.gate, x));
    auto *up = ggml_mul_mat(ctx, w.up, x);
    return ggml_add(ctx, residual, ggml_mul_mat(ctx, w.down, ggml_mul(ctx, gate, up)));
}

std::vector<ggml_fp16_t> make_mask(int keys, int tokens, int past, int block)
{
    std::vector<ggml_fp16_t> mask(static_cast<size_t>(keys) * tokens, 0);
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    for (int token = 0; token < tokens; ++token) {
        const int allowed = std::min(keys, ((past + token) / block + 1) * block);
        std::fill(mask.begin() + static_cast<size_t>(token) * keys + allowed,
                  mask.begin() + static_cast<size_t>(token + 1) * keys, masked);
    }
    return mask;
}

} // namespace

std::vector<float> JevModel::Impl::encode_window(const std::vector<float> &features, int total, int first,
                                                  int frames, int padded_frames)
{
    std::vector<float> window(static_cast<size_t>(mel_bins) * padded_frames);
    for (int bin = 0; bin < mel_bins; ++bin) {
        std::copy_n(features.data() + static_cast<size_t>(bin) * total + first, frames,
                    window.data() + static_cast<size_t>(bin) * padded_frames);
    }

    Graph graph(scheduler.get());
    auto *ctx = graph.context();
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, padded_frames, mel_bins);
    ggml_set_input(input);
    graph.inputs.emplace_back(input, window.data());
    auto *x = conv_stride_two(ctx, conv1, input);
    x = conv_stride_two(ctx, conv2, ggml_cont(ctx, ggml_transpose(ctx, x)));

    const int tokens = (frames + 3) / 4;
    if (x->ne[1] != tokens) {
        x = ggml_view_2d(ctx, x, x->ne[0], tokens, x->nb[1], 0);
    }
    std::vector<int32_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), 0);
    auto *position_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    ggml_set_input(position_tensor);
    graph.inputs.emplace_back(position_tensor, positions.data());
    auto mask = make_mask(tokens, tokens, 0, audio_block);
    auto *attention_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tokens, tokens);
    ggml_set_input(attention_mask);
    graph.inputs.emplace_back(attention_mask, mask.data());

    std::vector<Tensor *> updates;
    for (const auto &w : audio_layers) {
        auto *normalized = rms(ctx, x, w.input_norm, audio_config.eps);
        auto *attn = full_attention(ctx, audio_config, w.attention, normalized,
                                    position_tensor, attention_mask, nullptr, 0, updates);
        x = feed_forward(ctx, w, ggml_add(ctx, x, attn), audio_config.eps, false);
    }
    x = rms(ctx, x, audio_norm, audio_config.eps);
    const int output_tokens = (tokens + adaptor_stride - 1) / adaptor_stride;
    const int padding = output_tokens * adaptor_stride - tokens;
    if (padding) x = ggml_pad(ctx, x, 0, padding, 0, 0);
    x = ggml_reshape_2d(ctx, x, audio_config.width * adaptor_stride, output_tokens);
    x = project(ctx, adaptor2, ggml_relu(ctx, project(ctx, adaptor1, x)));
    graph.run(x, updates);
    std::vector<float> out(static_cast<size_t>(text_config.width) * output_tokens);
    ggml_backend_tensor_get(x, out.data(), 0, ggml_nbytes(x));
    if (!std::all_of(out.begin(), out.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Non-finite Jev audio embeddings");
    }
    return out;
}

JevModel::JevModel(const std::string &path, const std::string &backend, int threads)
    : impl_(std::make_unique<Impl>())
{
    auto &m = *impl_;
    ggml_context *metadata = nullptr;
    const Gguf gguf(gguf_init_from_file(path.c_str(), {true, &metadata}), gguf_free);
    m.weights.reset(metadata);
    if (!gguf || !m.weights) throw std::runtime_error("Unable to read Jev GGUF " + path);
    const auto arch = gguf_find_key(gguf.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(gguf.get(), arch) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(gguf.get(), arch)) != "audio_jev") {
        throw std::runtime_error("Expected a Qwen-Audio-3.1-Jev-Tiny GGUF");
    }

    auto audio_int = [&](const char *name) { return read_int(gguf.get(), std::string("audio_jev.audio.") + name); };
    auto text_int = [&](const char *name) { return read_int(gguf.get(), std::string("audio_jev.text.") + name); };
    m.audio_config = {
        audio_int("encoder_dim"), audio_int("intermediate_size"), audio_int("attention_heads"),
        audio_int("kv_heads"), audio_int("head_dim"), audio_int("head_dim"),
        read_float(gguf.get(), "audio_jev.audio.rms_norm_eps"), read_float(gguf.get(), "audio_jev.audio.rope_theta")
    };
    m.text_config = {
        text_int("hidden_size"), text_int("intermediate_size"), text_int("num_attention_heads"),
        text_int("num_key_value_heads"), text_int("head_dim"), text_int("rotary_dim"),
        read_float(gguf.get(), "audio_jev.text.rms_norm_eps"), read_float(gguf.get(), "audio_jev.text.rope_theta")
    };
    for (const auto &config : {m.audio_config, m.text_config}) {
        if (config.heads > 128 || config.head_dim > 512 || config.heads % config.kv_heads ||
            config.rotary_dim > config.head_dim || config.rotary_dim % 2) {
            throw std::runtime_error("Unsupported Jev attention dimensions");
        }
    }
    m.audio_block = audio_int("block_causal_size");
    m.audio_window = audio_int("window_size");
    m.adaptor_stride = audio_int("adaptor_downsample_rate");
    m.linear_head_dim = text_int("linear_key_head_dim");
    m.linear_heads = text_int("linear_num_key_heads");
    m.linear_kernel = text_int("linear_conv_kernel_dim");
    const int n_audio = audio_int("num_blocks");
    const int n_text = text_int("num_hidden_layers");
    if (audio_int("input_size") != mel_bins || m.adaptor_stride != 4 ||
        m.audio_window > 6000 || m.audio_block > m.audio_window ||
        m.linear_head_dim != 128 || m.linear_heads > 64 || m.linear_kernel < 2 ||
        m.linear_kernel > 16 || m.linear_head_dim != text_int("linear_value_head_dim") ||
        m.linear_heads != text_int("linear_num_value_heads") || n_audio > 8 || n_text > 32) {
        throw std::runtime_error("Unsupported Jev Tiny configuration");
    }

    m.tokenizer.pattern = rstk::TiktokenPattern::Qwen;
    m.tokenizer.nfc_normalize = true;
    m.tokenizer.key_prefix = "audio_jev.tokenizer.";
    if (!m.tokenizer.load_from_gguf(gguf.get()) || m.tokenizer.n_vocab > text_int("vocab_size")) {
        throw std::runtime_error("Unable to load the Jev tokenizer");
    }

    for (const char *marker : {"<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>",
                               "<decide>", "<decide_streaming>"}) {
        const auto ids = m.tokenizer.encode_with_specials(marker);
        if (ids.size() != 1 || ids.front() < m.tokenizer.special_base) {
            throw std::runtime_error(std::string("Missing Jev tokenizer marker ") + marker);
        }
    }

    ggml_backend_load_all();
    m.cpu.reset(ggml_backend_cpu_init());
    if (!m.cpu) throw std::runtime_error("Unable to initialize the ggml CPU backend");
    if (threads > 0) ggml_backend_cpu_set_n_threads(m.cpu.get(), threads);
    if (backend != "cpu") {
        auto *device = backend == "auto" ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
                                         : ggml_backend_dev_by_name(backend.c_str());
        if (!device && backend == "auto") device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (device) m.gpu.reset(ggml_backend_dev_init(device, nullptr));
        if (!m.gpu && backend != "auto") {
            throw std::runtime_error("Unable to initialize ggml backend " + backend);
        }
    }
    const auto count = gguf_get_n_tensors(gguf.get());
    const auto type_key = gguf_find_key(gguf.get(), "audio_jev.text.layer_types");
    if (type_key < 0 || gguf_get_kv_type(gguf.get(), type_key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf.get(), type_key) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(gguf.get(), type_key) != static_cast<size_t>(n_text)) {
        throw std::runtime_error("Invalid Jev decoder layer types");
    }
    const int channels = audio_int("conv_dim");
    const int adaptor = audio_int("adaptor_ffn_dim");
    const int hidden = m.text_config.width;
    const int encoded = m.audio_config.width;
    auto affine = [&](const std::string &name, std::initializer_list<int> shape, int out,
                      ggml_type exact_type = GGML_TYPE_COUNT) {
        return Linear{m.tensor(name + ".weight", shape, exact_type),
                      m.tensor(name + ".bias", {out}, GGML_TYPE_F32)};
    };
    m.conv1 = affine("audio_encoder.conv1.conv", {3, mel_bins, channels}, channels, GGML_TYPE_F16);
    m.conv2 = affine("audio_encoder.conv2.conv", {3, channels, encoded}, encoded, GGML_TYPE_F16);
    m.adaptor1 = affine("audio_adaptor.linear1", {encoded * m.adaptor_stride, adaptor}, adaptor);
    m.adaptor2 = affine("audio_adaptor.linear2", {adaptor, hidden}, hidden);
    m.audio_norm = m.tensor("audio_encoder.norm.weight", {encoded}, GGML_TYPE_F32);
    m.text_norm = m.tensor("language_model.norm.weight", {hidden}, GGML_TYPE_F32);
    m.embedding = m.tensor("language_model.embed_tokens.weight", {hidden, text_int("vocab_size")});
    m.heads = {affine("jev_decision_head.choice", {hidden, 64}, 64),
               affine("jev_decision_head.noul", {hidden, 1}, 1),
               affine("jev_decision_head.score", {hidden, 10}, 10)};
    auto *filters = m.tensor("mel_filters", {fft_bins, mel_bins}, GGML_TYPE_F32);
    for (int i = 0; i < n_audio; ++i) {
        m.audio_layers.push_back(m.layer("audio_encoder.layers." + std::to_string(i) + ".", m.audio_config,
                                         false, false));
    }
    for (int i = 0; i < n_text; ++i) {
        const std::string type = gguf_get_arr_str(gguf.get(), type_key, i);
        if (type != "full_attention" && type != "linear_attention") {
            throw std::runtime_error("Unsupported Jev decoder layer " + type);
        }
        m.text_layers.push_back(m.layer("language_model.layers." + std::to_string(i) + ".", m.text_config,
                                        true, type == "linear_attention"));
    }

    m.weight_buffer.reset(ggml_backend_alloc_ctx_tensors(m.weights.get(), m.primary()));
    if (!m.weight_buffer) throw std::runtime_error("Unable to allocate Jev weights");
    ggml_backend_buffer_set_usage(m.weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    std::vector<char> buffer(8 * 1024 * 1024);
    for (int64_t i = 0; i < count; ++i) {
        auto *weight = ggml_get_tensor(m.weights.get(), gguf_get_tensor_name(gguf.get(), i));
        file.seekg(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), i));
        for (size_t offset = 0, remaining = ggml_nbytes(weight); remaining;) {
            const auto size = std::min(remaining, buffer.size());
            if (!file.read(buffer.data(), size)) throw std::runtime_error("Truncated Jev weights " + path);
            ggml_backend_tensor_set(weight, buffer.data(), offset, size);
            offset += size;
            remaining -= size;
        }
    }
    std::vector<float> values(mel_bins * fft_bins);
    ggml_backend_tensor_get(filters, values.data(), 0, ggml_nbytes(filters));
    WhisperMelConfig mel_config;
    mel_config.chunk_size = 1;
    mel_config.periodic_window = true;
    mel_config.drop_last_frame = true;
    m.mel = std::make_unique<WhisperMelExtractor>(mel_config, std::move(values));

    ggml_backend_t backends[] = {m.primary(), m.cpu.get()};
    m.scheduler.reset(ggml_backend_sched_new(backends, nullptr, m.gpu ? 2 : 1, graph_size, false, true));
    if (!m.scheduler) throw std::runtime_error("Unable to initialize the Jev graph scheduler");
}

JevModel::~JevModel() = default;
JevSequence::JevSequence() : impl_(std::make_unique<Impl>()) {}
JevSequence::~JevSequence() = default;

std::vector<int32_t> JevModel::tokenize(const std::string &text) const
{
    return impl_->tokenizer.encode_with_specials(text);
}

size_t JevModel::audio_token_count(size_t samples) const
{
    const auto frames = samples / hop_samples;
    const auto window = static_cast<size_t>(impl_->audio_window);
    return frames / window * ((window + audio_stride - 1) / audio_stride) +
           (frames % window + audio_stride - 1) / audio_stride;
}

int JevModel::Impl::extract_mel(const std::vector<float> &pcm, std::vector<float> &features) const
{
    if (pcm.size() <= 200 || pcm.size() > static_cast<size_t>(max_tokens) * audio_stride * hop_samples ||
        !std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("Expected finite 16 kHz mono audio longer than 200 samples within the Jev context");
    }
    return mel->Compute(pcm, features);
}

std::vector<float> JevModel::encode_audio(const std::vector<float> &pcm)
{
    auto &m = *impl_;
    if (pcm.size() != chunk_samples) {
        throw std::invalid_argument("Jev streaming audio requires exactly 2560 samples per chunk");
    }
    std::vector<float> features;
    const int frames = m.extract_mel(pcm, features);
    return m.encode_window(features, frames, 0, frames, frames);
}

std::vector<std::vector<float>> JevModel::encode_clips(const std::vector<std::vector<float>> &clips)
{
    auto &m = *impl_;
    struct Window
    {
        size_t clip;
        int first, frames, padded_frames;
    };
    std::vector<Window> windows;
    std::vector<std::vector<float>> features(clips.size()), output(clips.size());
    std::vector<int> frame_counts(clips.size());
    for (size_t clip = 0; clip < clips.size(); ++clip) {
        const int total = m.extract_mel(clips[clip], features[clip]);
        frame_counts[clip] = total;
        for (int first = 0; first < total; first += m.audio_window) {
            const int frames = std::min(total - first, m.audio_window);
            windows.push_back({clip, first, frames, frames});
        }
    }

    // Match HF's window bins. Padding affects the two convolutions before
    // the encoder masks invalid frames, even when executing windows separately.
    std::vector<size_t> order(windows.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return windows[a].frames < windows[b].frames;
    });
    constexpr size_t max_windows_per_bin = 48;
    constexpr int bin_gap_frames = 200;
    for (size_t begin = 0; begin < order.size();) {
        size_t end = begin + 1;
        while (end < order.size() && end - begin < max_windows_per_bin &&
               windows[order[end]].frames - windows[order[end - 1]].frames <= bin_gap_frames) {
            ++end;
        }
        for (size_t i = begin; i < end; ++i) {
            windows[order[i]].padded_frames = windows[order[end - 1]].frames;
        }
        begin = end;
    }
    for (const auto &window : windows) {
        auto encoded = m.encode_window(features[window.clip], frame_counts[window.clip], window.first,
                                        window.frames, window.padded_frames);
        auto &clip = output[window.clip];
        clip.insert(clip.end(), encoded.begin(), encoded.end());
    }
    return output;
}

std::unique_ptr<JevSequence> JevModel::new_sequence()
{
    auto &m = *impl_;
    auto sequence = std::unique_ptr<JevSequence>(new JevSequence);
    auto &s = *sequence->impl_;
    s.model = &m;
    s.context = new_context(2 * m.text_layers.size());
    for (const auto &w : m.text_layers) {
        LayerCache cache;
        auto *ctx = s.context.get();
        if (w.linear.qkv) {
            const int dim = m.linear_head_dim;
            cache.convolution = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m.linear_kernel - 1,
                                                    3 * dim * m.linear_heads);
            cache.recurrent = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, dim, m.linear_heads);
        } else {
            cache.keys = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m.text_config.head_dim,
                                             m.text_config.kv_heads, max_tokens);
            cache.values = ggml_dup_tensor(ctx, cache.keys);
        }
        s.layers.push_back(cache);
    }
    s.buffer.reset(ggml_backend_alloc_ctx_tensors(s.context.get(), m.primary()));
    if (!s.buffer) throw std::runtime_error("Unable to allocate Jev sequence state");
    ggml_backend_buffer_clear(s.buffer.get(), 0);
    return sequence;
}

std::vector<float> JevModel::decode(JevSequence &sequence, const std::vector<int32_t> &tokens,
                                    const std::vector<JevAudioSpan> &audio, JevHead head, bool cache)
{
    auto &m = *impl_;
    auto &s = *sequence.impl_;
    if (s.model != &m || s.failed || tokens.empty() || tokens.size() > size_t(max_tokens - s.position) ||
        (!cache && s.position != 0)) {
        throw std::invalid_argument("Invalid Jev sequence or context length exceeded");
    }
    const int count = static_cast<int>(tokens.size());
    const int keys = count + s.position;
    const int width = m.text_config.width;
    const size_t head_index = static_cast<size_t>(head);
    if (head_index >= m.heads.size() || !std::all_of(tokens.begin(), tokens.end(), [&](int32_t id) {
            return id >= 0 && id < m.embedding->ne[1];
        })) {
        throw std::invalid_argument("Invalid Jev token or decision head");
    }

    Graph graph(m.scheduler.get());
    auto *ctx = graph.context();
    auto *input = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    ggml_set_input(input);
    graph.inputs.emplace_back(input, tokens.data());
    auto *x = ggml_get_rows(ctx, m.embedding, input);
    size_t last_end = 0;
    for (const auto &span : audio) {
        const size_t rows = span.embeddings.size() / width;
        if (!rows || span.embeddings.size() % width || span.token_offset < last_end ||
            span.token_offset > tokens.size() || rows > tokens.size() - span.token_offset) {
            throw std::invalid_argument("Invalid Jev audio embedding span");
        }
        auto *embedding = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        ggml_set_input(embedding);
        graph.inputs.emplace_back(embedding, span.embeddings.data());
        x = ggml_set_2d_inplace(ctx, x, embedding, x->nb[1], span.token_offset * x->nb[1]);
        last_end = span.token_offset + rows;
    }
    std::vector<int32_t> positions(count);
    std::iota(positions.begin(), positions.end(), s.position);
    auto *position_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    ggml_set_input(position_tensor);
    graph.inputs.emplace_back(position_tensor, positions.data());
    auto mask = make_mask(keys, count, s.position, 1);
    auto *attention_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, count);
    ggml_set_input(attention_mask);
    graph.inputs.emplace_back(attention_mask, mask.data());

    std::vector<Tensor *> updates;
    for (size_t i = 0; i < m.text_layers.size(); ++i) {
        const auto &w = m.text_layers[i];
        auto *normalized = rms(ctx, x, w.input_norm, m.text_config.eps, true);
        auto *attn = w.linear.qkv
            ? m.linear_attention(ctx, w.linear, normalized, s.layers[i], updates)
            : full_attention(ctx, m.text_config, w.attention, normalized, position_tensor,
                             attention_mask, &s.layers[i], s.position, updates);
        x = feed_forward(ctx, w, ggml_add(ctx, x, attn), m.text_config.eps, true);
    }
    x = ggml_view_2d(ctx, x, width, 1, x->nb[1], (count - 1) * x->nb[1]);
    x = project(ctx, m.heads[head_index], rms(ctx, x, m.text_norm, m.text_config.eps, true));
    s.failed = true;
    graph.run(x, cache ? updates : std::vector<Tensor *>{});
    std::vector<float> out(x->ne[0]);
    ggml_backend_tensor_get(x, out.data(), 0, ggml_nbytes(x));
    s.position = keys;
    s.failed = false;
    return out;
}

} // namespace rs
