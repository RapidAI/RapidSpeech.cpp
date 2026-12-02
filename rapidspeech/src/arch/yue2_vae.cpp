// YuE2 VAE Decoder implementation
// Oobleck architecture with SnakeBeta activation
// Reference: YuE2-Vae/modeling_vae.py (OobleckDecoder)

#include "yue2.h"
#include "utils/rs_log.h"
#include "ggml.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace yue2 {

// Decoder architecture (from modeling_vae.py):
// - Input conv: latent_dim(64) -> 2048, k=7, pad=3
// - 6 DecoderBlocks in REVERSE stride order [6,5,4,4,2,2]:
//     SnakeBeta(in) -> ConvTranspose1d(k=2*stride, stride, pad=ceil(stride/2))
//                   -> ResUnit(dilation=1) -> ResUnit(dilation=3) -> ResUnit(dilation=9)
//   Channels: 2048->1024->512->256->128->64->64
// - Final: SnakeBeta(64) -> Conv1d(64->2, k=7, pad=3, bias=False), no tanh
// - ResidualUnit: SnakeBeta -> Conv1d(k=7, dil, pad=3*dil) -> SnakeBeta -> Conv1d(k=1)
// - SnakeBeta: x + (1/(beta+1e-9)) * sin(alpha*x)^2
// - Weight norm: w = g * v / ||v||  (precomputed in Python converter into weight_v)

// Fold PyTorch weight_norm parametrization: w = g * v / ||v||
//
// PyTorch stores Conv1d weight [OC, IC, K] and ConvTranspose1d weight [IC, OC, K].
// weight_norm(dim=0) keeps g as [dim0, 1, 1] and normalizes v over all other dims,
// i.e. per channel along PyTorch dim 0. In the GGUF (written from the numpy array
// in C order with dims reversed on load), PyTorch dim 0 becomes ggml ne[2]; each
// channel slice is then a contiguous block of ne[1]*ne[0] elements.
//
// The fold runs in two passes over the destination context: create every tensor
// first (the context is no_alloc), let the caller allocate the whole context on
// the model backend, then fill. Writing straight into a tensor whose
// tensor->buffer is NULL works for the CPU backend but segfaults Metal:
// ggml_metal_get_buffer_id() reads buffer->context without a NULL check.
static struct ggml_tensor* create_folded_weight(
    struct ggml_context* out_ctx,
    struct ggml_tensor* v,
    const char* name)
{
    if (!v) {
        return nullptr;
    }

    struct ggml_tensor* out = ggml_new_tensor_3d(out_ctx, v->type, v->ne[0], v->ne[1], v->ne[2]);
    ggml_set_name(out, name);
    return out;
}

// Read a tensor that may live in a backend buffer (Metal/CUDA) or in a plain
// ggml context whose data pointer is a plain host allocation.
static void read_tensor_data(const struct ggml_tensor* t, void* dst, size_t nbytes)
{
    const struct ggml_backend_buffer* buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (buf) {
        ggml_backend_tensor_get(t, dst, 0, nbytes);
    } else {
        GGML_ASSERT(t->data != NULL);
        std::memcpy(dst, t->data, nbytes);
    }
}

static void write_tensor_data(struct ggml_tensor* t, const void* src, size_t nbytes)
{
    const struct ggml_backend_buffer* buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (buf) {
        ggml_backend_tensor_set(t, src, 0, nbytes);
    } else {
        GGML_ASSERT(t->data != NULL);
        std::memcpy(t->data, src, nbytes);
    }
}

static void fill_folded_weight(
    struct ggml_tensor* out,
    struct ggml_tensor* v,
    struct ggml_tensor* g)
{
    if (!out || !v) {
        return;
    }

    const int64_t c  = v->ne[2];             // PyTorch dim 0 (channels carrying the norm)
    const int64_t n  = v->ne[1] * v->ne[0];  // elements per channel slice
    GGML_ASSERT(g->ne[0] == 1 && g->ne[1] == 1 && g->ne[2] == c);

    const size_t total = (size_t)c * n;
    std::vector<float> vf(total);
    std::vector<float> gf(c);

    if (v->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(total);
        read_tensor_data(v, raw.data(), total * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < total; ++i) vf[i] = ggml_fp16_to_fp32(raw[i]);
    } else {
        read_tensor_data(v, vf.data(), total * sizeof(float));
    }

    if (g->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(c);
        read_tensor_data(g, raw.data(), c * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < c; ++i) gf[i] = ggml_fp16_to_fp32(raw[i]);
    } else {
        read_tensor_data(g, gf.data(), c * sizeof(float));
    }

    std::vector<float> of(total);
    for (int64_t ch = 0; ch < c; ++ch) {
        const float* vs = vf.data() + ch * n;
        float sum = 0.0f;
        for (int64_t j = 0; j < n; ++j) sum += vs[j] * vs[j];
        const float scale = gf[ch] / (sqrtf(sum) + 1e-12f);
        float* os = of.data() + ch * n;
        for (int64_t j = 0; j < n; ++j) os[j] = vs[j] * scale;
    }

    if (out->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(total);
        for (size_t i = 0; i < total; ++i) raw[i] = ggml_fp32_to_fp16(of[i]);
        write_tensor_data(out, raw.data(), total * sizeof(ggml_fp16_t));
    } else {
        write_tensor_data(out, of.data(), total * sizeof(float));
    }
}

// Load VAE weights
bool YuE2Model::LoadVAEWeights(struct ggml_context* weight_ctx)
{
    auto get_tensor = [weight_ctx](const char* name) -> ggml_tensor* {
        return ggml_get_tensor(weight_ctx, name);
    };

    // Check if VAE weights exist
    vae_wt_.in_conv_weight_v = get_tensor("vae.decoder.layers.0.weight_v");
    if (!vae_wt_.in_conv_weight_v) {
        RS_LOG_WARN("VAE decoder weights not found in GGUF");
        return false;
    }

    RS_LOG_INFO("Loading VAE decoder weights (folding weight norm)...");

    const std::string kInConv  = "vae.decoder.layers.0";
    const std::string kOutConv = "vae.decoder.layers.8";

    auto layer_name = [](int a, int b, int c) {
        char buf[256];
        snprintf(buf, sizeof(buf), "vae.decoder.layers.%d.layers.%d.layers.%d", a, b, c);
        return std::string(buf);
    };

    // Collect all conv weight bases: in conv, each stage's up-conv, res conv1/conv2, out conv
    std::vector<std::string> bases;
    bases.push_back(kInConv);
    bases.push_back(kOutConv);
    for (int stage = 1; stage <= 6; ++stage) {
        char buf[256];
        snprintf(buf, sizeof(buf), "vae.decoder.layers.%d.layers.1", stage);
        bases.push_back(buf);  // up-conv
        for (int r = 0; r < 3; ++r) {
            bases.push_back(layer_name(stage, r + 2, 1));  // conv1
            bases.push_back(layer_name(stage, r + 2, 3));  // conv2
        }
    }

    // Persistent context holding every tensor the decoder graph references.
    // It is created no_alloc and handed to ggml_backend_alloc_ctx_tensors()
    // right before the fill pass, so all decoder weights end up in a real
    // backend buffer (see the note on read/write_tensor_data above).
    {
        const size_t n_tensors = 4 * bases.size() + 256;  // folds + copies + slack
        struct ggml_init_params fparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        vae_fold_ctx_ = ggml_init(fparams);
        if (!vae_fold_ctx_) {
            RS_LOG_ERR("Failed to allocate VAE weight context (%zu tensors)", n_tensors);
            return false;
        }
    }

    struct FoldJob {
        struct ggml_tensor* out;
        struct ggml_tensor* v;
        struct ggml_tensor* g;
    };
    struct CopyJob {
        struct ggml_tensor* dst;
        struct ggml_tensor* src;
    };
    std::vector<FoldJob> fold_jobs;
    std::vector<CopyJob> copy_jobs;

    // Pass 1: declare every tensor, no data yet
    auto fold = [this, &get_tensor, &fold_jobs](const std::string& base) -> struct ggml_tensor* {
        std::string vname = base + ".weight_v";
        std::string gname = base + ".weight_g";
        std::string oname = base + ".weight";
        struct ggml_tensor* v = get_tensor(vname.c_str());
        struct ggml_tensor* g = get_tensor(gname.c_str());
        if (!v) return nullptr;
        struct ggml_tensor* out = create_folded_weight(vae_fold_ctx_, v, oname.c_str());
        fold_jobs.push_back({out, v, g});
        return out;
    };

    auto copy = [this, &get_tensor, &copy_jobs](const char* name) -> struct ggml_tensor* {
        struct ggml_tensor* src = get_tensor(name);
        if (!src) return nullptr;
        struct ggml_tensor* dst = ggml_dup_tensor(vae_fold_ctx_, src);
        ggml_set_name(dst, name);
        copy_jobs.push_back({dst, src});
        return dst;
    };

    // Input conv (latent_dim=64 -> channels*32=2048), k=7, padding=3
    vae_wt_.in_conv_weight_v = fold(kInConv);
    vae_wt_.in_conv_weight_g = nullptr;
    vae_wt_.in_conv_bias = copy("vae.decoder.layers.0.bias");

    // 6 DecoderBlocks: layers.1 .. layers.6 (execution order = Sequential order)
    vae_wt_.stages.clear();
    vae_wt_.stages.resize(6);
    for (int stage = 0; stage < 6; ++stage) {
        char prefix[256];
        VAEStage& vae_stage = vae_wt_.stages[stage];

        // layers.N.layers.0 = SnakeBeta(in_channels)
        snprintf(prefix, sizeof(prefix), "vae.decoder.layers.%d.layers.0", stage + 1);
        vae_stage.up_alpha = copy((std::string(prefix) + ".alpha").c_str());
        vae_stage.up_beta = copy((std::string(prefix) + ".beta").c_str());

        // layers.N.layers.1 = ConvTranspose1d
        snprintf(prefix, sizeof(prefix), "vae.decoder.layers.%d.layers.1", stage + 1);
        vae_stage.up_conv_weight_v = fold(prefix);
        vae_stage.up_conv_weight_g = nullptr;
        vae_stage.up_conv_bias = copy((std::string(prefix) + ".bias").c_str());

        // layers.N.layers.2/3/4 = ResidualUnit(dilation 1, 3, 9)
        vae_stage.res_units.clear();
        vae_stage.res_units.resize(3);
        for (int res_idx = 0; res_idx < 3; ++res_idx) {
            VAEResUnit& res = vae_stage.res_units[res_idx];

            // SnakeBeta 1 (out_channels)
            res.snake1_alpha = copy(layer_name(stage + 1, res_idx + 2, 0).append(".alpha").c_str());
            res.snake1_beta  = copy(layer_name(stage + 1, res_idx + 2, 0).append(".beta").c_str());

            // Conv1 (k=7, dilated)
            res.conv1_weight_v = fold(layer_name(stage + 1, res_idx + 2, 1));
            res.conv1_weight_g = nullptr;
            res.conv1_bias = copy(layer_name(stage + 1, res_idx + 2, 1).append(".bias").c_str());

            // SnakeBeta 2
            res.snake2_alpha = copy(layer_name(stage + 1, res_idx + 2, 2).append(".alpha").c_str());
            res.snake2_beta  = copy(layer_name(stage + 1, res_idx + 2, 2).append(".beta").c_str());

            // Conv2 (k=1)
            res.conv2_weight_v = fold(layer_name(stage + 1, res_idx + 2, 3));
            res.conv2_weight_g = nullptr;
            res.conv2_bias = copy(layer_name(stage + 1, res_idx + 2, 3).append(".bias").c_str());
        }
    }

    // Final activation + output conv (layers.7 = SnakeBeta, layers.8 = Conv1d 64->2, no bias)
    vae_wt_.out_alpha = copy("vae.decoder.layers.7.alpha");
    vae_wt_.out_beta = copy("vae.decoder.layers.7.beta");
    vae_wt_.out_conv_weight_v = fold(kOutConv);
    vae_wt_.out_conv_weight_g = nullptr;
    vae_wt_.out_conv_bias = nullptr;  // bias=False in reference

    // Allocate the whole decoder weight context on the model backend, then fill
    vae_fold_buffer_ = ggml_backend_alloc_ctx_tensors(vae_fold_ctx_, backend_);
    if (!vae_fold_buffer_) {
        RS_LOG_ERR("Failed to allocate VAE weights on backend (%zu folds, %zu copies)",
                   fold_jobs.size(), copy_jobs.size());
        return false;
    }
    RS_LOG_INFO("VAE weights: %zu folded + %zu copied onto backend",
                fold_jobs.size(), copy_jobs.size());

    // Pass 2: fill
    for (const CopyJob& job : copy_jobs) {
        std::vector<char> tmp(ggml_nbytes(job.src));
        read_tensor_data(job.src, tmp.data(), tmp.size());
        write_tensor_data(job.dst, tmp.data(), tmp.size());
    }
    for (const FoldJob& job : fold_jobs) {
        fill_folded_weight(job.out, job.v, job.g);
    }

    // Sanity check: all required tensors present
    if (!vae_wt_.out_alpha || !vae_wt_.out_conv_weight_v) {
        RS_LOG_ERR("VAE decoder missing final layer tensors");
        return false;
    }
    for (int stage = 0; stage < 6; ++stage) {
        VAEStage& st = vae_wt_.stages[stage];
        if (!st.up_alpha || !st.up_conv_weight_v || !st.up_conv_bias) {
            RS_LOG_ERR("VAE stage %d missing upsampling tensors", stage + 1);
            return false;
        }
        for (int r = 0; r < 3; ++r) {
            VAEResUnit& res = st.res_units[r];
            if (!res.snake1_alpha || !res.conv1_weight_v || !res.snake1_beta ||
                !res.snake2_alpha || !res.conv2_weight_v || !res.conv1_bias || !res.conv2_bias) {
                RS_LOG_ERR("VAE stage %d residual unit %d missing tensors", stage + 1, r + 1);
                return false;
            }
        }
    }

    RS_LOG_INFO("VAE decoder weights loaded successfully (6 stages x 3 residual units)");
    return true;
}

// SnakeBeta activation: x + (1/(beta+1e-9)) * sin(alpha*x)^2
struct ggml_tensor* apply_snake_beta(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* alpha,
    struct ggml_tensor* beta)
{
    // alpha, beta: [channels] stored in log-space
    // x: [length, channels, batch] after conv1d

    // Cast to F32 for Metal compatibility
    alpha = ggml_cast(ctx, alpha, GGML_TYPE_F32);
    beta = ggml_cast(ctx, beta, GGML_TYPE_F32);

    // Expand from log-space (epsilon 1e-9 from the reference is negligible in fp32)
    alpha = ggml_exp(ctx, alpha);
    beta = ggml_exp(ctx, beta);

    // Reshape for broadcasting: [1, channels, 1] to match x's [length, channels, batch]
    int n_channels = alpha->ne[0];
    alpha = ggml_reshape_3d(ctx, alpha, 1, n_channels, 1);
    beta = ggml_reshape_3d(ctx, beta, 1, n_channels, 1);

    // Compute sin(alpha * x)^2
    struct ggml_tensor* scaled = ggml_mul(ctx, x, alpha);
    struct ggml_tensor* sin_x = ggml_sin(ctx, scaled);
    struct ggml_tensor* sin_sq = ggml_mul(ctx, sin_x, sin_x);

    // (1/beta) * sin^2
    struct ggml_tensor* modulation = ggml_div(ctx, sin_sq, beta);

    // x + modulation
    return ggml_add(ctx, x, modulation);
}

// Apply weight normalization: w = g * v / ||v||
struct ggml_tensor* apply_weight_norm(
    struct ggml_context* ctx,
    struct ggml_tensor* weight_v,
    struct ggml_tensor* weight_g)
{
    // weight_v: [out, in, kw] in ggml layout (out_channels, in_channels, kernel_size)
    // weight_g: [out, 1, 1] - norm per output channel

    int out_ch = (int)weight_v->ne[0];  // output channels
    int in_ch = (int)weight_v->ne[1];   // input channels
    int kw = (int)weight_v->ne[2];      // kernel width

    // Get the actual output channel count from weight_g
    int g_out_ch = (int)weight_g->ne[0];

    if (g_out_ch != out_ch) {
        RS_LOG_ERR("Weight norm channel mismatch: weight_g has %d, weight_v expects %d", g_out_ch, out_ch);
        return weight_v;  // Return unnormalized
    }

    // Flatten to [out_ch, in_ch*kw]
    int n = in_ch * kw;
    struct ggml_tensor* w_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, weight_v), out_ch, n);

    // Cast to F32 for stable math
    struct ggml_tensor* w_f32 = ggml_cast(ctx, w_2d, GGML_TYPE_F32);

    // ||v|| per output channel: sqrt(sum(v^2, axis=1))
    // We need to sum along the second dimension (in_ch*kw)
    struct ggml_tensor* sq = ggml_sqr(ctx, w_f32);           // [out_ch, n]

    // Transpose to [n, out_ch] so we can use sum_rows
    struct ggml_tensor* sq_t = ggml_transpose(ctx, sq);      // [n, out_ch]
    struct ggml_tensor* sum_sq = ggml_sum_rows(ctx, sq_t);   // [1, out_ch]
    struct ggml_tensor* norm = ggml_sqrt(ctx, sum_sq);       // [1, out_ch]

    // Transpose norm back and broadcast to match w_f32: [out_ch, n]
    struct ggml_tensor* norm_t = ggml_transpose(ctx, norm);  // [out_ch, 1]
    struct ggml_tensor* norm_r = ggml_repeat(ctx, norm_t, w_f32);

    // v_normalized = v / ||v||
    struct ggml_tensor* v_norm = ggml_div(ctx, w_f32, norm_r);

    // Flatten weight_g to [out_ch, 1]
    struct ggml_tensor* g_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, weight_g), out_ch, 1);
    struct ggml_tensor* g_f32 = ggml_cast(ctx, g_2d, GGML_TYPE_F32);
    struct ggml_tensor* g_r = ggml_repeat(ctx, g_f32, v_norm);  // [out_ch, n]

    // weight = v_normalized * g
    struct ggml_tensor* weight = ggml_mul(ctx, v_norm, g_r);  // [out_ch, n]

    // Cast back to original type
    weight = ggml_cast(ctx, weight, weight_v->type);

    // Reshape back to original 3D shape [out_ch, in_ch, kw]
    weight = ggml_reshape_3d(ctx, weight, out_ch, in_ch, kw);

    return weight;
}

// Helper to prepare conv weight for ggml (permute from [out, in, kernel] to [kernel, in, out])
struct ggml_tensor* prepare_conv_weight(
    struct ggml_context* ctx,
    struct ggml_tensor* weight_v,
    struct ggml_tensor* weight_g)
{
    // Apply weight norm
    struct ggml_tensor* w = apply_weight_norm(ctx, weight_v, weight_g);

    // Permute from PyTorch [out, in, kernel] to ggml [kernel, in, out]
    w = ggml_permute(ctx, w, 2, 1, 0, 3);
    w = ggml_cont(ctx, w);

    return w;
}

// Simplified weight preparation - skip weight norm for now
struct ggml_tensor* prepare_conv_weight_simple(
    struct ggml_context* ctx,
    struct ggml_tensor* weight_v,
    struct ggml_tensor* weight_g)
{
    // weight_v from GGUF is already in ggml format: [kernel, in_ch, out_ch]
    // The conversion script already did the permutation
    // Just return it directly (weight norm skipped for Metal compatibility)

    return weight_v;
}

// Build the Oobleck VAE decoder graph.
//
// Reference: YuE2-Vae/modeling_vae.py OobleckDecoder.
// Decoder block execution order is the reverse of the encoder stride order:
//   strides [6, 5, 4, 4, 2, 2], kernels 2*stride, padding ceil(stride/2).
// Each block runs 3 residual units with dilations (1, 3, 9).
struct ggml_tensor* YuE2Model::BuildVAEDecoder(
    struct ggml_context* ctx,
    struct ggml_tensor* latents)
{
    // Decoder strides in execution order (reverse of encoder [2,2,4,4,5,6])
    const int strides[] = {6, 5, 4, 4, 2, 2};
    const int dilations[] = {1, 3, 9};
    const int num_stages = (int)vae_wt_.stages.size();

    RS_LOG_INFO("Building Oobleck VAE decoder (%d stages)...", num_stages);
    RS_LOG_INFO("Latents: [%lld, %lld, %lld]", latents->ne[0], latents->ne[1], latents->ne[2]);

    auto add_bias = [ctx](struct ggml_tensor* t, struct ggml_tensor* b) {
        if (!b) return t;
        struct ggml_tensor* bias = ggml_cast(ctx, b, GGML_TYPE_F32);
        struct ggml_tensor* bias_r = ggml_reshape_3d(ctx, bias, 1, bias->ne[0], 1);
        return ggml_add(ctx, t, bias_r);
    };

    // Input conv: latent_dim(64) -> 2048, k=7, padding=3
    struct ggml_tensor* x = ggml_conv_1d(ctx, vae_wt_.in_conv_weight_v, latents, 1, 3, 1);
    x = add_bias(x, vae_wt_.in_conv_bias);

    RS_LOG_INFO("Input conv: [%lld, %lld, %lld]", x->ne[0], x->ne[1], x->ne[2]);

    for (int stage = 0; stage < num_stages; ++stage) {
        VAEStage& st = vae_wt_.stages[stage];
        const int stride = strides[stage];
        const int pad = (stride + 1) / 2;  // ceil(stride/2), PyTorch convT padding

        // SnakeBeta (in_channels) then ConvTranspose1d
        x = apply_snake_beta(ctx, x, st.up_alpha, st.up_beta);

        // ggml conv_transpose_1d only supports p0=0; it returns the "full" result
        // with length (L-1)*stride + kernel. PyTorch crops `pad` samples from both
        // sides, so emulate that with a view.
        struct ggml_tensor* full = ggml_conv_transpose_1d(ctx, st.up_conv_weight_v, x, stride, 0, 1);
        const int64_t full_len = full->ne[0];
        const int64_t out_len = full_len - 2 * pad;
        GGML_ASSERT(out_len > 0);

        x = ggml_view_3d(ctx, full, out_len, full->ne[1], full->ne[2],
                         full->nb[1], full->nb[2], (size_t)pad * full->nb[0]);
        x = ggml_cont(ctx, x);
        x = add_bias(x, st.up_conv_bias);

        RS_LOG_INFO("Stage %d: up stride=%d -> [%lld, %lld, %lld]",
                    stage + 1, stride, x->ne[0], x->ne[1], x->ne[2]);

        // 3 residual units with dilations 1, 3, 9
        for (int r = 0; r < 3; ++r) {
            VAEResUnit& res = st.res_units[r];
            const int dil = dilations[r];
            const int conv_pad = dil * 3;  // (dilation * (7 - 1)) // 2

            struct ggml_tensor* residual = x;

            x = apply_snake_beta(ctx, x, res.snake1_alpha, res.snake1_beta);
            x = ggml_conv_1d(ctx, res.conv1_weight_v, x, 1, conv_pad, dil);
            x = add_bias(x, res.conv1_bias);

            x = apply_snake_beta(ctx, x, res.snake2_alpha, res.snake2_beta);
            x = ggml_conv_1d(ctx, res.conv2_weight_v, x, 1, 0, 1);
            x = add_bias(x, res.conv2_bias);

            x = ggml_add(ctx, x, residual);
        }
    }

    // Final SnakeBeta(64) + Conv1d(64 -> 2, k=7, pad=3), no bias, no tanh
    x = apply_snake_beta(ctx, x, vae_wt_.out_alpha, vae_wt_.out_beta);
    x = ggml_conv_1d(ctx, vae_wt_.out_conv_weight_v, x, 1, 3, 1);

    RS_LOG_INFO("VAE decoder output: [%lld, %lld, %lld]", x->ne[0], x->ne[1], x->ne[2]);

    return x;
}

} // namespace yue2
