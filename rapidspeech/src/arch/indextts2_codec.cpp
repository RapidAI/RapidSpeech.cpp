// IndexTTS-2.5 EnhancedCodec (codec.pth): ConvNeXt/Vocos encoder-decoder +
// single ResidualVQ (factorized, l2-normalized codebook).
//
// Mirrors upstream indextts/codec/models.py:EnhancedCodec + kmeans/vocos.py
// VocosBackbone/ConvNeXtBlock + amphion_codec/quantize/*.py ResidualVQ:
//
//   quantize(x):                    decode(codes):
//     down Conv1d(1024,1024,3,s2,p1)    vq2emb: raw codebook[codes] [T,8]
//     GELU                                  ↓ out_project WNConv1d → [T,1024]
//     enc: embed Conv1d(1024→384,K7)    decoder VocosBackbone → [T,1024]
//       LN → 12× ConvNeXtBlock              (embed Conv1d 1024→384 K7 → LN →
//       final LN → Linear(384→1024)         12× ConvNeXt → final LN →
//     in_project WNConv1d(1024→8,K1)        Linear(384→1024))
//     l2-normalize z_e + codebook →     nearest-upsample ×2 (channels dim)
//     argmax cosine → codes             up Conv1d(1024,1024,3,p1) → [2T,1024]
//
// ConvNeXtBlock (input [C, T]):
//     x = dwconv(x)               # depthwise K=7, p=3
//     x = LayerNorm(x.T).T        # eps=1e-6
//     x = pwconv2(gelu(pwconv1(x))) * gamma
//     x = residual + x
//
// The weight_norm splits of in_project/out_project are fused by the
// converter (plain .weight), and the runtime fuses the raw codebook with
// out_project at decode time (z_q = codebook[c]·out_project — same numerics
// as calling the linear on the [T,8] embedding).
//
// All graphs are one-shot ggml graphs; T is ~1k frames so conv ops use the
// im2col + mul_mat pattern (validated in kokoro / xasr conv paths).

#include "indextts2.h"

#include "ggml.h"
#include "utils/rs_log.h"

#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace indextts2 {

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
static ggml_tensor *ec_t(const std::unordered_map<std::string, ggml_tensor *> &m,
                         const std::string &key) {
    auto it = m.find(key);
    return (it != m.end()) ? it->second : nullptr;
}

// Host-side f32 reader that handles F16 (and quantized) tensors — same
// pattern as tensor_get_f32 in indextts2_gpt.cpp. The codebook /
// out_project weights are stored F16 by the converter (2D tensors take the
// --dtype path).
static void ec_tensor_get_f32(ggml_tensor *t, float *dst, size_t n_elem) {
    if (!t) { std::memset(dst, 0, n_elem * sizeof(float)); return; }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, 0, n_elem * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (t->type == GGML_TYPE_F16) {
        auto *src = reinterpret_cast<ggml_fp16_t *>(raw.data());
        for (size_t i = 0; i < n_elem; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
        return;
    }
    const auto *tt = ggml_get_type_traits(t->type);
    if (tt && tt->to_float) {
        tt->to_float(raw.data(), dst, (int64_t)n_elem);
        return;
    }
    std::memset(dst, 0, n_elem * sizeof(float));
}

// layernorm over the channel axis (ne[0]) of a channels-fast [C, T] tensor,
// eps=1e-6 (VocosBackbone). ggml_norm normalizes over ne[0] — exactly
// PyTorch nn.LayerNorm(dim) applied to the channel axis. No transposes.
static ggml_tensor *layer_norm_1e6(ggml_context *ctx, ggml_tensor *x,
                                   ggml_tensor *w, ggml_tensor *b) {
    x = ggml_norm(ctx, x, 1e-6f);
    if (w) x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

// Linear: y = w @ x + b (w stored [out, in] nn.Linear convention).
static ggml_tensor *linear(ggml_context *ctx, ggml_tensor *x,
                           ggml_tensor *w, ggml_tensor *b) {
    if (!w) return x;
    ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// 1D convolution via ggml_im2col + mul_mat (same pattern as kokoro's
// kokoro_conv_1d_2d). x: [C_in, T] (channels-fast); the conv weight w is the
// PyTorch Conv1d weight stored as-is → ggml ne=(K, C_in, C_out), which
// flattens to the kokoro [K*Cin, Cout] layout exactly (ne0=K fastest).
// Returns [C_out, T_out].
static ggml_tensor *conv1d_im2col(ggml_context *ctx, ggml_tensor *x,
                                  ggml_tensor *w, ggml_tensor *b,
                                  int stride, int pad) {
    const int C_in = (int)x->ne[0];
    const int T    = (int)x->ne[1];
    const int K    = (int)w->ne[0];
    const int C_out = (int)w->ne[2];
    const int T_out = (T + 2 * pad - K) / stride + 1;

    // ggml_im2col wants the src as (T, C) — time fastest (ggml_conv_1d
    // layout), so transpose.
    ggml_tensor *x_TC = ggml_cont(ctx, ggml_transpose(ctx, x)); // [T, C_in]
    // Shape-reference tensor: only ne[0]=K and ne[1]=Cin are read.
    ggml_tensor *shape_ref = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, C_in, 1);
    ggml_tensor *col = ggml_im2col(ctx, shape_ref, x_TC,
                                   /*s0*/ stride, /*s1*/ 0,
                                   /*p0*/ pad, /*p1*/ 0,
                                   /*d0*/ 1, /*d1*/ 0, /*is_2D*/ false,
                                   GGML_TYPE_F32);       // [K*Cin, T_out]
    // The stored weight [K, C_in, C_out] flattens to [K*Cin, C_out] — the
    // exact kokoro_conv_1d_2d operand layout (K fastest, then Cin).
    ggml_tensor *w2d = ggml_reshape_2d(ctx, w, K * C_in, C_out);
    ggml_tensor *y = ggml_mul_mat(ctx, w2d, col);        // [C_out, T_out]
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// Depthwise conv (groups=C) via ggml_conv_1d_dw. w: [C, 1, K] PyTorch →
// ggml ne=(K, 1, C). Returns [C, T_out] (channels-fast).
static ggml_tensor *conv1d_depthwise(ggml_context *ctx, ggml_tensor *x,
                                     ggml_tensor *w, ggml_tensor *b,
                                     int stride, int pad) {
    const int C = (int)x->ne[0];
    const int T = (int)x->ne[1];
    ggml_tensor *x_TC = ggml_cont(ctx, ggml_transpose(ctx, x)); // [T, C]
    // ggml_conv_1d_dw expects (T, C) input with ne0=T and a F16 kernel
    // (im2col F16 path), exactly like the conformer conv module in
    // indextts2_gpt.cpp.
    ggml_tensor *w_f16 = (w->type == GGML_TYPE_F16) ? w
                                                    : ggml_cast(ctx, w, GGML_TYPE_F16);
    ggml_tensor *y = ggml_conv_1d_dw(ctx, w_f16, x_TC, stride, pad, 1); // [T, C]
    y = ggml_reshape_2d(ctx, y, T, C);                                  // ne=(T, C)
    y = ggml_cont(ctx, ggml_transpose(ctx, y));                         // [C, T]
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// One ConvNeXtBlock. x: [C, T] (channels-fast). gamma: [C].
static ggml_tensor *convnext_block(
    ggml_context *ctx, ggml_tensor *x,
    const std::unordered_map<std::string, ggml_tensor *> &t,
    const std::string &p) {
    const int C = (int)x->ne[0];
    ggml_tensor *res = x;

    // dwconv K=7 p=3, groups=C
    ggml_tensor *h = conv1d_depthwise(
        ctx, x, ec_t(t, p + "dwconv.weight"), ec_t(t, p + "dwconv.bias"), 1, 3);

    // LayerNorm over channels (eps=1e-6): channels are ne[0] → ggml_norm.
    h = layer_norm_1e6(ctx, h, ec_t(t, p + "norm.weight"),
                       ec_t(t, p + "norm.bias"));

    // pwconv1: Linear C→FF (operates on channel dim): [FF, C] @ [C, T]
    h = linear(ctx, h, ec_t(t, p + "pwconv1.weight"),
               ec_t(t, p + "pwconv1.bias"));
    h = ggml_gelu(ctx, h);
    h = linear(ctx, h, ec_t(t, p + "pwconv2.weight"),
               ec_t(t, p + "pwconv2.bias"));

    // gamma scale (per channel).
    ggml_tensor *g = ec_t(t, p + "gamma");
    if (g) {
        ggml_tensor *g2 = ggml_reshape_2d(ctx, g, C, 1);
        h = ggml_mul(ctx, h, g2);
    }
    return ggml_add(ctx, res, h);
}

// VocosBackbone. x: [C_in, T] (channels-fast); returns [vocos_dim, T].
static ggml_tensor *vocos_backbone(
    ggml_context *ctx, ggml_tensor *x,
    const std::unordered_map<std::string, ggml_tensor *> &t,
    const std::string &p, const HParams &hp) {
    // embed Conv1d(C_in→vocos_dim, K=7, p=3)
    x = conv1d_im2col(ctx, x, ec_t(t, p + "embed.weight"),
                      ec_t(t, p + "embed.bias"), 1, 3);
    // norm (LayerNorm over channels, eps=1e-6) — channels are ne[0].
    x = layer_norm_1e6(ctx, x, ec_t(t, p + "norm.weight"),
                       ec_t(t, p + "norm.bias"));
    // convnext blocks
    for (int i = 0; i < hp.codec_vocos_layers; ++i)
        x = convnext_block(ctx, x, t, p + "convnext." + std::to_string(i) + ".");
    // final_layer_norm (over channels)
    x = layer_norm_1e6(ctx, x, ec_t(t, p + "final_layer_norm.weight"),
                       ec_t(t, p + "final_layer_norm.bias"));
    return x; // [vocos_dim, T]
}

// Graph 1: quantize. input hidden [1024, T] → codes [T], z_q [T, 1024].
// Runs on the scheduler; codes/quantized_out are read back to host.
static bool enhanced_codec_quantize(
    const EnhancedCodecWeights &w, const HParams &hp,
    const float *hidden, int T, ggml_backend_sched_t sched,
    std::vector<int32_t> &codes, std::vector<float> &z_q) {
    const auto &t = w.tensors;
    const int C = hp.sc_hidden; // 1024
    if (!ec_t(t, "down.weight") || !ec_t(t, "encoder.0.embed.weight") ||
        !ec_t(t, "quantizer.quantizers.0.codebook.weight")) {
        RS_LOG_ERR("[indextts2] enhanced_codec tensors missing");
        return false;
    }

    std::vector<uint8_t> meta(ggml_tensor_overhead() * 16384 +
                              ggml_graph_overhead_custom(16384, false));
    ggml_init_params ip = { meta.size(), meta.data(), true };
    ggml_context *ctx = ggml_init(ip);
    ggml_cgraph *gf = ggml_new_graph_custom(ctx, 16384, false);

    ggml_tensor *xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_set_name(xin, "ec_in");
    ggml_set_input(xin);

    // down: Conv1d(1024, 1024, 3, stride=2, pad=1) → [1024, T/2] → GELU.
    const int T_half = (T - 1) / 2 + 1; // (T + 2 - 3)/2 + 1 = (T-1)/2+1
    ggml_tensor *x = conv1d_im2col(ctx, xin, ec_t(t, "down.weight"),
                                   ec_t(t, "down.bias"), 2, 1);
    x = ggml_gelu(ctx, x);

    // encoder.0 VocosBackbone: [1024, T/2] → [T/2, 384].
    ggml_tensor *h = vocos_backbone(ctx, x, t, "encoder.0.", hp);
    // encoder.1 Linear 384→1024: [T/2, 1024]
    h = linear(ctx, h, ec_t(t, "encoder.1.weight"), ec_t(t, "encoder.1.bias"));

    // quantizer in_project (fused WNConv1d 1024→8, K=1): [T/2, 1024] → [T/2, 8].
    ggml_tensor *z_e = linear(ctx, h,
        ec_t(t, "quantizer.quantizers.0.in_project.weight"),
        ec_t(t, "quantizer.quantizers.0.in_project.bias"));

    // L2-normalize z_e per frame; normalize codebook rows → argmax cosine.
    // Do the codebook math on the host (T/2 × 8192 × 8 is small).
    ggml_set_name(z_e, "ec_z_e");
    ggml_set_output(z_e);
    ggml_build_forward_expand(gf, z_e);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        RS_LOG_ERR("[indextts2] ec quantize graph alloc failed");
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(xin, hidden, 0, (size_t)C * T * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        RS_LOG_ERR("[indextts2] ec quantize compute failed");
        ggml_free(ctx);
        return false;
    }
    std::vector<float> z_e_buf((size_t)T_half * 8);
    ggml_backend_tensor_get(z_e, z_e_buf.data(), 0,
                            z_e_buf.size() * sizeof(float));
    ggml_free(ctx);

    // Codebook [8192, 8] raw → normalize rows on host.
    ggml_tensor *cb_t = ec_t(t, "quantizer.quantizers.0.codebook.weight");
    const int V = (int)cb_t->ne[1]; // 8192 (ggml ne0=8 fastest, ne1=V)
    const int CB_D = (int)cb_t->ne[0];
    std::vector<float> cb((size_t)V * CB_D);
    ec_tensor_get_f32(cb_t, cb.data(), cb.size());
    std::vector<float> cb_norm(cb.size());
    for (int v = 0; v < V; ++v) {
        double n2 = 0.0;
        for (int d = 0; d < CB_D; ++d)
            n2 += (double)cb[(size_t)v * CB_D + d] * cb[(size_t)v * CB_D + d];
        const float inv = (float)(1.0 / (std::sqrt(n2) + 1e-12));
        for (int d = 0; d < CB_D; ++d)
            cb_norm[(size_t)v * CB_D + d] = cb[(size_t)v * CB_D + d] * inv;
    }

    codes.assign((size_t)T_half, 0);
    for (int tt = 0; tt < T_half; ++tt) {
        double n2 = 0.0;
        for (int d = 0; d < 8; ++d)
            n2 += (double)z_e_buf[(size_t)tt * 8 + d] * z_e_buf[(size_t)tt * 8 + d];
        const float inv = (float)(1.0 / (std::sqrt(n2) + 1e-12));
        float best = -2.0f;
        int best_v = 0;
        for (int v = 0; v < V; ++v) {
            float dot = 0.0f;
            for (int d = 0; d < 8; ++d)
                dot += z_e_buf[(size_t)tt * 8 + d] * inv *
                       cb_norm[(size_t)v * CB_D + d];
            if (dot > best) { best = dot; best_v = v; }
        }
        codes[tt] = best_v;
    }

    // z_q = out_project(codebook[codes]) — the vq2emb path (raw codebook).
    // Done on the host: T/2 × 8 @ [1024, 8] is small.
    ggml_tensor *op_w = ec_t(t, "quantizer.quantizers.0.out_project.weight");
    ggml_tensor *op_b = ec_t(t, "quantizer.quantizers.0.out_project.bias");
    const int OC = (int)op_w->ne[1]; // 1024 (ne0=8 fastest, ne1=1024)
    std::vector<float> opw((size_t)OC * 8), opb((size_t)OC, 0.0f);
    ec_tensor_get_f32(op_w, opw.data(), opw.size());
    if (op_b) ec_tensor_get_f32(op_b, opb.data(), opb.size());
    // z_q is unused on the quantize path (kept for parity with upstream
    // quantize(); the caller only consumes `codes`).
    z_q.assign((size_t)T_half * OC, 0.0f);
    for (int tt = 0; tt < T_half; ++tt) {
        const float *row = &cb[(size_t)codes[tt] * CB_D];
        for (int c = 0; c < OC; ++c) {
            float acc = opb[c];
            for (int d = 0; d < 8; ++d)
                acc += opw[(size_t)c * 8 + d] * row[d];
            z_q[(size_t)tt * OC + c] = acc;
        }
    }
    return true;
}

// Graph 2: decode. codes [T] → [2T, 1024].
static bool enhanced_codec_decode(
    const EnhancedCodecWeights &w, const HParams &hp,
    const std::vector<int32_t> &codes, ggml_backend_sched_t sched,
    std::vector<float> &out, int &T_out) {
    const auto &t = w.tensors;
    const int OC = hp.sc_hidden; // 1024
    const int T = (int)codes.size();
    const int CB_D = 8;

    // vq2emb on host: z_q as (T, OC) C-fast (row-major) — transposed into
    // the [OC, T] C-fast input buffer for the decoder graph below.
    ggml_tensor *cb_t = ec_t(t, "quantizer.quantizers.0.codebook.weight");
    ggml_tensor *op_w = ec_t(t, "quantizer.quantizers.0.out_project.weight");
    ggml_tensor *op_b = ec_t(t, "quantizer.quantizers.0.out_project.bias");
    if (!cb_t || !op_w) {
        RS_LOG_ERR("[indextts2] ec decode: codebook/out_project missing");
        return false;
    }
    const int V = (int)cb_t->ne[1];
    std::vector<float> cb((size_t)V * CB_D);
    ec_tensor_get_f32(cb_t, cb.data(), cb.size());
    std::vector<float> opw((size_t)OC * 8), opb((size_t)OC, 0.0f);
    ec_tensor_get_f32(op_w, opw.data(), opw.size());
    if (op_b) ec_tensor_get_f32(op_b, opb.data(), opb.size());
    std::vector<float> z_q((size_t)T * OC);
    for (int tt = 0; tt < T; ++tt) {
        const int cidx = (codes[tt] >= 0 && codes[tt] < V) ? codes[tt] : 0;
        const float *row = &cb[(size_t)cidx * CB_D];
        for (int c = 0; c < OC; ++c) {
            float acc = opb[c];
            for (int d = 0; d < CB_D; ++d)
                acc += opw[(size_t)c * 8 + d] * row[d];
            z_q[(size_t)tt * OC + c] = acc;
        }
    }

    // Decoder graph: [1024, T] → VocosBackbone → Linear → [1024, T].
    std::vector<uint8_t> meta(ggml_tensor_overhead() * 16384 +
                              ggml_graph_overhead_custom(16384, false));
    ggml_init_params ip = { meta.size(), meta.data(), true };
    ggml_context *ctx = ggml_init(ip);
    ggml_cgraph *gf = ggml_new_graph_custom(ctx, 16384, false);

    ggml_tensor *xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, OC, T);
    ggml_set_name(xin, "ec_dec_in");
    ggml_set_input(xin);

    ggml_tensor *h = vocos_backbone(ctx, xin, t, "decoder.0.", hp);
    // decoder.1: Linear(384→1024) applied on the channel axis → [1024, T].
    h = linear(ctx, h, ec_t(t, "decoder.1.weight"), ec_t(t, "decoder.1.bias"));
    ggml_set_name(h, "ec_dec_out");
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        RS_LOG_ERR("[indextts2] ec decode graph alloc failed");
        ggml_free(ctx);
        return false;
    }
    // z_q is (T, OC) row-major but xin is [OC, T] C-fast — transpose.
    {
        std::vector<float> cf(z_q.size());
        for (int tt = 0; tt < T; ++tt)
            for (int c = 0; c < OC; ++c)
                cf[(size_t)c + (size_t)tt * OC] = z_q[(size_t)tt * OC + c];
        ggml_backend_tensor_set(xin, cf.data(), 0, cf.size() * sizeof(float));
    }
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        RS_LOG_ERR("[indextts2] ec decode compute failed");
        ggml_free(ctx);
        return false;
    }
    // h: [1024, T] channels-fast → flat readout is C-fast (c + t*OC).
    std::vector<float> dec((size_t)T * OC);
    ggml_backend_tensor_get(h, dec.data(), 0, dec.size() * sizeof(float));
    ggml_free(ctx);

    // Nearest ×2 along time (F.interpolate(mode="nearest") on the [B, C, T]
    // tensor): duplicate each time column. up_in is fed to a ggml input
    // tensor [OC, 2T], so it keeps the C-fast layout.
    std::vector<float> up_in((size_t)2 * T * OC);
    for (int tt = 0; tt < T; ++tt)
        for (int c = 0; c < OC; ++c)
            up_in[(size_t)c + (size_t)(2 * tt + 1) * OC] =
                up_in[(size_t)c + (size_t)(2 * tt) * OC] = dec[(size_t)c + (size_t)tt * OC];

    // Second graph: [OC, 2T] → up Conv1d(K=3, p=1) → [OC, 2T].
    ggml_init_params ip2 = { meta.size(), meta.data(), true };
    ctx = ggml_init(ip2);
    gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_tensor *x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, OC, 2 * T);
    ggml_set_name(x2, "ec_up_in");
    ggml_set_input(x2);
    ggml_tensor *y = conv1d_im2col(ctx, x2, ec_t(t, "up.weight"),
                                   ec_t(t, "up.bias"), 1, 1);
    ggml_set_name(y, "ec_up_out");
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        RS_LOG_ERR("[indextts2] ec up graph alloc failed");
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(x2, up_in.data(), 0, up_in.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        RS_LOG_ERR("[indextts2] ec up compute failed");
        ggml_free(ctx);
        return false;
    }
    // y: [OC, 2T] channels-fast → output must be (T, OC) C-fast for the
    // length regulator, so transpose on readout.
    std::vector<float> yc((size_t)2 * T * OC);
    ggml_backend_tensor_get(y, yc.data(), 0, yc.size() * sizeof(float));
    ggml_free(ctx);

    out.assign((size_t)2 * T * OC, 0.0f);
    for (int tt = 0; tt < 2 * T; ++tt)
        for (int c = 0; c < OC; ++c)
            out[(size_t)tt * OC + c] = yc[(size_t)c + (size_t)tt * OC];
    T_out = 2 * T;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Model methods
// ---------------------------------------------------------------------------
bool Model::RunEnhancedCodecQuantize(State &s, ggml_backend_sched_t sched,
                                     const float *hidden, int T,
                                     std::vector<int32_t> &codes) {
    (void)s;
    std::vector<float> z_q;
    return enhanced_codec_quantize(enc_codec_, hp_, hidden, T, sched,
                                   codes, z_q);
}

bool Model::RunEnhancedCodecDecode(State &s, ggml_backend_sched_t sched,
                                   const std::vector<int32_t> &codes,
                                   std::vector<float> &out, int &T_out) {
    (void)s;
    std::vector<float> z_q;
    return enhanced_codec_decode(enc_codec_, hp_, codes, sched, out, T_out);
}

} // namespace indextts2
