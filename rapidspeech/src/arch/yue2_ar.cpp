// YuE2 AR (autoregressive) stage.
//
// Mirrors modeling_yue2.Attention / DecoderLayer (AR path only — generation
// never mixes in the NAR projections):
//
//   embed → per layer {
//       input_layernorm → q/k/v proj → per-head q_norm/k_norm → RoPE
//       → KV-cache append → causal attention → o_proj (residual)
//       → post_attention_layernorm → SwiGLU MLP (residual)
//   } → norm → lm_head
//
// The KV cache lives in a persistent backend buffer (see yue2.h): every pass
// appends its columns with ggml_set_rows and attends over the first n_used of
// them. Nothing is copied on the hot path, and the buffer stays valid for the
// NAR stage, whose AR prefix is the same token sequence.
//
// Sampling ports yue2/sampling.py exactly: phase allowlist, min_tokens gating
// of the end token, window repetition penalty, temperature, top-k threshold
// with ties, then top-p. The random stream is std::mt19937 seeded from
// GenParams::seed — the distributions match the reference, the individual
// draw values do not (torch's generator is not reproducible from C++).

#include "yue2.h"
#include "../utils/rs_log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace yue2 {

// -----------------------------------------------------------------------------
// Causal mask: F16 [n_used keys, n_tokens queries], row-major.
// flash_attn_ext reads the mask as F16 on both the CPU and the Metal backend.
// -1e4 instead of -inf: exp(-1e4 - max) is exactly 0 in F32 softmax, and the
// value stays well inside F16 range.
// -----------------------------------------------------------------------------
void YuE2Model::FillCausalMask(ggml_tensor* mask, int n_used, int n_tokens, int n_past)
{
    std::vector<ggml_fp16_t> m((size_t)n_used * n_tokens);
    for (int q = 0; q < n_tokens; ++q) {
        for (int k = 0; k < n_used; ++k) {
            m[(size_t)q * n_used + k] = ggml_fp32_to_fp16(k <= n_past + q ? 0.0f : -1e4f);
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
}

// -----------------------------------------------------------------------------
// AR graph: n_tokens tokens starting at cache slot n_past; attention sees
// n_used = n_past + n_tokens columns.
// -----------------------------------------------------------------------------
ggml_cgraph* YuE2Model::BuildARGraph(ggml_context* ctx0, int n_tokens, int n_past,
                                     int n_used, bool need_logits)
{
    const int n_embd    = hp_.n_embd;
    const int n_layer   = hp_.n_layer;
    const int n_head    = hp_.n_head;
    const int n_kv_head = hp_.n_kv_head;
    const int head_dim  = hp_.head_dim;

    // The visible prefix is the cache history plus this pass's tokens; the
    // positions come from `write_idx` below.
    GGML_ASSERT(n_used == n_past + n_tokens);

    ggml_tensor* inp_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_ids, "ar_inp_ids");
    ggml_set_input(inp_ids);

    // Absolute cache slots; also the RoPE position ids.
    ggml_tensor* write_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(write_idx, "ar_write_idx");
    ggml_set_input(write_idx);

    // A single query token can only see the past, so no mask is needed there.
    ggml_tensor* mask = nullptr;
    if (n_tokens > 1) {
        mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_used, n_tokens);
        ggml_set_name(mask, "ar_causal_mask");
        ggml_set_input(mask);
    }

    ggml_tensor* cur = ggml_get_rows(ctx0, wt_.token_embd, inp_ids);
    ggml_set_name(cur, "ar_embd");

    for (int il = 0; il < n_layer; ++il) {
        const Weights::Layer& layer = wt_.layers[il];

        ggml_tensor* h = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
        h = ggml_mul(ctx0, h, layer.attn_norm);

        ggml_tensor* Q = ggml_mul_mat(ctx0, layer.attn_q, h);
        ggml_tensor* K = ggml_mul_mat(ctx0, layer.attn_k, h);
        ggml_tensor* V = ggml_mul_mat(ctx0, layer.attn_v, h);

        Q = ggml_reshape_3d(ctx0, Q, head_dim, n_head, n_tokens);
        K = ggml_reshape_3d(ctx0, K, head_dim, n_kv_head, n_tokens);
        V = ggml_reshape_3d(ctx0, V, head_dim, n_kv_head, n_tokens);

        // Qwen3-style per-head QK RMSNorm, applied to the head dim before RoPE.
        Q = ggml_mul(ctx0, ggml_rms_norm(ctx0, Q, hp_.rms_norm_eps), layer.attn_q_norm);
        K = ggml_mul(ctx0, ggml_rms_norm(ctx0, K, hp_.rms_norm_eps), layer.attn_k_norm);

        // Half-split RoPE over the full head dim. The reference rotates
        // (x[i], x[i + head_dim/2]) by inv_freq[i] (`_apply_rotary` in
        // modeling_yue2.py), which is ggml's NEOX mode — NORMAL would pair the
        // interleaved (x[2i], x[2i+1]) instead and scramble the positions.
        Q = ggml_rope_ext(ctx0, Q, write_idx, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                          hp_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        K = ggml_rope_ext(ctx0, K, write_idx, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                          hp_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Append the new columns. set_rows takes F32 rows of the cache's ne0
        // width and batches over ne2, so the projection's head axis moves to
        // ne2 — the copy covers this pass's tokens only, never the history.
        ggml_tensor* k_new = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
        ggml_tensor* v_new = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));
        ggml_tensor* k_cache = ggml_set_rows(ctx0, kv_cache_.k[il], k_new, write_idx);
        ggml_tensor* v_cache = ggml_set_rows(ctx0, kv_cache_.v[il], v_new, write_idx);
        ggml_format_name(k_cache, "ar_k_%d", il);

        ggml_tensor* k = ggml_view_3d(ctx0, k_cache, head_dim, n_used, n_kv_head,
                                      k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor* v = ggml_view_3d(ctx0, v_cache, head_dim, n_used, n_kv_head,
                                      v_cache->nb[1], v_cache->nb[2], 0);

        ggml_tensor* q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
        ggml_tensor* attn = ggml_flash_attn_ext(ctx0, q, k, v, mask,
                                                1.0f / std::sqrt((float)head_dim), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);

        // [head_dim, n_head, n_tokens] is contiguous and identical to the
        // [n_embd, n_tokens] o_proj input.
        attn = ggml_reshape_2d(ctx0, attn, n_embd, n_tokens);
        cur = ggml_add(ctx0, cur, ggml_mul_mat(ctx0, layer.attn_output, attn));

        ggml_tensor* h2 = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
        h2 = ggml_mul(ctx0, h2, layer.ffn_norm);
        ggml_tensor* gate = ggml_silu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate, h2));
        ggml_tensor* up = ggml_mul_mat(ctx0, layer.ffn_up, h2);
        cur = ggml_add(ctx0, cur, ggml_mul_mat(ctx0, layer.ffn_down, ggml_mul(ctx0, gate, up)));
    }

    cur = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
    cur = ggml_mul(ctx0, cur, wt_.output_norm);

    if (need_logits) {
        // Only the last position is sampled; slicing keeps the [vocab, T]
        // projection from materializing for multi-token passes.
        if (n_tokens > 1) {
            cur = ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1],
                               (size_t)(n_tokens - 1) * cur->nb[1]);
        }
        cur = ggml_mul_mat(ctx0, wt_.lm_head, cur);
        ggml_set_name(cur, "logits");
    } else {
        ggml_set_name(cur, "ar_hidden");
    }
    ggml_set_output(cur);

    ggml_cgraph* gf = ggml_new_graph(ctx0);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// -----------------------------------------------------------------------------
// Sampling — protocol.distribution() + torch.multinomial equivalent.
// `scores` is modified in place (masking / penalties / temperature / filters).
// -----------------------------------------------------------------------------
int YuE2Model::SampleToken(std::vector<float>& scores, const Sampling& sampling,
                           const std::vector<int>& history, int step, bool abc_phase,
                           std::mt19937& rng)
{
    const int n = (int)scores.size();
    const int end_id = abc_phase ? proto::kAbcEnd : proto::kMusicEnd;

    // Parity hook: the raw top-20 logits before any masking, so a step can be
    // diffed against the reference's `logits` (RS_YUE2_DUMP_LOGITS=<path>).
    if (const char* dump = getenv("RS_YUE2_DUMP_LOGITS")) {
        if (*dump) {
            static FILE* f = fopen(dump, "w");
            if (f) {
                std::vector<int> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 20, order.end(),
                                  [&](int a, int b) { return scores[a] > scores[b]; });
                fprintf(f, "%s %d", abc_phase ? "abc" : "semantic", step);
                for (int i = 0; i < 20; ++i) {
                    fprintf(f, " %d:%.6f", order[i], scores[order[i]]);
                }
                fputc('\n', f);
                fflush(f);
            }
        }
    }

    // Phase allowlist: abc keeps the ordinary text vocabulary (ABC notation is
    // plain text), semantic keeps the codec range only. Both keep the end id.
    for (int i = 0; i < n; ++i) {
        const bool allowed = abc_phase
            ? (i < proto::kEod)
            : (i >= proto::kCodecOffset && i < proto::kCodecOffset + proto::kCodecSize);
        if (!allowed && i != end_id) {
            scores[i] = -INFINITY;
        }
    }
    // min_tokens gates the end token, so at least that many content tokens are
    // produced before the phase may stop.
    if (step < sampling.min_tokens && end_id < n) {
        scores[end_id] = -INFINITY;
    }

    // Window repetition penalty over the generated history (prompt excluded).
    const int win = std::min<int>(sampling.penalty_window, (int)history.size());
    if (sampling.repetition_penalty != 1.0f && win > 0) {
        std::unordered_map<int, int> freq;
        freq.reserve((size_t)win * 2);
        for (int i = (int)history.size() - win; i < (int)history.size(); ++i) {
            const int id = history[i];
            if (id >= 0 && id < n) {
                ++freq[id];
            }
        }
        for (const auto& kv : freq) {
            const float alpha = std::pow(sampling.repetition_penalty, (float)kv.second);
            float& s = scores[kv.first];
            s = (s < 0.0f) ? s * alpha : s / alpha;  // -inf stays -inf
        }
    }

    if (sampling.temperature <= 0.0f) {
        return (int)(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
    if (sampling.temperature != 1.0f) {
        for (float& s : scores) {
            s /= sampling.temperature;
        }
    }

    // Top-k: threshold is the k-th largest value, so ties survive.
    if (sampling.top_k > 0 && sampling.top_k < n) {
        std::vector<float> tmp(scores);
        std::nth_element(tmp.begin(), tmp.begin() + (sampling.top_k - 1), tmp.end(),
                         std::greater<float>());
        const float thr = tmp[sampling.top_k - 1];
        for (float& s : scores) {
            if (s < thr) {
                s = -INFINITY;
            }
        }
    }

    // Top-p: keep the smallest prefix of the descending order whose mass does
    // not exceed top_p (element 0 always kept), masked by cumulative mass.
    if (sampling.top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return scores[a] > scores[b]; });

        float max_s = scores[order[0]];
        double sum = 0.0;
        std::vector<float> prob((size_t)n);
        for (int i = 0; i < n; ++i) {
            const float v = scores[order[i]];
            prob[i] = std::isfinite(v) ? std::exp(v - max_s) : 0.0f;
            sum += prob[i];
        }
        if (sum > 0.0) {
            const double inv = 1.0 / sum;
            double cum = 0.0;
            for (int i = 0; i < n; ++i) {
                const float p = (float)(prob[i] * inv);
                const bool removed = i > 0 && (cum > (double)sampling.top_p);
                cum += p;
                if (removed) {
                    scores[order[i]] = -INFINITY;
                }
            }
        }
    }

    // Softmax + categorical draw (torch.multinomial(probs, 1)).
    float max_s = -INFINITY;
    for (float s : scores) {
        max_s = std::max(max_s, s);
    }
    if (!std::isfinite(max_s)) {
        RS_LOG_WARN("AR sampler: all candidates masked; falling back to argmax");
        return (int)(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
    double sum = 0.0;
    std::vector<float> prob((size_t)n);
    for (int i = 0; i < n; ++i) {
        prob[i] = std::isfinite(scores[i]) ? std::exp(scores[i] - max_s) : 0.0f;
        sum += prob[i];
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double r = uni(rng) * sum;
    double cum = 0.0;
    for (int i = 0; i < n; ++i) {
        cum += prob[i];
        if (r < cum) {
            return i;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        if (prob[i] > 0.0f) {
            return i;
        }
    }
    return 0;
}

// -----------------------------------------------------------------------------
// One AR graph pass. See the header for the contract.
// -----------------------------------------------------------------------------
bool YuE2Model::ARForward(const int* ids, int n_tokens, int n_past, bool need_logits,
                          std::vector<float>* scores)
{
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 4096 + (1 << 20),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context* ctx0 = ggml_init(params);
    if (!ctx0) {
        RS_LOG_ERR("AR: ggml_init failed");
        return false;
    }

    const int n_used = n_past + n_tokens;
    ggml_cgraph* gf = BuildARGraph(ctx0, n_tokens, n_past, n_used, need_logits);

    bool ok = true;
    if (!ggml_gallocr_alloc_graph(allocr_, gf)) {
        RS_LOG_ERR("AR: graph allocation failed (%d tokens at %d)", n_tokens, n_past);
        ok = false;
    } else {
        std::vector<int32_t> ids32(n_tokens);
        std::vector<int32_t> idx(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            ids32[i] = (int32_t)ids[i];
            idx[i] = (int32_t)(n_past + i);
        }
        ggml_tensor* t_ids = ggml_graph_get_tensor(gf, "ar_inp_ids");
        ggml_tensor* t_idx = ggml_graph_get_tensor(gf, "ar_write_idx");
        ggml_backend_tensor_set(t_ids, ids32.data(), 0, ids32.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_idx, idx.data(), 0, idx.size() * sizeof(int32_t));

        if (n_tokens > 1) {
            ggml_tensor* t_mask = ggml_graph_get_tensor(gf, "ar_causal_mask");
            FillCausalMask(t_mask, n_used, n_tokens, n_past);
        }

        const enum ggml_status st = ggml_backend_graph_compute(backend_, gf);
        if (st != GGML_STATUS_SUCCESS) {
            RS_LOG_ERR("AR: compute failed with status %d", st);
            ok = false;
        } else if (need_logits && scores) {
            ggml_tensor* t_logits = ggml_graph_get_tensor(gf, "logits");
            scores->resize((size_t)hp_.vocab_size);
            ggml_backend_tensor_get(t_logits, scores->data(), 0,
                                    scores->size() * sizeof(float));
        }
    }

    kv_cache_.n_used = n_used;
    ggml_free(ctx0);
    return ok;
}

// -----------------------------------------------------------------------------
// AR generation for one phase. `prompt_tokens` is the protocol prefix
// (token_prefixes() in protocol.py); returns the generated tokens without the
// end token, or an empty vector on failure.
// -----------------------------------------------------------------------------
std::vector<int> YuE2Model::RunAR(const std::vector<int>& prompt_tokens,
                                  const Sampling& sampling, const char* phase)
{
    const bool abc_phase = (strcmp(phase, "abc") == 0);
    const int end_id = abc_phase ? proto::kAbcEnd : proto::kMusicEnd;
    const int n_prompt = (int)prompt_tokens.size();

    if (n_prompt < 1) {
        RS_LOG_ERR("AR(%s): empty prompt", phase);
        return {};
    }
    if (n_prompt + sampling.max_tokens + 2 > proto::kContext) {
        RS_LOG_ERR("AR(%s): prefix %d + budget %d exceeds the %d-token context",
                   phase, n_prompt, sampling.max_tokens, proto::kContext);
        return {};
    }

    // The cache holds the whole prefix plus the generation budget plus the end
    // token that the NAR stage expects at the end of its AR prefix.
    if (!kv_cache_.Ensure(backend_, hp_, n_prompt + sampling.max_tokens + 2)) {
        return {};
    }
    kv_cache_.Clear();

    // Per-stage RNG: the reference reseeds a request-local generator in both
    // stages, so each phase draws from a fresh stream at the same seed.
    std::mt19937 rng(gen_params_.seed);

    // ---- Prefill: the whole prefix in one pass, as the reference does. ----
    std::vector<float> scores;
    if (!ARForward(prompt_tokens.data(), n_prompt, 0, true, &scores)) {
        return {};
    }

    RS_LOG_INFO("AR(%s): prefill %d tokens", phase, n_prompt);

    // ---- Decode loop ----
    std::vector<int> generated;
    generated.reserve(sampling.max_tokens);
    bool hit_end = false;

    for (int step = 0; step < sampling.max_tokens; ++step) {
        const int tok = SampleToken(scores, sampling, generated, step, abc_phase, rng);
        if (tok == end_id) {
            hit_end = true;
            break;
        }
        generated.push_back(tok);
        RS_LOG_DEBUG("AR(%s): step %d token %d", phase, step, tok);

        // Every generated token is forwarded, including the last one when the
        // budget runs out: the NAR stage reuses this cache as its AR prefix, so
        // the token's K/V slot must hold real values rather than whatever the
        // freshly allocated buffer happened to contain. Only the final forward
        // skips the lm_head projection (no further sampling happens).
        const int pos = n_prompt + (int)generated.size() - 1;
        const bool more_steps = (step + 1 < sampling.max_tokens);
        if (!ARForward(&generated.back(), 1, pos, more_steps, more_steps ? &scores : nullptr)) {
            return {};
        }
    }

    // The NAR prefix is prompt + codec tokens + MUSIC_END, so the end token's
    // K/V must be in the cache even though sampling never consumed it.
    if (!ARForward(&end_id, 1, n_prompt + (int)generated.size(), false, nullptr)) {
        return {};
    }

    RS_LOG_INFO("AR(%s): generated %zu tokens%s (cache %d)",
                phase, generated.size(), hit_end ? " + end" : " (budget reached)",
                kv_cache_.n_used);
    return generated;
}

} // namespace yue2
