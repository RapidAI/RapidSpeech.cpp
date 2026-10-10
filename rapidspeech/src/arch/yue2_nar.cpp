// YuE2 NAR (non-autoregressive) stage — acoustic flow matching.
//
// Mirrors yue2/nar.py + modeling_yue2.YuE2ForCausalLM.nar_velocity():
//
//   x ~ N(0,I) [frames, 64]
//   repeat 32 times (midpoint, dt = 1/32):
//       v  = velocity(x_t, t)          t  = 1 - step*dt
//       xm = x - v*(dt/2)
//       x  = x - velocity(xm, t-dt/2)*dt
//
//   velocity(state, raw_t):
//       x_nar = pad(state, 1 frame each side, zeros)
//       h = vae2llm(x_nar) + time_embedder(sigmoid_shift(raw_t)) + latent_pos_embed
//       per layer: h += nar_attn(nar_layernorm(h)) attending over
//                       [AR-prefix K/V] ++ [this pass's K/V]  (bidirectional)
//                  h += nar_mlp(nar_pre_mlp_layernorm(h))
//       return llm2vae(norm(h))[1:-1]
//
// The AR prefix K/V is the KV cache left by the semantic AR pass, so no
// re-prefill is needed for the first (usual: only) chunk. Each velocity
// evaluation writes its own K/V into the cache slots right after the prefix:
// the K/V of the current state replaces the previous evaluation's, exactly as
// the reference recomputes and concatenates them per call.
//
// Noise: reproduced bit-exactly from torch.randn(..., generator=manual_seed(seed))
// on the generic CPU kernel path (aten normal_fill + uniform_real_distribution
// <float>, used on arm64/MPS hosts). YUE2_NOISE_LOAD=<raw f32 [frames,64]> feeds
// a reference tensor instead (needed when the reference ran on AVX2/x86, whose
// vectorized fill draws a different stream).

#include "yue2.h"
#include "../utils/rs_log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace yue2 {

// -----------------------------------------------------------------------------
// Noise
// -----------------------------------------------------------------------------
namespace {

// at::normal_distribution< float > via normal_fill_16: Box-Muller with
// u1 = 1 - u (the uniform is drawn on [0,1) but log needs (0,1]), computed in
// double and rounded to float exactly like the reference kernel.
void NormalFill16(float* d)
{
    for (int j = 0; j < 8; ++j) {
        const float u1 = 1.0f - d[j];
        const float u2 = d[j + 8];
        const float radius = (float)std::sqrt(-2.0 * std::log((double)u1));
        const double theta = 2.0 * M_PI * (double)u2;
        d[j]     = (float)((double)radius * std::cos(theta));
        d[j + 8] = (float)((double)radius * std::sin(theta));
    }
}

// torch.randn([n]) with a freshly seeded CPU generator:
//   * every element is first filled with (uint32 & 0xFFFFFF) * 2^-24
//   * the fill is then transformed in blocks of 16; if the size is not a
//     multiple of 16 the last 16 uniforms are drawn again and re-transformed.
std::vector<float> TorchRandnCpu(int64_t n, uint32_t seed)
{
    std::vector<float> data((size_t)n);
    if (n <= 0) {
        return data;
    }
    std::mt19937 eng(seed);  // same MT19937 stream as torch's CPU engine
    const float inv = 1.0f / 16777216.0f;  // 2^-24
    for (int64_t i = 0; i < n; ++i) {
        data[(size_t)i] = (float)(eng() & 0xFFFFFFu) * inv;
    }
    for (int64_t i = 0; i + 15 < n; i += 16) {
        NormalFill16(data.data() + i);
    }
    if (n % 16 != 0) {
        float* tail = data.data() + n - 16;
        for (int j = 0; j < 16; ++j) {
            tail[j] = (float)(eng() & 0xFFFFFFu) * inv;
        }
        NormalFill16(tail);
    }
    return data;
}

std::vector<float> LoadRawF32(const char* path, size_t n_values, bool& ok)
{
    std::vector<float> out;
    ok = false;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        RS_LOG_ERR("cannot open %s", path);
        return out;
    }
    out.resize(n_values);
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n_values * sizeof(float)));
    if ((size_t)in.gcount() != n_values * sizeof(float)) {
        RS_LOG_ERR("%s holds %lld floats, need %zu", path, (long long)(in.gcount() / sizeof(float)),
                   n_values);
        out.clear();
        return out;
    }
    ok = true;
    return out;
}

// protocol: torch.logit(torch.tensor(t, float64)).clamp(-20, 20).item()
double RawTimestep(double t)
{
    const double r = std::log(t) - std::log1p(-t);
    return std::min(20.0, std::max(-20.0, r));
}

} // namespace

// Sinusoidal latent position table, [n_embd, n_rows] in ggml layout
// (element (d, t) at d + t*n_embd). AudioPositionEmbedding is not stored in the
// checkpoint (it is a non-learnable buffer), so it is rebuilt here.
//
// div_term = exp(arange(0, n_embd, 2) * (-log(10000) / n_embd)): the frequency
// index steps by 2, so div[j] = exp(-log(10000) * 2j / n_embd). This differs
// from TimestepEmbedder's table, which uses arange(half)/half (step 1).
std::vector<float> YuE2Model::BuildLatentPosEmb(int n_rows) const
{
    const int H = hp_.n_embd;
    const int half = H / 2;
    std::vector<double> div((size_t)half);
    for (int j = 0; j < half; ++j) {
        div[(size_t)j] = std::exp((double)(2 * j) * (-std::log(10000.0) / (double)H));
    }
    std::vector<float> pe((size_t)H * n_rows);
    const int max_pos = hp_.max_latent_frames > 0 ? hp_.max_latent_frames - 1 : n_rows;
    for (int t = 0; t < n_rows; ++t) {
        const int pos = std::min(t, max_pos);
        for (int j = 0; j < half; ++j) {
            const double a = (double)pos * div[(size_t)j];
            pe[(size_t)(2 * j) + (size_t)t * H]     = (float)std::sin(a);
            pe[(size_t)(2 * j + 1) + (size_t)t * H] = (float)std::cos(a);
        }
    }
    return pe;
}

// -----------------------------------------------------------------------------
// Velocity graph
// -----------------------------------------------------------------------------
//
// n_nar    tokens in this pass (n_frames + 2 padded frames)
// ar_len   tokens already in the KV cache (the AR prefix)
// n_total  ar_len + n_nar — the attention key set
ggml_cgraph* YuE2Model::BuildNARGraph(ggml_context* ctx0, int n_nar, int ar_len, int n_total)
{
    // Parity probes (YUE2_PROBE_DIR): intermediate tensors are named and marked
    // as graph outputs, which pins them in their own allocator buffers so they
    // can still be read after the compute (they are the values a reference run
    // dumps at the same points).
    const char* probe_dir = getenv("YUE2_PROBE_DIR");
    const bool probe = probe_dir && *probe_dir;
    auto mark = [&](ggml_tensor* t, const char* name) {
        if (probe) {
            ggml_set_name(t, name);
            ggml_set_output(t);
        }
        return t;
    };

    const int n_embd    = hp_.n_embd;
    const int n_layer   = hp_.n_layer;
    const int n_head    = hp_.n_head;
    const int n_kv_head = hp_.n_kv_head;
    const int head_dim  = hp_.head_dim;
    const int latent_dim = hp_.latent_dim;

    // Padded ODE state [latent_dim, n_nar]: ne[0] is the feature axis, so the
    // host buffer holds element (d, frame) at d + frame*latent_dim.
    ggml_tensor* state = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, latent_dim, n_nar);
    ggml_set_name(state, "nar_state");
    ggml_set_input(state);

    // Sinusoidal timestep embedding [256] — one scalar for all frames.
    ggml_tensor* t_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 256);
    ggml_set_name(t_emb, "nar_time_emb");
    ggml_set_input(t_emb);

    // Latent frame position embedding [n_embd, n_nar].
    ggml_tensor* pos_emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_nar);
    ggml_set_name(pos_emb, "nar_pos_emb");
    ggml_set_input(pos_emb);

    // Cache slots written by this pass: [ar_len, ar_len + n_nar).
    ggml_tensor* write_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_nar);
    ggml_set_name(write_idx, "nar_write_idx");
    ggml_set_input(write_idx);

    ggml_tensor* cur = ggml_mul_mat(ctx0, wt_.vae2llm_w, state);
    if (wt_.vae2llm_b) {
        cur = ggml_add(ctx0, cur, wt_.vae2llm_b);
    }

    // time_embedder.mlp: Linear(256,H) -> SiLU -> Linear(H,H)
    ggml_tensor* tm = ggml_mul_mat(ctx0, wt_.time_mlp0_w, t_emb);
    if (wt_.time_mlp0_b) {
        tm = ggml_add(ctx0, tm, wt_.time_mlp0_b);
    }
    tm = ggml_silu(ctx0, tm);
    tm = ggml_mul_mat(ctx0, wt_.time_mlp2_w, tm);
    if (wt_.time_mlp2_b) {
        tm = ggml_add(ctx0, tm, wt_.time_mlp2_b);
    }

    cur = ggml_add(ctx0, cur, tm);        // broadcast over the frame axis
    cur = ggml_add(ctx0, cur, pos_emb);
    mark(cur, "nar_probe_emb");

    for (int il = 0; il < n_layer; ++il) {
        const Weights::Layer& layer = wt_.layers[il];

        ggml_tensor* h = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
        h = ggml_mul(ctx0, h, layer.nar_attn_norm);

        ggml_tensor* Q = ggml_mul_mat(ctx0, layer.nar_attn_q, h);
        ggml_tensor* K = ggml_mul_mat(ctx0, layer.nar_attn_k, h);
        ggml_tensor* V = ggml_mul_mat(ctx0, layer.nar_attn_v, h);

        Q = ggml_reshape_3d(ctx0, Q, head_dim, n_head, n_nar);
        K = ggml_reshape_3d(ctx0, K, head_dim, n_kv_head, n_nar);
        V = ggml_reshape_3d(ctx0, V, head_dim, n_kv_head, n_nar);

        Q = ggml_mul(ctx0, ggml_rms_norm(ctx0, Q, hp_.rms_norm_eps), layer.nar_attn_q_norm);
        K = ggml_mul(ctx0, ggml_rms_norm(ctx0, K, hp_.rms_norm_eps), layer.nar_attn_k_norm);

        // RoPE positions continue after the AR prefix; same NEOX (rotate-half)
        // convention as the AR graph.
        Q = ggml_rope_ext(ctx0, Q, write_idx, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                          hp_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        K = ggml_rope_ext(ctx0, K, write_idx, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                          hp_.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Same append path as the AR stage: the cache holds the AR prefix in
        // slots [0, ar_len) and this pass's K/V lands right behind it.
        ggml_tensor* k_new = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
        ggml_tensor* v_new = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));
        ggml_tensor* k_cache = ggml_set_rows(ctx0, kv_cache_.k[il], k_new, write_idx);
        ggml_tensor* v_cache = ggml_set_rows(ctx0, kv_cache_.v[il], v_new, write_idx);

        ggml_tensor* k = ggml_view_3d(ctx0, k_cache, head_dim, n_total, n_kv_head,
                                      k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor* v = ggml_view_3d(ctx0, v_cache, head_dim, n_total, n_kv_head,
                                      v_cache->nb[1], v_cache->nb[2], 0);

        // No mask: NAR queries attend to the whole key set (AR prefix + NAR),
        // matching the hybrid mask's NAR->AR and NAR->NAR rows.
        ggml_tensor* q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
        ggml_tensor* attn = ggml_flash_attn_ext(ctx0, q, k, v, nullptr,
                                                1.0f / std::sqrt((float)head_dim), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);

        attn = ggml_reshape_2d(ctx0, attn, n_embd, n_nar);
        cur = ggml_add(ctx0, cur, ggml_mul_mat(ctx0, layer.nar_attn_output, attn));

        ggml_tensor* h2 = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
        h2 = ggml_mul(ctx0, h2, layer.nar_ffn_norm);
        ggml_tensor* gate = ggml_silu(ctx0, ggml_mul_mat(ctx0, layer.nar_ffn_gate, h2));
        ggml_tensor* up = ggml_mul_mat(ctx0, layer.nar_ffn_up, h2);
        cur = ggml_add(ctx0, cur, ggml_mul_mat(ctx0, layer.nar_ffn_down, ggml_mul(ctx0, gate, up)));
        if (il == 0) {
            mark(cur, "nar_probe_l0");
        }
    }

    // model.norm is shared with the AR path.
    cur = ggml_rms_norm(ctx0, cur, hp_.rms_norm_eps);
    cur = ggml_mul(ctx0, cur, wt_.output_norm);

    cur = ggml_mul_mat(ctx0, wt_.llm2vae_w, cur);
    if (wt_.llm2vae_b) {
        cur = ggml_add(ctx0, cur, wt_.llm2vae_b);
    }
    mark(cur, "nar_probe_vel_full");

    // Drop the two pad frames: llm2vae(...)[0, 1:-1].
    cur = ggml_view_2d(ctx0, cur, latent_dim, n_nar - 2, cur->nb[1], cur->nb[1]);
    ggml_set_name(cur, "nar_velocity");
    ggml_set_output(cur);

    ggml_cgraph* gf = ggml_new_graph(ctx0);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

// -----------------------------------------------------------------------------
// NAR stage
// -----------------------------------------------------------------------------
//
// ar_tokens  full AR sequence: plan prefix + codec tokens (+CODEC_OFFSET) + MUSIC_END
// ar_len     len(ar_tokens)
// n_frames   number of codec frames (= number of latent frames)
//
// Returns latents [n_frames, latent_dim] row-major (the layout the VAE decoder
// and the reference's latent.npy use).
std::vector<float> YuE2Model::RunNAR(const std::vector<int>& ar_tokens, int ar_len,
                                     int n_frames, int context)
{
    const int latent_dim = hp_.latent_dim;
    if (n_frames < 1 || ar_len != (int)ar_tokens.size() || ar_len < n_frames + 1) {
        RS_LOG_ERR("NAR: inconsistent input (ar_len=%d, n_frames=%d, tokens=%zu)",
                   ar_len, n_frames, ar_tokens.size());
        return {};
    }
    const int n_prefix = ar_len - n_frames - 1;  // plan prefix without codec/MUSIC_END
    if (context < 1 || context > proto::kContext) {
        context = proto::kContext;
    }

    // protocol.chunk_ranges: one original chunk per (context - prefix - 3)/2 frames.
    const int chunk_size = std::min((context - n_prefix - 3) / 2, context);
    if (chunk_size < 1) {
        RS_LOG_ERR("NAR: prefix %d leaves no acoustic context in %d tokens", n_prefix, context);
        return {};
    }
    const int n_chunks = (n_frames + chunk_size - 1) / chunk_size;

    // Noise for the whole song: one draw, sliced per chunk (noise[a:b]).
    std::vector<float> noise;
    {
        const char* load = getenv("YUE2_NOISE_LOAD");
        if (load && *load) {
            bool ok = false;
            noise = LoadRawF32(load, (size_t)n_frames * latent_dim, ok);
            if (!ok) {
                return {};
            }
            RS_LOG_INFO("[parity] noise loaded from %s", load);
        } else {
            noise = TorchRandnCpu((int64_t)n_frames * latent_dim, gen_params_.seed);
        }
    }

    const int steps = gen_params_.ode_steps > 0 ? gen_params_.ode_steps : 32;
    const double dt = 1.0 / (double)steps;
    const double half_dt = dt / 2.0;

    RS_LOG_INFO("NAR: %d frames, %d chunk(s) of <= %d, %d ODE steps (%s)",
                n_frames, n_chunks, chunk_size, steps, gen_params_.ode_method.c_str());

    std::vector<float> latents((size_t)n_frames * latent_dim, 0.0f);
    size_t n_nonfinite = 0;

    for (int a = 0; a < n_frames; a += chunk_size) {
        const int b = std::min(a + chunk_size, n_frames);
        const int n_chunk = b - a;
        const int nar_len = n_chunk + 2;                 // one pad frame each side
        const int ar_chunk_len = n_prefix + n_chunk + 1; // prefix + codec + MUSIC_END
        const int n_total = ar_chunk_len + nar_len;

        if (n_total > hp_.max_pos) {
            RS_LOG_ERR("NAR: chunk needs %d positions, model context is %d", n_total, hp_.max_pos);
            return {};
        }
        if (!kv_cache_.Ensure(backend_, hp_, n_total)) {
            return {};
        }

        // Reuse the semantic pass's cache for the first chunk when it already
        // holds exactly this token sequence; otherwise (later chunks, or a
        // standalone call) prefill it here.
        const bool reuse = (a == 0 && kv_cache_.n_used == ar_chunk_len);
        if (!reuse) {
            std::vector<int> chunk_tokens(ar_tokens.begin(), ar_tokens.begin() + n_prefix);
            chunk_tokens.insert(chunk_tokens.end(), ar_tokens.begin() + n_prefix + a,
                                ar_tokens.begin() + n_prefix + b);
            chunk_tokens.push_back(proto::kMusicEnd);
            kv_cache_.Clear();
            if (!ARForward(chunk_tokens.data(), ar_chunk_len, 0, false, nullptr)) {
                RS_LOG_ERR("NAR: AR prefix prefill failed");
                return {};
            }
            RS_LOG_INFO("NAR: chunk %d prefilled %d AR tokens", a / chunk_size, ar_chunk_len);
        }

        // ---- ODE state, ggml layout: element (d, frame) at d + frame*latent_dim ----
        std::vector<float> state((size_t)latent_dim * n_chunk);
        for (int f = 0; f < n_chunk; ++f) {
            const float* src = noise.data() + (size_t)(a + f) * latent_dim;
            std::copy(src, src + latent_dim, state.begin() + (size_t)f * latent_dim);
        }

        // Padded graph input, rebuilt per evaluation (pad frames stay zero).
        std::vector<float> padded((size_t)latent_dim * nar_len, 0.0f);
        const std::vector<float> pos_emb = BuildLatentPosEmb(nar_len);
        std::vector<int32_t> write_idx((size_t)nar_len);
        for (int i = 0; i < nar_len; ++i) {
            write_idx[(size_t)i] = (int32_t)(ar_chunk_len + i);
        }

        // Parity probes: the first evaluation of the first chunk sees exactly the
        // inputs the reference sees, so its intermediates bisect the velocity.
        const char* probe_dir = getenv("YUE2_PROBE_DIR");
        int probe_evals = 0;

        // One velocity evaluation: raw_t is the (unshifted) reference timestep.
        auto velocity = [&](const std::vector<float>& st, double raw_t,
                            std::vector<float>& out) -> bool {
            for (int f = 0; f < n_chunk; ++f) {
                std::copy(st.begin() + (size_t)f * latent_dim,
                          st.begin() + (size_t)(f + 1) * latent_dim,
                          padded.begin() + (size_t)(f + 1) * latent_dim);
            }

            // time_embedder input: sigmoid-shifted raw timestep -> cos/sin table
            const float t_sig = 1.0f / (1.0f + std::exp(-(float)raw_t));
            const float shift = hp_.timestep_shift;
            const float ts = shift * t_sig / (1.0f + (shift - 1.0f) * t_sig);
            std::vector<float> t_emb(256);
            for (int j = 0; j < 128; ++j) {
                const float freq = std::exp(-std::log(10000.0f) * (float)j / 128.0f);
                const float ang = ts * freq;
                t_emb[(size_t)j] = std::cos(ang);
                t_emb[(size_t)(128 + j)] = std::sin(ang);
            }

            struct ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead() * 4096 + (1 << 20),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context* ctx0 = ggml_init(params);
            if (!ctx0) {
                RS_LOG_ERR("NAR: ggml_init failed");
                return false;
            }

            ggml_cgraph* gf = BuildNARGraph(ctx0, nar_len, ar_chunk_len, n_total);

            bool ok = true;
            if (!ggml_gallocr_alloc_graph(allocr_, gf)) {
                RS_LOG_ERR("NAR: graph allocation failed (%d tokens)", nar_len);
                ok = false;
            } else {
                ggml_tensor* t_state = ggml_graph_get_tensor(gf, "nar_state");
                ggml_tensor* t_time = ggml_graph_get_tensor(gf, "nar_time_emb");
                ggml_tensor* t_pos = ggml_graph_get_tensor(gf, "nar_pos_emb");
                ggml_tensor* t_idx = ggml_graph_get_tensor(gf, "nar_write_idx");

                ggml_backend_tensor_set(t_state, padded.data(), 0,
                                        padded.size() * sizeof(float));
                ggml_backend_tensor_set(t_time, t_emb.data(), 0, t_emb.size() * sizeof(float));
                // Both constant inputs are re-uploaded on every evaluation.
                // Pinning the buffer pointer across calls is not safe: the graph
                // allocator recycles an input tensor's buffer for later nodes
                // once its consumers have run, so the contents do not survive
                // the compute that follows the upload.
                ggml_backend_tensor_set(t_pos, pos_emb.data(), 0,
                                        pos_emb.size() * sizeof(float));
                ggml_backend_tensor_set(t_idx, write_idx.data(), 0,
                                        write_idx.size() * sizeof(int32_t));

                const enum ggml_status st_status = ggml_backend_graph_compute(backend_, gf);
                if (st_status != GGML_STATUS_SUCCESS) {
                    RS_LOG_ERR("NAR: compute failed with status %d", st_status);
                    ok = false;
                } else {
                    ggml_tensor* t_v = ggml_graph_get_tensor(gf, "nar_velocity");
                    out.resize((size_t)latent_dim * n_chunk);
                    ggml_backend_tensor_get(t_v, out.data(), 0, out.size() * sizeof(float));

                    if (probe_dir && *probe_dir && a == 0 && probe_evals == 0) {
                        auto dump = [&](const char* name, size_t n_bytes) {
                            ggml_tensor* t = ggml_graph_get_tensor(gf, name);
                            if (!t) {
                                RS_LOG_WARN("probe: %s not in the graph", name);
                                return;
                            }
                            std::vector<char> buf(n_bytes);
                            ggml_backend_tensor_get(t, buf.data(), 0, n_bytes);
                            std::string path = std::string(probe_dir) + "/" + name + ".bin";
                            std::ofstream pf(path, std::ios::binary);
                            pf.write(buf.data(), (std::streamsize)buf.size());
                            RS_LOG_INFO("probe: %s (%zu B) -> %s", name, n_bytes, path.c_str());
                        };
                        // The timestep sinusoid is deliberately not dumped: it is
                        // a 1 KB input tensor, and the graph allocator recycles an
                        // input's buffer as soon as its consumer has run, so its
                        // contents after the compute are unrelated to what was
                        // uploaded. (That recycling is why every constant input is
                        // re-uploaded per evaluation above.)
                        dump("nar_probe_emb", (size_t)hp_.n_embd * nar_len * sizeof(float));
                        dump("nar_probe_l0", (size_t)hp_.n_embd * nar_len * sizeof(float));
                        dump("nar_probe_vel_full", (size_t)latent_dim * nar_len * sizeof(float));
                        // AR prefix K/V of layer 0, first kv head: the NAR's whole
                        // view of the plan + codec tokens.
                        for (int is_k = 0; is_k < 2; ++is_k) {
                            ggml_tensor* c = is_k ? kv_cache_.k[0] : kv_cache_.v[0];
                            const size_t n_b = (size_t)ar_chunk_len * c->nb[1];
                            std::vector<char> buf(n_b);
                            ggml_backend_tensor_get(c, buf.data(), 0, n_b);
                            std::string path = std::string(probe_dir) +
                                               (is_k ? "/nar_ar_k0.bin" : "/nar_ar_v0.bin");
                            std::ofstream pf(path, std::ios::binary);
                            pf.write(buf.data(), (std::streamsize)buf.size());
                            RS_LOG_INFO("probe: ar_%s0 (%zu B) -> %s", is_k ? "k" : "v",
                                        n_b, path.c_str());
                        }
                    }
                    ++probe_evals;
                }
            }

            ggml_free(ctx0);
            return ok;
        };

        // ---- Midpoint solve (reference `solve`) ----
        std::vector<float> v1, v2, mid((size_t)latent_dim * n_chunk);
        const size_t chunk_begin = (size_t)a * latent_dim;
        for (int step = 0; step < steps; ++step) {
            const double t = 1.0 - (double)step * dt;
            if (!velocity(state, RawTimestep(t), v1)) {
                return {};
            }
            for (size_t i = 0; i < state.size(); ++i) {
                mid[i] = state[i] - v1[i] * (float)half_dt;
            }
            if (!velocity(mid, RawTimestep(t - half_dt), v2)) {
                return {};
            }
            for (size_t i = 0; i < state.size(); ++i) {
                state[i] -= v2[i] * (float)dt;
            }
        }

        for (size_t i = 0; i < state.size(); ++i) {
            if (!std::isfinite(state[i])) {
                ++n_nonfinite;
            }
            latents[chunk_begin + i] = state[i];
        }
        RS_LOG_INFO("NAR: chunk %d/%d done (frames [%d,%d))", a / chunk_size + 1, n_chunks, a, b);
    }

    if (n_nonfinite > 0) {
        RS_LOG_WARN("NAR: %zu non-finite latent values (the reference raises here)", n_nonfinite);
    }

    // Parity hook: raw f32 [n_frames, latent_dim] — np.fromfile(path, np.float32).reshape(-1, 64)
    const char* dump = getenv("YUE2_LATENT_DUMP");
    if (dump && *dump) {
        std::ofstream out(dump, std::ios::binary);
        if (out) {
            out.write(reinterpret_cast<const char*>(latents.data()),
                      (std::streamsize)(latents.size() * sizeof(float)));
            RS_LOG_INFO("NAR: latents dumped to %s", dump);
        }
    }

    RS_LOG_INFO("NAR: produced %d latent frames (%.2f s at 25 fps)", n_frames, n_frames / 25.0);
    return latents;
}

// Convenience wrapper: semantic codec tokens (no CODEC_OFFSET) -> latents.
// Needs the plan prefix from GenerateABC (abc_tokens_) and the semantic AR pass.
std::vector<float> YuE2Model::GenerateLatents(const std::vector<int>& tokens)
{
    const int n_codec = (int)tokens.size();
    if (n_codec < 1) {
        RS_LOG_ERR("GenerateLatents: no codec tokens");
        return {};
    }
    if (abc_tokens_.empty() && gen_params_.cot != "off") {
        RS_LOG_ERR("GenerateLatents: no ABC tokens (run GenerateABC first)");
        return {};
    }

    // Same sequence the semantic AR pass fed its cache, rebuilt from the stored
    // plan tokens (never by re-tokenizing the decoded ABC text).
    std::vector<int> ar_tokens = TokenPrefixes(gen_params_.cot, abc_tokens_);
    if (gen_params_.cot == "off") {
        ar_tokens = TokenPrefixes("off", {});
    }
    for (int t : tokens) {
        if (t < 0 || t >= proto::kCodecSize) {
            RS_LOG_ERR("GenerateLatents: codec token %d out of range", t);
            return {};
        }
        ar_tokens.push_back(t + proto::kCodecOffset);
    }
    ar_tokens.push_back(proto::kMusicEnd);

    return RunNAR(ar_tokens, (int)ar_tokens.size(), n_codec, proto::kContext);
}

} // namespace yue2
