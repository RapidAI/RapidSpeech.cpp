#pragma once

// YuE2-3B AR–NAR music generation model.
//
// Pipeline (text-to-music):
//   1. AR stage: style + lyrics → ABC notation score + semantic tokens
//   2. NAR stage: flow matching (ODE) → acoustic latents (64-dim)
//   3. VAE decoder: latents → 48kHz stereo audio
//
// Architecture:
//   - 28-layer Transformer (2048d, 16 heads, GQA with 8 KV heads)
//   - Dual-path per layer: AR (causal) + NAR (bidirectional)
//   - RoPE (theta=1M), RMSNorm, SwiGLU MLP
//   - vocab_size=184704 (ABC notation + semantic tokens)
//
// This file declares the weight pointers and public model class.
// Forward graphs are in yue2_ar.cpp (AR stage) and yue2_nar.cpp (NAR stage).

#include "../core/rs_context.h"
#include "../core/rs_model.h"
#include "../frontend/tiktoken_bpe.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declarations
struct rs_context_t;
class ISpeechModel;

namespace yue2 {

// -----------------------------------------------------------------------------
// Hyperparameters (populated from GGUF metadata)
// -----------------------------------------------------------------------------
struct HParams
{
    // Transformer architecture
    int n_layer       = 28;
    int n_embd        = 2048;
    int n_head        = 16;
    int n_kv_head     = 8;
    int head_dim      = 128;    // = n_embd / n_head
    int ff_dim        = 6144;   // intermediate_size
    int vocab_size    = 184704;
    int max_pos       = 24576;

    // RoPE
    float rope_theta  = 1000000.0f;

    // RMSNorm
    float rms_norm_eps = 1e-6f;

    // NAR flow matching
    int latent_dim         = 64;
    int max_latent_frames  = 24576;
    float timestep_shift   = 1.0f;
    std::string latent_type = "vae";

    // ODE solver config (runtime)
    int ode_steps          = 32;
    std::string ode_method = "midpoint";
};

// -----------------------------------------------------------------------------
// Weight tensors (AR + NAR dual-path)
// -----------------------------------------------------------------------------
struct Weights
{
    // ---- Embeddings ----
    ggml_tensor* token_embd = nullptr;       // [vocab_size, n_embd]
    ggml_tensor* output_norm = nullptr;      // [n_embd]
    ggml_tensor* lm_head = nullptr;          // [vocab_size, n_embd]

    // ---- NAR auxiliary heads ----
    ggml_tensor* llm2vae_w = nullptr;        // [n_embd, latent_dim]
    ggml_tensor* llm2vae_b = nullptr;        // [latent_dim]
    ggml_tensor* vae2llm_w = nullptr;        // [latent_dim, n_embd]
    ggml_tensor* vae2llm_b = nullptr;        // [n_embd]

    // Time embedder (for NAR flow matching timestep conditioning)
    ggml_tensor* time_mlp0_w = nullptr;      // [n_embd, 256]
    ggml_tensor* time_mlp0_b = nullptr;      // [n_embd]
    ggml_tensor* time_mlp2_w = nullptr;      // [n_embd, n_embd]
    ggml_tensor* time_mlp2_b = nullptr;      // [n_embd]

    // Latent position embedding (for NAR acoustic latents)
    ggml_tensor* latent_pos_embd = nullptr;  // [max_latent_frames, n_embd]

    // ---- Transformer layers (dual-path: AR + NAR) ----
    struct Layer
    {
        // AR path (causal self-attention for autoregressive generation)
        ggml_tensor* attn_norm = nullptr;
        ggml_tensor* attn_q = nullptr;
        ggml_tensor* attn_k = nullptr;
        ggml_tensor* attn_v = nullptr;
        ggml_tensor* attn_q_norm = nullptr;  // QK normalization
        ggml_tensor* attn_k_norm = nullptr;
        ggml_tensor* attn_output = nullptr;

        ggml_tensor* ffn_norm = nullptr;
        ggml_tensor* ffn_gate = nullptr;     // SwiGLU gate
        ggml_tensor* ffn_up = nullptr;       // SwiGLU up
        ggml_tensor* ffn_down = nullptr;     // SwiGLU down

        // NAR path (bidirectional self-attention for flow matching)
        ggml_tensor* nar_attn_norm = nullptr;
        ggml_tensor* nar_attn_q = nullptr;
        ggml_tensor* nar_attn_k = nullptr;
        ggml_tensor* nar_attn_v = nullptr;
        ggml_tensor* nar_attn_q_norm = nullptr;
        ggml_tensor* nar_attn_k_norm = nullptr;
        ggml_tensor* nar_attn_output = nullptr;

        ggml_tensor* nar_ffn_norm = nullptr;
        ggml_tensor* nar_ffn_gate = nullptr;
        ggml_tensor* nar_ffn_up = nullptr;
        ggml_tensor* nar_ffn_down = nullptr;
    };

    std::vector<Layer> layers;
};

// -----------------------------------------------------------------------------
// VAE decoder weights (Oobleck architecture)
// -----------------------------------------------------------------------------
struct VAEResUnit
{
    ggml_tensor* snake1_alpha = nullptr;
    ggml_tensor* snake1_beta = nullptr;
    ggml_tensor* conv1_weight_v = nullptr;
    ggml_tensor* conv1_weight_g = nullptr;
    ggml_tensor* conv1_bias = nullptr;
    ggml_tensor* snake2_alpha = nullptr;
    ggml_tensor* snake2_beta = nullptr;
    ggml_tensor* conv2_weight_v = nullptr;
    ggml_tensor* conv2_weight_g = nullptr;
    ggml_tensor* conv2_bias = nullptr;
};

struct VAEStage
{
    ggml_tensor* up_alpha = nullptr;
    ggml_tensor* up_beta = nullptr;
    ggml_tensor* up_conv_weight_v = nullptr;
    ggml_tensor* up_conv_weight_g = nullptr;
    ggml_tensor* up_conv_bias = nullptr;
    std::vector<VAEResUnit> res_units;
};

struct VAEWeights
{
    ggml_tensor* in_conv_weight_v = nullptr;
    ggml_tensor* in_conv_weight_g = nullptr;
    ggml_tensor* in_conv_bias = nullptr;
    std::vector<VAEStage> stages;
    ggml_tensor* out_alpha = nullptr;
    ggml_tensor* out_beta = nullptr;
    ggml_tensor* out_conv_weight_v = nullptr;
    ggml_tensor* out_conv_weight_g = nullptr;
    ggml_tensor* out_conv_bias = nullptr;
};

// -----------------------------------------------------------------------------
// AR KV cache — persistent backend buffer shared with the NAR stage
// -----------------------------------------------------------------------------
//
// Layout per layer: one 3D tensor [head_dim, n_ctx, n_kv_head], which is
// exactly the layout ggml_flash_attn_ext documents for k/v
// ("k: [n_embd_k, n_kv, n_head_kv]"), so attention reads the cache zero-copy.
//
// The graph appends with ggml_set_rows(cache, new_rows, write_idx) where
// new_rows is [head_dim, n_tokens, n_kv_head] F32 (set_rows requires an F32
// source and dst->ne[2] == src->ne[2]) — only the new columns are written, the
// history is never re-copied. The same buffer is read by the NAR stage as its
// AR-prefix key/value set, matching the reference CachedNAR, which caches the
// K/V of the AR prefix per layer.
struct KVCache
{
    int n_ctx     = 0;   // capacity in tokens
    int n_used    = 0;   // written tokens
    int n_layer   = 0;
    int n_kv_head = 0;
    int head_dim  = 0;
    bool use_f16  = true;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor*> k;  // [head_dim, n_ctx, n_kv_head]
    std::vector<ggml_tensor*> v;

    // Allocate (or grow) the cache. Growing preserves the written history.
    bool Ensure(ggml_backend_t backend, const HParams& hp, int n_ctx_needed);
    void Free();
    void Clear() { n_used = 0; }
};

// -----------------------------------------------------------------------------
// Token protocol (yue2/protocol.py, PROTOCOL_VERSION "yue2-native-v1")
// -----------------------------------------------------------------------------
namespace proto
{
constexpr int kEod        = 151643;  // <|endoftext|>: leads every prompt
constexpr int kAbcStart   = 151847;
constexpr int kAbcEnd     = 151848;
constexpr int kMusicStart = 151851;
constexpr int kMusicEnd   = 151852;
constexpr int kCodecOffset = 151853;
constexpr int kCodecSize   = 32768;
constexpr int kContext     = 24576;

// instr, then "\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
const char* InstructionText(const std::string& cot);
} // namespace proto

// -----------------------------------------------------------------------------
// Per-stage sampling parameters (mirrors protocol.Sampling)
// -----------------------------------------------------------------------------
struct Sampling
{
    float temperature   = 1.0f;
    float top_p         = 0.95f;
    int   top_k         = 100;
    float repetition_penalty = 1.2f;
    int   penalty_window = 50;
    int   min_tokens    = 200;
    int   max_tokens    = 9000;
};

// -----------------------------------------------------------------------------
// Public model interface
// -----------------------------------------------------------------------------
class YuE2Model : public ISpeechModel
{
public:
    YuE2Model();
    ~YuE2Model() override;

    // ---- ISpeechModel interface ----
    bool Load(const std::unique_ptr<rs_context_t>& ctx, ggml_backend_t backend) override;
    void Free();

    const RSModelMeta& GetMeta() const override;
    std::shared_ptr<RSState> CreateState() override {
        // YuE2 doesn't use RSState for generation, but return a dummy to satisfy RSProcessor
        return std::make_shared<RSState>();
    }

    std::string GetTranscription(RSState& state) override { return ""; }

    // Encoding/decoding not used for music generation
    bool Encode(const std::vector<float>& audio, RSState& state,
                ggml_backend_sched_t sched) override { return false; }
    bool Decode(RSState& state, ggml_backend_sched_t sched) override { return false; }


    // Text-to-music generation (ISpeechModel standard interface)
    bool PushText(RSState& state, const char* text, const char* lang,
                  const char* instruct) override;

    bool Generate(RSState& state, ggml_backend_sched_t sched);

    // Retrieve generated audio
    bool GetAudio(RSState& state, std::vector<float>& pcm_out, int& sample_rate) {
        (void)state;
        if (generated_pcm_.empty()) return false;
        pcm_out = std::move(generated_pcm_);
        sample_rate = generated_sample_rate_;
        return true;
    }

    // ---- YuE2-specific API ----

    // Set music generation parameters
    struct GenParams
    {
        std::string style;        // Style description (e.g., "upbeat pop")
        std::string lyrics;       // Song lyrics
        std::string cot = "full"; // "full", "melody", or "off"

        // ABC (plan) stage sampling — protocol.GenerationConfig.abc
        Sampling abc = {/*temperature*/ 0.7f, /*top_p*/ 0.9f, /*top_k*/ 30,
                        /*repetition_penalty*/ 1.005f, /*penalty_window*/ 100,
                        /*min_tokens*/ 32, /*max_tokens*/ 4096};

        // Semantic (codec) stage sampling — protocol.GenerationConfig.semantic
        Sampling semantic;  // defaults: 1.0 / 0.95 / 100 / 1.2 / 50 / 200 / 9000

        // NAR flow matching
        int ode_steps = 32;
        std::string ode_method = "midpoint";

        // Random seed (both AR stages and the NAR noise reset to it)
        uint32_t seed = 831001;
    };

    void SetGenParams(const GenParams& params);

    const GenParams& GetGenParams() const { return gen_params_; }

    // Set style/lyrics directly, bypassing the "style: <style> | lyrics: <lyrics>"
    // string format that PushText() parses.
    void SetMusicInput(const std::string& style, const std::string& lyrics);

    // Number of channels in generated_pcm_ (interleaved). YuE2 synthesizes
    // 48 kHz stereo.
    int GetAudioChannels() const { return 2; }

    // Generate ABC notation score (AR stage).
    std::string GenerateABC(const std::string& style, const std::string& lyrics);

    // Generate acoustic latents from tokens (NAR stage).
    std::vector<float> GenerateLatents(const std::vector<int>& tokens);
    // Decode latents to audio (VAE decoder, requires separate GGUF)
    std::vector<float> DecodeLatents(const std::vector<float>& latents);

    // Last ABC score produced by the plan stage (for callers/reporting).
    const std::string& GetABCText() const { return abc_text_; }

private:
    // ---- Internal state ----
    HParams hp_;
    Weights wt_;
    VAEWeights vae_wt_;
    KVCache kv_cache_;
    RSModelMeta meta_;

    rs_context_t* ctx_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    ggml_gallocr_t allocr_ = nullptr;

    GenParams gen_params_;
    std::mt19937 rng_;

    // Accumulated input
    std::string style_text_;
    std::string lyrics_text_;

    // Generated output (stored for retrieval)
    std::vector<float> generated_pcm_;
    int generated_sample_rate_ = 48000;

    // Plan/semantic stage results (kept so the NAR can reuse the AR KV cache)
    std::string abc_text_;
    std::vector<int> abc_tokens_;   // exact plan-stage ids (never re-tokenized)
    std::vector<int> semantic_tokens_;
    int ar_cache_len_ = 0;   // tokens written by the semantic AR pass

    // Tokenizer (qwen.tiktoken BPE, stored in the GGUF metadata)
    rstk::TiktokenTokenizer tokenizer_;

    // Synthesized latent position embedding rows [n_embd, n] (host side);
    // the checkpoint's latent_pos_embed.pe is the textbook sinusoidal table and
    // is rebuilt here instead of being stored (24576 x 2048 x 4 B).
    std::vector<float> BuildLatentPosEmb(int n_rows) const;

    // VAE decoder available
    bool has_vae_decoder_ = false;

    // Separate VAE GGUF context (if loaded from separate file)
    gguf_context* vae_ctx_gguf_ = nullptr;
    ggml_context* vae_ctx_gguf_data_ = nullptr;

    // Context holding VAE weights with folded weight-norm (w = g*v/||v||),
    // and the backend buffer its tensors live in. Keeping the tensors in a
    // plain ggml context (no buffer) makes the Metal backend segfault.
    ggml_context* vae_fold_ctx_ = nullptr;
    ggml_backend_buffer_t vae_fold_buffer_ = nullptr;

    // ---- Forward passes ----

    // AR stage: run the tokenizer/protocol prompt and sample tokens.
    // phase: "abc" (ends on ABC_END) or "semantic" (ends on MUSIC_END).
    std::vector<int> RunAR(const std::vector<int>& prompt_tokens,
                           const Sampling& sampling, const char* phase);

    // Semantic AR stage (stage 2): codec tokens for the plan in abc_tokens_.
    // Leaves its full prefix in the KV cache for the NAR stage.
    bool RunSemanticStage();

    // One AR graph pass over `n_tokens` tokens placed at cache slots
    // [n_past, n_past + n_tokens). Advances kv_cache_.n_used; `scores`
    // receives the last position's logits when `need_logits` is set.
    bool ARForward(const int* ids, int n_tokens, int n_past, bool need_logits,
                   std::vector<float>* scores);

    // NAR stage: flow-matching ODE over the acoustic latents.
    std::vector<float> RunNAR(const std::vector<int>& ar_tokens, int ar_len,
                              int n_frames, int context);

    // Helper: build the AR computation graph (prefill / decode / cache-only
    // prefill of the NAR's ar_tokens).
    //   n_tokens  tokens fed in this pass
    //   n_past    tokens already in the cache
    //   n_used    cache length visible to attention (n_past + n_tokens)
    //   need_logits  emit the last-position logits output
    ggml_cgraph* BuildARGraph(ggml_context* ctx0, int n_tokens, int n_past,
                              int n_used, bool need_logits);

    // Helper: causal F16 attention mask for a multi-token pass.
    void FillCausalMask(ggml_tensor* mask, int n_used, int n_tokens, int n_past);

    // Helper: load VAE decoder weights
    bool LoadVAEWeights(struct ggml_context* weight_ctx);

    // Helper: build VAE decoder graph
    struct ggml_tensor* BuildVAEDecoder(struct ggml_context* ctx,
                                        struct ggml_tensor* latents);

    // Helper: decode one VAE tile (latents [64, T] time-major) to planar stereo.
    std::vector<float> DecodeVAETile(ggml_backend_t backend, const float* latents_tmem,
                                     int n_frames);

    // Helper: build the NAR velocity graph (one midpoint step).
    ggml_cgraph* BuildNARGraph(ggml_context* ctx0, int n_nar, int ar_len,
                               int n_total);

    // Sampling (protocol.distribution + multinomial)
    int SampleToken(std::vector<float>& scores, const Sampling& sampling,
                    const std::vector<int>& history, int step, bool abc_phase,
                    std::mt19937& rng);

    // Protocol helpers
    static std::string BuildPromptText(const std::string& cot,
                                       const std::string& style,
                                       const std::string& lyrics);
    std::vector<int> TokenPrefixes(const std::string& cot,
                                   const std::vector<int>& abc_ids) const;
};

} // namespace yue2
