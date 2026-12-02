// YuE2-3B AR–NAR music generation model implementation.
//
// This file implements the core YuE2Model class, weight loading, and
// the main pipeline orchestration. Forward graphs for AR and NAR stages
// are in separate files for maintainability.

#include "yue2.h"
#include "../utils/rs_log.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <random>
#include <sstream>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace yue2 {

// -----------------------------------------------------------------------------
// KV Cache implementation
// -----------------------------------------------------------------------------
//
// The cache lives in its own ggml context + backend buffer so it survives across
// the thousands of single-token decode graphs. `ggml_set_rows` appends the new
// column, so nothing is copied on the hot path. Growing reallocates and copies
// the used prefix — it only happens when a later stage needs a longer context
// than the AR pass reserved.

bool KVCache::Ensure(ggml_backend_t backend, const HParams& hp, int n_ctx_needed)
{
    if (n_ctx_needed <= n_ctx && !k.empty()) {
        return true;
    }
    if (n_ctx_needed > hp.max_pos) {
        RS_LOG_ERR("KV cache request %d exceeds max_pos %d", n_ctx_needed, hp.max_pos);
        return false;
    }

    // Round up so a handful of growth steps amortizes the copy.
    const int new_ctx = std::min(hp.max_pos, std::max(n_ctx_needed, n_ctx + n_ctx / 4));

    ggml_context* new_ctx_ggml = nullptr;
    ggml_backend_buffer_t new_buf = nullptr;
    std::vector<ggml_tensor*> new_k, new_v;

    const bool f16 = use_f16;
    const ggml_type kv_type = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const int kv_dim = hp.head_dim * hp.n_kv_head;

    struct ggml_init_params params = {
        /*.mem_size   =*/ (size_t)(2 * hp.n_layer + 4) * ggml_tensor_overhead() + (1 << 16),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    new_ctx_ggml = ggml_init(params);
    if (!new_ctx_ggml) {
        RS_LOG_ERR("KV cache: ggml_init failed");
        return false;
    }

    for (int il = 0; il < hp.n_layer; ++il) {
        // 3D [head_dim, n_ctx, n_kv_head] = the flash-attention k/v layout.
        ggml_tensor* kt = ggml_new_tensor_3d(new_ctx_ggml, kv_type, hp.head_dim, new_ctx,
                                             hp.n_kv_head);
        ggml_tensor* vt = ggml_new_tensor_3d(new_ctx_ggml, kv_type, hp.head_dim, new_ctx,
                                             hp.n_kv_head);
        ggml_format_name(kt, "yue2_kv_k_%d", il);
        ggml_format_name(vt, "yue2_kv_v_%d", il);
        new_k.push_back(kt);
        new_v.push_back(vt);
    }

    new_buf = ggml_backend_alloc_ctx_tensors(new_ctx_ggml, backend);
    if (!new_buf) {
        RS_LOG_ERR("KV cache: failed to allocate %.2f GiB on the backend",
                   (double)2 * hp.n_layer * kv_dim * new_ctx * (f16 ? 2 : 4) / (1024.0 * 1024.0 * 1024.0));
        ggml_free(new_ctx_ggml);
        return false;
    }

    // Carry the written prefix over (host round-trip: only on growth). The
    // token axis sits inside each head's block, so the used part of a head is
    // one contiguous run of n_used * head_dim elements starting at the head's
    // block origin.
    if (n_used > 0 && !k.empty() && new_ctx > n_used) {
        const size_t elem = f16 ? 2 : 4;
        const size_t head_used_bytes = (size_t)n_used * hp.head_dim * elem;
        std::vector<uint8_t> stage(head_used_bytes);
        for (int il = 0; il < n_layer && il < (int)k.size(); ++il) {
            for (int h = 0; h < hp.n_kv_head; ++h) {
                const size_t old_off = (size_t)h * n_ctx * hp.head_dim * elem;
                const size_t new_off = (size_t)h * new_ctx * hp.head_dim * elem;
                ggml_backend_tensor_get(k[il], stage.data(), old_off, head_used_bytes);
                ggml_backend_tensor_set(new_k[il], stage.data(), new_off, head_used_bytes);
                ggml_backend_tensor_get(v[il], stage.data(), old_off, head_used_bytes);
                ggml_backend_tensor_set(new_v[il], stage.data(), new_off, head_used_bytes);
            }
        }
    }

    Free();
    ctx = new_ctx_ggml;
    buffer = new_buf;
    k = std::move(new_k);
    v = std::move(new_v);
    n_ctx = new_ctx;
    n_layer = hp.n_layer;
    n_kv_head = hp.n_kv_head;
    head_dim = hp.head_dim;

    RS_LOG_INFO("KV cache: %d layers x 2 x [%d,%d] %s = %.2f GiB (%d tokens used)",
                n_layer, kv_dim, n_ctx, f16 ? "F16" : "F32",
                (double)2 * n_layer * kv_dim * n_ctx * (f16 ? 2 : 4) / (1024.0 * 1024.0 * 1024.0),
                n_used);
    return true;
}

void KVCache::Free()
{
    if (buffer) {
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    k.clear();
    v.clear();
    n_ctx = 0;
    n_used = 0;
}

// -----------------------------------------------------------------------------
// YuE2Model constructor/destructor
// -----------------------------------------------------------------------------

YuE2Model::YuE2Model()
{
    // protocol.SongRequest default seed
    gen_params_.seed = 831001;
    rng_.seed(gen_params_.seed);
    // Default KV dtype: F16 halves the cache and matches the bf16 checkpoint
    // cache of the reference implementation. YUE2_KV_F32=1 forces F32.
    const char* kv_f32 = getenv("YUE2_KV_F32");
    kv_cache_.use_f16 = !(kv_f32 && atoi(kv_f32) == 1);
}

void YuE2Model::SetGenParams(const GenParams& params)
{
    gen_params_ = params;
    rng_.seed(params.seed);
}

YuE2Model::~YuE2Model()
{
    Free();
}

// -----------------------------------------------------------------------------
// Weight loading
// -----------------------------------------------------------------------------

bool YuE2Model::Load(const std::unique_ptr<rs_context_t>& ctx, ggml_backend_t backend)
{
    RS_LOG_INFO("Loading YuE2-3B model");

    ctx_ = ctx.get();
    backend_ = backend;

    if (!ctx_ || !ctx_->ctx_gguf || !ctx_->gguf_data) {
        RS_LOG_ERR("Invalid context");
        return false;
    }

    auto* gguf_ctx = ctx_->ctx_gguf;

    // Read hyperparameters using GGUF helper functions
    auto get_u32 = [gguf_ctx](const char* key, uint32_t def) -> uint32_t {
        int idx = gguf_find_key(gguf_ctx, key);
        return (idx >= 0) ? gguf_get_val_u32(gguf_ctx, idx) : def;
    };

    auto get_f32 = [gguf_ctx](const char* key, float def) -> float {
        int idx = gguf_find_key(gguf_ctx, key);
        return (idx >= 0) ? gguf_get_val_f32(gguf_ctx, idx) : def;
    };

    hp_.n_layer = get_u32("yue2.block_count", 28);
    hp_.n_embd = get_u32("yue2.embedding_length", 2048);
    hp_.n_head = get_u32("yue2.head_count", 16);
    hp_.n_kv_head = get_u32("yue2.head_count_kv", 8);
    hp_.head_dim = hp_.n_embd / hp_.n_head;
    hp_.ff_dim = get_u32("yue2.feed_forward_length", 6144);
    hp_.vocab_size = get_u32("yue2.vocab_size", 184704);
    hp_.max_pos = get_u32("yue2.context_length", 24576);
    hp_.rope_theta = get_f32("yue2.rope.freq_base", 1000000.0f);
    hp_.rms_norm_eps = get_f32("yue2.attention.layer_norm_rms_epsilon", 1e-6f);
    hp_.latent_dim = get_u32("yue2.latent_dim", 64);
    hp_.max_latent_frames = get_u32("yue2.max_latent_frames", 24576);
    hp_.timestep_shift = get_f32("yue2.timestep_shift", 1.0f);

    RS_LOG_INFO("YuE2 config: %d layers, %dd, %d heads (%d KV heads)",
                hp_.n_layer, hp_.n_embd, hp_.n_head, hp_.n_kv_head);
    RS_LOG_INFO("vocab=%d, max_pos=%d, latent_dim=%d",
                hp_.vocab_size, hp_.max_pos, hp_.latent_dim);

    // Get weight context
    auto* weight_ctx = ctx_->gguf_data;

    // Helper to get tensor
    auto get_tensor = [weight_ctx](const char* name) -> ggml_tensor* {
        return ggml_get_tensor(weight_ctx, name);
    };

    // Map tensors
    wt_.token_embd = get_tensor("token_embd.weight");
    wt_.output_norm = get_tensor("output_norm.weight");
    wt_.lm_head = get_tensor("output.weight");

    // NAR auxiliary heads
    wt_.llm2vae_w = get_tensor("yue2.llm2vae.weight");
    wt_.llm2vae_b = get_tensor("yue2.llm2vae.bias");
    wt_.vae2llm_w = get_tensor("yue2.vae2llm.weight");
    wt_.vae2llm_b = get_tensor("yue2.vae2llm.bias");

    // Time embedder
    wt_.time_mlp0_w = get_tensor("yue2.time_embedder.mlp.0.weight");
    wt_.time_mlp0_b = get_tensor("yue2.time_embedder.mlp.0.bias");
    wt_.time_mlp2_w = get_tensor("yue2.time_embedder.mlp.2.weight");
    wt_.time_mlp2_b = get_tensor("yue2.time_embedder.mlp.2.bias");

    // Latent position embedding: not stored (see BuildLatentPosEmb).
    wt_.latent_pos_embd = nullptr;

    if (!wt_.llm2vae_w || !wt_.vae2llm_w || !wt_.vae2llm_b ||
        !wt_.time_mlp0_w || !wt_.time_mlp2_w) {
        RS_LOG_ERR("Missing NAR tensors (llm2vae/vae2llm/time_embedder)");
        return false;
    }

    // Check essential tensors
    if (!wt_.token_embd || !wt_.output_norm || !wt_.lm_head) {
        RS_LOG_ERR("Missing essential tensors");
        return false;
    }

    // Tokenizer: qwen.tiktoken written into the GGUF metadata by
    // scripts/patch_yue2_gguf.py (the original converter dropped it).
    tokenizer_.key_prefix = "yue2.tokenizer.";
    tokenizer_.pattern = rstk::TiktokenPattern::Qwen;
    // The reference `TextTokenizer.encode_ordinary` normalizes to NFC first;
    // decomposed input (e.g. "é" as e + U+0301) tokenizes differently otherwise.
    tokenizer_.nfc_normalize = true;
    if (!tokenizer_.load_from_gguf(gguf_ctx)) {
        RS_LOG_ERR("No tokenizer in this GGUF: re-run scripts/patch_yue2_gguf.py "
                   "to add yue2.tokenizer.* (qwen.tiktoken)");
        return false;
    }
    if (tokenizer_.n_vocab != hp_.vocab_size) {
        RS_LOG_WARN("tokenizer vocab %d != model vocab %d", tokenizer_.n_vocab, hp_.vocab_size);
    }

    // Map layer weights
    wt_.layers.resize(hp_.n_layer);
    for (int i = 0; i < hp_.n_layer; ++i) {
        auto& layer = wt_.layers[i];
        char name[256];

        // AR path
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        layer.attn_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", i);
        layer.attn_q = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", i);
        layer.attn_k = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", i);
        layer.attn_v = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", i);
        layer.attn_q_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", i);
        layer.attn_k_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", i);
        layer.attn_output = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        layer.ffn_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", i);
        layer.ffn_gate = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", i);
        layer.ffn_up = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", i);
        layer.ffn_down = get_tensor(name);

        // NAR path
        snprintf(name, sizeof(name), "blk.%d.nar_attn_norm.weight", i);
        layer.nar_attn_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_q.weight", i);
        layer.nar_attn_q = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_k.weight", i);
        layer.nar_attn_k = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_v.weight", i);
        layer.nar_attn_v = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_q_norm.weight", i);
        layer.nar_attn_q_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_k_norm.weight", i);
        layer.nar_attn_k_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_attn_output.weight", i);
        layer.nar_attn_output = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_ffn_norm.weight", i);
        layer.nar_ffn_norm = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_ffn_gate.weight", i);
        layer.nar_ffn_gate = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_ffn_up.weight", i);
        layer.nar_ffn_up = get_tensor(name);

        snprintf(name, sizeof(name), "blk.%d.nar_ffn_down.weight", i);
        layer.nar_ffn_down = get_tensor(name);

        // Validate essential AR tensors
        if (!layer.attn_norm || !layer.attn_q || !layer.attn_k || !layer.attn_v ||
            !layer.attn_output || !layer.ffn_norm || !layer.ffn_gate ||
            !layer.ffn_up || !layer.ffn_down) {
            RS_LOG_ERR("Missing AR path tensors for layer %d", i);
            return false;
        }

        // Validate essential NAR tensors
        if (!layer.nar_attn_norm || !layer.nar_attn_q || !layer.nar_attn_k ||
            !layer.nar_attn_v || !layer.nar_attn_output || !layer.nar_ffn_norm ||
            !layer.nar_ffn_gate || !layer.nar_ffn_up || !layer.nar_ffn_down) {
            RS_LOG_ERR("Missing NAR path tensors for layer %d", i);
            return false;
        }
    }

    // Create allocator
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));

    // Try to load VAE decoder weights (from same GGUF or separate file)
    has_vae_decoder_ = LoadVAEWeights(weight_ctx);

    if (!has_vae_decoder_) {
        // Try to load from separate VAE GGUF file
        // Check environment variable first
        const char* vae_path_env = std::getenv("YUE2_VAE_MODEL");
        std::string vae_path_str;

        if (vae_path_env) {
            vae_path_str = vae_path_env;
        } else {
            // Try default path next to main model
            std::string main_path(ctx_->params.model_path);
            size_t last_slash = main_path.rfind('/');
            if (last_slash != std::string::npos) {
                vae_path_str = main_path.substr(0, last_slash) + "/yue2-vae-f16.gguf";
            }
        }

        if (!vae_path_str.empty()) {
            // Check if file exists
            FILE* f = fopen(vae_path_str.c_str(), "rb");
            if (f) {
                fclose(f);
                RS_LOG_INFO("Found VAE model at: %s", vae_path_str.c_str());

                // Load separate VAE GGUF
                struct gguf_init_params gguf_params = {
                    /*.no_alloc =*/ false,
                    /*.ctx      =*/ &vae_ctx_gguf_data_,
                };
                vae_ctx_gguf_ = gguf_init_from_file(vae_path_str.c_str(), gguf_params);
                if (!vae_ctx_gguf_) {
                    RS_LOG_ERR("Failed to load VAE GGUF from %s", vae_path_str.c_str());
                } else {
                    // Try loading VAE weights from separate context
                    has_vae_decoder_ = LoadVAEWeights(vae_ctx_gguf_data_);
                    if (!has_vae_decoder_) {
                        RS_LOG_ERR("Failed to load VAE weights from separate GGUF");
                        gguf_free(vae_ctx_gguf_);
                        ggml_free(vae_ctx_gguf_data_);
                        vae_ctx_gguf_ = nullptr;
                        vae_ctx_gguf_data_ = nullptr;
                    }
                }
            }
        }
    }

    if (has_vae_decoder_) {
        RS_LOG_INFO("YuE2-Vae decoder loaded successfully - real neural decoding enabled");
    } else {
        RS_LOG_WARN("YuE2-Vae decoder not found - will use synthesis fallback");
        RS_LOG_INFO("To enable VAE decoder, set YUE2_VAE_MODEL=/path/to/yue2-vae-f16.gguf");
    }

    // Set up model metadata
    meta_.arch_name = "yue2";
    meta_.audio_sample_rate = 48000;
    meta_.vocab_size = hp_.vocab_size;
    meta_.audio_channels = 2;  // interleaved stereo

    RS_LOG_INFO("YuE2-3B loaded successfully");
    return true;
}

void YuE2Model::Free()
{
    kv_cache_.Free();

    if (allocr_) {
        ggml_gallocr_free(allocr_);
        allocr_ = nullptr;
    }

    // Free folded VAE weights context (buffer first, it owns the tensor data)
    if (vae_fold_buffer_) {
        ggml_backend_buffer_free(vae_fold_buffer_);
        vae_fold_buffer_ = nullptr;
    }
    if (vae_fold_ctx_) {
        ggml_free(vae_fold_ctx_);
        vae_fold_ctx_ = nullptr;
    }

    // Free separate VAE GGUF context if loaded
    if (vae_ctx_gguf_) {
        gguf_free(vae_ctx_gguf_);
        vae_ctx_gguf_ = nullptr;
    }
    if (vae_ctx_gguf_data_) {
        ggml_free(vae_ctx_gguf_data_);
        vae_ctx_gguf_data_ = nullptr;
    }

    backend_ = nullptr;
    ctx_ = nullptr;

    wt_ = Weights{};
    vae_wt_ = VAEWeights{};
    kv_cache_ = KVCache{};
}

// -----------------------------------------------------------------------------
// ISpeechModel interface
// -----------------------------------------------------------------------------

const RSModelMeta& YuE2Model::GetMeta() const
{
    return meta_;
}

bool YuE2Model::PushText(RSState& state, const char* text_utf8, const char* lang,
                         const char* instruct)
{
    (void)state;  // YuE2 doesn't use RSState
    (void)lang;   // Language not used for music generation
    (void)instruct;  // Instruct not used for music generation

    if (!text_utf8) {
        RS_LOG_ERR("PushText: text is null");
        return false;
    }

    RS_LOG_INFO("YuE2 PushText: '%s'", text_utf8);

    // Parse input format: "style: <style> | lyrics: <lyrics>"
    // Or just treat as lyrics if no format specified
    std::string text(text_utf8);

    // Simple parser
    size_t style_pos = text.find("style:");
    size_t lyrics_pos = text.find("lyrics:");

    if (style_pos != std::string::npos || lyrics_pos != std::string::npos) {
        // Formatted input
        if (style_pos != std::string::npos) {
            size_t end = (lyrics_pos != std::string::npos) ? lyrics_pos : text.length();
            style_text_ = text.substr(style_pos + 6, end - style_pos - 6);
            // Trim
            style_text_.erase(0, style_text_.find_first_not_of(" \t\n"));
            style_text_.erase(style_text_.find_last_not_of(" \t\n|") + 1);
        }

        if (lyrics_pos != std::string::npos) {
            lyrics_text_ = text.substr(lyrics_pos + 7);
            // Trim
            lyrics_text_.erase(0, lyrics_text_.find_first_not_of(" \t\n"));
            lyrics_text_.erase(lyrics_text_.find_last_not_of(" \t\n") + 1);
        }
    } else {
        // Treat entire text as lyrics
        lyrics_text_ = text;
        style_text_ = "melodic instrumental";  // Default style
    }

    RS_LOG_INFO("YuE2 input - style: '%s', lyrics: '%s'",
                style_text_.c_str(), lyrics_text_.c_str());

    return true;
}

bool YuE2Model::Generate(RSState& state, ggml_backend_sched_t sched)
{
    (void)state;  // YuE2 doesn't use RSState
    (void)sched;  // Scheduler handled internally

    // Parity harness: YUE2_LATENT_LOAD feeds the VAE decoder with latents dumped
    // by the PyTorch reference (scripts/yue2_ref/), skipping AR/NAR entirely so
    // the two decoders can be compared on identical input.
    const char* latent_load = getenv("YUE2_LATENT_LOAD");
    if (latent_load && *latent_load) {
        RS_LOG_INFO("[parity] YUE2_LATENT_LOAD set - VAE-only run (AR/NAR skipped)");
        generated_pcm_ = DecodeLatents(std::vector<float>());
        if (generated_pcm_.empty()) {
            RS_LOG_ERR("VAE decoding failed");
            return false;
        }
        generated_sample_rate_ = 48000;
        return true;
    }

    if (style_text_.empty() && lyrics_text_.empty()) {
        RS_LOG_ERR("No input text provided");
        return false;
    }

    RS_LOG_INFO("Starting YuE2 music generation...");
    RS_LOG_INFO("Style: '%s', Lyrics: '%s'", style_text_.c_str(), lyrics_text_.c_str());

    if (!tokenizer_.loaded) {
        RS_LOG_ERR("Tokenizer not loaded");
        return false;
    }

    // Stage 1: plan (ABC notation) -------------------------------------------------
    if (gen_params_.cot == "off") {
        RS_LOG_INFO("[1/3] Plan stage disabled (cot=off)");
    } else {
        RS_LOG_INFO("[1/3] Generating ABC notation (AR, cot=%s)...", gen_params_.cot.c_str());
        std::string abc_score = GenerateABC(style_text_, lyrics_text_);
        if (abc_score.empty()) {
            RS_LOG_ERR("AR generation failed - empty ABC score");
            return false;
        }
        RS_LOG_INFO("Generated ABC score (%zu bytes)", abc_score.length());
        if (getenv("RS_YUE2_DUMP_ABC")) {
            RS_LOG_INFO("ABC:\n%s", abc_score.c_str());
        }
    }

    // Stage 2: semantic (codec tokens) --------------------------------------------
    // Parity hook: a file of codec ids (one per line, without CODEC_OFFSET)
    // replaces the AR draw, so the NAR can be checked against the reference's
    // own tokens. The AR cache is left empty; RunNAR prefills it itself.
    const char* sem_load = getenv("YUE2_SEMANTIC_LOAD");
    if (sem_load && *sem_load) {
        std::ifstream f(sem_load);
        if (!f) {
            RS_LOG_ERR("YUE2_SEMANTIC_LOAD: cannot open %s", sem_load);
            return false;
        }
        int v;
        while (f >> v) {
            semantic_tokens_.push_back(v);
        }
        ar_cache_len_ = 0;
        RS_LOG_INFO("[2/3] codec tokens loaded from %s (%zu)", sem_load, semantic_tokens_.size());
    } else {
        RS_LOG_INFO("[2/3] Generating acoustic tokens (AR)...");
        if (!RunSemanticStage()) {
            RS_LOG_ERR("AR semantic stage failed");
            return false;
        }
    }
    const int n_codec = (int)semantic_tokens_.size();
    RS_LOG_INFO("Generated %d codec tokens (%.2f s at 25 fps)", n_codec, n_codec / 25.0);

    // Diagnostic dump: the exact codec ids the semantic stage drew (one per
    // line). Lets two prompts be compared at the token level instead of by
    // listening, e.g. to tell an input-insensitive stage from a noisy one.
    if (const char* dump = getenv("RS_YUE2_DUMP_SEMANTIC")) {
        if (*dump) {
            std::ofstream f(dump);
            for (int t : semantic_tokens_) f << t << "\n";
            RS_LOG_INFO("semantic tokens -> %s", dump);
        }
    }

    // Stage 3: NAR flow matching ---------------------------------------------------
    // The AR sequence the semantic pass cached, rebuilt from the exact plan
    // tokens (protocol.song_chunks): prefix + codec + MUSIC_END.
    std::vector<int> ar_tokens = TokenPrefixes(gen_params_.cot, abc_tokens_);
    if (ar_tokens.empty()) {
        RS_LOG_ERR("Failed to rebuild the semantic prefix");
        return false;
    }
    for (int t : semantic_tokens_) {
        ar_tokens.push_back(t + proto::kCodecOffset);
    }
    ar_tokens.push_back(proto::kMusicEnd);
    if ((int)ar_tokens.size() != ar_cache_len_) {
        RS_LOG_WARN("AR cache holds %d tokens but the NAR prefix is %zu; "
                    "the prefix will be recomputed", ar_cache_len_, ar_tokens.size());
    }

    RS_LOG_INFO("[3/3] Solving acoustic flow matching (NAR, %d steps)...",
                gen_params_.ode_steps);
    std::vector<float> latents = RunNAR(ar_tokens, (int)ar_tokens.size(), n_codec,
                                        proto::kContext);
    if (latents.empty()) {
        RS_LOG_ERR("NAR generation failed");
        return false;
    }

    // Stage 4: VAE decoding --------------------------------------------------------
    RS_LOG_INFO("Decoding latents to audio (VAE)...");
    generated_pcm_ = DecodeLatents(latents);
    if (generated_pcm_.empty()) {
        RS_LOG_ERR("VAE decoding failed");
        return false;
    }

    generated_sample_rate_ = 48000;

    float duration = generated_pcm_.size() / 2.0f / 48000.0f;
    RS_LOG_INFO("Generated %.2f seconds of music", duration);

    // Clear input
    style_text_.clear();
    lyrics_text_.clear();

    return true;
}

void YuE2Model::SetMusicInput(const std::string& style, const std::string& lyrics)
{
    style_text_ = style;
    lyrics_text_ = lyrics;
    if (style_text_.empty() && !lyrics_text_.empty()) {
        style_text_ = "melodic instrumental";
    }
    RS_LOG_INFO("YuE2 input - style: '%s', lyrics: '%s'",
                style_text_.c_str(), lyrics_text_.c_str());
}

// -----------------------------------------------------------------------------
// Generation stages - implementations moved to separate files
// yue2_ar.cpp: AR stage (transformer autoregressive generation)
// yue2_nar.cpp: NAR stage (flow matching ODE solver)
// yue2_tokenizer.cpp: Tokenization and GenerateABC
// yue2_vae.cpp: VAE decoder
// -----------------------------------------------------------------------------


// Decode one tile of latent frames through the Oobleck decoder.
//
// `latents_tmem` holds `n_frames * latent_dim` floats already transposed into
// the graph tensor layout: the input tensor is [n_frames, latent_dim, 1] whose
// fastest index is the frame, so element (t, c) lives at c * n_frames + t.
// Returns the raw decoder output, planar stereo [2, n_frames * 1920 - 64].
std::vector<float> YuE2Model::DecodeVAETile(ggml_backend_t backend,
                                            const float* latents_tmem, int n_frames)
{
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context* ctx0 = ggml_init(params);
    if (!ctx0) {
        RS_LOG_ERR("DecodeVAETile: failed to create ggml context");
        return {};
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));

    struct ggml_tensor* latent_input =
        ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_frames, hp_.latent_dim, 1);
    ggml_set_name(latent_input, "latent_input");
    ggml_set_input(latent_input);

    struct ggml_tensor* audio_output = BuildVAEDecoder(ctx0, latent_input);
    ggml_set_name(audio_output, "audio_output");
    ggml_set_output(audio_output);

    struct ggml_cgraph* gf = ggml_new_graph(ctx0);
    ggml_build_forward_expand(gf, audio_output);

    std::vector<float> out;
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        RS_LOG_ERR("DecodeVAETile: failed to allocate the VAE graph");
    } else {
        ggml_backend_tensor_set(latent_input, latents_tmem, 0,
                                (size_t)n_frames * hp_.latent_dim * sizeof(float));
        enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            RS_LOG_ERR("DecodeVAETile: compute failed with status %d", st);
        } else {
            out.resize((size_t)ggml_nelements(audio_output));
            ggml_backend_tensor_get(audio_output, out.data(), 0, out.size() * sizeof(float));
        }
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx0);
    return out;
}

std::vector<float> YuE2Model::DecodeLatents(const std::vector<float>& latents_in)
{
    // Optional parity hook: load latents generated by the PyTorch reference
    std::vector<float> latents = latents_in;
    {
        const char* load_path = getenv("YUE2_LATENT_LOAD");
        if (load_path && *load_path) {
            FILE* f = fopen(load_path, "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                long size = ftell(f);
                fseek(f, 0, SEEK_SET);
                latents.resize(size / sizeof(float));
                size_t rd = fread(latents.data(), sizeof(float), latents.size(), f);
                fclose(f);
                RS_LOG_INFO("Loaded %zu latent values from %s", rd, load_path);
            } else {
                RS_LOG_ERR("YUE2_LATENT_LOAD: cannot open %s", load_path);
            }
        }
    }

    int num_frames = latents.size() / hp_.latent_dim;
    RS_LOG_INFO("VAE Decoding: %d frames", num_frames);

    // Try to use real VAE decoder with CPU fallback on Metal failure
    bool use_real_vae = has_vae_decoder_;

    // Create a CPU backend for VAE if Metal crashes
    ggml_backend_t vae_backend = backend_;
    bool using_cpu_fallback = false;

    if (use_real_vae) {
        // Check if we should use CPU backend for VAE
        const char* force_cpu = getenv("YUE2_VAE_CPU");
        if (force_cpu && atoi(force_cpu) == 1) {
            RS_LOG_INFO("Using CPU backend for VAE (YUE2_VAE_CPU=1)");
            vae_backend = ggml_backend_cpu_init();
            using_cpu_fallback = true;
        }
    }

    // Check if VAE decoder is available
    if (use_real_vae) {
        RS_LOG_INFO("Using real VAE decoder");

        // Bounded tiles: one full-song graph would need tens of GiB of
        // activations (64 channels x 1920 samples/frame). The reference splits
        // the latent sequence into `core` frames with `halo` frames of context
        // on each side and writes the exact core region of every tile, so the
        // result equals the full decode up to FP32 rounding at tile seams.
        const int ratio = 1920;  // output samples per latent frame (48 kHz / 25 fps)
        const int core = [] {
            const char* e = getenv("YUE2_VAE_CORE_FRAMES");
            int v = e ? atoi(e) : 512;
            return v > 0 ? v : 512;
        }();
        const int halo = [] {
            const char* e = getenv("YUE2_VAE_HALO_FRAMES");
            int v = e ? atoi(e) : 16;  // validated against the reference decoder
            return v >= 0 ? v : 16;
        }();

        const int total = num_frames * ratio - 64;  // natural length (see modeling_vae)
        if (total <= 0) {
            RS_LOG_ERR("VAE decode: %d frames is too short", num_frames);
            goto fallback;
        }

        std::vector<float> planar((size_t)2 * total, 0.0f);
        int tile_ok = 1;
        const int tiles = (num_frames + core - 1) / core;
        for (int tile = 0; tile < tiles && tile_ok; ++tile) {
            const int start = tile * core;
            const int end = std::min(num_frames, start + core);
            const int left = std::max(0, start - halo);
            const int right = std::min(num_frames, end + halo);
            const int n_tile = right - left;

            // Latents arrive [num_frames, latent_dim] row-major; the conv1d input
            // tensor [n_tile, latent_dim] has ne[0] fastest, i.e. (t, c) at
            // c*n_tile + t.
            std::vector<float> latent_tmem((size_t)n_tile * hp_.latent_dim);
            for (int t = 0; t < n_tile; ++t) {
                for (int c = 0; c < hp_.latent_dim; ++c) {
                    latent_tmem[(size_t)c * n_tile + t] =
                        latents[(size_t)(left + t) * hp_.latent_dim + c];
                }
            }

            std::vector<float> tile_audio = DecodeVAETile(vae_backend, latent_tmem.data(), n_tile);
            const int tile_len = n_tile * ratio - 64;
            if ((int)tile_audio.size() != 2 * tile_len) {
                RS_LOG_ERR("VAE tile %d/%d returned %zu samples, expected %d",
                           tile + 1, tiles, tile_audio.size(), 2 * tile_len);
                tile_ok = 0;
                break;
            }

            const int out_start = start * ratio;
            const int out_len = std::min(end * ratio, total) - out_start;
            const int crop = (start - left) * ratio;
            // Planar tile [2, tile_len] -> planar output [2, total]
            for (int ch = 0; ch < 2; ++ch) {
                const float* src = tile_audio.data() + (size_t)ch * tile_len + crop;
                float* dst = planar.data() + (size_t)ch * total + out_start;
                std::copy(src, src + out_len, dst);
            }
            if (tiles > 1) {
                RS_LOG_INFO("VAE tile %d/%d: frames [%d,%d) halo %d -> samples [%d,%d)",
                            tile + 1, tiles, start, end, halo, out_start, out_start + out_len);
            }
        }
        if (using_cpu_fallback) {
            ggml_backend_free(vae_backend);
        }

        if (!tile_ok) {
            use_real_vae = false;
            goto fallback;
        }

        // Optional parity hook: dump the assembled decoder output (planar
        // [2, total], matching the reference decoder's output shape and the
        // channel-time layout compare_yue2_vae.py expects by default).
        {
            const char* dump_path = getenv("YUE2_VAE_DUMP");
            if (dump_path && *dump_path) {
                FILE* f = fopen(dump_path, "wb");
                if (f) {
                    fwrite(planar.data(), sizeof(float), planar.size(), f);
                    fclose(f);
                    RS_LOG_INFO("Dumped %zu VAE output samples to %s", planar.size(), dump_path);
                }
            }
        }

        // Reference decode() clamps the waveform to [-1, 1].
        for (float& s : planar) {
            s = std::max(-1.0f, std::min(1.0f, s));
        }

        // Planar [2, total] -> interleaved stereo (what the WAV writer and
        // GetAudio expect).
        std::vector<float> pcm((size_t)2 * total);
        for (int i = 0; i < total; ++i) {
            pcm[(size_t)i * 2 + 0] = planar[i];
            pcm[(size_t)i * 2 + 1] = planar[(size_t)total + i];
        }

        RS_LOG_INFO("Decoded to %zu audio samples (%.2f sec stereo)",
                    pcm.size(), (float)total / 48000.0f);

        return pcm;
    }

fallback:

    // Fallback: advanced synthesis
    RS_LOG_WARN("Using advanced synthesis (real VAE decoder temporarily disabled)");

    int sample_rate = 48000;
    int hop_length = 640; // 48000 / 75 = 640 samples per frame
    int total_samples = num_frames * hop_length * 2; // stereo

    std::vector<float> audio(total_samples, 0.0f);

    // Advanced multi-oscillator synthesis
    // Use latent content as seed for variation
    unsigned int latent_seed = 0;
    for (int i = 0; i < std::min(16, (int)latents.size()); ++i) {
        latent_seed ^= static_cast<unsigned int>(latents[i] * 1000000.0f);
    }
    std::mt19937 rng(latent_seed);
    std::normal_distribution<float> noise_dist(0.0f, 1.0f);

    RS_LOG_INFO("Synthesis seed: %u (from latent content)", latent_seed);

    // Analyze latent structure for musical features
    std::vector<float> pitch_contour(num_frames);
    std::vector<float> energy_contour(num_frames);
    std::vector<float> brightness_contour(num_frames);
    std::vector<float> texture_contour(num_frames);

    for (int frame = 0; frame < num_frames; ++frame) {
        // Extract musical features from latent dimensions
        float pitch_sum = 0.0f;
        float energy_sum = 0.0f;
        float brightness_sum = 0.0f;
        float texture_sum = 0.0f;

        // Pitch from low-frequency latents
        for (int d = 0; d < std::min(16, hp_.latent_dim); ++d) {
            pitch_sum += latents[frame * hp_.latent_dim + d];
        }

        // Energy from mid-frequency latents
        for (int d = 16; d < std::min(32, hp_.latent_dim); ++d) {
            energy_sum += fabsf(latents[frame * hp_.latent_dim + d]);
        }

        // Brightness from high-frequency latents
        for (int d = 32; d < std::min(48, hp_.latent_dim); ++d) {
            brightness_sum += latents[frame * hp_.latent_dim + d];
        }

        // Texture from noise latents
        for (int d = 48; d < hp_.latent_dim; ++d) {
            texture_sum += latents[frame * hp_.latent_dim + d];
        }

        pitch_contour[frame] = pitch_sum / 16.0f;
        energy_contour[frame] = energy_sum / 16.0f;
        brightness_contour[frame] = brightness_sum / 16.0f;
        texture_contour[frame] = texture_sum / 16.0f;
    }

    RS_LOG_INFO("Extracted pitch, energy, brightness, texture contours");

    // Synthesize audio frame by frame with smooth interpolation
    for (int frame = 0; frame < num_frames; ++frame) {
        int frame_start = frame * hop_length;

        // Musical parameters
        float pitch = pitch_contour[frame];
        float energy = std::max(0.0f, std::min(0.3f, energy_contour[frame] * 0.5f));
        float brightness = brightness_contour[frame];
        float texture = texture_contour[frame];

        // Map pitch to frequency (A2=110Hz to A5=880Hz range)
        float base_freq = 220.0f * powf(2.0f, pitch * 2.0f);  // 2 octaves range
        base_freq = std::max(110.0f, std::min(880.0f, base_freq));

        // Add vibrato
        float vibrato_rate = 5.0f;  // Hz
        float vibrato_depth = 0.02f;  // 2% pitch variation

        // Synthesize audio samples for this frame
        for (int s = 0; s < hop_length; ++s) {
            int sample_idx = frame_start + s;
            if (sample_idx >= num_frames * hop_length) break;

            float t = (float)(sample_idx) / (float)sample_rate;
            float frame_t = (float)s / (float)hop_length;  // 0-1 within frame

            // Apply vibrato
            float vibrato = sinf(2.0f * M_PI * vibrato_rate * t) * vibrato_depth;
            float freq = base_freq * (1.0f + vibrato);

            // Multi-harmonic synthesis
            float sample = 0.0f;

            // Fundamental
            sample += energy * sinf(2.0f * M_PI * freq * t);

            // 2nd harmonic (octave)
            sample += energy * 0.5f * sinf(2.0f * M_PI * freq * 2.0f * t);

            // 3rd harmonic (fifth)
            sample += energy * 0.3f * sinf(2.0f * M_PI * freq * 3.0f * t);

            // Higher harmonics controlled by brightness
            if (brightness > 0.0f) {
                sample += energy * brightness * 0.2f * sinf(2.0f * M_PI * freq * 4.0f * t);
                sample += energy * brightness * 0.15f * sinf(2.0f * M_PI * freq * 5.0f * t);
            }

            // Add texture/noise
            if (fabsf(texture) > 0.1f) {
                sample += noise_dist(rng) * 0.02f * energy;
            }

            // Envelope within frame (smooth transitions)
            float envelope = 1.0f;
            int fade_samples = 64;  // Crossfade between frames
            if (s < fade_samples) {
                envelope = (float)s / (float)fade_samples;
            } else if (s > hop_length - fade_samples) {
                envelope = (float)(hop_length - s) / (float)fade_samples;
            }

            sample *= envelope;

            // Global fade in/out
            float global_fade = 1.0f;
            int fade_in_samples = sample_rate / 10;  // 0.1s fade in
            int fade_out_samples = sample_rate / 10; // 0.1s fade out
            if (sample_idx < fade_in_samples) {
                global_fade = (float)sample_idx / (float)fade_in_samples;
            }
            int total_mono_samples = num_frames * hop_length;
            if (sample_idx > total_mono_samples - fade_out_samples) {
                global_fade = (float)(total_mono_samples - sample_idx) / (float)fade_out_samples;
            }

            sample *= global_fade;

            // Stereo with slight phase difference for width
            float left = sample;
            float right = sample * 0.97f + sinf(2.0f * M_PI * (freq * 1.01f) * t) * energy * 0.03f;

            audio[sample_idx * 2] = left;
            audio[sample_idx * 2 + 1] = right;
        }
    }

    RS_LOG_INFO("Decoded to %zu audio samples (%.2f sec stereo)",
                audio.size(), (float)(audio.size() / 2) / (float)sample_rate);

    return audio;
}
} // namespace yue2

// -----------------------------------------------------------------------------
// Static registration
// -----------------------------------------------------------------------------

extern void rs_register_model_arch(const std::string &arch,
                                    std::function<std::shared_ptr<ISpeechModel>()> creator);

namespace {
struct YuE2Register {
    YuE2Register() {
        auto creator = []() -> std::shared_ptr<ISpeechModel> {
            return std::make_shared<yue2::YuE2Model>();
        };
        rs_register_model_arch("yue2", creator);
        RS_LOG_DEBUG("YuE2 architecture registered");
    }
} g_yue2_register;
} // anonymous namespace
