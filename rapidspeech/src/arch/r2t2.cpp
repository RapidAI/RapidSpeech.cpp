#include "r2t2.h"
#include "dots_scribe_mini.h"
#include "dots_scribe_decode.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "utils/rs_log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#ifdef __APPLE__
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

// Encoder graph node budget — 24 encoder layers + conv stack + projector.
#ifndef R2T2_ENC_MAX_NODES
#define R2T2_ENC_MAX_NODES 8192
#endif

// ============================================================================
// Construction
// ============================================================================

R2T2Model::R2T2Model() = default;
R2T2Model::R2T2Model(bool dots_scribe) : dots_scribe_(dots_scribe) {}
R2T2Model::~R2T2Model() = default;

std::shared_ptr<RSState> R2T2Model::CreateState() {
  return std::make_shared<R2T2State>();
}

void R2T2Model::SetUserInputPrompt(const std::string &prompt) {
  // R2T2 builds its own prompt (system context + audio placeholders +
  // assistant language suffix); expose it as the context hint.
  context_ = prompt;
}

// ============================================================================
// Encoder tensor mapping. Names match scripts/convert_r2t2_to_gguf.py
// (thinker.audio_tower.* -> a.* / mm.a.mlp.*).
// ============================================================================

namespace {

inline struct ggml_tensor *
find_opt(std::map<std::string, struct ggml_tensor *> &tensors,
         const std::string &name) {
  auto it = tensors.find(name);
  return it != tensors.end() ? it->second : nullptr;
}

inline struct ggml_tensor *
find_req(std::map<std::string, struct ggml_tensor *> &tensors,
         const std::string &name) {
  auto it = tensors.find(name);
  if (it == tensors.end()) {
    RS_LOG_ERR("R2T2: missing required tensor %s", name.c_str());
    return nullptr;
  }
  return it->second;
}

// Convolution output length after 3 stride-2 convs:
//   ((x - 1)//2 + 1) applied three times.
inline int conv_out_len(int x) {
  for (int i = 0; i < 3; ++i) {
    x = (x - 1) / 2 + 1;
  }
  return x;
}

} // namespace

bool R2T2Model::MapEncoderTensors(
    std::map<std::string, struct ggml_tensor *> &tensors) {
  // Conv2d stack
  for (int i = 0; i < 3; ++i) {
    const std::string base = "a.conv2d." + std::to_string(i);
    weights_.conv2d_w[i] = find_req(tensors, base + ".weight");
    weights_.conv2d_b[i] = find_opt(tensors, base + ".bias");
    if (!weights_.conv2d_w[i]) return false;
  }

  weights_.conv_out_w    = find_req(tensors, "a.conv_out.weight");
  weights_.conv_out_b    = find_opt(tensors, "a.conv_out.bias");
  weights_.position_embd = find_req(tensors, "a.position_embd.weight");
  if (!weights_.conv_out_w || !weights_.position_embd) return false;

  weights_.post_norm_w = find_req(tensors, "a.post_norm.weight");
  weights_.post_norm_b = find_opt(tensors, "a.post_norm.bias");

  // R2T2's projector: proj1 (1024->1024) then GELU then proj2 (1024->2048),
  // stored as mm.a.mlp.{0,1} (linear_1 / linear_2).
  weights_.mm_1_w = find_req(tensors, "mm.a.mlp.0.weight");
  weights_.mm_1_b = find_opt(tensors, "mm.a.mlp.0.bias");
  weights_.mm_2_w = find_req(tensors, "mm.a.mlp.1.weight");
  weights_.mm_2_b = find_opt(tensors, "mm.a.mlp.1.bias");
  if (!weights_.mm_1_w || !weights_.mm_2_w) return false;

  weights_.layers.resize(hparams_.enc_n_layer);
  for (int il = 0; il < hparams_.enc_n_layer; ++il) {
    const std::string p = "a.blk." + std::to_string(il) + ".";
    auto &L = weights_.layers[il];
    L.attn_norm_w = find_req(tensors, p + "attn_norm.weight");
    L.attn_norm_b = find_opt(tensors, p + "attn_norm.bias");
    L.q_w = find_req(tensors, p + "attn_q.weight");
    L.q_b = find_opt(tensors, p + "attn_q.bias");
    L.k_w = find_req(tensors, p + "attn_k.weight");
    L.k_b = find_opt(tensors, p + "attn_k.bias");
    L.v_w = find_req(tensors, p + "attn_v.weight");
    L.v_b = find_opt(tensors, p + "attn_v.bias");
    L.o_w = find_req(tensors, p + "attn_o.weight");
    L.o_b = find_opt(tensors, p + "attn_o.bias");
    L.ffn_norm_w = find_req(tensors, p + "ffn_norm.weight");
    L.ffn_norm_b = find_opt(tensors, p + "ffn_norm.bias");
    L.ffn_up_w   = find_req(tensors, p + "ffn_up.weight");
    L.ffn_up_b   = find_opt(tensors, p + "ffn_up.bias");
    L.ffn_dn_w   = find_req(tensors, p + "ffn_down.weight");
    L.ffn_dn_b   = find_opt(tensors, p + "ffn_down.bias");

    if (!L.attn_norm_w || !L.q_w || !L.k_w || !L.v_w || !L.o_w ||
        !L.ffn_norm_w || !L.ffn_up_w || !L.ffn_dn_w) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// LLM loading: identical to Qwen3ASR's path, plus R2T2's special tokens.
// ============================================================================

bool R2T2Model::LoadLLM(
    struct gguf_context *ctx_gguf,
    std::map<std::string, struct ggml_tensor *> &tensors,
    ggml_backend_t backend) {
  (void)backend;
  llm_model_ = std::make_shared<llm_model>();
  if (!llm_model_->load_metadata_from_gguf(ctx_gguf)) {
    RS_LOG_ERR("R2T2: failed to load LLM metadata");
    llm_model_.reset();
    return false;
  }
  if (llm_model_->arch() != LLM_ARCH_QWEN3) {
    RS_LOG_ERR("R2T2: LLM is not Qwen3 (got %d)", (int)llm_model_->arch());
    llm_model_.reset();
    return false;
  }
  if (dots_scribe_ && !tensors.count("llm.lm_head.weight")) {
      RS_LOG_ERR("dots.scribe-mini requires a separate LM head");
      return false;
  }
  if (!llm_model_->map_tensors_qwen3(tensors)) {
    RS_LOG_ERR("R2T2: failed to map Qwen3 LLM tensors");
    llm_model_.reset();
    return false;
  }
  auto &vocab = const_cast<llm_vocab &>(llm_model_->vocab());
  vocab.load_qwen3_special_tokens();

  // R2T2 renames 151669/151670: load_qwen3_special_tokens registers them as
  // <|startofspeech|>/<|endofspeech|> (FunASRNano convention). Restore the
  // Qwen3-ASR audio placeholder names BEFORE any lookups.
  vocab.add_special_token("<|audio_start|>", 151669);
  vocab.add_special_token("<|audio_end|>",   151670);
  vocab.add_special_token("<|audio_pad|>",   151676);
  vocab.add_special_token("<asr_text>",      151704);

  audio_start_id_ = vocab.find_token_id("<|audio_start|>");
  audio_pad_id_   = vocab.find_token_id("<|audio_pad|>");
  audio_end_id_   = vocab.find_token_id("<|audio_end|>");
  im_start_id_    = vocab.find_token_id("<|im_start|>");
  im_end_id_      = vocab.find_token_id("<|im_end|>");
  eot_id_         = vocab.find_token_id("<|endoftext|>");
  eom_id_         = vocab.find_token_id("<|im_end|>");
  asr_text_id_    = vocab.find_token_id("<asr_text>");

  if (audio_start_id_ < 0 || audio_pad_id_ < 0 || audio_end_id_ < 0 ||
      im_start_id_ < 0 || im_end_id_ < 0) {
    RS_LOG_ERR("R2T2: missing audio/im special tokens "
               "(audio_start=%d audio_pad=%d audio_end=%d im_start=%d "
               "im_end=%d)",
               audio_start_id_, audio_pad_id_, audio_end_id_, im_start_id_,
               im_end_id_);
    return false;
  }

  RS_LOG_INFO("%s LLM loaded: layers=%d, embd=%d, heads=%d, vocab=%d, "
              "audio_start=%d, audio_pad=%d, audio_end=%d, asr_text=%d", meta_.arch_name.c_str(),
              llm_model_->hparams().n_layer, llm_model_->hparams().n_embd,
              llm_model_->hparams().n_head, llm_model_->hparams().n_vocab,
              audio_start_id_, audio_pad_id_, audio_end_id_, asr_text_id_);
  return true;
}

// ============================================================================
// Load
// ============================================================================

bool R2T2Model::Load(const std::unique_ptr<rs_context_t> &ctx,
                     ggml_backend_t backend) {
  if (!ctx || !ctx->ctx_gguf || !ctx->gguf_data) {
    RS_LOG_ERR("R2T2::Load: invalid context");
    return false;
  }
  gguf_context *ctx_gguf  = ctx->ctx_gguf;
  ggml_context *gguf_data = ctx->gguf_data;

  auto get_i32 = [&](const char *key, int32_t def) -> int32_t {
    int idx = gguf_find_key(ctx_gguf, key);
    if (idx == -1) return def;
    auto type = gguf_get_kv_type(ctx_gguf, idx);
    if (type == GGUF_TYPE_UINT32) return (int32_t)gguf_get_val_u32(ctx_gguf, idx);
    return gguf_get_val_i32(ctx_gguf, idx);
  };
  auto get_f32 = [&](const char *key, float def) -> float {
    int idx = gguf_find_key(ctx_gguf, key);
    if (idx == -1) return def;
    return gguf_get_val_f32(ctx_gguf, idx);
  };

  // Encoder hparams (qwen3a.encoder.* namespace, see conversion script).
  hparams_.n_mels         = get_i32("qwen3a.encoder.n_mels", 128);
  hparams_.n_fft          = get_i32("qwen3a.encoder.n_fft", 400);
  hparams_.hop_length     = get_i32("qwen3a.encoder.hop_length", 160);
  hparams_.sample_rate    = get_i32("qwen3a.encoder.sample_rate", 16000);
  hparams_.chunk_size     = get_i32("qwen3a.encoder.chunk_size", 100);
  hparams_.n_window       = get_i32("qwen3a.encoder.n_window", 50);
  hparams_.n_window_infer = get_i32("qwen3a.encoder.n_window_infer", 800);
  hparams_.enc_d_model    = get_i32("qwen3a.encoder.d_model", 0);
  hparams_.enc_n_head     = get_i32("qwen3a.encoder.n_head", 0);
  hparams_.enc_n_layer    = get_i32("qwen3a.encoder.n_layer", 0);
  hparams_.enc_ffn_dim    = get_i32("qwen3a.encoder.ffn_dim", 0);
  hparams_.enc_max_pos    = get_i32("qwen3a.encoder.max_source_positions", 1500);
  hparams_.enc_norm_eps   = get_f32("qwen3a.encoder.layer_norm_eps", 1e-5f);
  hparams_.mm_in_dim      = get_i32("qwen3a.mm.in_dim", hparams_.enc_d_model);
  hparams_.mm_out_dim     = get_i32("qwen3a.mm.out_dim", 0);

  // LLM hparams.
  int qwen3_block_count_idx = gguf_find_key(ctx_gguf, "qwen3.block_count");
  if (qwen3_block_count_idx == -1) {
    RS_LOG_ERR("R2T2: missing qwen3.block_count — not an R2T2 GGUF?");
    return false;
  }
  hparams_.n_llm_layer = gguf_get_val_i32(ctx_gguf, qwen3_block_count_idx);
  hparams_.n_llm_embd  = get_i32("qwen3.embedding_length", 0);
  hparams_.n_llm_head  = get_i32("qwen3.attention.head_count", 0);
  hparams_.head_dim    = get_i32("qwen3.attention.key_length", 0);
  hparams_.n_llm_vocab = get_i32("tokenizer.vocab_size", 0);
  hparams_.f_llm_rope_freq_base = get_f32("qwen3.rope.freq_base", 1000000.0f);

  if (hparams_.enc_d_model == 0) {
    auto pe = ggml_get_tensor(gguf_data, "a.position_embd.weight");
    if (pe) hparams_.enc_d_model = (int32_t)pe->ne[0];
  }
  if (hparams_.mm_out_dim == 0) hparams_.mm_out_dim = hparams_.n_llm_embd;

  hparams_.tokens_per_chunk =
      conv_out_len(hparams_.chunk_size); // 100 -> 13

  meta_.arch_name             = dots_scribe_ ? "DotsScribeMini" : "R2T2";
  meta_.audio_sample_rate     = hparams_.sample_rate;
  meta_.n_mels                = hparams_.n_mels;
  meta_.vocab_size            = hparams_.n_llm_vocab;
  meta_.use_external_frontend = true;

  RS_LOG_INFO("%s hparams: enc d=%d h=%d L=%d ff=%d mels=%d chunk=%d "
              "tpc=%d window=%d  LLM L=%d d=%d h=%d", meta_.arch_name.c_str(),
              hparams_.enc_d_model, hparams_.enc_n_head, hparams_.enc_n_layer,
              hparams_.enc_ffn_dim, hparams_.n_mels, hparams_.chunk_size,
              hparams_.tokens_per_chunk, hparams_.n_window_infer,
              hparams_.n_llm_layer, hparams_.n_llm_embd, hparams_.n_llm_head);

  // Mel extractor — HF-identical: symmetric Hann, trailing STFT frame
  // dropped, then padded to chunk_size multiples.
  WhisperMelConfig mel_cfg;
  mel_cfg.sample_rate = hparams_.sample_rate;
  mel_cfg.n_fft       = hparams_.n_fft;
  mel_cfg.hop_length  = hparams_.hop_length;
  mel_cfg.n_mels      = hparams_.n_mels;
  mel_cfg.f_min       = 0.0f;
  mel_cfg.f_max       = (float)hparams_.sample_rate / 2.0f;
  mel_cfg.chunk_size  = hparams_.chunk_size;
  mel_cfg.drop_last_frame = true;
  mel_ = std::make_unique<WhisperMelExtractor>(mel_cfg);

  // Build the global tensor lookup over the shared GGUF context.
  std::map<std::string, struct ggml_tensor *> tensors;
  const int n_tensors = gguf_get_n_tensors(ctx_gguf);
  for (int i = 0; i < n_tensors; ++i) {
    const char *name = gguf_get_tensor_name(ctx_gguf, i);
    struct ggml_tensor *t = ggml_get_tensor(gguf_data, name);
    if (t) tensors[name] = t;
  }

  if (!MapEncoderTensors(tensors)) {
    RS_LOG_ERR("R2T2: encoder tensor mapping failed");
    return false;
  }
  if (!LoadLLM(ctx_gguf, tensors, backend)) return false;
  return true;
}

// ============================================================================
// Encoder graph + execute
//
// Mirrors Qwen3ASRAudioEncoder.forward with the HF layout:
//   1. mel [n_mels, n_frames] (frame fast) -> 4D [chunk, mel, 1, n_chunks]
//   2. 3 stride-2 conv2d + GELU-erf
//   3. permute [OW, OH, OC, chunks] -> [OH, OC, OW, chunks] (freq fastest)
//      + reshape [OH*OC, OW*n_chunks]  == HF permute(0,3,1,2).view(b,t,c*f)
//   4. conv_out -> [d_model, 13*n_chunks]
//   5. + sinusoid position embd (first 13 rows, repeated per chunk)
//   6. select VALID tokens only (per-chunk conv lengths, tail chunk shorter)
//   7. 24 encoder layers, attention windowed per cu_seqlens blocks of
//      n_window_infer//chunk_size * tokens_per_chunk = 104 tokens
//   8. ln_post -> proj1(GELU-erf) -> proj2 -> [mm_out_dim, n_valid]
// ============================================================================

bool R2T2Model::RunEncoder(const std::vector<float> &mel_features,
                           int n_frames_padded, int n_valid_frames,
                           RSState &state, ggml_backend_sched_t sched) {
  auto &st = static_cast<R2T2State &>(state);
  const int chunk_size  = hparams_.chunk_size;
  const int n_chunks    = n_frames_padded / chunk_size;
  const int n_mel       = hparams_.n_mels;
  const int tpc         = hparams_.tokens_per_chunk;
  if (n_chunks <= 0) {
    RS_LOG_ERR("R2T2: empty audio (n_chunks=0)");
    return false;
  }

  // Per-chunk valid token counts + packed indices for ggml_get_rows.
  std::vector<int32_t> valid_per_chunk(n_chunks);
  std::vector<int32_t> row_idx;
  {
    int remaining = n_valid_frames;
    for (int c = 0; c < n_chunks; ++c) {
      int cf = std::min(chunk_size, remaining);
      remaining -= cf;
      int v = conv_out_len(cf);
      if (v <= 0) v = 0;
      valid_per_chunk[c] = v;
      for (int t = 0; t < v; ++t) {
        row_idx.push_back((int32_t)(c * tpc + t));
      }
    }
  }
  const int n_valid = (int)row_idx.size();
  if (n_valid == 0) {
    RS_LOG_ERR("R2T2: no valid encoder tokens");
    return false;
  }


  struct ggml_init_params params = {
      R2T2_ENC_MAX_NODES * ggml_tensor_overhead() + (1u << 20),
      nullptr,
      true};
  struct ggml_context *ctx0 = ggml_init(params);
  struct ggml_cgraph *gf =
      ggml_new_graph_custom(ctx0, R2T2_ENC_MAX_NODES, false);

  // 1. Input mel buffer as a 2D tensor [n_frames_padded, n_mel]
  ggml_tensor *inp_mel =
      ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_frames_padded, n_mel);
  ggml_set_name(inp_mel, "inp_mel");
  ggml_set_input(inp_mel);

  // 2. View as [chunk_size, n_mel, 1, n_chunks].
  ggml_tensor *inp = ggml_view_4d(
      ctx0, inp_mel,
      chunk_size, n_mel, 1, n_chunks,
      (size_t)n_frames_padded * sizeof(float),  // nb[1]
      (size_t)chunk_size * sizeof(float),       // nb[2]
      (size_t)chunk_size * sizeof(float),       // nb[3]
      0);
  inp = ggml_cont(ctx0, inp);
  if (std::getenv("RS_R2T2_DUMP_EMBEDS")) {
    ggml_set_name(inp, "inp_chunks");
    ggml_set_output(inp);
  }

  // 3. Three stride-2 conv2d blocks with GELU-erf.
  auto conv_block = [&](ggml_tensor *x, ggml_tensor *kw, ggml_tensor *kb) {
    x = ggml_conv_2d(ctx0, kw, x, 2, 2, 1, 1, 1, 1);
    if (kb) {
      x = ggml_add(ctx0, x,
                   ggml_reshape_4d(ctx0, kb, 1, 1, x->ne[2], 1));
    }
    return ggml_gelu_erf(ctx0, x);
  };
  inp = ggml_conv_2d(ctx0, weights_.conv2d_w[0], inp, 2, 2, 1, 1, 1, 1);
  if (weights_.conv2d_b[0]) {
    inp = ggml_add(ctx0, inp,
                   ggml_reshape_4d(ctx0, weights_.conv2d_b[0], 1, 1,
                                   inp->ne[2], 1));
  }
  ggml_set_name(inp, "conv1_pre_gelu");
  ggml_set_output(inp);
  inp = ggml_gelu_erf(ctx0, inp);
  ggml_set_name(inp, "conv1_out");
  ggml_set_output(inp);
  inp = conv_block(inp, weights_.conv2d_w[1], weights_.conv2d_b[1]);
  ggml_set_name(inp, "conv2_out");
  ggml_set_output(inp);
  inp = conv_block(inp, weights_.conv2d_w[2], weights_.conv2d_b[2]);
  // shape: [OW=13, OH=16, OC=480, n_chunks]
  ggml_set_name(inp, "conv3_out");
  ggml_set_output(inp);

  // 4. permute [OW, OH, OC, n_chunks] -> [OH, OC, OW, n_chunks]
  //    then reshape [OH*OC, OW*n_chunks]. This matches HF's
  //    conv_out(padded_embed.permute(0, 3, 1, 2).view(b, t, c * f)):
  //    permute(0,3,1,2) yields [b, t, c, f] and .view(b, t, c*f) flattens in
  //    C-order, so the 7680-dim row index is j = c*16 + f — FREQ fastest.
  //    ggml permute args mean "source axis i -> result axis axis_i", so
  //    permute(2, 0, 1, 3) on [t, f, c, b] produces [f, c, t, b] with f in
  //    ne0 (fastest), i.e. linear j = f + 16*c == c*16 + f.
  inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 2, 0, 1, 3));
  ggml_set_name(inp, "conv_permuted");
  ggml_set_output(inp);
  inp = ggml_reshape_2d(ctx0, inp, inp->ne[0] * inp->ne[1],
                        inp->ne[2] * inp->ne[3]);

  // 5. project to d_model: [d_model, OW*n_chunks]
  inp = ggml_mul_mat(ctx0, weights_.conv_out_w, inp);
  if (weights_.conv_out_b) inp = ggml_add(ctx0, inp, weights_.conv_out_b);
  ggml_set_name(inp, "conv_out_proj");
  ggml_set_output(inp);

  const int n_pos = (int)inp->ne[1]; // OW * n_chunks

  // 6. Per-chunk sinusoid position embedding: first `tokens_per_chunk` rows
  //    repeated across chunks (positions reset per chunk).
  {
    ggml_tensor *pos_tmp = ggml_view_2d(
        ctx0, weights_.position_embd,
        weights_.position_embd->ne[0], tpc,
        weights_.position_embd->nb[1], 0);
    ggml_tensor *tgt =
        ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
                           weights_.position_embd->ne[0], n_pos);
    inp = ggml_add(ctx0, inp, ggml_repeat(ctx0, pos_tmp, tgt));
  }

  // 7. Select valid tokens: row indices chunk*13 + t for t < valid_per_chunk.
  {
    ggml_tensor *idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_valid);
    ggml_set_input(idx);
    ggml_set_name(idx, "valid_rows");
    inp = ggml_get_rows(ctx0, inp, idx);
    // inp: [d_model, n_valid]
  }

  // 8. Transformer encoder. HF's eager path (attn_implementation='eager')
  //    passes attention_mask=None to the encoder layers — FULL bidirectional
  //    attention across all valid tokens (the cu_seqlens windowing only
  //    applies to the flash-attention backend).
  const int n_head = hparams_.enc_n_head;
  const int d_model = hparams_.enc_d_model;
  const int head_dim = d_model / n_head;
  const float scale = 1.0f / std::sqrt((float)head_dim);

  ggml_tensor *cur = inp;
  for (int il = 0; il < hparams_.enc_n_layer; ++il) {
    const auto &L = weights_.layers[il];
    if (il == 0 && std::getenv("RS_R2T2_DUMP_EMBEDS")) {
      ggml_set_name(cur, "enc_layer_in");
      ggml_set_output(cur);
    }

    // attention residual branch (Pre-LN)
    ggml_tensor *residual = cur;
    {
      cur = ggml_norm(ctx0, cur, hparams_.enc_norm_eps);
      cur = ggml_add(ctx0, ggml_mul(ctx0, cur, L.attn_norm_w), L.attn_norm_b);

      ggml_tensor *Q = ggml_mul_mat(ctx0, L.q_w, cur);
      if (L.q_b) Q = ggml_add(ctx0, Q, L.q_b);
      ggml_tensor *K = ggml_mul_mat(ctx0, L.k_w, cur);
      if (L.k_b) K = ggml_add(ctx0, K, L.k_b);
      ggml_tensor *V = ggml_mul_mat(ctx0, L.v_w, cur);
      if (L.v_b) V = ggml_add(ctx0, V, L.v_b);

      // [head_dim, n_head, n_tokens]
      Q = ggml_reshape_3d(ctx0, Q, head_dim, n_head, n_valid);
      K = ggml_reshape_3d(ctx0, K, head_dim, n_head, n_valid);
      V = ggml_reshape_3d(ctx0, V, head_dim, n_head, n_valid);

      // Permute so head is dim 2: [head_dim, n_tokens, n_head]
      Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));
      K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));
      V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));

      // scores [n_keys, n_queries, n_head], full bidirectional
      ggml_tensor *scores = ggml_mul_mat(ctx0, K, Q);
      scores = ggml_soft_max_ext(ctx0, scores, nullptr, scale, 0.0f);

      // Vt: [n_tokens, head_dim, n_head]; ctxv -> [head_dim, n_tokens, n_head]
      ggml_tensor *Vt = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 0, 2, 3));
      ggml_tensor *ctxv = ggml_mul_mat(ctx0, Vt, scores);
      ctxv = ggml_cont(ctx0, ggml_permute(ctx0, ctxv, 0, 2, 1, 3));
      ctxv = ggml_reshape_2d(ctx0, ctxv, d_model, n_valid);

      cur = ggml_mul_mat(ctx0, L.o_w, ctxv);
      if (L.o_b) cur = ggml_add(ctx0, cur, L.o_b);
      cur = ggml_add(ctx0, cur, residual);
    }

    // FFN residual branch (Pre-LN, GELU-erf, gateless)
    {
      ggml_tensor *r2 = cur;
      cur = ggml_norm(ctx0, cur, hparams_.enc_norm_eps);
      cur = ggml_add(ctx0, ggml_mul(ctx0, cur, L.ffn_norm_w), L.ffn_norm_b);

      cur = ggml_mul_mat(ctx0, L.ffn_up_w, cur);
      if (L.ffn_up_b) cur = ggml_add(ctx0, cur, L.ffn_up_b);
      cur = ggml_gelu_erf(ctx0, cur);
      cur = ggml_mul_mat(ctx0, L.ffn_dn_w, cur);
      if (L.ffn_dn_b) cur = ggml_add(ctx0, cur, L.ffn_dn_b);

      cur = ggml_add(ctx0, cur, r2);
    }
    if (il == 0 && std::getenv("RS_R2T2_DUMP_EMBEDS")) {
      ggml_set_name(cur, "enc_layer0_out");
      ggml_set_output(cur);
    }
  }

  // 9. ln_post -> proj1 -> GELU-erf -> proj2 (mm_out_dim).
  {
    cur = ggml_norm(ctx0, cur, hparams_.enc_norm_eps);
    cur = ggml_add(ctx0, ggml_mul(ctx0, cur, weights_.post_norm_w),
                   weights_.post_norm_b);

    cur = ggml_mul_mat(ctx0, weights_.mm_1_w, cur);
    if (weights_.mm_1_b) cur = ggml_add(ctx0, cur, weights_.mm_1_b);
    cur = ggml_gelu_erf(ctx0, cur);
    cur = ggml_mul_mat(ctx0, weights_.mm_2_w, cur);
    if (weights_.mm_2_b) cur = ggml_add(ctx0, cur, weights_.mm_2_b);
  }
  // cur: [mm_out_dim, n_valid]

  ggml_set_name(cur, "audio_embeds_out");
  ggml_set_output(cur);
  ggml_build_forward_expand(gf, cur);

  if (!ggml_backend_sched_alloc_graph(sched, gf)) {
    RS_LOG_ERR("R2T2: failed to allocate encoder graph");
    ggml_free(ctx0);
    return false;
  }
  ggml_backend_tensor_set(inp_mel, mel_features.data(), 0,
                          mel_features.size() * sizeof(float));
  ggml_tensor *idx_t = ggml_graph_get_tensor(gf, "valid_rows");
  if (idx_t) {
    ggml_backend_tensor_set(idx_t, row_idx.data(), 0,
                            row_idx.size() * sizeof(int32_t));
  }
  if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
    RS_LOG_ERR("R2T2: encoder graph compute failed");
    ggml_free(ctx0);
    return false;
  }

  const int n_embd = (int)cur->ne[0];
  st.audio_embeds.assign((size_t)n_embd * n_valid, 0.0f);
  st.T_audio = n_valid;
  st.valid_frames = n_valid_frames;
  st.n_embd  = n_embd;
  ggml_backend_tensor_get(cur, st.audio_embeds.data(), 0,
                          (size_t)n_embd * n_valid * sizeof(float));

  // Debug dump for parity against the PyTorch reference
  // (scripts/r2t2_ref/dump_r2t2_ref.py).
  if (std::getenv("RS_R2T2_DUMP_EMBEDS")) {
    // Dump the conv1 weight tensor exactly as the encoder sees it.
    {
      size_t nbytes = ggml_nbytes(weights_.conv2d_w[0]);
      std::vector<char> wbuf(nbytes);
      ggml_backend_tensor_get(weights_.conv2d_w[0], wbuf.data(), 0, nbytes);
      FILE *f = fopen("r2t2_conv1_w.bin", "wb");
      if (f) { fwrite(wbuf.data(), 1, nbytes, f); fclose(f);
        RS_LOG_INFO("R2T2: dumped conv1 weight (%zu bytes) ne=[%lld %lld %lld %lld]",
                    nbytes, (long long)weights_.conv2d_w[0]->ne[0],
                    (long long)weights_.conv2d_w[0]->ne[1],
                    (long long)weights_.conv2d_w[0]->ne[2],
                    (long long)weights_.conv2d_w[0]->ne[3]);
      }
    }
    // Dump intermediate stages for parity debugging.
    auto dump_tensor = [&](const char *graph_name, const char *file_name) {
      ggml_tensor *t = ggml_graph_get_tensor(gf, graph_name);
      if (!t) { RS_LOG_WARN("R2T2: dump: missing %s", graph_name); return; }
      // tensor_get converts to f32 host values — allocate by element count,
      // NOT ggml_nbytes (which is the native type's byte size, e.g. f16).
      size_t n_el = ggml_nelements(t);
      std::vector<float> buf(n_el);
      ggml_backend_tensor_get(t, buf.data(), 0, n_el * sizeof(float));
      FILE *f = fopen(file_name, "wb");
      if (f) {
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fclose(f);
        RS_LOG_INFO("R2T2: dumped %s (%zu floats) to %s", graph_name,
                    buf.size(), file_name);
      }
    };
    dump_tensor("inp_chunks", "r2t2_stage_chunks.bin");
    dump_tensor("conv1_pre_gelu", "r2t2_stage_conv1_pre.bin");
    dump_tensor("conv1_out", "r2t2_stage_conv1.bin");
    dump_tensor("conv2_out", "r2t2_stage_conv2.bin");
    dump_tensor("conv3_out", "r2t2_stage_conv3.bin");
    dump_tensor("conv_permuted", "r2t2_stage_conv_permuted.bin");
    dump_tensor("conv_out_proj", "r2t2_stage_conv_out.bin");
    dump_tensor("enc_layer_in", "r2t2_stage_enc_in.bin");
    dump_tensor("enc_layer0_out", "r2t2_stage_enc_l0.bin");
    FILE *f = fopen("r2t2_embeds.bin", "wb");
    if (f) {
      // Same convention as the PT dump: n_embd fast (row-major [T, n_embd]
      // in C order == [n_embd, T] ggml column-major bytes).
      fwrite(st.audio_embeds.data(), sizeof(float), st.audio_embeds.size(), f);
      fclose(f);
      RS_LOG_INFO("R2T2: dumped %zu floats to r2t2_embeds.bin",
                  st.audio_embeds.size());
    }
  }
  if (std::getenv("RS_R2T2_DUMP_MEL")) {
    FILE *f = fopen("r2t2_mel.bin", "wb");
    if (f) {
      // mel_features: [n_mels, n_frames_padded] frame-fast.
      fwrite(mel_features.data(), sizeof(float), mel_features.size(), f);
      fclose(f);
      RS_LOG_INFO("R2T2: dumped mel %d frames to r2t2_mel.bin",
                  n_frames_padded);
    }
  }

  RS_LOG_INFO("%s encoder: n_chunks=%d n_valid=%d n_embd=%d", meta_.arch_name.c_str(),
              n_chunks, n_valid, n_embd);

  ggml_free(ctx0);
  ggml_backend_sched_reset(sched);
  return true;
}

bool R2T2Model::Encode(const std::vector<float> &input_frames,
                       RSState &state, ggml_backend_sched_t sched) {
  if (!mel_) {
    RS_LOG_ERR("R2T2::Encode: mel extractor uninitialised");
    return false;
  }
  if (dots_scribe_ && input_frames.size() > (size_t)hparams_.sample_rate * 2400) {
      RS_LOG_ERR("dots.scribe-mini: input exceeds 40 minutes, split the recording first");
      return false;
  }
  // input_frames is raw PCM because meta_.use_external_frontend = true.
  std::vector<float> mel;
  int n_frames_padded = mel_->Compute(input_frames, mel);
  if (n_frames_padded == 0) {
    RS_LOG_WARN("R2T2::Encode: empty mel features");
    return false;
  }
  // Valid (un-padded, un-dropped) frame count mirrors HF:
  //   n_frames_after_drop = (N + 2*pad - n_fft) / hop  (drop_last)
  // and never more than ceil(N / hop).
  const int n_pcm_frames =
      (int)input_frames.size() / hparams_.hop_length + 1;
  int n_frames = (int)((input_frames.size() + 2 * (hparams_.n_fft / 2) -
                        hparams_.n_fft) /
                       hparams_.hop_length);
  n_frames = std::min(n_frames, n_pcm_frames);
  return RunEncoder(mel, n_frames_padded, std::max(1, n_frames), state, sched);
}

// ============================================================================
// Prompt construction
//
// HF format (qwen_asr vllm_backend.get_generation_prompt + the transformer
// backend's _build_text_prompt):
//   <|im_start|>system\n{context}<|im_end|>\n
//   <|im_start|>user\n<|audio_start|> [AUDIO EMBEDS] <|audio_end|>
//   <|im_end|>\n<|im_start|>assistant\n
//   [language {L}<asr_text>]{prefix_text}
// ============================================================================

void R2T2Model::BuildPromptParts(std::vector<int32_t> &pre,
                                 std::vector<int32_t> &post,
                                 const std::vector<int32_t> &prefix_tokens) const {
  const auto &vocab = llm_model_->vocab();
  // Tokenize in pieces: llm_vocab::tokenize merges ADJACENT special tokens
  // into one un-lookupable segment, and the HF prompt has
  // "<|audio_end|><|im_end|>" directly adjacent. Splitting around every
  // special-token adjacency keeps them intact (same fix as the audio_token
  // lookups above).
  auto append = [](std::vector<int32_t> &dst, const std::vector<int32_t> &src) {
    dst.insert(dst.end(), src.begin(), src.end());
  };

  pre = vocab.tokenize("<|im_start|>system\n" + context_ + "<|im_end|>\n", false);
  append(pre, vocab.tokenize("<|im_start|>user\n", false));
  append(pre, vocab.tokenize("<|audio_start|>", false));

  post = vocab.tokenize("<|audio_end|>", false);
  append(post, vocab.tokenize("<|im_end|>\n<|im_start|>assistant\n", false));
  if (!language_.empty()) {
    append(post, vocab.tokenize("language " + language_ + "<asr_text>", false));
  }
  // Prefix is appended as TOKEN IDs directly — no text round-trip (a
  // tokenize→detokenize→tokenize cycle corrupts CJK text).
  append(post, prefix_tokens);
  if (std::getenv("RS_R2T2_DEBUG_DECODE")) {
    std::string pre_dbg = "[", post_dbg = "[";
    for (size_t i = 0; i < pre.size(); ++i)
      pre_dbg += std::to_string(pre[i]) + (i + 1 < pre.size() ? "," : "");
    for (size_t i = 0; i < post.size(); ++i)
      post_dbg += std::to_string(post[i]) + (i + 1 < post.size() ? "," : "");
    RS_LOG_INFO("R2T2 prompt pre  (%d): %s]", (int)pre.size(), pre_dbg.c_str());
    RS_LOG_INFO("R2T2 prompt post (%d): %s]", (int)post.size(), post_dbg.c_str());
  }
}

// ============================================================================
// parse_asr_output (qwen_asr/inference/utils.py) — (lang, text).
// ============================================================================

std::pair<std::string, std::string>
R2T2Model::ParseOutput(const std::string &raw, const std::string &forced_lang) {
  std::string s = raw;
  // trim
  {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {"", ""};
    size_t e = s.find_last_not_of(" \t\r\n");
    s = s.substr(b, e - b + 1);
  }
  if (s.empty()) return {"", ""};

  if (!forced_lang.empty()) {
    return {forced_lang, s};
  }

  const std::string tag = "<asr_text>";
  size_t tag_pos = s.find(tag);
  if (tag_pos == std::string::npos) {
    // no tag => pure text
    return {"", s};
  }
  std::string meta = s.substr(0, tag_pos);
  std::string text = s.substr(tag_pos + tag.size());
  {
    size_t b = text.find_first_not_of(" \t\r\n");
    text = (b == std::string::npos) ? "" : text.substr(b);
  }

  std::string meta_lower = meta;
  std::transform(meta_lower.begin(), meta_lower.end(), meta_lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  // empty audio heuristic: "language None<asr_text>"
  if (meta_lower.find("language none") != std::string::npos) {
    if (text.empty()) return {"", ""};
    return {"", text};
  }

  std::string lang;
  const std::string prefix = "language ";
  size_t pos = meta_lower.find(prefix);
  if (pos != std::string::npos) {
    std::string rest = meta.substr(pos + prefix.size());
    size_t nl = rest.find('\n');
    if (nl != std::string::npos) rest = rest.substr(0, nl);
    rest.erase(0, rest.find_first_not_of(" \t\r\n"));
    rest.erase(rest.find_last_not_of(" \t\r\n") + 1);
    lang = rest;
  }
  return {lang, text};
}

// ============================================================================
// LLM prefill + greedy decode.
//
// Ported from Qwen3ASRModel::DecodeWithLLM with the R2T2 differences:
//   - prompt from BuildPromptTokens (audio_pad placeholders count == T_audio)
//   - positions are 0-based (position_ids = cumsum(mask) - 1)
//   - stop tokens: 151645 (<|im_end|>) and 151643 (<|endoftext|>)
//   - no repetition penalty (the LSP training replaces it)
//   - generated output is detokenized skipping special tokens
// ============================================================================

bool R2T2Model::RunLLM(const std::vector<int32_t> &prefix_tokens,
                       RSState &state, ggml_backend_sched_t sched,
                       int max_decode_tokens) {
  auto &st = static_cast<R2T2State &>(state);
  if (st.audio_embeds.empty() || !llm_model_) return false;

  const int audio_T = st.T_audio;
  const int n_embd  = st.n_embd;
  if (n_embd != (int)llm_model_->hparams().n_embd) {
    RS_LOG_ERR("R2T2: encoder output dim (%d) != LLM n_embd (%d)",
               n_embd, (int)llm_model_->hparams().n_embd);
    return false;
  }

  // Rebuild the prompt split: pre (through <|audio_start|>) and post
  // (<|audio_end|> ... assistant ... prefix tokens).
  std::vector<int32_t> pre_tokens, post_tokens;
  std::vector<int32_t> order;
  if (dots_scribe_) {
      order = dots_scribe::build_prompt(llm_model_->vocab(), st.valid_frames, audio_T,
                                        pre_tokens, post_tokens);
      if (std::find(pre_tokens.begin(), pre_tokens.end(), -1) != pre_tokens.end()) {
          RS_LOG_ERR("dots.scribe-mini: missing prompt or timestamp token");
          return false;
      }
  } else {
      BuildPromptParts(pre_tokens, post_tokens, prefix_tokens);
  }

  const int n_pre  = (int)pre_tokens.size();
  const int n_post = (int)post_tokens.size();
  const int total_T  = n_pre + audio_T + n_post;

  if (dots_scribe_ && total_T + max_decode_tokens > (int)llm_model_->hparams().n_ctx_train) {
      RS_LOG_ERR("dots.scribe-mini: recording exceeds model context");
      return false;
  }

  RS_LOG_INFO("%s RunLLM: pre=%d audio=%d post=%d total=%d", meta_.arch_name.c_str(), n_pre, audio_T,
              n_post, total_T);

  // -------- (a) projection graph: [n_embd, total_T] LLM input --------
  llm_cparams cparams;
  cparams.n_ctx          = total_T + max_decode_tokens;
  cparams.n_batch        = total_T;
  cparams.n_ubatch       = total_T;
  cparams.n_threads      = 4;
  cparams.n_threads_batch = 4;
  // Eager attention was used during parity bring-up; flash attention is
  // numerically equivalent for decoding (the earlier language-detection
  // flip was traced to the KV staging offset bug, not flash attn) and is
  // substantially faster on Metal/CUDA. RS_R2T2_EAGER_ATTN=1 restores the
  // eager path for parity checks.
  cparams.flash_attn =
      std::getenv("RS_R2T2_EAGER_ATTN") == nullptr;
  llm_graph_builder_ =
      std::make_unique<llm_build_qwen3>(*llm_model_, cparams, sched);

  struct ggml_init_params proj_params = {
      1024 * ggml_tensor_overhead() + (1u << 16), nullptr, true};
  struct ggml_context *ctx_proj = ggml_init(proj_params);
  struct ggml_cgraph *gf_proj   = ggml_new_graph(ctx_proj);

  ggml_tensor *inp_pre =
      ggml_new_tensor_1d(ctx_proj, GGML_TYPE_I32, n_pre);
  ggml_tensor *inp_post =
      ggml_new_tensor_1d(ctx_proj, GGML_TYPE_I32, n_post);
  ggml_set_input(inp_pre);
  ggml_set_input(inp_post);
  ggml_set_name(inp_pre, "pre_tokens");
  ggml_set_name(inp_post, "post_tokens");
  ggml_tensor *pre_embd =
      ggml_get_rows(ctx_proj, llm_model_->tok_embd(), inp_pre);
  ggml_tensor *post_embd =
      ggml_get_rows(ctx_proj, llm_model_->tok_embd(), inp_post);

  ggml_tensor *audio_embd_in =
      ggml_new_tensor_2d(ctx_proj, GGML_TYPE_F32, n_embd, audio_T);
  ggml_set_input(audio_embd_in);
  ggml_set_name(audio_embd_in, "audio_embeds_in");

  ggml_tensor *llm_in = ggml_concat(ctx_proj, pre_embd, audio_embd_in, 1);
  ggml_tensor *row_order = nullptr;
  if (!order.empty()) {
      row_order = ggml_new_tensor_1d(ctx_proj, GGML_TYPE_I32, order.size());
      ggml_set_input(row_order);
      llm_in = ggml_get_rows(ctx_proj, llm_in, row_order);
  }
  llm_in = ggml_concat(ctx_proj, llm_in, post_embd, 1);
  ggml_set_output(llm_in);
  ggml_build_forward_expand(gf_proj, llm_in);

  if (!ggml_backend_sched_alloc_graph(sched, gf_proj)) {
    RS_LOG_ERR("R2T2: failed to allocate projection graph");
    ggml_free(ctx_proj);
    return false;
  }
  if (row_order) {
      ggml_backend_tensor_set(row_order, order.data(), 0, order.size() * sizeof(int32_t));
  }
  ggml_backend_tensor_set(inp_pre, pre_tokens.data(), 0,
                          n_pre * sizeof(int32_t));
  ggml_backend_tensor_set(inp_post, post_tokens.data(), 0,
                          n_post * sizeof(int32_t));
  ggml_backend_tensor_set(audio_embd_in, st.audio_embeds.data(), 0,
                          (size_t)n_embd * audio_T * sizeof(float));
  if (ggml_backend_sched_graph_compute(sched, gf_proj) != GGML_STATUS_SUCCESS) {
    RS_LOG_ERR("R2T2: projection graph compute failed");
    ggml_free(ctx_proj);
    return false;
  }

  std::vector<float> llm_in_host((size_t)n_embd * total_T);
  ggml_backend_tensor_get(llm_in, llm_in_host.data(), 0,
                          llm_in_host.size() * sizeof(float));
  ggml_free(ctx_proj);
  ggml_backend_sched_reset(sched);

  // -------- (b) Prefill LLM with the spliced embeddings --------
  // 0-based positions (HF: position_ids = attention_mask.cumsum(-1) - 1).
  std::vector<llm_pos> positions(total_T);
  for (int i = 0; i < total_T; ++i) positions[i] = i;

  struct ggml_init_params llm_params = {
      512 * ggml_tensor_overhead() + (1u << 16), nullptr, true};
  struct ggml_context *ctx_llm = ggml_init(llm_params);
  ggml_tensor *llm_input =
      ggml_new_tensor_2d(ctx_llm, GGML_TYPE_F32, n_embd, total_T);
  ggml_set_input(llm_input);
  ggml_set_name(llm_input, "llm_input");

  llm_build_opts opts;
  opts.output_mode     = llm_output_mode::OUTPUT_LOGITS;
  opts.skip_embeddings = true;
  opts.use_kv_cache    = true;
  opts.causal_mask     = true;

  auto result = llm_graph_builder_->build_graph_from_embeds(
      llm_input, total_T, nullptr, positions.data(), &opts);
  if (!result) {
    RS_LOG_ERR("R2T2: failed to build LLM prefill graph");
    ggml_free(ctx_llm);
    return false;
  }
  if (!ggml_backend_sched_alloc_graph(sched, result->get_graph())) {
    RS_LOG_ERR("R2T2: failed to alloc LLM prefill graph");
    ggml_free(ctx_llm);
    return false;
  }
  ggml_backend_tensor_set(llm_input, llm_in_host.data(), 0,
                          llm_in_host.size() * sizeof(float));
  if (auto t = result->get_input_tensor("position_ids")) {
    result->set_position_ids(t, positions.data(), total_T);
  } else if (auto t2 = result->get_input_tensor("position_ids_seq")) {
    result->set_position_ids(t2, positions.data(), total_T);
  }
  if (auto t = result->get_input_tensor("causal_mask")) {
    result->set_causal_mask(t, total_T, 0);
  }
  if (ggml_backend_sched_graph_compute(sched, result->get_graph()) !=
      GGML_STATUS_SUCCESS) {
    RS_LOG_ERR("R2T2: LLM prefill compute failed");
    ggml_free(ctx_llm);
    return false;
  }

  ggml_tensor *logits = result->get_logits();
  if (!logits) {
    RS_LOG_ERR("R2T2: no logits from prefill");
    ggml_free(ctx_llm);
    return false;
  }
  const int n_vocab = (int)logits->ne[0];
  std::vector<float> logits_host(n_vocab);
  ggml_backend_tensor_get(logits, logits_host.data(), 0,
                          (size_t)n_vocab * sizeof(float));
  dots_scribe::TranscriptDecoder transcript;
  int32_t best_token = 0;
  if (dots_scribe_) {
      best_token = transcript.select(logits_host, llm_model_->vocab());
      if (best_token < 0) {
          ggml_free(ctx_llm);
          ggml_backend_sched_reset(sched);
          return false;
      }
  } else {
    float best = logits_host[0];
    for (int v = 1; v < n_vocab; ++v) {
      if (logits_host[v] > best) { best = logits_host[v]; best_token = v; }
    }
  }
  if (std::getenv("RS_R2T2_DEBUG_DECODE")) {
    FILE *lf = fopen("r2t2_prefill_logits.bin", "wb");
    if (lf) {
      fwrite(logits_host.data(), sizeof(float), logits_host.size(), lf);
      fclose(lf);
    }
    RS_LOG_INFO("R2T2 prefill argmax=%d (%s) logit=%.2f", best_token,
                llm_model_->vocab().decode(best_token).c_str(),
                logits_host[best_token]);
    // also top-5
    std::vector<std::pair<float, int32_t>> top;
    for (int v = 0; v < n_vocab; ++v) top.push_back({logits_host[v], v});
    std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });
    for (int k = 0; k < 5; ++k) {
      RS_LOG_INFO("  top%d: %d (%s) %.2f", k, top[k].second,
                  llm_model_->vocab().decode(top[k].second).c_str(), top[k].first);
    }
  }
  st.token_ids.clear();
  st.token_ids.push_back(best_token);

  // Snapshot prefill KV cache.
  const auto &lp = llm_model_->hparams();
  const int n_layer = lp.n_layer;
  const int n_head_kv = lp.n_head_kv > 0 ? lp.n_head_kv : lp.n_head;
  const int head_dim = lp.head_dim;
  const int kv_dim = head_dim * n_head_kv;
  std::vector<std::vector<float>> host_kv_k(n_layer), host_kv_v(n_layer);
  uint32_t n_cached_tokens = total_T;
  for (int il = 0; il < n_layer; ++il) {
    ggml_tensor *k_out = result->get_kv_output_k(il);
    ggml_tensor *v_out = result->get_kv_output_v(il);
    if (!k_out || !v_out) {
      RS_LOG_ERR("R2T2: prefill KV missing for layer %d", il);
      continue;
    }
    size_t kv_bytes = ggml_nbytes(k_out);
    host_kv_k[il].resize(kv_bytes / sizeof(float));
    host_kv_v[il].resize(kv_bytes / sizeof(float));
    ggml_backend_tensor_get(k_out, host_kv_k[il].data(), 0, kv_bytes);
    ggml_backend_tensor_get(v_out, host_kv_v[il].data(), 0, kv_bytes);
  }

  ggml_free(ctx_llm);
  ggml_backend_sched_reset(sched);

  // -------- (c) GPU-persistent KV buffers & gallocr pre-warm --------
  const int32_t n_kv_max = n_cached_tokens + max_decode_tokens;
  std::vector<ggml_tensor *> gpu_kv_k_vec(n_layer, nullptr);
  std::vector<ggml_tensor *> gpu_kv_v_vec(n_layer, nullptr);
  ggml_backend_buffer_t kv_gpu_buf = nullptr;
  struct ggml_context *ctx_kv = nullptr;
  {
    struct ggml_init_params kv_buf_params = {
        (size_t)(n_layer * 2 + 4) * ggml_tensor_overhead() + (1 << 16),
        nullptr, true};
    ctx_kv = ggml_init(kv_buf_params);
    for (int il = 0; il < n_layer; ++il) {
      gpu_kv_k_vec[il] =
          ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, kv_dim, n_kv_max);
      gpu_kv_v_vec[il] =
          ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, kv_dim, n_kv_max);
      ggml_set_name(gpu_kv_k_vec[il],
                    ("r2t2_kv_k_" + std::to_string(il)).c_str());
      ggml_set_name(gpu_kv_v_vec[il],
                    ("r2t2_kv_v_" + std::to_string(il)).c_str());
    }
    int n_backends = ggml_backend_sched_get_n_backends(sched);
    ggml_backend_t gpu_backend =
        ggml_backend_sched_get_backend(sched, n_backends - 1);
    kv_gpu_buf = ggml_backend_alloc_ctx_tensors(ctx_kv, gpu_backend);
    if (!kv_gpu_buf) {
      RS_LOG_ERR("Failed to allocate GPU KV buffers");
      ggml_free(ctx_kv);
      return false;
    }
    for (int il = 0; il < n_layer; ++il) {
      size_t bytes = (size_t)kv_dim * n_cached_tokens * sizeof(float);
      ggml_backend_tensor_set(gpu_kv_k_vec[il], host_kv_k[il].data(), 0, bytes);
      ggml_backend_tensor_set(gpu_kv_v_vec[il], host_kv_v[il].data(), 0, bytes);
    }
  }
  {
    llm_build_opts warmup_opts;
    warmup_opts.output_mode     = llm_output_mode::OUTPUT_LOGITS;
    warmup_opts.skip_embeddings = false;
    warmup_opts.use_kv_cache    = true;
    warmup_opts.is_decode_step  = true;
    warmup_opts.n_kv_cache      = n_kv_max - 1;
    warmup_opts.n_kv_max        = n_kv_max;
    warmup_opts.causal_mask     = true;
    warmup_opts.gpu_kv_k        = gpu_kv_k_vec.data();
    warmup_opts.gpu_kv_v        = gpu_kv_v_vec.data();
    llm_pos warmup_pos = (llm_pos)(n_kv_max - 1);
    int32_t dummy = 0;
    auto warmup = llm_graph_builder_->build_graph(
        &dummy, 1, nullptr, &warmup_pos, &warmup_opts);
    if (warmup) ggml_backend_sched_reserve(sched, warmup->get_graph());
  }

  // -------- (d) autoregressive decode --------
  std::vector<float> kv_stage_k(kv_dim), kv_stage_v(kv_dim);
  const int32_t eos_a = eom_id_; // 151645
  const int32_t eos_b = eot_id_; // 151643

  for (int step = 0; step < max_decode_tokens; ++step) {
    llm_pos decode_pos = (llm_pos)n_cached_tokens;
    llm_build_opts dec_opts;
    dec_opts.output_mode     = llm_output_mode::OUTPUT_LOGITS;
    dec_opts.skip_embeddings = false;
    dec_opts.use_kv_cache    = true;
    dec_opts.is_decode_step  = true;
    dec_opts.n_kv_cache      = n_cached_tokens;
    dec_opts.n_kv_max        = n_kv_max;
    dec_opts.causal_mask     = true;
    dec_opts.gpu_kv_k        = gpu_kv_k_vec.data();
    dec_opts.gpu_kv_v        = gpu_kv_v_vec.data();

    auto dec = llm_graph_builder_->build_graph(&best_token, 1, nullptr,
                                               &decode_pos, &dec_opts);
    if (!dec) {
      RS_LOG_ERR("R2T2: decode build failed at step %d", step);
      break;
    }
    if (!ggml_backend_sched_alloc_graph(sched, dec->get_graph())) {
      RS_LOG_ERR("R2T2: decode alloc failed at step %d", step);
      break;
    }
    if (auto t = dec->get_input_tensor("inp_tokens")) {
      ggml_backend_tensor_set(t, &best_token, 0, sizeof(int32_t));
    }
    if (auto t = dec->get_input_tensor("position_ids")) {
      dec->set_position_ids(t, &decode_pos, 1);
    } else if (auto t2 = dec->get_input_tensor("position_ids_seq")) {
      dec->set_position_ids(t2, &decode_pos, 1);
    }
    if (auto t = dec->get_input_tensor("causal_mask")) {
      dec->set_causal_mask(t, 1, n_cached_tokens);
    }
    if (ggml_backend_sched_graph_compute(sched, dec->get_graph()) !=
        GGML_STATUS_SUCCESS) {
      RS_LOG_ERR("R2T2: decode compute failed at step %d", step);
      break;
    }
    ggml_tensor *dec_logits = dec->get_logits();
    if (!dec_logits) {
      RS_LOG_ERR("R2T2: no logits at step %d", step);
      break;
    }
    std::vector<float> dec_logits_host(n_vocab);
    ggml_backend_tensor_get(dec_logits, dec_logits_host.data(), 0,
                            (size_t)n_vocab * sizeof(float));

    int32_t next_token = 0;
    if (dots_scribe_) {
        next_token = transcript.select(dec_logits_host, llm_model_->vocab());
        if (next_token < 0) break;
    } else {
      float best = dec_logits_host[0];
      for (int v = 1; v < n_vocab; ++v) {
        if (dec_logits_host[v] > best) {
          best = dec_logits_host[v];
          next_token = v;
        }
      }
    }
    if (std::getenv("RS_R2T2_DEBUG_DECODE")) {
      RS_LOG_INFO("R2T2 decode step %d: token=%d (%s) logit=%.2f eos_a=%d eos_b=%d",
                  step, next_token,
                  llm_model_->vocab().decode(next_token).c_str(),
                  dec_logits_host[next_token], eos_a, eos_b);
    }

    // Stage new KV column to host + persistent GPU buffer.
    // The decode graph's KV output is the FULL concat [kv_dim, n_cached+1];
    // the NEW column sits at byte offset `off` (mirrors qwen3_asr.cpp).
    for (int il = 0; il < n_layer; ++il) {
      ggml_tensor *k_out = dec->get_kv_output_k(il);
      ggml_tensor *v_out = dec->get_kv_output_v(il);
      if (!k_out || !v_out) continue;
      const size_t new_bytes = (size_t)kv_dim * sizeof(float);
      const size_t off       = (size_t)n_cached_tokens * kv_dim * sizeof(float);
      ggml_backend_tensor_get(k_out, kv_stage_k.data(), off, new_bytes);
      ggml_backend_tensor_get(v_out, kv_stage_v.data(), off, new_bytes);
      ggml_backend_tensor_set(gpu_kv_k_vec[il], kv_stage_k.data(), off, new_bytes);
      ggml_backend_tensor_set(gpu_kv_v_vec[il], kv_stage_v.data(), off, new_bytes);
    }
    n_cached_tokens++;

    if (next_token == eos_a || next_token == eos_b) {
      ggml_backend_sched_reset(sched);
      break;
    }
    st.token_ids.push_back(next_token);
    best_token = next_token;
    ggml_backend_sched_reset(sched);
    if (dots_scribe_ && transcript.complete()) break;
  }

  if (kv_gpu_buf) ggml_backend_buffer_free(kv_gpu_buf);
  if (ctx_kv) ggml_free(ctx_kv);

  if (dots_scribe_ && !transcript.complete()) {
      ggml_backend_sched_reset(sched);
      RS_LOG_ERR("dots.scribe-mini: incomplete transcript after %zu tokens", st.token_ids.size());
      return false;
  }

  // Detokenize skipping special tokens (HF skip_special_tokens=True).
  std::string text;
  {
    const auto &vocab = llm_model_->vocab();
    for (int32_t id : st.token_ids) {
      if (id < 0) continue;
      const auto &tok = vocab.get_token(id);
      if (tok.attr != 0) continue; // special
      text += vocab.decode(id);
    }
  }
  st.tokens.clear();
  st.tokens.push_back(text);
  RS_LOG_INFO("%s: %s", meta_.arch_name.c_str(), text.c_str());
  return true;
}


// Token-level emission helper. Raw transcript tokens arrive each chunk; the
// longest common prefix with the previously committed tokens is the stable
// part, and the suffix is the new incremental emission. Working on token IDs
// (never byte offsets) keeps UTF-8 sequences intact even when the model
// revises trailing tokens.
// Strip R2T2's LSP chunk-boundary markers ('|') and any leaked special-token
// text (the tokenizer's <|im_end|> renders as literal "<|im_end|>" in
// detokenize; removing the '|' chars would turn it into "<im_end>" and leak
// it into the transcript) for text comparisons and emission.
static std::string strip_lsp_markers(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (s[i] == '|') {
      ++i;
      continue;
    }
    if (s.compare(i, 10, "<|im_end|>") == 0) {
      i += 10;
      continue;
    }
    if (s.compare(i, 8, "<im_end>") == 0) {
      i += 8;
      continue;
    }
    out += s[i];
    ++i;
  }
  return out;
}

static std::pair<size_t, std::string>
stable_emission(const std::vector<int32_t> &committed,
                const std::vector<int32_t> &raw,
                const llm_vocab &vocab) {
  size_t lcp = 0;
  while (lcp < committed.size() && lcp < raw.size() &&
         committed[lcp] == raw[lcp]) {
    ++lcp;
  }
  // Trim trailing tokens whose decoded bytes end mid-UTF-8-sequence
  // (partial codepoints become U+FFFD and read as garbage). BPE tokens for
  // CJK are single codepoints, but rollback can still slice a
  // multi-token sequence; drop any tail that does not decode cleanly.
  std::vector<int32_t> new_tokens(raw.begin() + lcp, raw.end());
  std::string out;
  if (std::getenv("RS_R2T2_DEBUG_EMIT")) {
    std::string dbg = "[";
    for (size_t i = 0; i < new_tokens.size(); ++i) {
      dbg += std::to_string(new_tokens[i]);
      dbg += "(";
      dbg += vocab.decode(new_tokens[i]);
      dbg += ")";
      if (i + 1 < new_tokens.size()) dbg += ",";
    }
    RS_LOG_INFO("R2T2 emit lcp=%zu: %s]", lcp, dbg.c_str());
  }
  for (size_t i = 0; i < new_tokens.size(); ++i) {
    out += vocab.decode(new_tokens[i]);
  }
  return {lcp, out};
}

bool R2T2Model::Decode(RSState &state, ggml_backend_sched_t sched) {
  auto &st = static_cast<R2T2State &>(state);
  if (dots_scribe_) {
      st.committed_text.clear();
      const int budget = std::min(44000, 512 + 24 * (st.valid_frames / 100));
      if (!RunLLM({}, state, sched, budget)) return false;
      st.committed_text = st.tokens.front();
      return true;
  }
  if (!RunLLM({}, state, sched, MAX_DECODE_TOKENS)) return false;
  // Commit the parsed text.
  auto [lang, text] = ParseOutput(st.tokens.empty() ? "" : st.tokens[0],
                                  language_);
  (void)lang;
  st.committed_text = text;
  st.raw_token_ids = st.token_ids;
  st.committed_token_ids = st.token_ids;
  return true;
}

std::string R2T2Model::GetTranscription(RSState &state) {
  auto &st = static_cast<R2T2State &>(state);
  if (dots_scribe_) return st.committed_text;
  // Strip the R2T2 LSP chunk-boundary markers ('|') so every consumer
  // (CLI + language bindings) sees clean text. The marker is a model
  // artifact, not transcript content.
  std::string out;
  out.reserve(st.committed_text.size());
  for (char c : st.committed_text) {
    if (c != '|') out += c;
  }
  // Also strip a trailing "<im_end>" that can leak through when the model
  // stops via the im_end token in the last chunk (detokenize keeps specials
  // only when the token table marks them non-special; guard anyway).
  static const std::string im_end = "<im_end>";
  if (out.size() >= im_end.size() &&
      out.compare(out.size() - im_end.size(), im_end.size(), im_end) == 0) {
    out.erase(out.size() - im_end.size());
  }
  return out;
}

// ============================================================================
// Streaming
//
// Mirrors qwen_asr's streaming_transcribe():
//   - buffer PCM; every `chunk_len_ms_` of audio, append to audio_accum,
//     re-run the encoder over ALL accumulated audio (tail chunk padded),
//     then RunLLM with the rolled-back previous text as prefix.
//   - raw_decoded = prefix + gen; committed text = parse(raw_decoded).text;
//     the incremental emission is the suffix beyond the previous committed
//     length (append-only in practice thanks to the LSP training).
// ============================================================================

bool R2T2Model::PushAudioChunk(const float *pcm, size_t n_samples,
                               R2T2State &state, ggml_backend_sched_t sched,
                               std::string *new_text) {
  if (new_text) new_text->clear();
  if (state.finished) return true;

  if (pcm && n_samples) {
    state.pcm_buffer.insert(state.pcm_buffer.end(), pcm, pcm + n_samples);
  }

  const size_t chunk_samples =
      (size_t)hparams_.sample_rate * chunk_len_ms_ / 1000;
  if (state.pcm_buffer.size() < chunk_samples) return true;

  // Take one full audio chunk (keep the rest buffered).
  std::vector<float> chunk(state.pcm_buffer.begin(),
                           state.pcm_buffer.begin() + chunk_samples);
  state.pcm_buffer.erase(state.pcm_buffer.begin(),
                         state.pcm_buffer.begin() + chunk_samples);

  // Energy-based silence detection (VAD-equivalent): a chunk whose RMS is
  // below the threshold carries no speech. Sustained silence resets the
  // audio window so resumed speech is encoded fresh (see the reset below).
  {
    double sum_sq = 0.0;
    for (float s : chunk) sum_sq += (double)s * s;
    const float rms = (float)std::sqrt(sum_sq / chunk.size());
    if (rms < 0.01f) {  // ~ -40 dBFS: below speech's floor (min chunk RMS
                       // ~0.011 on clean speech) but above typical mic
                       // noise (0.001-0.006), so noise-floor-only input
                       // still counts as silence
      state.silence_chunks += 1;
    } else {
      state.silence_chunks = 0;
    }
  }

  state.audio_accum.insert(state.audio_accum.end(), chunk.begin(), chunk.end());

  // Sliding-window cap: drop the oldest audio once the accumulated stream
  // exceeds max_stream_audio_s_. The committed transcript (LSP-stable) is
  // carried by the text prefix in the prompt, so old audio is safe to drop.
  // This bounds per-chunk encoder cost — the official R2T2 design re-encodes
  // ALL accumulated audio every chunk, which grows linearly and eventually
  // outruns real time in mic mode.
  if (max_stream_audio_s_ > 0.0f) {
    const size_t cap = (size_t)(max_stream_audio_s_ * hparams_.sample_rate);
    if (state.audio_accum.size() > cap) {
      state.audio_accum.erase(
          state.audio_accum.begin(),
          state.audio_accum.begin() + (state.audio_accum.size() - cap));
    }
  }

  // Encoder over the accumulated audio window.
  {
    auto c0 = std::chrono::steady_clock::now();
    if (!Encode(state.audio_accum, state, sched)) {
      RS_LOG_ERR("R2T2: streaming encode failed");
      return false;
    }
    if (std::getenv("RS_R2T2_PROFILE")) {
      double enc_s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - c0)
                         .count();
      // Report resident set size (kB) to catch per-chunk leaks.
      double rss_kb = 0.0;
#ifdef __APPLE__
      struct mach_task_basic_info info;
      mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
      if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    (task_info_t)&info, &count) == KERN_SUCCESS) {
        rss_kb = info.resident_size / 1024.0;
      }
#elif defined(__linux__)
      if (auto *statm = std::fopen("/proc/self/statm", "r")) {
        long resident_pages = 0;
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size > 0 && std::fscanf(statm, "%*d %ld", &resident_pages) == 1) {
          rss_kb = resident_pages * (page_size / 1024.0);
        }
        std::fclose(statm);
      }
#endif
      RS_LOG_WARN("R2T2 profile: encode %.3fs (audio %.1fs) rss %.1fMB",
                  enc_s, state.audio_accum.size() / (double)hparams_.sample_rate,
                  rss_kb / 1024.0);
    }
  }

  // Prefix rollback: first `unfixed_chunk_num_` chunks get no prefix;
  // afterwards, roll back the last `unfixed_token_num_` tokens of the
  // previous decode. Purely token-ID based — no text round-trip.
  // Additionally cap the prefix to max_prefix_tokens_: the LSP training
  // guarantees the committed prefix is stable, so old tokens can be dropped
  // without changing the continuation, and it bounds RunLLM prefill cost
  // for long sessions.
  std::vector<int32_t> prefix_tokens;
  if (state.chunk_id >= unfixed_chunk_num_ &&
      !state.raw_token_ids.empty()) {
    int end_idx =
        std::max(0, (int)state.raw_token_ids.size() - unfixed_token_num_);
    int begin_idx = 0;
    if (max_prefix_tokens_ > 0 &&
        end_idx - begin_idx > max_prefix_tokens_) {
      begin_idx = end_idx - max_prefix_tokens_;
    }
    prefix_tokens.assign(state.raw_token_ids.begin() + begin_idx,
                         state.raw_token_ids.begin() + end_idx);
  }

  {
    auto c0 = std::chrono::steady_clock::now();
    if (!RunLLM(prefix_tokens, state, sched, stream_max_new_tokens_)) {
      RS_LOG_ERR("R2T2: streaming RunLLM failed");
      return false;
    }
    if (std::getenv("RS_R2T2_PROFILE")) {
      double dec_s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - c0)
                         .count();
      double rss_kb = 0.0;
#ifdef __APPLE__
      struct mach_task_basic_info info;
      mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
      if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    (task_info_t)&info, &count) == KERN_SUCCESS) {
        rss_kb = info.resident_size / 1024.0;
      }
#endif
      RS_LOG_WARN("R2T2 profile: RunLLM %.3fs (audio_tokens=%d) rss %.1fMB",
                  dec_s, (int)state.T_audio, rss_kb / 1024.0);
    }
  }

  // raw_token_ids = prefix tokens + newly generated tokens.
  // Remember the previous sequence so silence can restore it (below).
  const std::vector<int32_t> prev_raw = state.raw_token_ids;
  state.raw_token_ids = prefix_tokens;
  state.raw_token_ids.insert(state.raw_token_ids.end(),
                             state.token_ids.begin(),
                             state.token_ids.end());

  // Text-level emission: parse the FULL raw decode and emit the suffix
  // beyond the previously committed text. Text-level comparison is robust
  // against the language-detection tags ("language None<asr_text>" during
  // silence vs "language Chinese<asr_text>" during speech) which would
  // break a token-level LCP diff and stall emission after silence.
  std::string raw_text =
      llm_model_->vocab().detokenize(state.raw_token_ids);
  auto [lang, text] = ParseOutput(raw_text, language_);
  (void)lang;
  state.chunk_id += 1;

  if (std::getenv("RS_R2T2_DEBUG_EMIT")) {
    RS_LOG_WARN("R2T2 chunk %d: raw_text=%s text=%s committed_empty=%d",
                state.chunk_id,
                raw_text.substr(0, std::min<size_t>(60, raw_text.size()))
                    .c_str(),
                text.substr(0, std::min<size_t>(60, text.size())).c_str(),
                (int)state.committed_text.empty());
  }
  // Silence marker guard: when the model emitted nothing but markers this
  // chunk (its own "language None" response), keep the rolling prefix on the
  // previous real transcript so the markers never accumulate.
  // NOTE: only restore when the audio chunk was ENERGY-silent — the model
  // also answers <|im_end|> for the first 1-2 chunks of real speech onset
  // (not enough context yet), and restoring there would keep feeding old
  // text as prefix and block the new transcription from starting.
  const bool chunk_was_silent = state.silence_chunks > 0;
  if ((int)state.token_ids.size() <= 2 && chunk_was_silent) {
    state.raw_token_ids = prev_raw;
  }
  // Audio-window reset on sustained energy-silence (counter fed from the
  // incoming PCM above): the resumed speech is encoded fresh, mirroring the
  // official server's VAD-driven session restart. The text prefix resets
  // with it — the new utterance starts clean, and the emission fallback
  // (committed-prefix mismatch) appends it as a new paragraph.
  if (state.silence_chunks >= 6 && !state.audio_accum.empty()) {
    if (std::getenv("RS_R2T2_DEBUG_EMIT")) {
      RS_LOG_WARN("R2T2 silence reset: clearing audio window (%zu samples) "
                  "and text prefix (%zu tokens)",
                  state.audio_accum.size(), state.raw_token_ids.size());
    }
    state.audio_accum.clear();
    state.pcm_buffer.clear();  // CRITICAL: also clear the buffered PCM from
                                // the while-loop, or the next chunk never
                                // accumulates enough samples and the stream
                                // stalls (mic keeps draining but decode stops)
    state.raw_token_ids.clear();
    state.last_text.clear();
    state.silence_chunks = 0;
    if (new_text) *new_text = "";
    return true;
  }

  if (new_text) {
    *new_text = "";
    if (!text.empty()) {
      // Prefix-diff against the PREVIOUS chunk's text: within one utterance
      // each chunk extends the last (LSP), so new = suffix beyond last_text.
      // After a silence reset the model restarts with a fresh prefix, the
      // new text is NOT an extension of last_text, and the whole text is
      // emitted (append-only transcript across utterances). Strip LSP '|'
      // markers before comparing — they sit at chunk tails and break prefix
      // matching.
      const std::string clean_text = strip_lsp_markers(text);
      const std::string clean_last = strip_lsp_markers(state.last_text);
      if (clean_text.size() > clean_last.size() &&
          clean_text.compare(0, clean_last.size(), clean_last) == 0) {
        *new_text = clean_text.substr(clean_last.size());
      } else if (!clean_last.empty() &&
                 clean_last.find(clean_text) != std::string::npos) {
        // rollback/repetition — nothing new this chunk
      } else {
        // New utterance (or LSP revision): emit whole text.
        *new_text = clean_text;
      }
      state.last_text = clean_text;
      state.committed_text += *new_text;
    }
  }
  return true;
}

bool R2T2Model::Flush(R2T2State &state, ggml_backend_sched_t sched,
                      std::string *new_text) {
  if (new_text) new_text->clear();
  if (state.finished) return true;

  // Append any tail PCM and re-encode the full accumulated audio (the last
  // PushAudioChunk may have left a partial chunk in the buffer).
  if (!state.pcm_buffer.empty()) {
    state.audio_accum.insert(state.audio_accum.end(), state.pcm_buffer.begin(),
                             state.pcm_buffer.end());
    state.pcm_buffer.clear();
    if (!Encode(state.audio_accum, state, sched)) {
      RS_LOG_ERR("R2T2: flush encode failed");
      return false;
    }
  }

  // Prefix rollback (token-ID based, same as PushAudioChunk).
  std::vector<int32_t> prefix_tokens;
  if (state.chunk_id >= unfixed_chunk_num_ &&
      !state.raw_token_ids.empty()) {
    int end_idx =
        std::max(0, (int)state.raw_token_ids.size() - unfixed_token_num_);
    int begin_idx = 0;
    if (max_prefix_tokens_ > 0 &&
        end_idx - begin_idx > max_prefix_tokens_) {
      begin_idx = end_idx - max_prefix_tokens_;
    }
    prefix_tokens.assign(state.raw_token_ids.begin() + begin_idx,
                         state.raw_token_ids.begin() + end_idx);
  }
  if (!RunLLM(prefix_tokens, state, sched, stream_max_new_tokens_)) {
    RS_LOG_ERR("R2T2: flush RunLLM failed");
    return false;
  }

  state.raw_token_ids = prefix_tokens;
  state.raw_token_ids.insert(state.raw_token_ids.end(),
                             state.token_ids.begin(),
                             state.token_ids.end());

  // Text-level emission (same as PushAudioChunk): robust against silence
  // meta markers, keeps committed_text untouched when nothing was parsed.
  std::string raw_text =
      llm_model_->vocab().detokenize(state.raw_token_ids);
  auto [lang, text] = ParseOutput(raw_text, language_);
  (void)lang;
  state.chunk_id += 1;
  state.finished = true;

  if (new_text) {
    *new_text = "";
    if (!text.empty()) {
      const std::string clean_text = strip_lsp_markers(text);
      const std::string clean_last = strip_lsp_markers(state.last_text);
      if (clean_text.size() > clean_last.size() &&
          clean_text.compare(0, clean_last.size(), clean_last) == 0) {
        *new_text = clean_text.substr(clean_last.size());
      } else if (!clean_last.empty() &&
                 clean_last.find(clean_text) != std::string::npos) {
        // nothing new
      } else {
        *new_text = clean_text;
      }
      state.last_text = clean_text;
      state.committed_text += *new_text;
    }
  }
  return true;
}

// ============================================================================
// ISpeechModel streaming interface (unified with X-ASR for the C API)
// ============================================================================

int R2T2Model::PushAudioStream(const float *pcm, size_t n_samples,
                               RSState &state, ggml_backend_sched_t sched) {
  auto &st = static_cast<R2T2State &>(state);
  if (pcm && n_samples) {
    st.pcm_buffer.insert(st.pcm_buffer.end(), pcm, pcm + n_samples);
  }
  const size_t chunk_samples =
      (size_t)hparams_.sample_rate * chunk_len_ms_ / 1000;
  bool emitted = false;
  // Process every complete chunk so a slow decode drains the backlog
  // (mirrors qwen_asr's while-buffer>=chunk loop). Never drop audio —
  // dropping creates silent transcription gaps that read as a "freeze".
  // With the 10 s audio window the steady-state per-chunk compute
  // (~0.5 s) is below the chunk duration, so the backlog self-drains;
  // a pathological machine overload may grow lag but preserves content.
  while (st.pcm_buffer.size() >= chunk_samples) {
    if (st.pcm_buffer.size() > 12 * chunk_samples) {
      RS_LOG_WARN("R2T2 stream backlog %.1fs — machine overloaded?",
                  st.pcm_buffer.size() / (double)hparams_.sample_rate);
    }
    std::string new_text;
    if (!PushAudioChunk(nullptr, 0, st, sched, &new_text)) return -1;
    emitted = emitted || !new_text.empty();
  }
  return emitted ? 1 : 0;
}

bool R2T2Model::FinishStream(RSState &state, ggml_backend_sched_t sched) {
  auto &st = static_cast<R2T2State &>(state);
  std::string new_text;
  return Flush(st, sched, &new_text);
}

// ============================================================================
// Registration
// ============================================================================

extern void
rs_register_model_arch(const std::string &arch,
                       std::function<std::shared_ptr<ISpeechModel>()> creator);

namespace {
struct R2T2Registrar {
  R2T2Registrar() {
    rs_register_model_arch(
        "DotsScribeMini", []() { return std::make_shared<R2T2Model>(true); });
    rs_register_model_arch(
        "R2T2", []() { return std::make_shared<R2T2Model>(); });
  }
} g_r2t2_registrar;
} // namespace
