#pragma once

#include "core/rs_context.h"
#include "core/rs_model.h"
#include "frontend/whisper_mel.h"
#include "llm_graph.h"
#include "llm_model.h"
#include "qwen3.h"
#include "rapidspeech.h" // RS_API

#include <map>
#include <memory>
#include <string>
#include <vector>

struct R2T2State;

/**
 * Hyperparameters for R2T2 (Confucius4-R2T2), the Qwen3-ASR-1.7B fine-tune
 * for true streaming ASR (netease-youdao/Confucius4-R2T2).
 *
 * Audio tower mirrors Qwen3ASRHParams with one behavioural difference: the
 * audio encoder pads the mel frames into n_window*2 = 100-frame chunks and
 * packs ONLY the valid tokens (row-major per chunk) before the transformer;
 * attention is then windowed per `cu_seqlens` blocks of
 * n_window_infer//(n_window*2) * tokens_per_chunk = 8*13 = 104 tokens.
 *
 * LLM side is the same Qwen3 dense transformer as Qwen3ASR (1.7B: 28 layers,
 * hidden 2048, heads 16/kv 8, head_dim 128, vocab 151936, no lm_head).
 */
struct R2T2HParams {
  // Audio frontend
  int32_t n_mels         = 128;
  int32_t n_fft          = 400;
  int32_t hop_length     = 160;
  int32_t sample_rate    = 16000;
  int32_t chunk_size     = 100;  // mel frames per chunk (n_window * 2)
  int32_t tokens_per_chunk = 13; // after 3 stride-2 conv2d blocks
  int32_t n_window       = 50;
  int32_t n_window_infer = 800;  // attention window in mel frames

  // Encoder transformer
  int32_t enc_d_model    = 0;
  int32_t enc_n_head     = 0;
  int32_t enc_n_layer    = 0;
  int32_t enc_ffn_dim    = 0;
  int32_t enc_max_pos    = 0;     // sinusoid table length
  float   enc_norm_eps   = 1e-5f;

  // MLP projector dims (encoder d_model -> LLM n_embd).
  int32_t mm_in_dim      = 0;
  int32_t mm_out_dim     = 0;

  // LLM (Qwen3)
  int32_t n_llm_layer    = 0;
  int32_t n_llm_embd     = 0;
  int32_t n_llm_head     = 0;
  int32_t head_dim       = 0;
  int32_t n_llm_vocab    = 0;
  float   f_llm_rope_freq_base = 1000000.0f;
};

/**
 * Encoder + projector weight bundle (identical layout to Qwen3ASR).
 * The position table is a synthesized sinusoid table (13 x d_model).
 */
struct R2T2Weights {
  struct ggml_tensor *conv2d_w[3] = {nullptr, nullptr, nullptr};
  struct ggml_tensor *conv2d_b[3] = {nullptr, nullptr, nullptr};
  struct ggml_tensor *conv_out_w  = nullptr;
  struct ggml_tensor *conv_out_b  = nullptr;
  struct ggml_tensor *position_embd = nullptr;

  struct EncLayer {
    struct ggml_tensor *attn_norm_w = nullptr, *attn_norm_b = nullptr;
    struct ggml_tensor *q_w = nullptr, *q_b = nullptr;
    struct ggml_tensor *k_w = nullptr, *k_b = nullptr;
    struct ggml_tensor *v_w = nullptr, *v_b = nullptr;
    struct ggml_tensor *o_w = nullptr, *o_b = nullptr;
    struct ggml_tensor *ffn_norm_w = nullptr, *ffn_norm_b = nullptr;
    struct ggml_tensor *ffn_up_w  = nullptr, *ffn_up_b  = nullptr;
    struct ggml_tensor *ffn_dn_w  = nullptr, *ffn_dn_b  = nullptr;
  };
  std::vector<EncLayer> layers;

  struct ggml_tensor *post_norm_w = nullptr;
  struct ggml_tensor *post_norm_b = nullptr;

  struct ggml_tensor *mm_1_w = nullptr, *mm_1_b = nullptr;
  struct ggml_tensor *mm_2_w = nullptr, *mm_2_b = nullptr;
};

/**
 * R2T2 true-streaming ASR model.
 *
 * Offline path (Encode/Decode, used for parity and the offline CLI):
 *   - Whisper mel (HF-identical: trailing STFT frame dropped) -> pad to
 *     chunk_size multiples -> conv stack (GELU after each) -> conv_out
 *     (correct HF channel order) -> + sinusoid pos embd -> select valid
 *     tokens -> 24 encoder layers with cu_seqlens-windowed attention ->
 *     ln_post -> proj1(GELU) -> proj2 -> LLM-dim audio embeddings.
 *   - Decode: splice R2T2 prompt embeddings + audio embeddings, prefill,
 *     greedy decode until 151645/151643 (no repetition penalty).
 *
 * Streaming path (PushAudioChunk / Flush):
 *   - PCM is buffered into mel-aligned frames; every time a full 100-frame
 *     mel chunk is available the encoder runs on the whole accumulated audio
 *     (chunk-by-chunk conv + windowed attention), then the LLM decodes with
 *     the previous text (minus unfixed_token_num tokens) as prefix prompt.
 *     Only the longest stable prefix (LSP) is emitted — append-only text.
 */
class RS_API R2T2Model : public ISpeechModel {
public:
  R2T2Model();
  explicit R2T2Model(bool dots_scribe);
  ~R2T2Model() override;

  bool Load(const std::unique_ptr<rs_context_t> &ctx,
            ggml_backend_t backend) override;
  std::shared_ptr<RSState> CreateState() override;
  bool Encode(const std::vector<float> &input_frames, RSState &state,
              ggml_backend_sched_t sched) override;
  bool Decode(RSState &state, ggml_backend_sched_t sched) override;
  std::string GetTranscription(RSState &state) override;

  const RSModelMeta &GetMeta() const override { return meta_; }

  void SetUserInputPrompt(const std::string &prompt) override;

  // ---- Streaming API (unified ISpeechModel interface, mirrors X-ASR) ----
  bool PushAudioChunk(const float *pcm, size_t n_samples, R2T2State &state,
                      ggml_backend_sched_t sched, std::string *new_text);
  bool Flush(R2T2State &state, ggml_backend_sched_t sched,
             std::string *new_text);
  void SetChunkLenMs(int ms) { chunk_len_ms_ = ms; }
  void SetUnfixedTokenNum(int n) { unfixed_token_num_ = n; }
  void SetUnfixedChunkNum(int n) { unfixed_chunk_num_ = n; }
  void SetContext(const std::string &context) { context_ = context; }
  void SetLanguage(const std::string &lang) { language_ = lang; }

  // ---- ISpeechModel streaming interface ----
  bool SupportsStreaming() const override { return !dots_scribe_; }
  // 800 ms chunk: short enough for snappy partials on mic (compute
  // 0.2-0.7 s/chunk on M1 Metal < chunk duration), long enough for stable
  // LSP text. Official R2T2 range is 80 ms-2 s; 160 (1.6 s) trades latency
  // for throughput if desired.
  int RecommendedStreamChunkFrames() const override { return 80; }
  void SetStreamChunkLenMs(int ms) override { chunk_len_ms_ = ms; }
  void SetStreamLanguage(const std::string &lang) override {
    language_ = lang;
  }
  void SetStreamContext(const std::string &context) override {
    context_ = context;
  }
  void SetStreamMaxAudioS(float seconds) override {
    max_stream_audio_s_ = seconds;
  }
  int PushAudioStream(const float *pcm, size_t n_samples, RSState &state,
                      ggml_backend_sched_t sched) override;
  bool FinishStream(RSState &state, ggml_backend_sched_t sched) override;

private:
  bool dots_scribe_ = false;
  RSModelMeta             meta_;
  R2T2HParams             hparams_;
  R2T2Weights             weights_;
  std::unique_ptr<WhisperMelExtractor> mel_;

  // LLM components
  llm_model_ptr                    llm_model_;
  std::unique_ptr<llm_build_qwen3> llm_graph_builder_;

  int32_t audio_start_id_ = -1;
  int32_t audio_pad_id_   = -1;
  int32_t audio_end_id_   = -1;
  int32_t im_start_id_    = -1;
  int32_t im_end_id_      = -1;
  int32_t eot_id_         = -1;   // 151643
  int32_t eom_id_         = -1;   // 151645
  int32_t asr_text_id_    = -1;   // 151704

  // Streaming knobs
  int chunk_len_ms_      = 160;   // audio pushed per decode (encoder chunks
                                  // are still 100 mel frames = 1 s)
  int unfixed_token_num_ = 1;
  int unfixed_chunk_num_ = 0;
  float max_stream_audio_s_ = 10.0f; // sliding-window cap for streaming:
                                  // keep only the most recent N seconds of
                                  // accumulated audio + the committed text
                                  // prefix (LSP-stable), bounding per-chunk
                                  // compute for mic/real-time use (~24 ms
                                  // compute per 1 s audio on M1 Metal; 20 s
                                  // made per-chunk cost 0.96 s > 0.8 s chunk
                                  // and lag accumulated — 10 s keeps it at
                                  // ~0.6 s with margin)
  int max_prefix_tokens_ = 64;     // cap on the committed-text prefix fed to
                                  // the LLM each chunk (LSP guarantees the
                                  // prefix is stable, so old tokens are
                                  // safe to drop; bounds RunLLM prefill for
                                  // long sessions). 0 = unlimited.
  int stream_max_new_tokens_ = 8;  // per-chunk generation cap for streaming
                                  // (official examples use 2..4; the prefix
                                  // is in the prompt, so only the NEW text
                                  // is generated). Bounds decode steps and
                                  // the KV buffer size (512 -> 8).
  std::string context_;           // hotword / topic hint (system prompt)
  std::string language_;          // forced language, e.g. "Chinese"

  static constexpr int MAX_DECODE_TOKENS = 512;

  bool MapEncoderTensors(std::map<std::string, struct ggml_tensor *> &tensors);
  bool LoadLLM(struct gguf_context *ctx_gguf,
               std::map<std::string, struct ggml_tensor *> &tensors,
               ggml_backend_t backend);

  // Encoder graph + execute. `mel_frames` is [n_mels, n_frames] (frame fast).
  // Fills state.audio_embeds ([n_embd, T_valid] row-major, n_embd fast).
  bool RunEncoder(const std::vector<float> &mel_features,
                  int n_frames_padded, int n_valid_frames, RSState &state,
                  ggml_backend_sched_t sched);

  // LLM prefill + greedy decode. The caller supplies the text tokens that
  // come AFTER the assistant kick-off (prefix text); the model builds the
  // full R2T2 prompt around the audio embeddings:
  //   system/context + user + <|audio_start|> | AUDIO EMBS |
  //   <|audio_end|> + im_end + im_start + assistant + language + prefix
  // On success fills state.token_ids (the *new* tokens) and state.tokens.
  bool RunLLM(const std::vector<int32_t> &prefix_tokens,
              RSState &state, ggml_backend_sched_t sched,
              int max_decode_tokens);

  // Split the R2T2 prompt at the audio placeholder.
  //   pre:  <|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n
  //         <|audio_start|>
  //   post: <|audio_end|><|im_end|>\n<|im_start|>assistant\n
  //         [language {L}<asr_text>]{prefix_tokens}
  void BuildPromptParts(std::vector<int32_t> &pre,
                        std::vector<int32_t> &post,
                        const std::vector<int32_t> &prefix_tokens) const;

  // parse_asr_output: split "language X<asr_text>text" into (lang, text),
  // collapse repetition runs. When language_ is forced, text is verbatim.
  static std::pair<std::string, std::string>
  ParseOutput(const std::string &raw, const std::string &forced_lang);
};

/**
 * Per-request state.
 */
struct R2T2State : public RSState {
  // Encoded audio embeddings: [n_embd, T_audio], n_embd fast (row-major).
  std::vector<float>   audio_embeds;
  int32_t              T_audio = 0;
  int32_t              valid_frames = 0;
  int32_t              n_embd  = 0;

  // Decode bookkeeping.
  std::vector<int32_t> token_ids;     // tokens of the LAST decode run
  std::vector<std::string> tokens;    // emitted text pieces

  // Streaming state.
  std::vector<float> pcm_buffer;      // unconsumed PCM
  std::vector<float> audio_accum;     // all audio seen so far (16k mono)
  int                 chunk_id = 0;
  std::vector<int32_t> raw_token_ids; // last full decode (prompt prefix + gen)
  std::vector<int32_t> committed_token_ids; // tokens of the emitted text
  std::string         committed_text; // append-only stable text
  std::string         last_text;      // previous chunk's parsed text (for
                                      // prefix-diff emission within an
                                      // utterance; resets naturally after
                                      // silence because the new utterance
                                      // text won't be a prefix extension)
  bool                finished = false;
  int                 silence_chunks = 0; // consecutive empty-parse chunks
};
