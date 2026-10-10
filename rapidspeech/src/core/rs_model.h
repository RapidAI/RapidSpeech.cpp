#pragma once

#include "frontend/audio_processor.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Internal State Base Class (Used for KV Cache or RNN States)
struct RSState {
  virtual ~RSState() = default;
};

struct rs_context_t;

// Model Metadata
struct RSModelMeta {
  std::string arch_name;
  int audio_sample_rate = 16000;
  int n_mels = 80;
  int vocab_size = 0;
  // Channels per frame of the model's audio *output* (TTS/music). 1 = mono,
  // 2 = interleaved stereo (YuE2 music). Frontends that consume raw PCM from
  // the C API need this to size the WAV header correctly.
  int audio_channels = 1;
  // When true, RSProcessor skips its built-in fbank pipeline and passes raw
  // PCM directly to model->Encode() as `input_frames`. Models such as
  // Qwen3-ASR run their own Whisper-style mel extractor instead of the
  // shared Kaldi-style AudioProcessor.
  bool use_external_frontend = false;

  // Analysis window for the shared AudioProcessor frontend. Defaults to
  // Hamming (SenseVoice, FunASR-Nano). Kaldi-style frontends (FireRedVAD,
  // MiMoASR) should set this to WindowType::POVEY so the periodic Hamming
  // doesn't bias the fbank away from the training distribution.
  WindowType window_type = WindowType::HAMMING;
};

// --- Core Model Interface ---
class ISpeechModel {
public:
  virtual ~ISpeechModel() = default;

  // 1. Loading Phase: Parse GGUF, load weights to ggml_backend
  virtual bool Load(const std::unique_ptr<rs_context_t> &ctx,
                    ggml_backend_t backend) = 0;

  // 2. State Creation: Create an independent state for each request
  virtual std::shared_ptr<RSState> CreateState() = 0;

  // 3. Encode/Preprocess: e.g., Audio -> Encoder Hidden States
  // Updated: Pass the backend scheduler to handle memory allocation and compute
  virtual bool Encode(const std::vector<float> &input_frames, RSState &state,
                      ggml_backend_sched_t sched) = 0;

  // Optional model-level batching for requests with identical frontend feature
  // lengths. Default preserves existing behavior by encoding each state
  // independently on the same scheduler.
  virtual bool EncodeBatch(const std::vector<const std::vector<float> *> &inputs,
                           const std::vector<RSState *> &states,
                           ggml_backend_sched_t sched) {
    if (inputs.size() != states.size()) return false;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i] || !states[i]) return false;
      ggml_backend_sched_reset(sched);
      if (!Encode(*inputs[i], *states[i], sched)) return false;
    }
    return true;
  }

  // 4. Decode/Generate: e.g., Hidden States -> Text Tokens
  virtual bool Decode(RSState &state, ggml_backend_sched_t sched) = 0;

  // Optional model-level decoder batching for states with identical encoded
  // sequence lengths and compatible runtime decode flags.
  virtual bool DecodeBatch(const std::vector<RSState *> &states,
                           ggml_backend_sched_t sched) {
    for (auto *state : states) {
      if (!state) return false;
      ggml_backend_sched_reset(sched);
      if (!Decode(*state, sched)) return false;
    }
    return true;
  }

  virtual std::string GetTranscription(RSState &state) = 0;

  // 2-pass support: runtime control of LLM rescoring (FunASRNano only).
  // Default no-ops — only FunASRNanoModel overrides these.
  virtual void SetUseLLM(bool use) { (void)use; }
  virtual bool SupportsTwoPass() const { return false; }

  // CTC pre-check before LLM decode: runs a lightweight CTC pass to
  // detect silence and skip expensive LLM decoding when no speech is
  // present.  Reduces hallucination on silence but adds a small latency
  // overhead.  Disabled by default.  (FunASRNano only.)
  virtual void SetCTCPrecheck(bool enable) { (void)enable; }

  // Set the user input prompt for the LLM decoder (FunASRNano only).
  virtual void SetUserInputPrompt(const std::string &prompt) { (void)prompt; }

  // Set hotwords for RAG contextual biasing (FunASRNano only). The model
  // retrieves the entries matching the CTC hypothesis and injects them into the
  // LLM prompt. An empty list disables biasing.
  virtual void SetHotwords(const std::vector<std::string> &hotwords) {
    (void)hotwords;
  }

  // --- True streaming ASR interface ---
  // Drive the model's chunked encoder + continuous decoder directly,
  // bypassing the Encode/Decode Process() cadence. X-ASR (Zipformer2
  // transducer) and R2T2 (Qwen3-ASR LSP) override these; everything else
  // inherits the no-op defaults and SupportsStreaming() == false.

  // True if the model has a chunked streaming path.
  virtual bool SupportsStreaming() const { return false; }

  // Recommended streaming chunk length in fbank frames (10 ms each) for
  // real-time (mic) use. X-ASR: 32 (320 ms). R2T2: 160 (1.6 s) — short
  // chunks make its per-chunk decode outrun real time and degrade quality.
  virtual int RecommendedStreamChunkFrames() const { return 32; }

  // Set the streaming chunk length in milliseconds (80..2000 for R2T2,
  // multiples of 160 for X-ASR). Call before the first push.
  virtual void SetStreamChunkLenMs(int ms) { (void)ms; }

  // Push PCM ([-1,1] @ 16 kHz); processes all complete chunks and extends
  // the running hypothesis (see GetTranscription). Returns:
  //   1 = new text emitted, 0 = no new text, -1 = error.
  virtual int PushAudioStream(const float *pcm, size_t n_samples,
                              RSState &state, ggml_backend_sched_t sched) {
    (void)pcm; (void)n_samples; (void)state; (void)sched; return -1;
  }

  // Flush the tail so trailing speech is emitted. Returns false on error.
  virtual bool FinishStream(RSState &state, ggml_backend_sched_t sched) {
    (void)state; (void)sched; return false;
  }

  // Streaming language hint (R2T2 only; e.g. "Chinese"). Default no-op.
  virtual void SetStreamLanguage(const std::string &lang) { (void)lang; }

  // Streaming context / hotword hint (R2T2 only). Default no-op.
  virtual void SetStreamContext(const std::string &context) {
    (void)context;
  }

  // Cap the accumulated audio kept in streaming state (seconds). Beyond the
  // cap the oldest audio is dropped — safe because the LSP-stable committed
  // text prefix is carried in the prompt — bounding per-chunk encoder cost
  // for long real-time sessions (R2T2 only). Default no-op.
  virtual void SetStreamMaxAudioS(float seconds) { (void)seconds; }

  // --- TTS interface (default no-ops; overridden by TTS models) ---

  virtual bool PushText(RSState &state, const char *text,
                        const char *language = nullptr,
                        const char *instruct = nullptr) {
    (void)state; (void)text; (void)language; (void)instruct; return false;
  }

  virtual bool PushReferenceAudio(RSState &state, const float *samples,
                                  int n_samples, int sample_rate,
                                  ggml_backend_sched_t sched) {
    (void)state; (void)samples; (void)n_samples; (void)sample_rate;
    (void)sched; return false;
  }

  virtual bool PushReferenceText(RSState &state, const char *ref_text) {
    (void)state; (void)ref_text; return false;
  }

  virtual int GetAudioOutput(RSState &state, float **out_data) {
    (void)state; (void)out_data; return 0;
  }

  using AudioChunkCallback = std::function<void(const float *pcm, size_t n)>;

  virtual bool SupportsTTSStreaming() const { return false; }

  virtual bool DecodeStream(RSState &state, ggml_backend_sched_t sched,
                            AudioChunkCallback emit) {
    (void)state; (void)sched; (void)emit; return false;
  }

  // Independent emotion control (IndexTTS-2). Default no-ops; only emotion-aware
  // TTS models override these.
  //
  // PushEmotionAudio: separate emotion reference audio (distinct from the
  // speaker/timbre reference pushed via PushReferenceAudio).
  virtual bool PushEmotionAudio(RSState &state, const float *samples,
                                int n_samples, int sample_rate,
                                ggml_backend_sched_t sched) {
    (void)state; (void)samples; (void)n_samples; (void)sample_rate;
    (void)sched; return false;
  }

  // SetEmotionControl: select the emotion mode and its parameters.
  //   mode:       0=from speaker, 1=from emo audio, 2=from vector, 3=from text
  //   emo_alpha:  blend weight (emo_weight); 0..1
  //   vec8:       8-d emotion vector [happy, angry, sad, afraid, disgusted,
  //               melancholic, surprised, calm], or nullptr
  //   use_random: random prototype selection in the vector path
  //   apply_bias: apply the bias de-emphasis to vec8 (mode 2)
  //   emo_text:   emotion description text (mode 3), or nullptr
  virtual void SetEmotionControl(RSState &state, int mode, float emo_alpha,
                                 const float *vec8, bool use_random,
                                 bool apply_bias, const char *emo_text) {
    (void)state; (void)mode; (void)emo_alpha; (void)vec8;
    (void)use_random; (void)apply_bias; (void)emo_text;
  }

  // Set number of MaskGIT diffusion steps (OmniVoice TTS only). Default 32.
  virtual void SetDiffusionSteps(int n_steps) { (void)n_steps; }

  // Set speaking rate (IndexTTS-2.5 duration_factor: >1 slower, <1 faster).
  virtual void SetDurationFactor(float factor) { (void)factor; }

  // Set RNG seed for sampling-based TTS models. Default no-op; CosyVoice3LM
  // overrides this to seed its RAS sampler. Called by RSProcessor before
  // CreateState() so the new seed propagates into the per-request state.
  virtual void SetSeed(uint64_t seed) { (void)seed; }

  // Get metadata
  virtual const RSModelMeta &GetMeta() const = 0;
};
