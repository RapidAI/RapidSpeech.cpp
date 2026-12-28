#include "core/rs_processor.h"
#ifndef __EMSCRIPTEN__
#include "arch/cosyvoice3.h"
#endif
#include "arch/xasr.h"
#if !defined(__EMSCRIPTEN__) || defined(RS_WASM_T2M)
#include "arch/yue2.h"
#include "arch/ace_music.h"
#endif
#include "ggml-backend.h"
#include "utils/rs_log.h"
#include <chrono>
#include <iostream>

RSProcessor::RSProcessor(std::shared_ptr<ISpeechModel> model,
                         ggml_backend_sched_t sched)
    : model_(model), sched_(sched) {

  STFTConfig config;
  if (model_) {
    const auto &meta = model_->GetMeta();
    config.sample_rate = meta.audio_sample_rate;
    config.n_mels = meta.n_mels;
    config.window_type = meta.window_type;

    // SenseVoice specific frontend config
    config.use_lfr = true;
    config.lfr_m = 7;
    config.lfr_n = 6;
  }

  audio_proc_ = std::make_unique<AudioProcessor>(config);
  if (model_) {
    state_ = model_->CreateState();
  }
}

RSProcessor::~RSProcessor() {
  StopTtsWorker();
}

void RSProcessor::PushAudio(const float *data, size_t size) {
  audio_buffer_.Push(data, size);
}

void RSProcessor::SetCMVN(const std::vector<float> &means,
                          const std::vector<float> &vars) {
  if (audio_proc_) {
    audio_proc_->SetCMVN(means, vars);
  }
}

void RSProcessor::SetUserInputPrompt(const std::string &prompt) {
  if (model_) {
    model_->SetUserInputPrompt(prompt);
  }
}

void RSProcessor::SetHotwords(const std::vector<std::string> &hotwords) {
  if (model_) {
    model_->SetHotwords(hotwords);
  }
}

int RSProcessor::Process() {
  if (!model_ || !state_ || !sched_) {
    RS_LOG_ERR("Processor error: Missing model, state, or scheduler.");
    return -1;
  }

  if (audio_buffer_.Size() < static_cast<size_t>(chunk_size_samples_)) {
    return 0;
  }

  std::vector<float> pcm_chunk = audio_buffer_.Pop(audio_buffer_.Size());
  float pcm_duration = pcm_chunk.size() / model_->GetMeta().audio_sample_rate;
  std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point fist_start =
      std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
  std::vector<float> features;
  if (model_->GetMeta().use_external_frontend) {
    // Architectures like Qwen3-ASR own their mel pipeline and want raw PCM.
    features = std::move(pcm_chunk);
  } else {
    audio_proc_->Compute(pcm_chunk, features);
  }
  end = std::chrono::steady_clock::now();
  RS_LOG_INFO("compute features takes: %f",
              std::chrono::duration_cast<std::chrono::microseconds>(end - start)
                      .count() /
                  1e6);
  if (features.empty())
    return 0;

  // --- CRITICAL FIX FOR Encode Graph ---
  // Reset the scheduler to clear memory assignments before building/allocating
  // the Encode graph.
  ggml_backend_sched_reset(sched_);

  // 3. Model Encoding
  start = std::chrono::steady_clock::now();
  if (!model_->Encode(features, *state_, sched_)) {
    RS_LOG_ERR("Model encoding failed.");
    return -1;
  }
  end = std::chrono::steady_clock::now();
  RS_LOG_INFO("encoder takes: %f",
              std::chrono::duration_cast<std::chrono::microseconds>(end - start)
                      .count() /
                  1e6);

  // --- CRITICAL FIX FOR Decode Graph ---
  // Since Decode builds a NEW ggml_cgraph with its own context, we MUST reset
  // the scheduler again to prevent "GGML_ASSERT(!sched->is_alloc)" failure. The
  // previous graph (Encode) has already finished execution, so it's safe to
  // clear.
  ggml_backend_sched_reset(sched_);

  // 4. Model Decoding
  start = std::chrono::steady_clock::now();
  if (!model_->Decode(*state_, sched_)) {
    RS_LOG_ERR("Model decoding failed.");
    return -1;
  }
  end = std::chrono::steady_clock::now();
  RS_LOG_INFO("decoder takes: %f",
              std::chrono::duration_cast<std::chrono::microseconds>(end - start)
                      .count() /
                  1e6);

  RS_LOG_INFO(
      "RTF is: %f",
      std::chrono::duration_cast<std::chrono::microseconds>(end - fist_start)
              .count() /
          1e6 / pcm_duration);
  return 1;
}

int RSProcessor::DecodeOnly() {
  if (!model_ || !state_ || !sched_) {
    RS_LOG_ERR("DecodeOnly: Missing model, state, or scheduler.");
    return -1;
  }

  if (!model_->SupportsTwoPass()) {
    RS_LOG_ERR("DecodeOnly: model does not support 2-pass rescoring.");
    return -1;
  }

  ggml_backend_sched_reset(sched_);

  auto start = std::chrono::steady_clock::now();
  if (!model_->Decode(*state_, sched_)) {
    RS_LOG_ERR("Model decoding failed in DecodeOnly.");
    return -1;
  }
  auto end = std::chrono::steady_clock::now();
  RS_LOG_INFO("re-decoder takes: %f",
              std::chrono::duration_cast<std::chrono::microseconds>(end - start)
                      .count() /
                  1e6);
  return 1;
}

std::string RSProcessor::GetTextResult() {
  text_accumulator_ = model_->GetTranscription(*state_);
  return text_accumulator_;
}

// ---------------------------------------------------------------------------
// True streaming ASR (X-ASR)
// ---------------------------------------------------------------------------

bool RSProcessor::SupportsStreaming() const {
  return dynamic_cast<XASRModel *>(model_.get()) != nullptr;
}

void RSProcessor::SetStreamChunkLen(int decode_chunk_len) {
  auto *xasr = dynamic_cast<XASRModel *>(model_.get());
  if (xasr) xasr->SetChunkLen(decode_chunk_len);
}

int RSProcessor::PushAudioStream(const float *pcm, size_t n_samples) {
  auto *xasr = dynamic_cast<XASRModel *>(model_.get());
  if (!xasr || !state_ || !sched_) return -1;
  auto &st = static_cast<XASRState &>(*state_);
  const size_t before = st.tokens.size();
  if (!xasr->EncodeStreamingChunk(pcm, n_samples, st, sched_)) return -1;
  return st.tokens.size() != before ? 1 : 0;
}

int RSProcessor::FinishStream() {
  auto *xasr = dynamic_cast<XASRModel *>(model_.get());
  if (!xasr || !state_ || !sched_) return -1;
  auto &st = static_cast<XASRState &>(*state_);
  return xasr->FinishStream(st, sched_) ? 1 : -1;
}

std::string RSProcessor::GetStreamText() {
  if (!model_ || !state_) return {};
  return model_->GetTranscription(*state_);
}

void RSProcessor::ResetStream() {
  if (model_) state_ = model_->CreateState();
}

void RSProcessor::Reset() {
  StopTtsWorker();
  audio_buffer_ = CircularBuffer();
  text_accumulator_.clear();
  last_token_id_ = -1;
  tts_encoded_ = false;
  tts_decoded_ = false;
  tts_audio_buf_.clear();
  tts_audio_read_pos_ = 0;
  if (model_) {
    state_ = model_->CreateState();
  }
}

// =====================================================================
// TTS methods
// =====================================================================

void RSProcessor::SetTTSParams(const char *instruct, const char *language,
                                int seed) {
  if (instruct) tts_instruct_ = instruct;
  if (language) tts_language_ = language;
  tts_seed_ = seed;
  // Propagate the seed to the underlying TTS model and rebuild state so the
  // per-request RNG is seeded *before* sampling begins. Without this, the
  // sampler runs with the model's default seed regardless of --seed.
  if (model_) {
    model_->SetSeed((uint64_t)(uint32_t)seed);
    state_ = model_->CreateState();
  }
}

void RSProcessor::SetDiffusionSteps(int n_steps) {
  if (model_) model_->SetDiffusionSteps(n_steps);
}

int RSProcessor::PushText(const char *text, const char *language) {
  if (!model_ || !state_) return -1;
  const char *lang = language ? language : tts_language_.c_str();
  return model_->PushText(*state_, text, lang, tts_instruct_.c_str()) ? 0 : -1;
}

int RSProcessor::PushReferenceAudio(const float *samples, int n_samples,
                                     int sample_rate) {
  if (!model_ || !state_ || !sched_) return -1;
  return model_->PushReferenceAudio(*state_, samples, n_samples, sample_rate,
                                    sched_) ? 0 : -1;
}

int RSProcessor::PushReferenceText(const char *ref_text) {
  if (!model_ || !state_) return -1;
  return model_->PushReferenceText(*state_, ref_text) ? 0 : -1;
}

int RSProcessor::PushEmotionAudio(const float *samples, int n_samples,
                                  int sample_rate) {
  if (!model_ || !state_ || !sched_) return -1;
  return model_->PushEmotionAudio(*state_, samples, n_samples, sample_rate,
                                  sched_) ? 0 : -1;
}

void RSProcessor::SetEmotionControl(int mode, float emo_alpha,
                                    const float *vec8, bool use_random,
                                    bool apply_bias, const char *emo_text) {
  if (!model_ || !state_) return;
  model_->SetEmotionControl(*state_, mode, emo_alpha, vec8, use_random,
                            apply_bias, emo_text);
}

int RSProcessor::ProcessTTS() {
  if (!model_ || !state_ || !sched_) return -1;

  if (!tts_encoded_) {
    ggml_backend_sched_reset(sched_);
    if (!model_->Encode({}, *state_, sched_)) return -1;
    tts_encoded_ = true;
  }

  if (tts_decoded_) {
    return 0;
  }

  ggml_backend_sched_reset(sched_);
  bool ok = model_->Decode(*state_, sched_);
  tts_decoded_ = true;
  if (!ok) return -1;

  float *chunk_data = nullptr;
  int chunk_n = model_->GetAudioOutput(*state_, &chunk_data);
  if (chunk_n > 0 && chunk_data) {
    tts_audio_buf_.assign(chunk_data, chunk_data + chunk_n);
    tts_audio_read_pos_ = 0;
  }

  return 0;  // offline: single call, done
}

// ---------------------------------------------------------------------------
// TTS streaming (rs-tts-online).
//
// Worker thread runs CosyVoice3LMModel::DecodeStream. Each emitted PCM chunk
// is pushed onto `tts_chunk_queue_` under `tts_queue_mu_`; the caller-side
// `ProcessTTSStream` blocks on `tts_queue_cv_` until either a chunk arrives
// or the worker finishes. Bounded queue (kTtsChunkQueueMax) gives natural
// back-pressure when the consumer falls behind.
// ---------------------------------------------------------------------------

void RSProcessor::StopTtsWorker() {
  if (tts_worker_.joinable()) {
    // Drain any pending chunks so a blocked worker (in `emit`) can exit.
    {
      std::lock_guard<std::mutex> lk(tts_queue_mu_);
      tts_chunk_queue_.clear();
      tts_stream_done_.store(true);
    }
    tts_queue_cv_.notify_all();
    tts_worker_.join();
  }
  tts_stream_started_ = false;
  tts_stream_done_.store(false);
  tts_stream_error_.store(false);
  {
    std::lock_guard<std::mutex> lk(tts_queue_mu_);
    tts_chunk_queue_.clear();
  }
}

int RSProcessor::ProcessTTSStream() {
  if (!model_ || !state_ || !sched_) return -1;

#ifdef __EMSCRIPTEN__
  // CosyVoice3 streaming path is excluded from the WASM build (CV3 sources
  // are not compiled there). Callers should use ProcessTTS() instead.
  RS_LOG_ERR("ProcessTTSStream: not available in WASM build");
  return -1;
#else
  if (!model_->SupportsTTSStreaming()) {
    RS_LOG_ERR("ProcessTTSStream: model does not support TTS streaming");
    return -1;
  }

  if (!tts_stream_started_) {
    // Spawn worker. The lambda captures `this` and the state pointer; both
    // outlive the worker because `StopTtsWorker` (called from dtor / Reset)
    // joins before they go out of scope.
    tts_stream_done_.store(false);
    tts_stream_error_.store(false);
    {
      std::lock_guard<std::mutex> lk(tts_queue_mu_);
      tts_chunk_queue_.clear();
    }
    tts_stream_started_ = true;

    auto *state_raw = state_.get();
    auto sched = sched_;
    tts_worker_ = std::thread([this, state_raw, sched]() {
      auto emit_cb = [this](const float *pcm, size_t n) {
        if (!pcm || n == 0) return;
        std::unique_lock<std::mutex> lk(tts_queue_mu_);
        // Back-pressure: wait if the consumer is far behind. Bail out if
        // a Stop request arrives while we're blocked.
        tts_queue_cv_.wait(lk, [&] {
          return tts_chunk_queue_.size() < kTtsChunkQueueMax ||
                 tts_stream_done_.load();
        });
        if (tts_stream_done_.load()) return;
        tts_chunk_queue_.emplace_back(pcm, pcm + n);
        lk.unlock();
        tts_queue_cv_.notify_all();
      };
      ggml_backend_sched_reset(sched);
      bool ok = model_->DecodeStream(*state_raw, sched, emit_cb);
      {
        std::lock_guard<std::mutex> lk(tts_queue_mu_);
        if (!ok) tts_stream_error_.store(true);
        tts_stream_done_.store(true);
      }
      tts_queue_cv_.notify_all();
    });
  }

  // Wait for the next chunk OR the worker to finish.
  std::unique_lock<std::mutex> lk(tts_queue_mu_);
  tts_queue_cv_.wait(lk, [&] {
    return !tts_chunk_queue_.empty() || tts_stream_done_.load();
  });

  if (!tts_chunk_queue_.empty()) {
    tts_audio_buf_ = std::move(tts_chunk_queue_.front());
    tts_chunk_queue_.pop_front();
    tts_audio_read_pos_ = 0;
    lk.unlock();
    tts_queue_cv_.notify_all();   // unblock worker's back-pressure wait
    return 1;
  }

  // Queue empty AND worker done.
  const bool err = tts_stream_error_.load();
  lk.unlock();
  if (err) return -1;
  // Final empty result: caller's GetAudioOutput returns 0; we report 0 = done.
  tts_audio_buf_.clear();
  tts_audio_read_pos_ = 0;
  return 0;
#endif
}

int RSProcessor::GetAudioOutput(float **out_data) {
  if (tts_audio_buf_.empty() ||
      tts_audio_read_pos_ >= static_cast<int>(tts_audio_buf_.size())) {
    *out_data = nullptr;
    return 0;
  }
  *out_data = tts_audio_buf_.data() + tts_audio_read_pos_;
  int n = static_cast<int>(tts_audio_buf_.size()) - tts_audio_read_pos_;
  tts_audio_read_pos_ = static_cast<int>(tts_audio_buf_.size());
  return n;
}

void RSProcessor::SetMusicParams(const MusicParams &params) {
  music_params_ = params;
  music_params_set_ = true;
}

int RSProcessor::PushMusicText(const char *style, const char *lyrics) {
#if defined(__EMSCRIPTEN__) && !defined(RS_WASM_T2M)
  (void)style;
  (void)lyrics;
  RS_LOG_ERR("PushMusicText: not available in this WASM build");
  return -1;
#else
  if (!model_ || !state_) {
    return -1;
  }
    if (auto *request = dynamic_cast<ace_music::State *>(state_.get())) {
        request->style = style ? style : "";
        request->lyrics = lyrics ? lyrics : "";
        return 0;
    }
  auto *yue2_model = dynamic_cast<yue2::YuE2Model *>(model_.get());
  if (!yue2_model) {
    std::cerr << "[PushMusicText] ERROR: Unsupported music architecture\n";
    return -1;
  }
  yue2_model->SetMusicInput(style ? style : "", lyrics ? lyrics : "");
  return 0;
#endif
}

int RSProcessor::GenerateMusic() {
#if defined(__EMSCRIPTEN__) && !defined(RS_WASM_T2M)
  RS_LOG_ERR("GenerateMusic: not available in this WASM build");
  return -1;
#else
  if (!model_ || !state_ || !sched_) {
    return -1;
  }

    if (auto *flash = dynamic_cast<ace_music::AceMusicModel *>(model_.get())) {
        tts_audio_read_pos_ = 0;
        tts_audio_buf_.clear();
        tts_audio_buf_ = flash->generate(static_cast<ace_music::State &>(*state_), music_params_, sched_);
        return tts_audio_buf_.empty() ? -1 : 0;
    }
  // Cast to YuE2Model to access music generation methods
  auto* yue2_model = dynamic_cast<yue2::YuE2Model*>(model_.get());
  if (!yue2_model) {
    std::cerr << "[GenerateMusic] ERROR: Unsupported music architecture\n";
    return -1;
  }

  // Apply generation parameters set via the C API, keeping the model's own
  // values for anything the caller did not override (notably a negative seed,
  // which means "stay nondeterministic"). These tune the semantic (codec)
  // stage; the plan stage keeps the protocol's ABC defaults.
  if (music_params_set_) {
    yue2::YuE2Model::GenParams gp = yue2_model->GetGenParams();
    if (music_params_.seed >= 0) {
      gp.seed = static_cast<uint32_t>(music_params_.seed);
    }
    gp.semantic.temperature = music_params_.temperature;
    gp.semantic.top_p = music_params_.top_p;
    gp.semantic.top_k = music_params_.top_k;
    gp.semantic.repetition_penalty = music_params_.repetition_penalty;
    gp.semantic.max_tokens = music_params_.max_tokens;
    gp.ode_steps = music_params_.ode_steps;
    yue2_model->SetGenParams(gp);
  }

  // Generate music via the three-stage pipeline
  bool ok = yue2_model->Generate(*state_, sched_);
  if (!ok) {
    std::cerr << "[GenerateMusic] ERROR: YuE2 Generate() failed\n";
    return -1;
  }

  // Retrieve generated audio from YuE2Model
  std::vector<float> pcm_out;
  int sample_rate = 0;
  if (!yue2_model->GetAudio(*state_, pcm_out, sample_rate) || pcm_out.empty()) {
    std::cerr << "[GenerateMusic] ERROR: YuE2 GetAudio() failed or returned empty audio\n";
    return -1;
  }

  // Store audio in TTS buffer for retrieval via GetAudioOutput
  tts_audio_buf_ = std::move(pcm_out);
  tts_audio_read_pos_ = 0;

  std::cout << "[GenerateMusic] Generated " << tts_audio_buf_.size()
            << " samples at " << sample_rate << " Hz\n";
  return 0;
#endif
}

// CircularBuffer implementation...
void CircularBuffer::Push(const float *data, size_t size) {
  if (data && size > 0) {
    buffer_.insert(buffer_.end(), data, data + size);
  }
}

std::vector<float> CircularBuffer::Pop(size_t size) {
  if (buffer_.size() < size)
    return {};
  std::vector<float> result(size);
  for (size_t i = 0; i < size; ++i) {
    result[i] = buffer_.front();
    buffer_.pop_front();
  }
  return result;
}

size_t CircularBuffer::Size() const { return buffer_.size(); }
