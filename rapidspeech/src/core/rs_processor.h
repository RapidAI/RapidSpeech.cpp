#pragma once

#include "frontend/audio_processor.h"
#include "ggml-backend.h"
#include "rs_model.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#define SENSE_VOICE_MAX_GRAPH_SIZE 8196
/**
 * Simple thread-safe-ish circular buffer for raw PCM samples.
 */
class CircularBuffer {
public:
  void Push(const float *data, size_t size);
  std::vector<float> Pop(size_t size);
  size_t Size() const;

private:
  std::deque<float> buffer_;
};

/**
 * RSProcessor orchestrates the entire speech processing pipeline:
 * Audio Buffer -> Feature Extraction -> Model Encoding -> Model Decoding ->
 * Text/Audio Output
 *
 * Supports both ASR (text output) and TTS (audio output) tasks.
 */
class RSProcessor {
public:
  /**
   * Constructor
   * @param model Shared pointer to the architecture-specific model
   * @param sched Backend scheduler used for inference
   */
  RSProcessor(std::shared_ptr<ISpeechModel> model, ggml_backend_sched_t sched);

  ~RSProcessor();

  // --- ASR methods ---

  /**
   * Pushes raw PCM audio samples into the internal buffer.
   */
  void PushAudio(const float *data, size_t size);

  /**
   * Updates the CMVN (Mean and Variance) parameters for the audio frontend.
   */
  void SetCMVN(const std::vector<float> &means, const std::vector<float> &vars);

  /**
   * Sets the user input prompt for the LLM decoder (FunASRNano only).
   */
  void SetUserInputPrompt(const std::string &prompt);

  /**
   * Sets hotwords for RAG contextual biasing (FunASRNano only).
   */
  void SetHotwords(const std::vector<std::string> &hotwords);

  /**
   * Executes one iteration of the processing pipeline.
   * @return 0: No new results, 1: New text/audio output available, -1: Error
   */
  int Process();

  /**
   * Re-run Decode only (skip Encode), used for 2-pass rescoring.
   * @return 0: No output, 1: Has output, -1: Error
   */
  int DecodeOnly();

  /**
   * Returns the accumulated text result.
   */
  std::string GetTextResult();

  // --- True streaming ASR (X-ASR only) ---
  // These bypass the Encode/Decode Process() cadence and drive the model's
  // chunked encoder + continuous transducer directly. SupportsStreaming()
  // returns false for models without a streaming path.

  /** True if the loaded model supports chunked streaming (X-ASR). */
  bool SupportsStreaming() const;

  /** Set streaming chunk length in fbank frames (16/32/48/96/192). */
  void SetStreamChunkLen(int decode_chunk_len);

  /**
   * Push PCM ([-1,1] @ 16 kHz); processes all complete chunks and extends the
   * running hypothesis. @return 1 if new tokens were emitted, 0 if not,
   * -1 on error.
   */
  int PushAudioStream(const float *pcm, size_t n_samples);

  /** Flush the tail (pads silence) so trailing speech is emitted. */
  int FinishStream();

  /** Current running transcription for the stream. */
  std::string GetStreamText();

  /** Reset the streaming state to start a fresh utterance. */
  void ResetStream();

  // --- TTS methods ---

  /**
   * Set TTS generation parameters.
   */
  void SetTTSParams(const char *instruct, const char *language, int seed);

  /**
   * Set number of MaskGIT diffusion steps (OmniVoice TTS only).
   * Default 32. Fewer steps = faster but lower quality.
   */
  void SetDiffusionSteps(int n_steps);

  /**
   * Push text for TTS synthesis.
   * @return 0 on success, -1 on error
   */
  int PushText(const char *text, const char *language = nullptr);

  /**
   * Push reference audio for voice cloning (optional, TTS only).
   * @return 0 on success, -1 on error
   */
  int PushReferenceAudio(const float *samples, int n_samples, int sample_rate);

  /**
   * Push reference text for voice cloning (optional, TTS only).
   * Must be called before ProcessTTS if using reference audio.
   * @return 0 on success, -1 on error
   */
  int PushReferenceText(const char *ref_text);

  /**
   * Push an independent emotion reference audio (TTS only; IndexTTS-2).
   * @return 0 on success, -1 on error
   */
  int PushEmotionAudio(const float *samples, int n_samples, int sample_rate);

  /**
   * Configure emotion control (TTS only; IndexTTS-2). See ISpeechModel.
   */
  void SetEmotionControl(int mode, float emo_alpha, const float *vec8,
                         bool use_random, bool apply_bias,
                         const char *emo_text);

  /**
   * Run one TTS processing step.
   * First call runs encoder + duration + flow decoder.
   * Subsequent calls run vocoder on mel chunks.
   * @return 1: Audio available, 0: Done, -1: Error
   */
  int ProcessTTS();

  /**
   * Run one TTS streaming step for models that advertise chunk streaming.
   *
   * First call spawns a background worker that drives
   * the model's `DecodeStream`. Each PCM chunk emitted by the
   * worker is pushed onto an internal queue. Each `ProcessTTSStream` call
   * blocks until either the next chunk arrives or the worker finishes,
   * then swaps the chunk into `tts_audio_buf_` so the regular
   * `GetAudioOutput` C-API path returns it.
   *
   * @return 1: chunk available (read via GetAudioOutput)
   *         0: done (worker finished, queue empty)
   *        -1: error
   */
  int ProcessTTSStream();

  bool SupportsTTSStreaming() const {
    return model_ && model_->SupportsTTSStreaming();
  }

  /**
   * Get synthesized audio output.
   * @param out_data Pointer to internal buffer (do not free)
   * @return Number of samples available, 0 if none
   */
  int GetAudioOutput(float **out_data);

  // --- Music generation (YuE2 or ACE Music) ---

  /**
   * Music generation parameters. A negative `seed` keeps the model's current
   * (time-based) seed; the remaining fields are copied verbatim.
   */
  struct MusicParams {
    int seed = -1;
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 100;
    float repetition_penalty = 1.2f;
    int max_tokens = 9000;
    int ode_steps = 32;
    // Optional, synchronous checkpoints for the Studio worker.
    std::function<void(const char *, int, int)> progress;

  };

  /**
   * Set music generation parameters, applied by the next GenerateMusic().
   */
  void SetMusicParams(const MusicParams &params);
    void set_music_progress(const std::function<void(const char *, int, int)> &callback)
    {
        music_params_.progress = callback;
    }

  /**
   * Push style + lyrics for music generation (YuE2 or ACE Music), bypassing the
   * "style: ... | lyrics: ..." text format parsed by PushText().
   * Either argument may be empty.
   * @return 0 on success, -1 on error
   */
  int PushMusicText(const char *style, const char *lyrics);

  /**
   * Trigger music generation (YuE2 or ACE Music).
   * @return 0 on success, -1 on error
   */
  int GenerateMusic();

  // --- Internal API for C Bindings ---

  size_t GetAudioBufferSize() const { return audio_buffer_.Size(); }

  int GetAudioSampleRate() const {
    return model_ ? model_->GetMeta().audio_sample_rate : 16000;
  }

  bool IsValid() const {
    return model_ != nullptr && state_ != nullptr && sched_ != nullptr;
  }

  std::string GetArchName() const {
    return model_ ? model_->GetMeta().arch_name : std::string();
  }

  /**
   * Reset processor state for a new utterance.
   */
  void Reset();

private:
  std::shared_ptr<ISpeechModel> model_;
  std::shared_ptr<RSState> state_;
  std::unique_ptr<AudioProcessor> audio_proc_;

  ggml_backend_sched_t sched_;

  CircularBuffer audio_buffer_;
  std::string text_accumulator_;

  int last_token_id_ = -1;
  int chunk_size_samples_ = 8000; // 500ms chunks

  // TTS parameters
  std::string tts_instruct_ = "male";
  std::string tts_language_ = "English";
  int tts_seed_ = 42;

  // Music (YuE2 or ACE Music) parameters; only applied once the caller sets them, so the
  // model's own defaults survive otherwise.
  MusicParams music_params_;
  bool music_params_set_ = false;

  // TTS state
  bool tts_encoded_ = false;
  bool tts_decoded_ = false;
  std::vector<float> tts_audio_buf_;
  int tts_audio_read_pos_ = 0;

  // ----- TTS streaming (rs-tts-online) -------------------------------------
  // Background worker drives the model's `DecodeStream`; each emitted
  // PCM chunk is pushed onto `tts_chunk_queue_`. `ProcessTTSStream` blocks
  // on `tts_queue_cv_` until either a chunk arrives or the worker finishes,
  // then swaps the chunk into `tts_audio_buf_`.
  std::thread tts_worker_;
  std::mutex  tts_queue_mu_;
  std::condition_variable tts_queue_cv_;
  std::deque<std::vector<float>> tts_chunk_queue_;
  std::atomic<bool> tts_stream_done_{false};
  std::atomic<bool> tts_stream_error_{false};
  bool tts_stream_started_ = false;
  static constexpr size_t kTtsChunkQueueMax = 8;

  void StopTtsWorker();
};
