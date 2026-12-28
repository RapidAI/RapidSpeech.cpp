#ifndef RAPIDSPEECH_H
#define RAPIDSPEECH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

// --- API Export Macro ---
// RS_STATIC: fully static build (no shared library). RS_API expands to nothing
// so callers get plain symbols with no __declspec(dllimport/dllexport), which
// is required when the core is linked statically into an executable.
#if defined(RS_STATIC)
#define RS_API
#elif defined(_WIN32)
#if defined(RAPIDSPEECH_BUILD)
#define RS_API __declspec(dllexport)
#else
#define RS_API __declspec(dllimport)
#endif
#else
#define RS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================
// Error Handling
// ============================================

// Error codes
typedef enum {
  RS_OK = 0,
  RS_ERR_INVALID_ARGS = -1,
  RS_ERR_INIT_FAILED = -2,
  RS_ERR_MODEL_LOAD_FAILED = -3,
  RS_ERR_INFERENCE_FAILED = -4,
  RS_ERR_OUT_OF_MEMORY = -5,
  RS_ERR_FILE_NOT_FOUND = -6,
  RS_ERR_UNSUPPORTED_FORMAT = -7,
  RS_ERR_BUFFER_FULL = -8,
  RS_ERR_NOT_IMPLEMENTED = -9
} rs_error_t;

// Error information (optional, for detailed error reporting)
typedef struct {
  rs_error_t code;
  char message[256];
} rs_error_info_t;

// Get last error info (thread-local)
RS_API rs_error_info_t rs_get_last_error(void);

// Clear last error
RS_API void rs_clear_error(void);

// Audio Jev decision API. Request JSON uses task, question, criteria, optional
// question_id, audio_roles, score_values, and pad_final_chunk. Audio is supplied
// separately as mono 16 kHz float32 PCM. Pass NULL to omit detailed errors.
#define RS_JEV_SAMPLE_RATE 16000
#define RS_JEV_CHUNK_SAMPLES 2560
#define RS_JEV_CONTEXT_SECONDS 328

typedef struct rs_jev_model_t rs_jev_model_t;
typedef struct rs_jev_stream_t rs_jev_stream_t;

typedef struct {
  const float *samples;
  size_t count;
} rs_jev_audio_t;

RS_API rs_jev_model_t *rs_jev_model_load(const char *path, int32_t threads, bool use_gpu,
                                        rs_error_info_t *error);
// Multiple inference workers share a single set of weights and require CUDA.
RS_API rs_jev_model_t *rs_jev_model_load_with_workers(const char *path, int32_t threads, bool use_gpu,
                                                     int32_t frontend_workers, int32_t cuda_workers,
                                                     rs_error_info_t *error);
// Offline CUDA microbatching. A batch size of 1 runs requests individually.
RS_API rs_jev_model_t *rs_jev_model_load_with_batch(const char *path, int32_t threads, bool use_gpu,
                                                   int32_t frontend_workers, int32_t cuda_workers,
                                                   int32_t batch_size, int32_t batch_wait_ms,
                                                   rs_error_info_t *error);
RS_API void rs_jev_model_free(rs_jev_model_t *model);

// Results are UTF-8 JSON owned by the caller. Free them with rs_jev_json_free.
// A NULL result indicates an error. Offline accepts one or two clips.
RS_API char *rs_jev_classify(rs_jev_model_t *model, const char *request,
                             const rs_jev_audio_t *audio, size_t count, rs_error_info_t *error);

// Streams retain the model and accept arbitrary packet sizes. Push and finish
// return JSON arrays of zero or more decisions. Calls on one stream must follow
// packet order. Free handles after all active calls have returned.
RS_API rs_jev_stream_t *rs_jev_stream_start(rs_jev_model_t *model, const char *request,
                                            rs_error_info_t *error);
RS_API char *rs_jev_stream_push(rs_jev_stream_t *stream, const float *pcm, size_t count,
                                rs_error_info_t *error);
RS_API char *rs_jev_stream_finish(rs_jev_stream_t *stream, rs_error_info_t *error);
RS_API void rs_jev_stream_free(rs_jev_stream_t *stream);
RS_API void rs_jev_json_free(char *json);

// ============================================
// Core Type Definitions
// ============================================

// Forward declaration for ggml types used by optional callbacks
struct ggml_tensor;

// Context Handle (Opaque Pointer)
typedef struct rs_context_t rs_context_t;

// Task Types
//   RS_TASK_T2M — text-to-music (ACE Music / YuE2 / Stable Audio 3). Requires a music GGUF;
//   rs_init_from_file() rejects the combination otherwise. A music context is
//   driven either by rs_process() (one blocking call per song) or by
//   rs_generate_music(); rs_process() on a music context initialized with any
//   other task type is an error.
typedef enum {
  RS_TASK_ASR_OFFLINE = 0,
  RS_TASK_ASR_ONLINE,
  RS_TASK_TTS_OFFLINE,
  RS_TASK_TTS_ONLINE,
  RS_TASK_E2E_SPEECH_LLM,  // End-to-End Speech LLM
  RS_TASK_T2M              // Text-to-music (YuE2 or ACE Music)
} rs_task_type_t;

// Model Metadata (read-only information about loaded model)
typedef struct {
  char arch_name[64];      // Model architecture name (e.g., "SenseVoiceSmall")
  int32_t audio_sample_rate;  // Expected sample rate (e.g., 16000)
  int32_t n_mels;          // Number of mel bins
  int32_t vocab_size;      // Vocabulary size
  int32_t audio_channels;  // Channels of generated audio (1 = mono, 2 = stereo)
} rs_model_meta_t;

// Audio Processing Configuration
typedef struct {
  int32_t sample_rate;     // Audio sample rate (e.g., 16000)
  int32_t frame_size;      // Frame size in samples (e.g., 400 for 25ms)
  int32_t frame_step;      // Frame step in samples (e.g., 160 for 10ms)
  int32_t n_mels;          // Number of mel filterbanks
  bool use_lfr;            // Use Linear Frequency Reduction
  int32_t lfr_m;           // LFR stack frames
  int32_t lfr_n;           // LFR stride
  bool use_cmvn;           // Use CMVN normalization
} rs_audio_config_t;

// Default audio config generator
RS_API rs_audio_config_t rs_audio_config_default(void);

// Initialization Parameters
typedef struct {
  const char* model_path;   // GGUF model path
  int32_t n_threads;        // Number of CPU threads
  bool use_gpu;             // Whether to use GPU/NPU
  rs_task_type_t task_type; // Task type (ASR/TTS/LLM)
  rs_audio_config_t audio_config;  // Optional: override audio config from model
} rs_init_params_t;

// Default parameter generator
RS_API rs_init_params_t rs_default_params(void);

// --- Lifecycle Management ---

// Initialize context from file
// Returns: NULL on failure, use rs_get_last_error() for details
RS_API rs_context_t* rs_init_from_file(rs_init_params_t params);

// Free context and release all resources
RS_API void rs_free(rs_context_t* ctx);

// ============================================
// Model Information Query
// ============================================

// Get model metadata after successful initialization
// Returns: rs_model_meta_t struct (check arch_name[0] != '\0' for validity)
RS_API rs_model_meta_t rs_get_model_meta(const rs_context_t* ctx);

// Check if context is valid and ready for inference
RS_API bool rs_is_context_ready(const rs_context_t* ctx);

// ============================================
// Data Processing Interface (Unified Streaming Abstraction)
// ============================================

// Push audio data (ASR/E2E mode)
// pcm: 32-bit float audio data in range [-1.0, 1.0]
// n_samples: number of samples
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_push_audio(rs_context_t* ctx, const float* pcm, int32_t n_samples);

// Push text data (TTS/LLM mode)
// text: UTF-8 encoded null-terminated string
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_push_text(rs_context_t* ctx, const char* text);

// Push reference audio for voice cloning (TTS mode, optional)
// samples: 32-bit float reference audio data
// n_samples: number of samples
// sample_rate: reference audio sample rate
// Returns: 0 on success, -1 on error
RS_API int rs_push_reference_audio(rs_context_t* ctx, const float* samples,
                                   int32_t n_samples, int32_t sample_rate);

// Push reference text for voice cloning (TTS mode, optional)
// ref_text: UTF-8 encoded transcript of the reference audio
// Must be called before rs_process when using rs_push_reference_audio.
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_push_reference_text(rs_context_t* ctx, const char* ref_text);

// Emotion control mode (IndexTTS-2).
typedef enum {
    RS_EMO_FROM_SPEAKER = 0, // follow the speaker/timbre reference audio
    RS_EMO_FROM_AUDIO   = 1, // an independent emotion reference audio
    RS_EMO_FROM_VECTOR  = 2, // an 8-d emotion vector
    RS_EMO_FROM_TEXT    = 3, // an emotion description text (via QwenEmotion)
} rs_emotion_mode_t;

// Push an independent emotion reference audio (TTS mode, IndexTTS-2).
// Distinct from rs_push_reference_audio, which sets the speaker/timbre.
// Returns: RS_OK on success, error code on failure.
RS_API rs_error_t rs_push_emotion_audio(rs_context_t* ctx, const float* samples,
                                        int32_t n_samples, int32_t sample_rate);

// Set speaking rate (TTS mode, IndexTTS-2.5 duration_factor).
//   factor: 1.0 = default; >1 slows down; <1 speeds up (valid 0.5-2.0)
// Must be called before rs_process.
// Returns: RS_OK on success, error code on failure.
RS_API rs_error_t rs_set_duration_factor(rs_context_t* ctx, float factor);

// Configure emotion control (TTS mode, IndexTTS-2).
//   mode:       see rs_emotion_mode_t
//   emo_alpha:  blend weight (0..1); webui default is 0.65
//   vec8:       8-d vector [happy, angry, sad, afraid, disgusted, melancholic,
//               surprised, calm], or NULL (required for RS_EMO_FROM_VECTOR)
//   use_random: random prototype selection in the vector path
//   apply_bias: apply bias de-emphasis to vec8 (RS_EMO_FROM_VECTOR)
//   emo_text:   emotion description (RS_EMO_FROM_TEXT), or NULL → use main text
// Returns: RS_OK on success, error code on failure.
RS_API rs_error_t rs_set_emotion(rs_context_t* ctx, rs_emotion_mode_t mode,
                                 float emo_alpha, const float* vec8,
                                 bool use_random, bool apply_bias,
                                 const char* emo_text);

// Execute single inference step
// For RS_TASK_T2M this is one blocking call that renders the whole song from
// the previously pushed music input, so it only ever returns 1 or -1.
// Returns: 0=No output yet, 1=Has output, -1=Error (use rs_get_last_error)
RS_API int32_t rs_process(rs_context_t* ctx);

// ============================================
// Result Retrieval Interface
// ============================================

// Music generation parameters (YuE2 or ACE Music).
// Zeroed fields are invalid: always start from rs_default_music_params().
typedef struct {
  int32_t seed;                // < 0 = nondeterministic (time-based)
  float   temperature;         // AR sampling temperature (default 1.0)
  float   top_p;               // AR nucleus sampling (default 0.95)
  int32_t top_k;               // AR top-k (default 100)
  float   repetition_penalty;  // AR repetition penalty (default 1.2)
  int32_t max_tokens;          // Music token limit (ACE Music: 25 per second, default 9000)
  int32_t ode_steps;           // Flow steps (ACE Music: midpoint intervals, default 32)
} rs_music_params_t;

// Default music generation parameters
RS_API rs_music_params_t rs_default_music_params(void);

// Set music generation parameters (YuE2 or ACE Music). Applied by the next
// rs_generate_music() call. A negative seed requests model-specific seeding.
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_set_music_params(rs_context_t* ctx,
                                      const rs_music_params_t* params);

// Push style + lyrics for music generation (YuE2 or ACE Music).
// Either argument may be NULL/empty. For ACE Music, omit lyrics for an instrumental.
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_push_music_input(rs_context_t* ctx, const char* style,
                                      const char* lyrics);

// Trigger music generation (YuE2 or ACE Music, call before rs_get_audio_output).
// Same work as rs_process() on an RS_TASK_T2M context; it is also accepted on a
// music context initialized with any other task type, so direct callers keep
// working without changing their init params.
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_generate_music(rs_context_t* ctx);

// Get generated audio (TTS / music mode)
// out_pcm: Pointer to internal buffer (do not free)
// Returns: number of samples available, 0 if none, -1 on error
// Frames are interleaved when the model is multichannel — see
// rs_model_meta_t.audio_channels (2 for ACE Music / YuE2 / stable-audio3 music).
RS_API int32_t rs_get_audio_output(rs_context_t* ctx, float** out_pcm);

// Get generated text (ASR mode)
// Returns: null-terminated UTF-8 string (do not free, valid until next rs_process)
RS_API const char* rs_get_text_output(rs_context_t* ctx);

// Check if there is pending output available
RS_API bool rs_has_output(const rs_context_t* ctx);

// ============================================
// Advanced Configuration (Optional)
// ============================================

// Set number of threads dynamically (for CPU backend)
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_set_n_threads(rs_context_t* ctx, int32_t n_threads);

// Override CMVN parameters (advanced users)
// means: array of n_mels mean values
// vars: array of n_mels variance values
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_set_cmvn_params(rs_context_t* ctx,
                                      const float* means,
                                      const float* vars,
                                      int32_t n_mels);

// Set audio chunk size for streaming processing
// chunk_size_ms: chunk duration in milliseconds (e.g., 1000 for 1 second)
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_set_chunk_size(rs_context_t* ctx, int32_t chunk_size_ms);

// Get current audio buffer size in milliseconds
// Returns: buffer duration in ms, -1 on error
RS_API int32_t rs_get_audio_buffer_duration_ms(const rs_context_t* ctx);

// Reset processing state (clear audio buffer, text accumulator, etc.)
// Returns: RS_OK on success, error code on failure
RS_API rs_error_t rs_reset(rs_context_t* ctx);

// ── TTS parameters ──

// Set TTS generation parameters (OmniVoice only).
// instruct: voice description, e.g. "male, young adult, moderate pitch"
// language: target language, e.g. "English" or "zh"
// seed: random seed for reproducible generation
// Returns: RS_OK on success
RS_API rs_error_t rs_set_tts_params(rs_context_t* ctx, const char* instruct,
                                     const char* language, int32_t seed);

// Set number of MaskGIT diffusion steps (OmniVoice TTS only, default 32).
// Fewer steps = faster but lower quality (min 1, max 128).
// Returns: RS_OK on success
RS_API rs_error_t rs_set_tts_diffusion_steps(rs_context_t* ctx, int32_t n_steps);

// ── 2-pass (CTC + LLM rescoring) support ──

// Set user input prompt for the LLM decoder (FunASRNano only).
// For example: "语音转写：" (default), "Transcribe speech to text:", etc.
// Returns: RS_OK on success
RS_API rs_error_t rs_set_user_input_prompt(rs_context_t* ctx, const char* prompt);

// Set hotwords for RAG contextual biasing (FunASRNano only, other models no-op).
// The model runs a CTC pass, retrieves the hotwords whose pinyin approximately
// matches the CTC hypothesis, and injects that subset into the LLM prompt.
// `words` is an array of `count` UTF-8 strings; pass count=0 (or words=NULL) to
// clear all hotwords. Requires the LLM decoder to be enabled.
// Returns: RS_OK on success
RS_API rs_error_t rs_set_hotwords(rs_context_t* ctx, const char* const* words,
                                  int32_t count);

// Enable/disable LLM decoder at runtime (FunASRNano only, other models no-op).
// When disabled, Decode() uses CTC-greedy (fast, lower accuracy).
// When enabled,  Decode() uses the LLM (slower, higher accuracy).
// Typical 2-pass flow: push audio, process with LLM=off (first pass),
//   then rs_redecode with LLM=on (second pass).
// Returns: RS_OK on success
RS_API rs_error_t rs_set_use_llm(rs_context_t* ctx, bool use_llm);

// Enable/disable a CTC pre-check pass before LLM decoding (FunASRNano only).
// When enabled, a lightweight CTC decode runs first to detect silence —
// if no speech tokens are found the expensive LLM decode is skipped,
// preventing hallucinated output on noise/silence segments.
// Disabled by default.  Adds a small latency overhead (~ms) when enabled.
// Returns: RS_OK on success
RS_API rs_error_t rs_set_ctc_precheck(rs_context_t* ctx, bool enable);

// Re-run the decoder only (skip encoder) — used after rs_set_use_llm to
// rescore the same encoder output with different decoder settings.
// Caller must have completed at least one rs_process() first.
// Returns: 0=No output, 1=Has output, -1=Error
RS_API int32_t rs_redecode(rs_context_t* ctx);

// ============================================
// True Streaming ASR (X-ASR, R2T2)
//
// These drive the model's chunked encoder + continuous decoder directly,
// bypassing the rs_push_audio/rs_process cadence. Feed PCM incrementally and
// read the running transcription with sub-second latency. For models without
// a streaming path (SenseVoice/FunASR/...), rs_asr_stream_supported returns
// false and the other calls are no-ops returning RS_ERROR.
//
// Supported models:
//   - X-ASR (Zipformer2 transducer): chunk length in fbank frames
//     (16/32/48/96/192 ≈ 160..1920 ms, multiples of 16)
//   - R2T2 (Confucius4-R2T2, Qwen3-ASR LSP): chunk length in fbank frames
//     too (each frame = 10 ms); e.g. 160 = 1.6 s. Append-only output.
//     Optional: rs_asr_stream_set_language / rs_asr_stream_set_context.
//
// Typical loop:
//   if (!rs_asr_stream_supported(ctx)) { ... use rs_process instead ... }
//   rs_asr_stream_set_chunk_len(ctx, 32);           // 320 ms chunks
//   rs_asr_stream_set_language(ctx, "Chinese");     // optional (R2T2)
//   while (have_audio)                               // 16 kHz mono, [-1,1]
//     if (rs_asr_stream_push(ctx, pcm, n) == 1)
//       printf("\r%s", rs_asr_stream_get_text(ctx)); // updated partial
//   rs_asr_stream_finish(ctx);                        // flush the tail
//   printf("%s\n", rs_asr_stream_get_text(ctx));      // final
//   rs_asr_stream_reset(ctx);                         // next utterance
// ============================================

// True if the loaded model supports chunked streaming (X-ASR, R2T2).
RS_API bool rs_asr_stream_supported(const rs_context_t* ctx);

// Set the streaming chunk length in fbank frames (10 ms each):
//   X-ASR: 16/32/48/96/192 ≈ 160/320/480/960/1920 ms. Must be a multiple
//          of 16.
//   R2T2: any positive frame count (80..2000 ms per the model's design);
//          e.g. 16 = 160 ms, 160 = 1.6 s.
// Larger = higher latency but lower RTF. Call before the first push.
// Returns RS_OK on success.
RS_API rs_error_t rs_asr_stream_set_chunk_len(rs_context_t* ctx, int32_t n_fbank_frames);

// Set the streaming language hint (R2T2 only; e.g. "Chinese", "English").
// Forces text-only output (no "language X<asr_text>" meta). No-op for other
// models. Returns RS_OK on success.
RS_API rs_error_t rs_asr_stream_set_language(rs_context_t* ctx, const char* language);

// Set the streaming context / hotword hint (R2T2 only; system prompt text).
// No-op for other models. Returns RS_OK on success.
RS_API rs_error_t rs_asr_stream_set_context(rs_context_t* ctx, const char* context);

// Cap the accumulated audio kept in streaming state (seconds, R2T2 only).
// The LSP-stable committed text is carried in the prompt, so old audio can
// be dropped; this bounds per-chunk encoder cost for long real-time
// sessions. 0 or negative disables the cap. Returns RS_OK on success.
RS_API rs_error_t rs_asr_stream_set_max_audio_s(rs_context_t* ctx, float seconds);

// Push PCM (16 kHz mono, [-1,1]); processes all complete chunks and extends
// the running transcription. Returns: 1=new text emitted, 0=none, -1=error.
RS_API int32_t rs_asr_stream_push(rs_context_t* ctx, const float* pcm, int32_t n_samples);

// Current running transcription (UTF-8, do not free; valid until the next
// stream call).
RS_API const char* rs_asr_stream_get_text(rs_context_t* ctx);

// Flush the tail (pads silence) so trailing speech is emitted. Returns RS_OK.
RS_API rs_error_t rs_asr_stream_finish(rs_context_t* ctx);

// Reset the streaming state to start a fresh utterance. Returns RS_OK.
RS_API rs_error_t rs_asr_stream_reset(rs_context_t* ctx);

// ============================================
// Voice Activity Detection (VAD)
// Independent handle (separate from rs_context_t). Auto-dispatches on the
// GGUF `general.architecture` field, currently {"silero-vad", "firered-vad",
// "ten-vad"}.
// ============================================

typedef struct rs_vad_t rs_vad_t;

// Collapsed speech segment in seconds (relative to first pushed sample).
typedef struct {
    float start_s;
    float end_s;
} rs_vad_segment_t;

// Per-frame postprocessor output. Frame rate depends on the backend:
//   silero-vad : ~31.25 fps (512-sample window @ 16 kHz)
//   firered-vad: 100 fps (10 ms shift)
//   ten-vad    : 62.5 fps (256-sample hop @ 16 kHz)
typedef struct {
    int32_t frame_idx;       // 1-based monotonic frame counter
    float   raw_prob;        // model output, [0..1]
    float   smoothed_prob;   // FireRed only; equals raw_prob on Silero/TEN
    int32_t is_speech;       // postprocessor decision (1=speech)
    int32_t is_speech_start; // 1 on the frame that begins a segment
    int32_t is_speech_end;   // 1 on the frame that ends a segment
} rs_vad_frame_t;

// Open a VAD model from a GGUF file. `use_gpu` is honored when a GPU backend
// is compiled in (e.g. WebGPU under WASM); CPU fallback is automatic.
RS_API rs_vad_t* rs_vad_init_from_file(const char* model_path,
                                       int32_t n_threads, bool use_gpu);

// Release a VAD model (state, weights, backend).
RS_API void rs_vad_free(rs_vad_t* vad);

// Reset all streaming state (caches, postprocessor, audio remainder,
// queued segments, queued frames). Sample counter is reset to 0.
RS_API rs_error_t rs_vad_reset(rs_vad_t* vad);

// Set the speech-probability threshold (0..1). Default per-model.
RS_API rs_error_t rs_vad_set_threshold(rs_vad_t* vad, float threshold);

// Push 16 kHz mono float PCM. Completed segments are appended to the
// internal segment queue; per-frame events to the frame queue.
RS_API rs_error_t rs_vad_push_audio(rs_vad_t* vad,
                                    const float* pcm, int32_t n_samples);

// Latest activity readouts (post-push).
RS_API int32_t     rs_vad_is_speech(const rs_vad_t* vad);     // 1 or 0
RS_API float       rs_vad_get_probability(const rs_vad_t* vad);
RS_API const char* rs_vad_get_arch(const rs_vad_t* vad);

// Drain queued speech segments. Returns number written to `out` (<= capacity).
// Drained entries are removed from the internal queue.
RS_API int32_t rs_vad_drain_segments(rs_vad_t* vad,
                                     rs_vad_segment_t* out, int32_t capacity);

// Drain queued per-frame events. Same semantics as drain_segments.
RS_API int32_t rs_vad_drain_frames(rs_vad_t* vad,
                                   rs_vad_frame_t* out, int32_t capacity);

// One-shot offline detection. Resets state, pushes the whole utterance,
// flushes any open segment, writes up to `capacity` segments into `out`.
// Returns the total number of segments detected (may exceed capacity).
RS_API int32_t rs_vad_detect_full(rs_vad_t* vad,
                                  const float* pcm, int32_t n_samples,
                                  rs_vad_segment_t* out, int32_t capacity);

// ============================================
// Speaker Embedding (CAMPPlus 192-d)
// Independent handle (separate from rs_context_t / rs_vad_t). The GGUF must
// declare `general.architecture = "campplus"`.
// ============================================

typedef struct rs_speaker_t rs_speaker_t;

// Open a CAMPPlus model from a GGUF file. `use_gpu` is honored when a GPU
// backend is compiled in; CPU fallback is automatic. Returns nullptr on
// failure (see rs_get_last_error()).
RS_API rs_speaker_t* rs_speaker_init_from_file(const char* model_path,
                                               int32_t n_threads, bool use_gpu);

// Release a speaker model (state, weights, backend).
RS_API void rs_speaker_free(rs_speaker_t* sp);

// Embedding dimensionality (always 192 for CAMPPlus).
RS_API int32_t rs_speaker_dim(const rs_speaker_t* sp);

// Required PCM sample rate (always 16000 for CAMPPlus).
RS_API int32_t rs_speaker_sample_rate(const rs_speaker_t* sp);

// Compute a 192-d L2-normalised speaker embedding from 16 kHz mono float PCM.
// `out_emb` must hold at least `rs_speaker_dim()` floats; on success exactly
// that many are written.
RS_API rs_error_t rs_speaker_embed(rs_speaker_t* sp,
                                   const float* pcm, int32_t n_samples,
                                   float* out_emb, int32_t out_capacity);

// Cosine similarity between two embeddings (utility, no handle needed).
// Returns 0.0f if either pointer is null or dim <= 0.
RS_API float rs_speaker_cosine(const float* a, const float* b, int32_t dim);

// ============================================
// Utility Functions
// ============================================

// Get library version string
RS_API const char* rs_get_version(void);

// Get ggml backend name in use
RS_API const char* rs_get_backend_name(const rs_context_t* ctx);

//── Importance Matrix Collection (activation-aware quantization) ──

// Set a per-node imatrix observer.  The callback fires once per MUL_MAT
// node DURING graph compute (via ggml_backend_sched_set_eval_callback), so
// the node's src1 (activation input) is still live and not yet overwritten
// by downstream ops sharing the same sched buffer slot.  Pass NULL for
// callback to unregister.
RS_API void rs_set_imatrix_callback(rs_context_t* ctx,
                                     void (*callback)(void* userdata,
                                                      struct ggml_tensor* node),
                                     void* userdata);

#ifdef __cplusplus
}
#endif

#endif // RAPIDSPEECH_H
