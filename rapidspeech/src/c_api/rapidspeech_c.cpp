#include "core/rs_context.h"
#include "core/rs_model.h"
#include "core/rs_processor.h"
#include "arch/cosyvoice3.h"
#include "arch/funasr-nano.h"
#include "arch/kokoro.h"
#include "arch/omnivoice.h"
#include "arch/sensevoice.h"
#include "rapidspeech.h"
#include "utils/rs_log.h"
#include <cstdarg>

#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// ============================================
// Internal Thread-Local Error Storage
// ============================================

#if defined(_MSC_VER)
#define THREAD_LOCAL __declspec(thread)
#else
#define THREAD_LOCAL thread_local
#endif

static THREAD_LOCAL rs_error_info_t g_last_error = {RS_OK, ""};

static void set_error(rs_error_t code, const char *format, ...) {
  g_last_error.code = code;
  va_list args;
  va_start(args, format);
  vsnprintf(g_last_error.message, sizeof(g_last_error.message), format, args);
  va_end(args);
  RS_LOG_ERR("C-API Error: %s", g_last_error.message);
}

// Text-to-music architectures generate a whole song in one blocking call, so
// they are driven by rs_generate_music() rather than the ASR/TTS stepping path.
static bool arch_is_music(const char *arch_name) {
  const std::string arch = arch_name ? arch_name : "";
  return arch == "ace-music-v1-flash" || arch == "yue2" || arch == "stable-audio3";
}

// ============================================
// Error Handling Implementation
// ============================================

RS_API rs_error_info_t rs_get_last_error(void) { return g_last_error; }

RS_API void rs_clear_error(void) {
  g_last_error.code = RS_OK;
  g_last_error.message[0] = '\0';
}

// ============================================
// Default Configuration Generators
// ============================================

RS_API rs_audio_config_t rs_audio_config_default(void) {
  rs_audio_config_t config;
  config.sample_rate = 16000;
  config.frame_size = 400; // 25ms @ 16k
  config.frame_step = 160; // 10ms @ 16k
  config.n_mels = 80;
  config.use_lfr = true;
  config.lfr_m = 7;
  config.lfr_n = 6;
  config.use_cmvn = true;
  return config;
}

RS_API rs_init_params_t rs_default_params(void) {
  rs_init_params_t params;
  params.model_path = nullptr;
  params.n_threads = 4;
  params.use_gpu = true;
  params.task_type = RS_TASK_ASR_OFFLINE;
  params.audio_config = rs_audio_config_default();
  return params;
}

// ============================================
// Lifecycle Management
// ============================================

RS_API rs_context_t *rs_init_from_file(rs_init_params_t params) {
  // Validate parameters
  if (!params.model_path) {
    set_error(RS_ERR_INVALID_ARGS, "model_path is NULL");
    return nullptr;
  }

  if (params.n_threads <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "n_threads must be positive");
    return nullptr;
  }

  try {
    // Defined in rs_context.cpp
    extern rs_context_t *rs_context_init_internal(rs_init_params_t params);
    rs_context_t *ctx = rs_context_init_internal(params);

    if (!ctx) {
      set_error(RS_ERR_INIT_FAILED, "rs_context_init_internal returned NULL");
      return nullptr;
    }

    // The task type is a promise about what the caller will do with the
    // context; catch a mismatch here instead of at the first rs_process().
    if (params.task_type == RS_TASK_T2M) {
      const rs_model_meta_t meta = rs_get_model_meta(ctx);
      if (!arch_is_music(meta.arch_name)) {
        const std::string arch = meta.arch_name;
        rs_free(ctx);
        set_error(RS_ERR_INVALID_ARGS,
                  "RS_TASK_T2M needs a text-to-music model, got '%s'",
                  arch.c_str());
        return nullptr;
      }
    }

    return ctx;

  } catch (const std::bad_alloc &e) {
    set_error(RS_ERR_OUT_OF_MEMORY, "Memory allocation failed: %s", e.what());
    return nullptr;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INIT_FAILED, "Initialization failed: %s", e.what());
    return nullptr;
  } catch (...) {
    set_error(RS_ERR_INIT_FAILED, "Unknown exception during initialization");
    return nullptr;
  }
}

RS_API void rs_free(rs_context_t *ctx) {
  if (ctx) {
    delete ctx;
  }
}

// ============================================
// Model Information Query
// ============================================

RS_API rs_model_meta_t rs_get_model_meta(const rs_context_t *ctx) {
  rs_model_meta_t meta;
  std::memset(&meta, 0, sizeof(meta));

  if (!ctx || !ctx->model) {
    return meta; // Return zeroed struct
  }

  const auto &model_meta = ctx->model->GetMeta();

  // Safely copy architecture name
  std::strncpy(meta.arch_name, model_meta.arch_name.c_str(),
               sizeof(meta.arch_name) - 1);
  meta.arch_name[sizeof(meta.arch_name) - 1] = '\0';

  meta.audio_sample_rate = model_meta.audio_sample_rate;
  meta.n_mels = model_meta.n_mels;
  meta.vocab_size = model_meta.vocab_size;
  meta.audio_channels = model_meta.audio_channels;

  return meta;
}

RS_API bool rs_is_context_ready(const rs_context_t *ctx) {
  if (!ctx)
    return false;
  if (!ctx->processor)
    return false;
  if (!ctx->model)
    return false;
  if (!ctx->sched)
    return false;
  return true;
}

// ============================================
// Data Processing Interface
// ============================================

RS_API rs_error_t rs_push_audio(rs_context_t *ctx, const float *pcm,
                                int32_t n_samples) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (!ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Processor not initialized");
    return RS_ERR_INVALID_ARGS;
  }

  if (!pcm || n_samples <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "Invalid audio data or n_samples <= 0");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    ctx->processor->PushAudio(pcm, static_cast<size_t>(n_samples));
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushAudio failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushAudio unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_push_text(rs_context_t *ctx, const char *text) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (!ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Processor not initialized");
    return RS_ERR_INVALID_ARGS;
  }

  if (!text) {
    set_error(RS_ERR_INVALID_ARGS, "Text is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    if (ctx->processor->PushText(text) != 0) {
      set_error(RS_ERR_INFERENCE_FAILED, "PushText failed");
      return RS_ERR_INFERENCE_FAILED;
    }
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushText failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushText unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API int32_t rs_process(rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return -1;
  }

  try {
    int result;
    // Route to TTS, music or ASR processing based on model architecture
    const std::string &arch = ctx->processor->GetArchName();
    if (arch_is_music(arch.c_str())) {
      // Music has no partial state to poll: the whole song is generated in one
      // blocking call, so the result is 1 (audio ready) or -1 (error).
      if (ctx->params.task_type != RS_TASK_T2M) {
        set_error(RS_ERR_INVALID_ARGS,
                  "Model '%s' is text-to-music: initialize with RS_TASK_T2M, "
                  "or call rs_generate_music() directly",
                  arch.c_str());
        return -1;
      }
      if (ctx->processor->GenerateMusic() != 0) {
        set_error(RS_ERR_INFERENCE_FAILED, "Music generation failed");
        return -1;
      }
      return 1;
    }
    const bool is_tts =
        (arch == "openvoice2" || arch == "OmniVoice" ||
         arch == "cosyvoice3-llm" || arch == "cosyvoice3" ||
         arch == "kokoro" || arch == "indextts2" || arch == "voxcpm2" ||
         arch == "m5-tts");
    if (is_tts) {
      // Models advertise true chunk streaming through the common interface.
      const bool stream_requested =
          ctx->params.task_type == RS_TASK_TTS_ONLINE;
      const bool stream_supported = ctx->processor->SupportsTTSStreaming();
      if (stream_requested && stream_supported) {
        result = ctx->processor->ProcessTTSStream();
      } else {
        result = ctx->processor->ProcessTTS();
      }
    } else {
      result = ctx->processor->Process();
    }

    if (result < 0) {
      set_error(RS_ERR_INFERENCE_FAILED, "Processing failed");
    }

    return result;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "Process exception: %s", e.what());
    return -1;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "Process unknown error");
    return -1;
  }
}

// ============================================
// Result Retrieval Interface
// ============================================

RS_API rs_music_params_t rs_default_music_params(void) {
  rs_music_params_t params;
  params.seed = -1;  // nondeterministic
  params.temperature = 1.0f;
  params.top_p = 0.95f;
  params.top_k = 100;
  params.repetition_penalty = 1.2f;
  params.max_tokens = 9000;
  params.ode_steps = 32;
  return params;
}

RS_API rs_error_t rs_set_music_params(rs_context_t *ctx,
                                      const rs_music_params_t *params) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if (!params) {
    set_error(RS_ERR_INVALID_ARGS, "params is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  // A zero-initialized struct would otherwise silently generate nothing.
  if (params->max_tokens <= 0 || params->ode_steps <= 0 ||
      params->temperature <= 0.0f || params->top_p <= 0.0f ||
      params->repetition_penalty <= 0.0f) {
    set_error(RS_ERR_INVALID_ARGS,
              "Invalid music params (start from rs_default_music_params())");
    return RS_ERR_INVALID_ARGS;
  }

  RSProcessor::MusicParams p;
  p.seed = params->seed;
  p.temperature = params->temperature;
  p.top_p = params->top_p;
  p.top_k = params->top_k;
  p.repetition_penalty = params->repetition_penalty;
  p.max_tokens = params->max_tokens;
  p.ode_steps = params->ode_steps;
  ctx->processor->SetMusicParams(p);
  return RS_OK;
}

RS_API rs_error_t rs_push_music_input(rs_context_t *ctx, const char *style,
                                      const char *lyrics) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if ((!style || !*style) && (!lyrics || !*lyrics)) {
    set_error(RS_ERR_INVALID_ARGS, "Both style and lyrics are empty");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    if (ctx->processor->PushMusicText(style, lyrics) != 0) {
      set_error(RS_ERR_INVALID_ARGS,
                "Music input rejected by model");
      return RS_ERR_INVALID_ARGS;
    }
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushMusicText failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_generate_music(rs_context_t *ctx) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (!ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Processor not initialized");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    int result = ctx->processor->GenerateMusic();
    if (result != 0) {
      set_error(RS_ERR_INFERENCE_FAILED, "Music generation failed");
      return RS_ERR_INFERENCE_FAILED;
    }
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "Generation exception: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "Generation unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API int32_t rs_get_audio_output(rs_context_t *ctx, float **out_pcm) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return -1;
  }

  if (!out_pcm) {
    set_error(RS_ERR_INVALID_ARGS, "out_pcm pointer is NULL");
    return -1;
  }

  if (!ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Processor not initialized");
    return -1;
  }

  return ctx->processor->GetAudioOutput(out_pcm);
}

RS_API int rs_push_reference_audio(rs_context_t *ctx, const float *samples,
                                       int32_t n_samples, int32_t sample_rate) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return -1;
  }
  if (!samples || n_samples <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "Invalid reference audio data");
    return -1;
  }
  try {
    return ctx->processor->PushReferenceAudio(samples, n_samples, sample_rate);
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushReferenceAudio failed: %s", e.what());
    return -1;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushReferenceAudio unknown error");
    return -1;
  }
}

RS_API rs_error_t rs_push_reference_text(rs_context_t *ctx, const char *ref_text) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if (!ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Processor not initialized");
    return RS_ERR_INVALID_ARGS;
  }
  if (!ref_text) {
    set_error(RS_ERR_INVALID_ARGS, "Reference text is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    if (ctx->processor->PushReferenceText(ref_text) != 0) {
      set_error(RS_ERR_INFERENCE_FAILED, "PushReferenceText failed");
      return RS_ERR_INFERENCE_FAILED;
    }
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushReferenceText failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushReferenceText unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_push_emotion_audio(rs_context_t *ctx, const float *samples,
                                        int32_t n_samples, int32_t sample_rate) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if (!samples || n_samples <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "Invalid emotion audio data");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    if (ctx->processor->PushEmotionAudio(samples, n_samples, sample_rate) != 0) {
      set_error(RS_ERR_INFERENCE_FAILED, "PushEmotionAudio failed");
      return RS_ERR_INFERENCE_FAILED;
    }
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushEmotionAudio failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "PushEmotionAudio unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_emotion(rs_context_t *ctx, rs_emotion_mode_t mode,
                                 float emo_alpha, const float *vec8,
                                 bool use_random, bool apply_bias,
                                 const char *emo_text) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    ctx->processor->SetEmotionControl((int)mode, emo_alpha, vec8, use_random,
                                      apply_bias, emo_text);
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetEmotion failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetEmotion unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API const char *rs_get_text_output(rs_context_t *ctx) {
  // Static buffer to hold the result
  // Note: Using a simple static buffer for C API compatibility
  // For multi-threaded use, consider using thread-local storage with proper
  // cleanup
  static std::string temp_res;

  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    temp_res.clear();
    return temp_res.c_str();
  }

  try {
    temp_res = ctx->processor->GetTextResult();
    return temp_res.c_str();
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "GetTextResult failed: %s", e.what());
    temp_res.clear();
    return temp_res.c_str();
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "GetTextResult unknown error");
    temp_res.clear();
    return temp_res.c_str();
  }
}

RS_API bool rs_has_output(const rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    return false;
  }
  // For ASR, check if there's accumulated text
  // This is a simplified check - could be enhanced based on task type
  const char *text = rs_get_text_output(const_cast<rs_context_t *>(ctx));
  return (text && std::strlen(text) > 0);
}

// ============================================
// Advanced Configuration
// ============================================

RS_API rs_error_t rs_set_n_threads(rs_context_t *ctx, int32_t n_threads) {
  if (!ctx) {
    set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (n_threads <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "n_threads must be positive");
    return RS_ERR_INVALID_ARGS;
  }

  // Note: This would require exposing thread setting in rs_context_t
  // For now, return not implemented
  set_error(RS_ERR_NOT_IMPLEMENTED, "rs_set_n_threads not implemented yet");
  return RS_ERR_NOT_IMPLEMENTED;
}

RS_API rs_error_t rs_set_cmvn_params(rs_context_t *ctx, const float *means,
                                     const float *vars, int32_t n_mels) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (!means || !vars) {
    set_error(RS_ERR_INVALID_ARGS, "means or vars is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (n_mels <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "n_mels must be positive");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    std::vector<float> means_vec(means, means + n_mels);
    std::vector<float> vars_vec(vars, vars + n_mels);
    ctx->processor->SetCMVN(means_vec, vars_vec);
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetCMVN failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetCMVN unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_tts_params(rs_context_t *ctx, const char *instruct,
                                    const char *language, int32_t seed) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    ctx->processor->SetTTSParams(instruct, language, seed);
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetTTSParams failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetTTSParams unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_tts_diffusion_steps(rs_context_t *ctx, int32_t n_steps) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if (n_steps < 1 || n_steps > 128) {
    set_error(RS_ERR_INVALID_ARGS, "n_steps must be in [1, 128]");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    ctx->processor->SetDiffusionSteps(n_steps);
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetDiffusionSteps failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetDiffusionSteps unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_chunk_size(rs_context_t *ctx, int32_t chunk_size_ms) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (chunk_size_ms <= 0) {
    set_error(RS_ERR_INVALID_ARGS, "chunk_size_ms must be positive");
    return RS_ERR_INVALID_ARGS;
  }

  // TODO: This would require exposing chunk_size_samples_ in RSProcessor
  set_error(RS_ERR_NOT_IMPLEMENTED, "rs_set_chunk_size not implemented yet");
  return RS_ERR_NOT_IMPLEMENTED;
}

RS_API int32_t rs_get_audio_buffer_duration_ms(const rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    return -1;
  }

  // Get buffer size in samples and convert to milliseconds
  size_t buffer_samples = ctx->processor->GetAudioBufferSize();
  int sample_rate = ctx->processor->GetAudioSampleRate();

  if (sample_rate <= 0) {
    return -1;
  }

  // duration_ms = (samples / sample_rate) * 1000
  int32_t duration_ms = static_cast<int32_t>(
      (static_cast<float>(buffer_samples) / sample_rate) * 1000.0f);
  return duration_ms;
}

RS_API rs_error_t rs_reset(rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  ctx->processor->Reset();
  return RS_OK;
}

// ============================================
// 2-pass (CTC + LLM rescoring) support
// ============================================

RS_API rs_error_t rs_set_user_input_prompt(rs_context_t *ctx,
                                           const char *prompt) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  if (!prompt) {
    set_error(RS_ERR_INVALID_ARGS, "prompt is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    ctx->processor->SetUserInputPrompt(std::string(prompt));
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetUserInputPrompt failed: %s",
              e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetUserInputPrompt unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_hotwords(rs_context_t *ctx, const char *const *words,
                                  int32_t count) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  try {
    std::vector<std::string> hotwords;
    if (words && count > 0) {
      hotwords.reserve(count);
      for (int32_t i = 0; i < count; ++i) {
        if (words[i])
          hotwords.emplace_back(words[i]);
      }
    }
    ctx->processor->SetHotwords(hotwords);
    return RS_OK;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetHotwords failed: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "SetHotwords unknown error");
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_set_use_llm(rs_context_t *ctx, bool use_llm) {
  if (!ctx || !ctx->model) {
    set_error(RS_ERR_INVALID_ARGS, "Context or model is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  ctx->model->SetUseLLM(use_llm);
  return RS_OK;
}

RS_API rs_error_t rs_set_ctc_precheck(rs_context_t *ctx, bool enable) {
  if (!ctx || !ctx->model) {
    set_error(RS_ERR_INVALID_ARGS, "Context or model is NULL");
    return RS_ERR_INVALID_ARGS;
  }

  ctx->model->SetCTCPrecheck(enable);
  return RS_OK;
}

RS_API int32_t rs_redecode(rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return -1;
  }

  try {
    int result = ctx->processor->DecodeOnly();
    if (result < 0)
      set_error(RS_ERR_INFERENCE_FAILED, "Re-decode failed");
    return result;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "Re-decode exception: %s", e.what());
    return -1;
  } catch (...) {
    set_error(RS_ERR_INFERENCE_FAILED, "Re-decode unknown error");
    return -1;
  }
}

// ============================================
// True Streaming ASR (X-ASR)
// ============================================

RS_API bool rs_asr_stream_supported(const rs_context_t *ctx) {
  if (!ctx || !ctx->processor) return false;
  return ctx->processor->SupportsStreaming();
}

RS_API rs_error_t rs_asr_stream_set_chunk_len(rs_context_t *ctx,
                                              int32_t n_fbank_frames) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  if (!ctx->processor->SupportsStreaming()) {
    set_error(RS_ERR_NOT_IMPLEMENTED, "Model does not support streaming");
    return RS_ERR_NOT_IMPLEMENTED;
  }
  if (n_fbank_frames <= 0 || n_fbank_frames % 16 != 0) {
    set_error(RS_ERR_INVALID_ARGS, "chunk_len must be a positive multiple of 16");
    return RS_ERR_INVALID_ARGS;
  }
  ctx->processor->SetStreamChunkLen(n_fbank_frames);
  return RS_OK;
}

RS_API int32_t rs_asr_stream_push(rs_context_t *ctx, const float *pcm,
                                  int32_t n_samples) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return -1;
  }
  try {
    int r = ctx->processor->PushAudioStream(pcm, (size_t)n_samples);
    if (r < 0) set_error(RS_ERR_INFERENCE_FAILED, "Streaming push failed");
    return r;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "Streaming push exception: %s", e.what());
    return -1;
  }
}

RS_API const char *rs_asr_stream_get_text(rs_context_t *ctx) {
  static THREAD_LOCAL std::string temp_res;
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    temp_res.clear();
    return temp_res.c_str();
  }
  try {
    temp_res = ctx->processor->GetStreamText();
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "GetStreamText failed: %s", e.what());
    temp_res.clear();
  }
  return temp_res.c_str();
}

RS_API rs_error_t rs_asr_stream_finish(rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  try {
    return ctx->processor->FinishStream() >= 0 ? RS_OK : RS_ERR_INFERENCE_FAILED;
  } catch (const std::exception &e) {
    set_error(RS_ERR_INFERENCE_FAILED, "FinishStream exception: %s", e.what());
    return RS_ERR_INFERENCE_FAILED;
  }
}

RS_API rs_error_t rs_asr_stream_reset(rs_context_t *ctx) {
  if (!ctx || !ctx->processor) {
    set_error(RS_ERR_INVALID_ARGS, "Context or processor is NULL");
    return RS_ERR_INVALID_ARGS;
  }
  ctx->processor->ResetStream();
  return RS_OK;
}

// ============================================
// Utility Functions
// ============================================

RS_API const char *rs_get_version(void) { return "0.1.0"; }

RS_API const char *rs_get_backend_name(const rs_context_t *ctx) {
  if (!ctx) {
    return "unknown";
  }

  // Return the primary backend name
  if (ctx->backends.empty()) {
    return "none";
  }

  // Get backend type from the first (primary) backend
  ggml_backend_t primary = ctx->backends[0];
  if (!primary) {
    return "none";
  }

  const char *backend_name = ggml_backend_name(primary);
  return backend_name ? backend_name : "unknown";
}

// ============================================
// Importance Matrix Collection
// ============================================

RS_API void rs_set_imatrix_callback(rs_context_t *ctx,
                                     void (*callback)(void *userdata,
                                                      struct ggml_tensor *node),
                                     void *userdata) {
    if (!ctx || !ctx->model) return;

    std::function<void(struct ggml_tensor *)> cb;
    if (callback) {
        cb = [callback, userdata](struct ggml_tensor *node) {
            callback(userdata, node);
        };
    }

    if (auto *omnivoice = dynamic_cast<OmniVoiceModel *>(ctx->model.get())) {
        omnivoice->set_imatrix_callback(cb);
        return;
    }
    if (auto *funasr = dynamic_cast<FunASRNanoModel *>(ctx->model.get())) {
        funasr->set_imatrix_callback(cb);
        return;
    }
    if (auto *sv = dynamic_cast<SenseVoiceModel *>(ctx->model.get())) {
        sv->set_imatrix_callback(cb);
        return;
    }
    if (auto *cv3 = dynamic_cast<CosyVoice3LMModel *>(ctx->model.get())) {
        cv3->set_imatrix_callback(cb);
        return;
    }
    if (auto *kk = dynamic_cast<KokoroModel *>(ctx->model.get())) {
        kk->set_imatrix_callback(cb);
        return;
    }
}

RS_API rs_error_t rs_set_duration_factor(rs_context_t* ctx, float factor) {
    if (!ctx) {
        set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
        return RS_ERR_INVALID_ARGS;
    }
    if (!ctx->model) {
        set_error(RS_ERR_MODEL_LOAD_FAILED, "Model not loaded");
        return RS_ERR_MODEL_LOAD_FAILED;
    }

    // Duration factor is model-specific, for now just log a warning
    RS_LOG_WARN("rs_set_duration_factor not yet implemented for this model");
    return RS_OK;
}

RS_API rs_error_t rs_asr_stream_set_context(rs_context_t* ctx, const char* context_text) {
    if (!ctx) {
        set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
        return RS_ERR_INVALID_ARGS;
    }
    if (!context_text) {
        set_error(RS_ERR_INVALID_ARGS, "Context text is NULL");
        return RS_ERR_INVALID_ARGS;
    }

    // Context setting is model-specific, for now just log a warning
    RS_LOG_WARN("rs_asr_stream_set_context not yet implemented for this model");
    return RS_OK;
}

RS_API rs_error_t rs_asr_stream_set_language(rs_context_t* ctx, const char* language) {
    if (!ctx) {
        set_error(RS_ERR_INVALID_ARGS, "Context is NULL");
        return RS_ERR_INVALID_ARGS;
    }
    if (!language) {
        set_error(RS_ERR_INVALID_ARGS, "Language is NULL");
        return RS_ERR_INVALID_ARGS;
    }

    // Language setting is model-specific, for now just log a warning
    RS_LOG_WARN("rs_asr_stream_set_language not yet implemented for this model");
    return RS_OK;
}
