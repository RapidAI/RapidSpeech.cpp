/**
 * rs-ttm-offline.cpp — Text-to-Music Generation (YuE2-3B)
 *
 * This tool generates music from text descriptions using YuE2-3B model.
 *
 * Pipeline: style + lyrics -> AR (ABC score) -> NAR (flow matching latents)
 *           -> Oobleck VAE decoder -> 48 kHz stereo WAV.
 */

#include "rapidspeech.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct TTMOptions {
  std::string model_path;
  std::string style = "melodic instrumental";
  std::string lyrics;
  std::string output_path = "output.wav";
  int seed = -1;
  int n_threads = 4;
  bool use_gpu = true;
  rs_music_params_t music = rs_default_music_params();
  bool peak_norm_set = false;
  float peak_norm = 0.0f;
  float gain = 1.0f;
};

static void print_usage(const char *prog) {
  std::cerr << "Usage: " << prog << " -m <model.gguf> -l \"lyrics\" [options]\n\n"
            << "Required:\n"
            << "  -m, --model <path>       YuE2 model path\n"
            << "  -l, --lyrics <text>      Song lyrics (or --lyrics-file)\n\n"
            << "Optional:\n"
            << "  -s, --style <text>       Music style (default: melodic instrumental)\n"
            << "  -o, --output <path>      Output WAV (default: output.wav)\n"
            << "      --lyrics-file <path> Read lyrics from a UTF-8 text file\n"
            << "      --seed <n>           Random seed (default: time-based)\n"
            << "      --max-tokens <n>     Max AR tokens for the ABC score (default: 9000)\n"
            << "      --temperature <f>    AR sampling temperature (default: 1.0)\n"
            << "      --top-p <f>          AR nucleus sampling (default: 0.95)\n"
            << "      --top-k <n>          AR top-k sampling (default: 100)\n"
            << "      --rep-penalty <f>    AR repetition penalty (default: 1.2)\n"
            << "      --ode-steps <n>      NAR flow-matching steps (default: 32)\n"
            << "      --peak-norm <f>      Peak-normalize output to <f> (0 = off)\n"
            << "      --gain <f>           Post-gain multiplier (default: 1.0)\n"
            << "      --threads <n>        CPU threads (default: 4)\n"
            << "      --gpu <true|false>   Enable GPU (default: true)\n";
}

static bool parse_bool(const std::string &v) {
  return v == "1" || v == "true" || v == "TRUE" || v == "yes";
}

static bool parse_args(int argc, char **argv, TTMOptions &opts) {
  std::string lyrics_file;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return false;
    } else if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
      opts.model_path = argv[++i];
    } else if ((arg == "-s" || arg == "--style") && i + 1 < argc) {
      opts.style = argv[++i];
    } else if ((arg == "-l" || arg == "--lyrics") && i + 1 < argc) {
      opts.lyrics = argv[++i];
    } else if (arg == "--lyrics-file" && i + 1 < argc) {
      lyrics_file = argv[++i];
    } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
      opts.output_path = argv[++i];
    } else if (arg == "--seed" && i + 1 < argc) {
      opts.seed = std::atoi(argv[++i]);
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      opts.music.max_tokens = std::atoi(argv[++i]);
    } else if (arg == "--temperature" && i + 1 < argc) {
      opts.music.temperature = (float)std::atof(argv[++i]);
    } else if (arg == "--top-p" && i + 1 < argc) {
      opts.music.top_p = (float)std::atof(argv[++i]);
    } else if (arg == "--top-k" && i + 1 < argc) {
      opts.music.top_k = std::atoi(argv[++i]);
    } else if (arg == "--rep-penalty" && i + 1 < argc) {
      opts.music.repetition_penalty = (float)std::atof(argv[++i]);
    } else if (arg == "--ode-steps" && i + 1 < argc) {
      opts.music.ode_steps = std::atoi(argv[++i]);
    } else if (arg == "--peak-norm" && i + 1 < argc) {
      opts.peak_norm = (float)std::atof(argv[++i]);
      opts.peak_norm_set = true;
    } else if (arg == "--gain" && i + 1 < argc) {
      opts.gain = (float)std::atof(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      opts.n_threads = std::atoi(argv[++i]);
    } else if (arg == "--gpu" && i + 1 < argc) {
      opts.use_gpu = parse_bool(argv[++i]);
    } else {
      std::cerr << "Warning: ignoring unknown argument '" << arg << "'\n";
    }
  }

  if (!lyrics_file.empty()) {
    std::ifstream f(lyrics_file, std::ios::binary);
    if (!f) {
      std::cerr << "Error: cannot open lyrics file: " << lyrics_file << "\n";
      return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    opts.lyrics = ss.str();
  }

  if (opts.model_path.empty()) {
    std::cerr << "Error: -m/--model is required\n";
    return false;
  }
  if (opts.lyrics.empty() && opts.style.empty()) {
    std::cerr << "Error: provide -l/--lyrics (or --lyrics-file) or -s/--style\n";
    return false;
  }
  return true;
}

static bool write_wav(const char *path, const std::vector<float> &pcm,
                     int sample_rate, int channels) {
  if (channels <= 0) channels = 1;
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;

  int num_frames = (int)pcm.size() / channels;
  int byte_rate = sample_rate * channels * 2;
  int block_align = channels * 2;
  int data_size = num_frames * block_align;
  int chunk_size = 36 + data_size;

  f.write("RIFF", 4);
  f.write(reinterpret_cast<const char*>(&chunk_size), 4);
  f.write("WAVE", 4);
  f.write("fmt ", 4);
  int fmt_size = 16;
  short audio_format = 1, ch = (short)channels, bps = 16;
  f.write(reinterpret_cast<const char*>(&fmt_size), 4);
  f.write(reinterpret_cast<const char*>(&audio_format), 2);
  f.write(reinterpret_cast<const char*>(&ch), 2);
  f.write(reinterpret_cast<const char*>(&sample_rate), 4);
  f.write(reinterpret_cast<const char*>(&byte_rate), 4);
  f.write(reinterpret_cast<const char*>(&block_align), 2);
  f.write(reinterpret_cast<const char*>(&bps), 2);
  f.write("data", 4);
  f.write(reinterpret_cast<const char*>(&data_size), 4);

  for (float s : pcm) {
    int16_t sample = static_cast<int16_t>(
        std::max(-1.0f, std::min(1.0f, s)) * 32767.0f);
    f.write(reinterpret_cast<const char*>(&sample), 2);
  }
  return f.good();
}

int main(int argc, char **argv) {
  TTMOptions opts;
  if (!parse_args(argc, argv, opts)) return 1;

  if (opts.seed < 0) opts.seed = static_cast<int>(time(nullptr));
  opts.music.seed = opts.seed;

  std::cout << "[ttm] RapidSpeech.cpp - Text-to-Music\n"
            << "[ttm] Model: " << opts.model_path << "\n"
            << "[ttm] Style: " << opts.style << "\n"
            << "[ttm] Lyrics: " << opts.lyrics.substr(0, 80)
            << (opts.lyrics.size() > 80 ? "..." : "") << "\n"
            << "[ttm] Seed: " << opts.seed
            << "  ODE steps: " << opts.music.ode_steps
            << "  Max tokens: " << opts.music.max_tokens << "\n"
            << "[ttm] Threads: " << opts.n_threads
            << "  GPU: " << (opts.use_gpu ? "ON" : "OFF") << "\n\n";

  rs_init_params_t params = rs_default_params();
  params.model_path = opts.model_path.c_str();
  params.n_threads = opts.n_threads;
  params.use_gpu = opts.use_gpu;
  params.task_type = RS_TASK_T2M;

  rs_context_t *ctx = rs_init_from_file(params);
  if (!ctx) {
    rs_error_info_t err = rs_get_last_error();
    std::cerr << "[ttm] ERROR: Failed to initialize: " << err.message << "\n";
    return 1;
  }

  rs_model_meta_t meta = rs_get_model_meta(ctx);
  std::cout << "[ttm] Architecture: " << meta.arch_name
            << "  SampleRate: " << meta.audio_sample_rate
            << "  Channels: " << meta.audio_channels << "\n";

  if (std::string(meta.arch_name) != "yue2") {
    std::cerr << "[ttm] ERROR: Not a YuE2 model\n";
    rs_free(ctx);
    return 1;
  }

  const int channels = meta.audio_channels > 0 ? meta.audio_channels : 2;

  if (rs_set_music_params(ctx, &opts.music) != RS_OK) {
    rs_error_info_t err = rs_get_last_error();
    std::cerr << "[ttm] ERROR: rs_set_music_params failed: " << err.message << "\n";
    rs_free(ctx);
    return 1;
  }

  if (rs_push_music_input(ctx, opts.style.c_str(), opts.lyrics.c_str()) != RS_OK) {
    rs_error_info_t err = rs_get_last_error();
    std::cerr << "[ttm] ERROR: " << err.message << "\n";
    rs_free(ctx);
    return 1;
  }

  std::cout << "[ttm] Running generation pipeline...\n";
  if (rs_generate_music(ctx) != RS_OK) {
    rs_error_info_t err = rs_get_last_error();
    std::cerr << "[ttm] ERROR: Music generation failed: " << err.message << "\n";
    rs_free(ctx);
    return 1;
  }

  float *audio = nullptr;
  int32_t len = rs_get_audio_output(ctx, &audio);

  if (len <= 0 || !audio) {
    std::cerr << "[ttm] ERROR: No audio generated\n";
    rs_free(ctx);
    return 1;
  }

  std::vector<float> pcm(audio, audio + len);
  rs_free(ctx);  // pcm is now an owned copy

  // Post-processing: gain + optional peak normalization.
  if (opts.gain != 1.0f) {
    for (float &v : pcm) v *= opts.gain;
  }
  if (opts.peak_norm_set && opts.peak_norm > 0.0f && !pcm.empty()) {
    float peak = 0.0f;
    for (float v : pcm) peak = std::max(peak, std::fabs(v));
    if (peak > 1e-6f) {
      const float scale = opts.peak_norm / peak;
      for (float &v : pcm) v *= scale;
      std::cout << "[ttm] Peak-normalized: peak " << peak << " -> "
                << opts.peak_norm << " (gain " << scale << "x)\n";
    }
  }

  float duration = (float)(len / channels) / (float)meta.audio_sample_rate;
  std::cout << "[ttm] Generated " << len << " samples (" << duration
            << " sec, " << channels << " ch)\n";

  if (!write_wav(opts.output_path.c_str(), pcm, meta.audio_sample_rate, channels)) {
    std::cerr << "[ttm] ERROR: Failed to save WAV\n";
    return 1;
  }

  std::cout << "[ttm] Saved to: " << opts.output_path << "\n";
  std::cout << "[ttm] Success!\n";

  return 0;
}
