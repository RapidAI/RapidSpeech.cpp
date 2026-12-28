#include "core/rs_context.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "utils/rs_log.h"
#include <cstring>

// Include corresponding backend headers based on macro definitions
#ifdef RS_USE_METAL
#include "ggml-metal.h"
#endif
#ifdef RS_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef RS_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef RS_USE_CANN
#include "ggml-cann.h"
#endif
#ifdef RS_USE_WEBGPU
#include "ggml-webgpu.h"
#endif

#include <cstring>
#include <functional>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Global registry for model architectures.
// Stored as a raw pointer so ASYNCIFY rewind cannot reset it — rewind
// re-runs global-object constructors but does not free heap allocations,
// so the map survives across suspend/resume cycles.
static std::unordered_map<std::string, ModelCreator> *s_model_registry = nullptr;

static std::unordered_map<std::string, ModelCreator> &get_model_registry() {
  if (!s_model_registry)
    s_model_registry = new std::unordered_map<std::string, ModelCreator>();
  return *s_model_registry;
}

void rs_register_model_arch(const std::string &arch, ModelCreator creator) {
  get_model_registry()[arch] = creator;
}

static bool rs_backend_name_contains(ggml_backend_t backend,
                                     const char *needle) {
  if (!backend || !needle)
    return false;
  const char *name = ggml_backend_name(backend);
  return name && std::string(name).find(needle) != std::string::npos;
}

static bool rs_cann_unsupported_quant_type(enum ggml_type type) {
  switch (type) {
  case GGML_TYPE_Q4_1:
  case GGML_TYPE_Q5_0:
  case GGML_TYPE_Q5_1:
  case GGML_TYPE_Q8_1:
  case GGML_TYPE_Q2_K:
  case GGML_TYPE_Q3_K:
  case GGML_TYPE_Q4_K:
  case GGML_TYPE_Q5_K:
  case GGML_TYPE_Q6_K:
  case GGML_TYPE_Q8_K:
  case GGML_TYPE_IQ1_S:
  case GGML_TYPE_IQ1_M:
  case GGML_TYPE_IQ2_XXS:
  case GGML_TYPE_IQ2_XS:
  case GGML_TYPE_IQ2_S:
  case GGML_TYPE_IQ3_XXS:
  case GGML_TYPE_IQ3_S:
  case GGML_TYPE_IQ4_NL:
  case GGML_TYPE_IQ4_XS:
  case GGML_TYPE_TQ1_0:
  case GGML_TYPE_TQ2_0:
  case GGML_TYPE_MXFP4:
  case GGML_TYPE_NVFP4:
    return true;
  default:
    return false;
  }
}

static bool rs_gguf_has_cann_unsupported_quant(const gguf_context *ctx,
                                               const char **bad_name,
                                               enum ggml_type *bad_type) {
  const int64_t n_tensors = gguf_get_n_tensors(ctx);
  for (int64_t i = 0; i < n_tensors; ++i) {
    enum ggml_type type = gguf_get_tensor_type(ctx, i);
    if (rs_cann_unsupported_quant_type(type)) {
      if (bad_name)
        *bad_name = gguf_get_tensor_name(ctx, i);
      if (bad_type)
        *bad_type = type;
      return true;
    }
  }
  return false;
}

rs_context_t::rs_context_t()
    : sched(nullptr), ctx_gguf(nullptr), gguf_data(nullptr) {}

rs_context_t::~rs_context_t() {
  // IMPORTANT: Clear processor and model first.
  // This ensures that any RSState or persistent backend buffers (especially
  // Metal resources) are deallocated while the backends and scheduler are still
  // valid.
  processor.reset();
  model.reset();

  // Free weight buffers explicitly to satisfy Metal residency set assertions
  for (auto buf : weight_buffers) {
    ggml_backend_buffer_free(buf);
  }
  weight_buffers.clear();

  // Now it is safe to free the scheduler as all its managed tensors/buffers are
  // gone
  if (sched)
    ggml_backend_sched_free(sched);
  for (auto s : extra_scheds)
    ggml_backend_sched_free(s);

  // Free all backend instances
  for (auto b : backends)
    ggml_backend_free(b);
  for (auto b : extra_gpu_backends)
    ggml_backend_free(b);
  for (auto b : extra_cpu_backends)
    ggml_backend_free(b);

  // Cleanup GGUF related resources
  if (ctx_gguf)
    gguf_free(ctx_gguf);
  if (gguf_data)
    ggml_free(gguf_data);
}

/**
 * Initialize backends: try CUDA -> Metal -> Vulkan -> CANN -> CPU in order of
 * priority
 */
bool rs_context_t::init_backend(bool prefer_cpu) {
  bool gpu_initialized = false;

  // Skip GPU for models that explicitly prefer CPU.
  if (prefer_cpu) {
    RS_LOG_INFO("Model prefers CPU — skipping GPU backend init");
  }

  if (params.use_gpu && !prefer_cpu) {
#ifdef RS_USE_CUDA
    if (!gpu_initialized) {
      ggml_backend_t b = ggml_backend_cuda_init(0); // Use device 0 by default
      if (b) {
        backends.push_back(b);
        RS_LOG_INFO("CUDA backend added to scheduler.");
        gpu_initialized = true;
      }
    }
#endif

#ifdef RS_USE_METAL
    if (!gpu_initialized) {
      ggml_backend_reg_t metal_reg = ggml_backend_metal_reg();
      if (metal_reg) {
        int n_dev = ggml_backend_reg_dev_count(metal_reg);
        RS_LOG_INFO("Metal registry found: %d device(s)", n_dev);
        ggml_backend_t b = ggml_backend_metal_init();
        if (b) {
          backends.push_back(b);
          RS_LOG_INFO("Metal backend added to scheduler.");
          gpu_initialized = true;
        } else {
          RS_LOG_WARN("Metal registry OK but ggml_backend_metal_init() returned NULL");
        }
      } else {
        RS_LOG_WARN("ggml_backend_metal_reg() returned NULL — Metal backend not registered");
      }
    }
#endif

#ifdef RS_USE_VULKAN
    if (!gpu_initialized) {
      ggml_backend_t b = ggml_backend_vk_init(0);
      if (b) {
        backends.push_back(b);
        RS_LOG_INFO("Vulkan backend added to scheduler.");
        gpu_initialized = true;
      }
    }
#endif

#ifdef RS_USE_CANN
    if (!gpu_initialized) {
      ggml_backend_t b = ggml_backend_cann_init(0);
      if (b) {
        backends.push_back(b);
        RS_LOG_INFO("CANN backend added to scheduler.");
        gpu_initialized = true;
      }
    }
#endif

#ifdef RS_USE_WEBGPU
    // WebGPU: portable GPU backend usable both natively (via Dawn) and in
    // Emscripten/browser builds. Tried last among GPU backends because the
    // native vendor-specific paths (CUDA/Metal/Vulkan/CANN) are typically
    // faster when available.
    if (!gpu_initialized) {
      ggml_backend_t b = ggml_backend_webgpu_init();
      if (b) {
        backends.push_back(b);
        RS_LOG_INFO("WebGPU backend added to scheduler.");
        gpu_initialized = true;
      } else {
        RS_LOG_WARN("ggml_backend_webgpu_init() returned NULL — no compatible "
                    "WebGPU adapter found");
      }
    }
#endif

    if (!gpu_initialized) {
      RS_LOG_WARN("GPU requested but no supported GPU backend could be "
                  "initialized. Falling back to CPU.");
    }
  }

  // Always add CPU backend as a fallback or for collaborative computing
  ggml_backend_t cpu = ggml_backend_cpu_init();
  if (cpu) {
    ggml_backend_cpu_set_n_threads(cpu, params.n_threads);
    backends.push_back(cpu);
  } else {
    RS_LOG_ERR("Failed to initialize CPU backend.");
    return false;
  }

  // Initialize the scheduler to distribute computation across backends.
  // ggml_backend_sched_new requires the LAST backend to be CPU type.
  // When GPU is available, op_offload=true keeps computation on GPU and only
  // uses CPU fallback for unsupported ops — avoids cross-device copies that
  // hurt small-model throughput.
  if (gpu_initialized) {
    sched = ggml_backend_sched_new(backends.data(), nullptr,
                                   (int)backends.size(), 65536, false, true);
    RS_LOG_INFO("Scheduler: GPU+CPU (op_offload=true, %d backend(s))",
                (int)backends.size());
  } else {
    int cpu_idx = (int)backends.size() - 1;
    sched = ggml_backend_sched_new(&backends[cpu_idx], nullptr, 1, 65536, false,
                                   false);
    RS_LOG_INFO("Scheduler: CPU-only mode");
  }
  return sched != nullptr;
}

std::vector<ggml_backend_sched_t>
rs_context_t::create_extra_gpu_scheds(int n) {
  if (backends.empty() || n <= 0) return {};

  // Only CUDA benefits from extra backends: Metal uses a single device
  // command queue (no real parallelism), CPU has no GPU stream concept.
  bool is_cuda = false;
  for (auto b : backends) {
    const char *name = b ? ggml_backend_name(b) : nullptr;
    if (name && strstr(name, "CUDA")) { is_cuda = true; break; }
  }
  if (!is_cuda) return {};

#ifdef RS_USE_CUDA
  std::vector<ggml_backend_sched_t> out;
  for (int i = 0; i < n; ++i) {
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!gpu) {
      RS_LOG_WARN("create_extra_gpu_scheds: backend %d init failed", i);
      break;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu) ggml_backend_cpu_set_n_threads(cpu, params.n_threads);

    std::vector<ggml_backend_t> bs;
    bs.push_back(gpu);
    if (cpu) bs.push_back(cpu);
    ggml_backend_sched_t sch = ggml_backend_sched_new(
        bs.data(), nullptr, (int)bs.size(), 65536, false, true);
    if (!sch) {
      RS_LOG_WARN("create_extra_gpu_scheds: sched %d new failed", i);
      ggml_backend_free(gpu);
      if (cpu) ggml_backend_free(cpu);
      break;
    }
    extra_gpu_backends.push_back(gpu);
    extra_cpu_backends.push_back(cpu);
    extra_scheds.push_back(sch);
    out.push_back(sch);
  }
  if (!out.empty())
    RS_LOG_INFO("Extra GPU scheds created: %d (CUDA multi-worker, shared weights)",
                (int)out.size());
  return out;
#else
  return {};
#endif
}

static bool load_model_weights(rs_context_t *ctx, bool prefer_cpu) {
  const auto &params = ctx->params;
  // 4. Allocate physical memory buffers on the appropriate backend.
  //    CPU-preferring models get CPU weights to avoid cross-device copies.
  int weight_backend_idx = prefer_cpu ? (int)ctx->backends.size() - 1 : 0;
  ggml_backend_buffer_t weight_buffer =
      ggml_backend_alloc_ctx_tensors(ctx->gguf_data, ctx->backends[weight_backend_idx]);
  if (weight_buffer) {
    ctx->weight_buffers.push_back(weight_buffer);
  }

  // 5. Load tensor data from the binary blob in the file
  FILE *f = fopen(params.model_path, "rb");
  if (!f) {
    RS_LOG_ERR("Failed to open model file for data loading: %s",
               params.model_path);
    return false;
  }

  size_t data_offset = gguf_get_data_offset(ctx->ctx_gguf);
  int64_t n_tensors = gguf_get_n_tensors(ctx->ctx_gguf);
  std::vector<char> read_buf;

  for (int64_t i = 0; i < n_tensors; ++i) {
    const char *name = gguf_get_tensor_name(ctx->ctx_gguf, i);
    struct ggml_tensor *t = ggml_get_tensor(ctx->gguf_data, name);

    if (t) {
      size_t t_offset = gguf_get_tensor_offset(ctx->ctx_gguf, i);
      size_t t_size = ggml_nbytes(t);

      if (t_size > 0) {
        if (read_buf.size() < t_size)
          read_buf.resize(t_size);

        fseek(f, data_offset + t_offset, SEEK_SET);
        if (fread(read_buf.data(), 1, t_size, f) != t_size) {
          RS_LOG_ERR("Failed to read data for tensor: %s", name);
          fclose(f);
          return false;
        }

        ggml_backend_tensor_set(t, read_buf.data(), 0, t_size);
      }
    }
  }
  fclose(f);

  return true;
}

rs_context_t *rs_context_init_internal(rs_init_params_t params) {
  auto ctx = std::make_unique<rs_context_t>();
  ctx->params = params;

  // 1. Load GGUF handle early to detect architecture before backend init.
  struct gguf_init_params g_params = {/*.no_alloc =*/true,
                                      /*.ctx      =*/&ctx->gguf_data};

  ctx->ctx_gguf = gguf_init_from_file(params.model_path, g_params);
  if (!ctx->ctx_gguf) {
    RS_LOG_ERR("Failed to load GGUF file: %s", params.model_path);
    return nullptr;
  }

  // 2. Detect architecture before backend init
  int64_t arch_key = gguf_find_key(ctx->ctx_gguf, "general.architecture");
  if (arch_key == -1) {
    RS_LOG_ERR("GGUF file missing 'general.architecture' key.");
    return nullptr;
  }
  std::string arch = gguf_get_val_str(ctx->ctx_gguf, arch_key);
  RS_LOG_INFO("Architecture detected: %s", arch.c_str());

  // Kokoro defaults to GPU now — the engine itself pins the stride-10
  // ConvTranspose1d inside the iSTFTNet generator to CPU (per-op split on
  // gen_sched), so pLBERT/text_enc/predictor run on Metal while only the
  // problematic generator op stays on CPU. Set RS_KOKORO_BACKEND=cpu to
  // force the entire pipeline back to CPU if needed.
  //
  // OpenVoice2 defaults to GPU when params.use_gpu=true; set
  // RS_OPENVOICE2_BACKEND=cpu to force CPU.
  const char *ov2_backend = std::getenv("RS_OPENVOICE2_BACKEND");
  bool openvoice2_force_cpu =
      arch == "openvoice2" && ov2_backend &&
      (std::string(ov2_backend) == "cpu" || std::string(ov2_backend) == "CPU");
  const char *kokoro_backend = std::getenv("RS_KOKORO_BACKEND");
  bool kokoro_force_cpu =
      arch == "kokoro" && kokoro_backend &&
      (std::string(kokoro_backend) == "cpu" || std::string(kokoro_backend) == "CPU");
  bool prefer_cpu = openvoice2_force_cpu || kokoro_force_cpu;

  // 3. Hardware detection and backend initialization
  if (!ctx->init_backend(prefer_cpu)) {
    RS_LOG_ERR("Failed to initialize backend scheduler.");
    return nullptr;
  }

  if (!prefer_cpu && arch == "kokoro" && !ctx->backends.empty() &&
      rs_backend_name_contains(ctx->backends.front(), "CANN")) {
    const char *bad_name = nullptr;
    enum ggml_type bad_type = GGML_TYPE_COUNT;
    if (rs_gguf_has_cann_unsupported_quant(ctx->ctx_gguf, &bad_name,
                                           &bad_type)) {
      RS_LOG_WARN(
          "Kokoro: CANN backend does not support %s weights for matmul "
          "(first tensor: %s). Loading Kokoro weights on CPU to avoid "
          "ggml_backend_sched_split_graph abort. Use q4_0/q8_0/f16/f32/bf16 "
          "Kokoro models for CANN acceleration.",
          ggml_type_name(bad_type), bad_name ? bad_name : "<unknown>");
      prefer_cpu = true;
    }
  }

  // Flash stages share the file but never need to be resident together.
  if (arch != "ace-music-v1-flash" && !load_model_weights(ctx.get(), prefer_cpu)) {
    return nullptr;
  }

  // 6. Create model instance from registered architectures
  auto it = get_model_registry().find(arch);
  if (it == get_model_registry().end()) {
    RS_LOG_ERR("Unsupported architecture: %s", arch.c_str());
    return nullptr;
  }

  ctx->model = it->second();

  // 7. Initialize processor and audio frontend
  ctx->processor = std::make_unique<RSProcessor>(ctx->model, ctx->sched);

  // 8. Execute model-specific Load (e.g., mapping pointers, loading CMVN)
  //    Use the correct backend: CPU-preferring models load on CPU.
  ggml_backend_t load_backend = ctx->backends[prefer_cpu ? (int)ctx->backends.size() - 1 : 0];
  if (!ctx->model->Load(ctx, load_backend)) {
    RS_LOG_ERR("Model load failed.");
    return nullptr;
  }

  RS_LOG_INFO("RapidSpeech context core initialized successfully.");
  return ctx.release();
}

/**
 * Helper to safely initialize a ggml context and graph.
 * Prevents 0x0 crashes by checking allocation results.
 */
bool init_compute_ctx(struct ggml_context **ctx, struct ggml_cgraph **gf,
                      int n_nodes) {
  // We add 1MB of buffer to the tensor overhead to be safe
  size_t mem_size = n_nodes * ggml_tensor_overhead() + (1024 * 1024);
  struct ggml_init_params params = {mem_size, nullptr, true};
  *ctx = ggml_init(params);
  if (!(*ctx)) {
    RS_LOG_ERR("ggml_init failed: out of memory for context.");
    return false;
  }
  *gf = ggml_new_graph_custom(*ctx, n_nodes, false);
  if (!(*gf)) {
    RS_LOG_ERR(
        "ggml_new_graph_custom failed: too many nodes or out of memory.");
    return false;
  }
  return true;
}
