#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ace_music
{
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct ModelFile
{
    const std::string &path;
    gguf_context *meta;
    ggml_context *tensors;
    ggml_backend_t backend;
    ggml_backend_sched_t sched;

    int64_t key(const std::string &name, gguf_type type) const
    {
        auto i = gguf_find_key(meta, name.c_str());
        if (i < 0 || gguf_get_kv_type(meta, i) != type) {
            throw std::runtime_error("Invalid ACE metadata: " + name);
        }
        return i;
    }

    int integer(const std::string &name) const
    {
        return gguf_get_val_u32(meta, key(name, GGUF_TYPE_UINT32));
    }

    float real(const std::string &name) const
    {
        return gguf_get_val_f32(meta, key(name, GGUF_TYPE_FLOAT32));
    }
};

inline void compute(ggml_backend_sched_t sched, ggml_cgraph *graph)
{
    if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ACE graph computation failed");
    }
}

// Keep just the current stage on the device. Copy in bounded pieces, including
// the 1.15 GB tied embedding. Text encoders look up rows directly on the device.
class Weights
{
public:
    explicit Weights(const ModelFile &file)
        : file_(file), ctx_(ggml_init({ggml_tensor_overhead() * 1400, nullptr, true}), ggml_free)
    {
        if (!ctx_)
            throw std::bad_alloc();
    }
    ~Weights()
    {
        ggml_backend_sched_reset(file_.sched);
    }

    ggml_tensor *get(const std::string &name)
    {
        auto *src = ggml_get_tensor(file_.tensors, name.c_str());
        if (!src)
            throw std::runtime_error("Missing ACE tensor: " + name);
        return ggml_set_name(ggml_dup_tensor(ctx_.get(), src), name.c_str());
    }

    void upload()
    {
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), file_.backend));
        if (!buffer_)
            throw std::runtime_error("Cannot allocate ACE stage weights");
        ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream input(file_.path, std::ios::binary);
        std::vector<char> block(8 << 20);
        for (auto *t = ggml_get_first_tensor(ctx_.get()); t; t = ggml_get_next_tensor(ctx_.get(), t)) {
            auto id = gguf_find_tensor(file_.meta, t->name);
            input.seekg(gguf_get_data_offset(file_.meta) + gguf_get_tensor_offset(file_.meta, id));
            for (size_t at = 0; at < ggml_nbytes(t); at += block.size()) {
                size_t n = std::min(block.size(), ggml_nbytes(t) - at);
                if (!input.read(block.data(), n)) {
                    throw std::runtime_error(std::string("Cannot read ACE tensor: ") + t->name);
                }
                ggml_backend_tensor_set(t, block.data(), at, n);
            }
        }
    }

private:
    const ModelFile &file_;
    Context ctx_;
    Buffer buffer_{nullptr, ggml_backend_buffer_free};
};
} // namespace ace_music
