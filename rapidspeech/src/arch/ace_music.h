#pragma once

#include "core/rs_context.h"
#include "frontend/tiktoken_bpe.h"
#include <memory>
#include <string>
#include <vector>

namespace ace_music
{
struct State : RSState
{
    std::string style, lyrics;
};

class AceMusicModel final : public ISpeechModel
{
public:
    bool Load(const std::unique_ptr<rs_context_t> &ctx, ggml_backend_t backend) override;
    const RSModelMeta &GetMeta() const override
    {
        return meta_;
    }
    std::shared_ptr<RSState> CreateState() override
    {
        return std::make_shared<State>();
    }
    bool Encode(const std::vector<float> &, RSState &, ggml_backend_sched_t) override
    {
        return false;
    }
    bool Decode(RSState &, ggml_backend_sched_t) override
    {
        return false;
    }
    std::string GetTranscription(RSState &) override
    {
        return {};
    }

    std::vector<float> generate(const State &state, const RSProcessor::MusicParams &params,
                                ggml_backend_sched_t sched);

private:
    RSModelMeta meta_{"ace-music-v1-flash", 48000, 80, 280845, 2};
    rstk::TiktokenTokenizer tokenizer_;
    std::string path_;
    gguf_context *file_ = nullptr;
    ggml_context *tensors_ = nullptr;
    ggml_backend_t backend_ = nullptr;
};
} // namespace ace_music
