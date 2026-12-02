#pragma once

#include "rapidspeech.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rs {

enum class JevHead { Choice, Noul, Score };

struct JevAudioSpan
{
    size_t token_offset;
    std::vector<float> embeddings;
};

class RS_API JevSequence
{
public:
    ~JevSequence();

private:
    friend class JevModel;
    JevSequence();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class RS_API JevModel
{
public:
    static constexpr int sample_rate = 16000;
    static constexpr int chunk_samples = 2560;
    static constexpr int max_tokens = 2048;

    // "auto" selects a ggml GPU when available. "cpu" forces the CPU.
    JevModel(const std::string &path, const std::string &backend, int threads);
    ~JevModel();

    std::vector<int32_t> tokenize(const std::string &text) const;
    size_t audio_token_count(size_t samples) const;
    std::vector<float> encode_audio(const std::vector<float> &pcm);
    std::vector<std::vector<float>> encode_clips(const std::vector<std::vector<float>> &clips);

    // The model must outlive its sequences. Use a fresh sequence for each prompt.
    // Calls on the same model are serialized by the caller.
    std::unique_ptr<JevSequence> new_sequence();
    std::vector<float> decode(JevSequence &sequence, const std::vector<int32_t> &tokens,
                              const std::vector<JevAudioSpan> &audio, JevHead head,
                              bool cache = true);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rs
