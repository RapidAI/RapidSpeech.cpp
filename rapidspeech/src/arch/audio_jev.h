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

struct JevAudioFeatures
{
    std::vector<float> values;
    int frames;
};

struct JevOfflineInput
{
    std::vector<int32_t> tokens;
    std::vector<JevAudioSpan> spans;
    std::vector<JevAudioFeatures> clips;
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
    class RS_API InferenceLock
    {
    public:
        ~InferenceLock();
        InferenceLock(const InferenceLock &) = delete;
        InferenceLock &operator=(const InferenceLock &) = delete;
        size_t worker() const { return worker_; }

    private:
        friend class JevModel;
        InferenceLock(JevModel &model, bool streaming);
        JevModel &model_;
        size_t worker_ = 0;
    };

    static constexpr int sample_rate = 16000;
    static constexpr int chunk_samples = 2560;
    static constexpr int max_tokens = 2048;

    // "auto" selects a ggml GPU when available. "cpu" forces the CPU.
    JevModel(const std::string &path, const std::string &backend, int threads);
    JevModel(const std::string &path, const std::string &backend, int threads,
             int frontend_workers, int cuda_workers);
    ~JevModel();

    std::vector<int32_t> tokenize(const std::string &text) const;
    size_t audio_token_count(size_t samples) const;
    bool uses_cuda() const;

    // Audio preparation is CPU-only and can run concurrently on this model.
    JevAudioFeatures prepare_audio(const std::vector<float> &pcm, double &wait_ms) const;
    JevAudioFeatures prepare_stream_audio(const std::vector<float> &pcm, double &wait_ms) const;

    // Leases one scheduler. Streaming always uses the primary scheduler.
    InferenceLock lock_inference(bool streaming = false);
    std::vector<float> encode_prepared_audio(const JevAudioFeatures &audio);
    std::vector<std::vector<float>> encode_prepared_clips(const std::vector<JevAudioFeatures> &clips,
                                                         size_t worker = 0);
    std::vector<float> encode_audio(const std::vector<float> &pcm);
    std::vector<std::vector<float>> encode_clips(const std::vector<std::vector<float>> &clips);

    // The model must outlive its sequences. Use a fresh sequence for each prompt.
    // The caller serializes scheduler operations.
    std::unique_ptr<JevSequence> new_sequence();
    std::unique_ptr<JevSequence> new_sequence(size_t worker);
    std::vector<float> decode(JevSequence &sequence, const std::vector<int32_t> &tokens,
                              const std::vector<JevAudioSpan> &audio, JevHead head,
                              bool cache = true);
    std::vector<float> decode_offline(size_t worker, const std::vector<int32_t> &tokens,
                                      const std::vector<JevAudioSpan> &audio, JevHead head);
    void encode_offline_batch(size_t worker, const std::vector<JevOfflineInput *> &inputs);
    std::vector<float> decode_offline_batch(size_t worker,
                                            const std::vector<JevOfflineInput *> &inputs, JevHead head);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rs
