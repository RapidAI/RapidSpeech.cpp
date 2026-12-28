#include "rs_jev_internal.h"
#include "rapidspeech.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

namespace rs {
namespace {

using rsjson::Value;
using Clock = std::chrono::steady_clock;

constexpr const char *audio_start = "<|audio_start|>";
constexpr const char *audio_end = "<|audio_end|>";

double elapsed_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Value metrics(size_t samples, double inference_ms)
{
    auto result = Value::object();
    result["audio_seconds"] = double(samples) / JevModel::sample_rate;
    result["inference_ms"] = inference_ms;
    result["rtf"] = inference_ms / (1000 * result["audio_seconds"].as_number());
    return result;
}

struct StageTiming
{
    double frontend_ms = 0;
    double frontend_wait_ms = 0;
    double model_wait_ms = 0;
    double encoder_ms = 0;
    double decoder_ms = 0;
    size_t batch_size = 1;

    double wait_ms() const
    {
        return frontend_wait_ms + model_wait_ms;
    }

    void report(Value &result) const
    {
        result["frontend_ms"] = frontend_ms;
        result["frontend_wait_ms"] = frontend_wait_ms;
        result["model_wait_ms"] = model_wait_ms;
        result["encoder_ms"] = encoder_ms;
        result["decoder_ms"] = decoder_ms;
        result["batch_size"] = batch_size;
    }
};

struct OfflineJob
{
    JevOfflineInput input;
    JevHead head;
    StageTiming timing;
    Clock::time_point queued;
    std::vector<float> logits;
    std::exception_ptr error;
    bool dispatched = false;
    bool done = false;
};

void run_offline(JevModel &model, OfflineJob &job)
{
    const auto wait_start = Clock::now();
    auto lock = model.lock_inference();
    job.timing.model_wait_ms = elapsed_ms(wait_start);
    const auto encoder_start = Clock::now();
    auto encoded = model.encode_prepared_clips(job.input.clips, lock.worker());
    for (size_t i = 0; i < encoded.size(); ++i) job.input.spans[i].embeddings = std::move(encoded[i]);
    job.timing.encoder_ms = elapsed_ms(encoder_start);
    const auto decoder_start = Clock::now();
    job.logits = model.decode_offline(lock.worker(), job.input.tokens, job.input.spans, job.head);
    job.timing.decoder_ms = elapsed_ms(decoder_start);
}

class OfflineBatcher
{
public:
    OfflineBatcher(size_t max_batch, std::chrono::milliseconds wait, size_t workers)
        : max_batch_(max_batch), wait_(wait), workers_(workers) {}

    void run(JevModel &model, OfflineJob &job)
    {
        std::vector<OfflineJob *> batch;
        batch.reserve(max_batch_);
        std::unique_lock<std::mutex> lock(mutex_);
        job.queued = Clock::now();
        pending_.push_back(&job);
        changed_.notify_all();
        const auto deadline = job.queued + wait_;
        while (!job.dispatched) {
            if (active_ == workers_) {
                changed_.wait(lock);
                continue;
            }
            batch.clear();
            for (auto *candidate : pending_) {
                if (compatible(job, *candidate)) batch.push_back(candidate);
                if (batch.size() == max_batch_) break;
            }
            if (batch.front() == &job && (batch.size() == max_batch_ || Clock::now() >= deadline)) {
                for (auto *item : batch) item->dispatched = true;
                pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                              [](const OfflineJob *item) { return item->dispatched; }),
                               pending_.end());
                ++active_;
                lock.unlock();
                changed_.notify_all();
                execute(model, batch);
                lock.lock();
                --active_;
                for (auto *item : batch) item->done = true;
                changed_.notify_all();
                break;
            }
            if (batch.front() != &job) {
                changed_.wait(lock);
            } else {
                changed_.wait_until(lock, deadline);
            }
        }
        changed_.wait(lock, [&job] { return job.done; });
        if (job.error) std::rethrow_exception(job.error);
    }

private:
    static bool compatible(const OfflineJob &a, const OfflineJob &b)
    {
        return a.head == b.head && a.input.tokens.size() == b.input.tokens.size() &&
               std::equal(a.input.clips.begin(), a.input.clips.end(),
                          b.input.clips.begin(), b.input.clips.end(),
                          [](const JevAudioFeatures &x, const JevAudioFeatures &y) { return x.frames == y.frames; });
    }

    static void execute(JevModel &model, const std::vector<OfflineJob *> &batch)
    {
        try {
            if (batch.size() == 1) {
                const auto batch_wait = elapsed_ms(batch.front()->queued);
                run_offline(model, *batch.front());
                batch.front()->timing.model_wait_ms += batch_wait;
                return;
            }
            std::vector<JevOfflineInput *> inputs;
            inputs.reserve(batch.size());
            for (auto *job : batch) inputs.push_back(&job->input);
            auto lock = model.lock_inference();
            const auto encoder_start = Clock::now();
            model.encode_offline_batch(lock.worker(), inputs);
            const auto decoder_start = Clock::now();
            const auto logits = model.decode_offline_batch(lock.worker(), inputs, batch.front()->head);
            const auto finished = Clock::now();
            const auto stride = logits.size() / batch.size();
            for (size_t i = 0; i < batch.size(); ++i) {
                auto &job = *batch[i];
                job.logits.assign(logits.begin() + i * stride, logits.begin() + (i + 1) * stride);
                job.timing.model_wait_ms = std::chrono::duration<double, std::milli>(encoder_start - job.queued).count();
                job.timing.encoder_ms = std::chrono::duration<double, std::milli>(decoder_start - encoder_start).count();
                job.timing.decoder_ms = std::chrono::duration<double, std::milli>(finished - decoder_start).count();
                job.timing.batch_size = batch.size();
            }
        } catch (...) {
            const auto error = std::current_exception();
            for (auto *job : batch) job->error = error;
        }
    }

    size_t max_batch_;
    std::chrono::milliseconds wait_;
    size_t workers_;
    size_t active_ = 0;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<OfflineJob *> pending_;
};

void append(std::vector<int32_t> &tokens, const std::vector<int32_t> &suffix)
{
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
}

bool nonempty(const std::string &text)
{
    return text.find_first_not_of(" \t\r\n\f\v") != std::string::npos;
}

Value field(const Value &request, const char *name, const char *alias)
{
    if (request.contains(name) && request.contains(alias) &&
        request[name].dump() != request[alias].dump()) {
        throw std::invalid_argument(std::string("Conflicting request fields ") + name + " and " + alias);
    }
    return request.contains(name) ? request[name] : request[alias];
}

} // namespace

JevRequest parse_jev_request(const Value &data, size_t audio_count, bool online)
{
    if (audio_count == 0 || audio_count > (online ? 1 : 2)) {
        throw std::invalid_argument("Invalid Jev audio count");
    }
    if (!data.is_object()) throw std::invalid_argument("Expected a JSON request object");
    const std::set<std::string> allowed{"task", "type", "question", "instructions", "criteria", "range",
        "question_id", "audio_roles", "score_values", "streaming", "pad_final_chunk"};
    for (const auto &entry : data.members()) {
        if (!allowed.count(entry.first)) throw std::invalid_argument("Unknown request field " + entry.first);
    }
    if ((data.contains("streaming") &&
         (!data["streaming"].is_bool() || data["streaming"].as_bool() != online)) ||
        (data.contains("pad_final_chunk") &&
         (!data["pad_final_chunk"].is_bool() || (!online && data["pad_final_chunk"].as_bool())))) {
        throw std::invalid_argument("Request streaming or padding settings do not match the executable");
    }

    JevRequest result{};
    result.pad_final = data["pad_final_chunk"].as_bool();
    result.task = field(data, "task", "type").as_string();
    result.question_id = data.contains("question_id") ? data["question_id"].as_string() : "q1";
    const auto question = field(data, "question", "instructions").as_string();
    if (!nonempty(result.question_id) || !nonempty(question)) {
        throw std::invalid_argument("question and question_id must be nonempty strings");
    }

    Value criteria = field(data, "criteria", "range");
    if (result.task == "choice") {
        result.head = JevHead::Choice;
        if (criteria.is_array()) {
            auto options = Value::object();
            for (const auto &item : criteria.items()) {
                const auto label = item.as_string();
                if (!nonempty(label) || options.contains(label)) {
                    throw std::invalid_argument("Choice labels must be distinct nonempty strings");
                }
                options[label] = label;
            }
            criteria = std::move(options);
        }
        if (!criteria.is_object() || criteria.members().size() < 2 || criteria.members().size() > 64) {
            throw std::invalid_argument("Choice requires 2 to 64 options");
        }
        for (const auto &entry : criteria.members()) {
            if (!nonempty(entry.first) || (!entry.second.is_null() && !nonempty(entry.second.as_string()))) {
                throw std::invalid_argument("Choice options require a name and a description or null");
            }
            result.labels.push_back(entry.first);
        }
    } else if (result.task == "noul") {
        result.head = JevHead::Noul;
        const auto &items = criteria.items();
        const bool numeric = items.size() == 2 && items[0].is_number() && items[1].is_number() &&
                             items[0].as_number() == 0 && items[1].as_number() == 1;
        if (numeric || (!data.contains("criteria") && !data.contains("range"))) {
            criteria = Value::object();
            criteria["true"] = online ? "The proposition is supported by the audio."
                                       : "The proposition in the question is true.";
            criteria["false"] = online ? "The proposition is not supported by the audio."
                                        : "The proposition in the question is false.";
        } else if (!criteria.is_object() || criteria.members().size() != 2 ||
                   !nonempty(criteria["true"].as_string()) || !nonempty(criteria["false"].as_string())) {
            throw std::invalid_argument("Noul criteria require [0,1] or true and false descriptions");
        }
    } else if (result.task == "score") {
        result.head = JevHead::Score;
        if (!criteria.is_array() || criteria.items().size() < 2 || criteria.items().size() > 10) {
            throw std::invalid_argument("Score requires 2 to 10 ordered levels");
        }
        std::set<std::string> distinct;
        for (const auto &item : criteria.items()) {
            const auto label = item.as_string();
            if (!nonempty(label) || !distinct.insert(label).second) {
                throw std::invalid_argument("Score levels must be distinct nonempty strings");
            }
            result.labels.push_back(label);
        }
        if (online) {
            criteria = Value::object();
            for (size_t i = 0; i < result.labels.size(); ++i) criteria[std::to_string(i)] = result.labels[i];
        }
    } else {
        throw std::invalid_argument("task must be choice, noul, or score");
    }

    if (data.contains("score_values")) {
        const auto &values = data["score_values"].items();
        if (result.head != JevHead::Score || values.size() != result.labels.size()) {
            throw std::invalid_argument("score_values requires one value per score level");
        }
        double previous = -std::numeric_limits<double>::infinity();
        for (const auto &item : values) {
            const auto value = item.as_number();
            if (!item.is_number() || !std::isfinite(value) || value <= previous) {
                throw std::invalid_argument("score_values must be finite and strictly increasing");
            }
            result.score_values.push_back(value);
            previous = value;
        }
    }

    const auto &roles = data["audio_roles"];
    if (!roles.is_null() && (!roles.is_array() || roles.items().size() != audio_count)) {
        throw std::invalid_argument("audio_roles must match the audio count");
    }
    auto descriptors = Value::array();
    for (size_t i = 0; i < audio_count; ++i) {
        const auto role = roles.is_null() ? "input" : roles.items()[i].as_string();
        if (role != "input" && role != "reference" && role != "comparison") {
            throw std::invalid_argument("Audio roles must be input, reference, or comparison");
        }
        auto descriptor = Value::object();
        descriptor["id"] = "audio_" + std::to_string(i);
        descriptor["role"] = role;
        descriptors.push_back(std::move(descriptor));
    }
    auto payload = Value::object();
    payload["state"]["audio"] = std::move(descriptors);
    payload["model"] = "qwen-audio-jev";
    auto &entry = payload["questions"][result.question_id];
    entry["type"] = result.task;
    entry["instructions"] = question;
    entry["criteria"] = std::move(criteria);
    const auto json = payload.dump();
    for (const char *marker : {"<decide>", "<decide_streaming>", "<|im_start|>", "<|im_end|>"}) {
        if (json.find(marker) != std::string::npos) throw std::invalid_argument("Reserved Jev token in the request");
    }
    result.prompt = "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n" +
                    json + "<|im_end|>\n<|im_start|>user\n" + (online ? audio_start : "");
    return result;
}

static Value response(const JevRequest &request, const std::vector<float> &logits, size_t &winner)
{
    if (!std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Non-finite Jev decision logits");
    }
    auto result = Value::object();
    result["model"] = "qwen-audio-3.1-jev-tiny";
    auto &answer = result["answers"][request.question_id];
    answer["type"] = request.task;
    if (request.head == JevHead::Noul) {
        answer["noul"] = 1.0 / (1.0 + std::exp(-double(logits.front())));
        return result;
    }

    const auto n = request.labels.size();
    winner = std::max_element(logits.begin(), logits.begin() + n) - logits.begin();
    std::vector<double> probabilities(n);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        probabilities[i] = std::exp(double(logits[i]) - logits[winner]);
        sum += probabilities[i];
    }
    auto distribution = Value::object();
    auto legend = Value::object();
    auto scale = Value::object();
    double score = 0, mapped = 0;
    for (size_t i = 0; i < n; ++i) {
        const double probability = probabilities[i] / sum;
        const auto level = std::to_string(i);
        distribution[request.head == JevHead::Choice ? request.labels[i] : level] = probability;
        legend[level] = request.labels[i];
        score += i * probability;
        if (!request.score_values.empty()) {
            scale[level] = request.score_values[i];
            mapped += request.score_values[i] * probability;
        }
    }
    if (request.head == JevHead::Choice) {
        answer["choice"] = request.labels[winner];
    } else {
        answer["score"] = score;
        answer["legend"] = std::move(legend);
        if (!request.score_values.empty()) {
            if (!std::isfinite(mapped)) throw std::runtime_error("Mapped Jev score is not finite");
            answer["mapped_score"] = mapped;
            answer["score_mapping"]["values"] = std::move(scale);
            answer["score_mapping"]["formula"] = "mapped_score = sum(probabilities[i] * values[i])";
        }
    }
    answer["probabilities"] = std::move(distribution);
    return result;
}

static rsjson::Value classify_jev_request(JevModel &model, const JevRequest &request,
                                         const std::vector<std::vector<float>> &clips, OfflineBatcher *batcher)
{
    const auto start = Clock::now();
    OfflineJob job{};
    job.head = request.head;
    auto &tokens = job.input.tokens;
    auto &spans = job.input.spans;
    tokens = model.tokenize(request.prompt);
    append(tokens, model.tokenize(audio_start));
    size_t samples = 0;
    for (const auto &clip : clips) {
        const size_t count = model.audio_token_count(clip.size());
        if (tokens.size() > JevModel::max_tokens || count > JevModel::max_tokens - tokens.size()) {
            throw std::invalid_argument("Jev context exceeds 2048 tokens");
        }
        spans.push_back({tokens.size(), {}});
        samples += clip.size();
        tokens.resize(tokens.size() + count, 0);
        append(tokens, model.tokenize(std::string(audio_end) +
                                     (spans.size() < clips.size() ? audio_start : "<decide>")));
    }
    if (tokens.size() > JevModel::max_tokens) throw std::invalid_argument("Jev context exceeds 2048 tokens");

    auto &timing = job.timing;
    const auto frontend_start = Clock::now();
    auto &features = job.input.clips;
    features.reserve(clips.size());
    for (const auto &clip : clips) {
        features.push_back(model.prepare_audio(clip, timing.frontend_wait_ms));
    }
    timing.frontend_ms = elapsed_ms(frontend_start) - timing.frontend_wait_ms;

    if (batcher) batcher->run(model, job);
    else run_offline(model, job);
    size_t winner = 0;
    auto result = response(request, job.logits, winner);
    auto measured = metrics(samples, elapsed_ms(start) - timing.wait_ms());
    timing.report(measured);
    result["metrics"] = std::move(measured);
    return result;
}

rsjson::Value classify_jev(JevModel &model, const JevRequest &request,
                           const std::vector<std::vector<float>> &clips)
{
    return classify_jev_request(model, request, clips, nullptr);
}

JevStream::JevStream(JevModel &model, JevRequest request)
    : model_(model), request_(std::move(request)), tokens_(model.tokenize(request_.prompt)),
      chunk_(JevModel::chunk_samples)
{
    if (tokens_.size() + 2 > JevModel::max_tokens) {
        throw std::invalid_argument("Jev streaming prompt exceeds the 2048-token context");
    }
    marker_ = model_.tokenize("<decide_streaming>").front();
    limit_ = (JevModel::max_tokens - tokens_.size()) / 2;
    auto lock = model_.lock_inference(true);
    sequence_ = model_.new_sequence();
}

rsjson::Value JevStream::step(size_t valid)
{
    const auto start = Clock::now();
    const size_t padding = chunk_.size() - valid;
    std::fill(chunk_.begin() + valid, chunk_.end(), 0.0f);
    const size_t offset = tokens_.size();
    tokens_.push_back(0);
    tokens_.push_back(marker_);
    try {
        StageTiming stages;
        const auto frontend_start = Clock::now();
        const auto features = model_.prepare_stream_audio(chunk_, stages.frontend_wait_ms);
        stages.frontend_ms = elapsed_ms(frontend_start) - stages.frontend_wait_ms;
        std::vector<float> logits;
        {
            const auto wait_start = Clock::now();
            auto lock = model_.lock_inference(true);
            stages.model_wait_ms = elapsed_ms(wait_start);
            const auto encoder_start = Clock::now();
            const std::vector<JevAudioSpan> audio{{offset, model_.encode_prepared_audio(features)}};
            stages.encoder_ms = elapsed_ms(encoder_start);
            const auto decoder_start = Clock::now();
            logits = model_.decode(*sequence_, tokens_, audio, request_.head);
            stages.decoder_ms = elapsed_ms(decoder_start);
        }
        const double step_ms = elapsed_ms(start) - stages.wait_ms();
        tokens_.clear();
        used_ = 0;
        samples_ += valid;
        total_ms_ += step_ms;
        if (!steps_) first_ms_ = step_ms;
        size_t winner = 0;
        auto event = Value::object();
        event["step"] = ++steps_;
        event["end_sample"] = samples_;
        event["time_seconds"] = double(samples_) / JevModel::sample_rate;
        event["response"] = response(request_, logits, winner);
        if (request_.head == JevHead::Score) event["score_level"] = winner;
        if (padding) event["padded_samples"] = padding;
        auto timing = metrics(samples_, total_ms_);
        timing["chunk_ms"] = step_ms;
        timing["chunk_rtf"] = step_ms * JevModel::sample_rate / (1000 * valid);
        timing["first_result_ms"] = first_ms_;
        stages.report(timing);
        event["metrics"] = std::move(timing);
        return event;
    } catch (...) {
        closed_ = true;
        throw;
    }
}

rsjson::Value JevStream::push(const float *samples, size_t count)
{
    if (closed_) throw std::invalid_argument("Jev stream is closed");
    if (count > remaining_samples()) {
        throw std::invalid_argument("Jev streaming context exceeds 2048 tokens");
    }
    if (count && (!samples || !std::all_of(samples, samples + count, [](float value) {
            return std::isfinite(value);
        }))) {
        throw std::invalid_argument("Expected finite mono float32 PCM");
    }
    auto result = Value::array();
    while (count) {
        const auto next = std::min(count, chunk_.size() - used_);
        std::copy_n(samples, next, chunk_.data() + used_);
        used_ += next;
        samples += next;
        count -= next;
        if (used_ == chunk_.size()) result.push_back(step(used_));
    }
    return result;
}

rsjson::Value JevStream::finish()
{
    if (closed_) throw std::invalid_argument("Jev stream is closed");
    if (used_ && !request_.pad_final) {
        throw std::invalid_argument("Partial 160 ms chunk. Set pad_final_chunk to process it");
    }
    if (!used_ && !steps_) throw std::invalid_argument("Jev stream has no audio");
    auto result = Value::array();
    if (used_) result.push_back(step(used_));
    closed_ = true;
    return result;
}

} // namespace rs

struct JevSharedModel
{
    JevSharedModel(const char *path, bool gpu, int threads, int frontend_workers, int cuda_workers,
                   int batch_size, int batch_wait_ms)
        : model(path, gpu ? "auto" : "cpu", threads, frontend_workers, cuda_workers)
    {
        if (batch_size > 1) {
            if (!model.uses_cuda()) throw std::invalid_argument("Jev offline batching requires a CUDA backend");
            batcher = std::make_unique<rs::OfflineBatcher>(batch_size, std::chrono::milliseconds(batch_wait_ms),
                                                        cuda_workers);
        }
    }
    rs::JevModel model;
    std::unique_ptr<rs::OfflineBatcher> batcher;
};

struct rs_jev_model_t
{
    std::shared_ptr<JevSharedModel> shared;
};

struct rs_jev_stream_t
{
    std::shared_ptr<JevSharedModel> shared;
    rs::JevStream stream;
    std::mutex mutex;
};

namespace {

template<typename T, typename Operation>
T jev_api(rs_error_info_t *error, rs_error_t fallback, Operation operation) noexcept
{
    if (error) {
        error->code = RS_OK;
        error->message[0] = '\0';
    }
    auto fail = [error](rs_error_t code, const char *message) {
        if (error) {
            error->code = code;
            std::snprintf(error->message, sizeof(error->message), "%s", message);
        }
    };
    try {
        return operation();
    } catch (const std::bad_alloc &) {
        fail(RS_ERR_OUT_OF_MEMORY, "Jev memory allocation failed");
    } catch (const std::invalid_argument &e) {
        fail(RS_ERR_INVALID_ARGS, e.what());
    } catch (const rsjson::Error &e) {
        fail(RS_ERR_INVALID_ARGS, e.what());
    } catch (const std::exception &e) {
        fail(fallback, e.what());
    } catch (...) {
        fail(fallback, "Unknown Jev error");
    }
    return nullptr;
}

char *copy_json(const rsjson::Value &result)
{
    const auto text = result.dump();
    auto output = std::make_unique<char[]>(text.size() + 1);
    std::memcpy(output.get(), text.c_str(), text.size() + 1);
    return output.release();
}

} // namespace

rs_jev_model_t *rs_jev_model_load(const char *path, int32_t threads, bool gpu, rs_error_info_t *error)
{
    return rs_jev_model_load_with_workers(path, threads, gpu, std::clamp<int32_t>(threads, 1, 4), 1, error);
}

rs_jev_model_t *rs_jev_model_load_with_workers(const char *path, int32_t threads, bool gpu,
                                             int32_t frontend_workers, int32_t cuda_workers,
                                             rs_error_info_t *error)
{
    return rs_jev_model_load_with_batch(path, threads, gpu, frontend_workers, cuda_workers, 1, 0, error);
}

rs_jev_model_t *rs_jev_model_load_with_batch(const char *path, int32_t threads, bool gpu,
                                           int32_t frontend_workers, int32_t cuda_workers,
                                           int32_t batch_size, int32_t batch_wait_ms,
                                           rs_error_info_t *error)
{
    return jev_api<rs_jev_model_t *>(error, RS_ERR_MODEL_LOAD_FAILED, [&] {
        if (!path || !*path || threads < 1) throw std::invalid_argument("Expected a model path and positive thread count");
        if (batch_size < 1 || batch_size > 8 || batch_wait_ms < 0 || (batch_size > 1 && !gpu)) {
            throw std::invalid_argument("Jev batch size must be 1 to 8, with nonnegative wait and CUDA for batching");
        }
        return new rs_jev_model_t{
            std::make_shared<JevSharedModel>(path, gpu, threads, frontend_workers, cuda_workers,
                                             batch_size, batch_wait_ms)};
    });
}

void rs_jev_model_free(rs_jev_model_t *model)
{
    delete model;
}

char *rs_jev_classify(rs_jev_model_t *model, const char *request,
                     const rs_jev_audio_t *audio, size_t count, rs_error_info_t *error)
{
    return jev_api<char *>(error, RS_ERR_INFERENCE_FAILED, [&] {
        if (!model || !request || !audio) throw std::invalid_argument("Missing Jev model, request, or audio");
        const auto options = rs::parse_jev_request(rsjson::parse(request), count, false);
        std::vector<std::vector<float>> clips;
        for (size_t i = 0; i < count; ++i) {
            if (!audio[i].samples || audio[i].count <= 200 ||
                audio[i].count > RS_JEV_SAMPLE_RATE * RS_JEV_CONTEXT_SECONDS) {
                throw std::invalid_argument("Invalid Jev audio length (expected 16 kHz PCM)");
            }
            clips.emplace_back(audio[i].samples, audio[i].samples + audio[i].count);
        }
        return copy_json(rs::classify_jev_request(model->shared->model, options, clips, model->shared->batcher.get()));
    });
}

rs_jev_stream_t *rs_jev_stream_start(rs_jev_model_t *model, const char *request, rs_error_info_t *error)
{
    return jev_api<rs_jev_stream_t *>(error, RS_ERR_INIT_FAILED, [&] {
        if (!model || !request) throw std::invalid_argument("Missing Jev model or request");
        auto options = rs::parse_jev_request(rsjson::parse(request), 1, true);
        return new rs_jev_stream_t{model->shared, {model->shared->model, std::move(options)}, {}};
    });
}

char *rs_jev_stream_push(rs_jev_stream_t *stream, const float *pcm, size_t count, rs_error_info_t *error)
{
    return jev_api<char *>(error, RS_ERR_INFERENCE_FAILED, [&] {
        if (!stream) throw std::invalid_argument("Missing Jev stream");
        std::lock_guard<std::mutex> lock(stream->mutex);
        return copy_json(stream->stream.push(pcm, count));
    });
}

char *rs_jev_stream_finish(rs_jev_stream_t *stream, rs_error_info_t *error)
{
    return jev_api<char *>(error, RS_ERR_INFERENCE_FAILED, [&] {
        if (!stream) throw std::invalid_argument("Missing Jev stream");
        std::lock_guard<std::mutex> lock(stream->mutex);
        return copy_json(stream->stream.finish());
    });
}

void rs_jev_stream_free(rs_jev_stream_t *stream)
{
    if (!stream) return;
    auto model = stream->shared;
    auto lock = model->model.lock_inference(true);
    delete stream;
}

void rs_jev_json_free(char *json)
{
    delete[] json;
}
