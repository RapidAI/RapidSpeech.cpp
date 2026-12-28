#pragma once

#include "core/rs_context.h"
#include "httplib.h"
#include "rapidspeech.h"
#include "rs_json.h"
#include "studio_assets.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace studio
{
namespace fs = std::filesystem;
using Json = rsjson::Value;
using Response = httplib::Response;

struct Audio
{
    std::vector<float> pcm;
    int rate = 0;
    int channels = 1;
    std::string backend;
    Json segments = Json::array();
    std::string transcript;
};

// One worker owns the music context. The server supplies its existing TTS
// scheduler and WAV encoder, so both API surfaces share the same voice model.
class StudioServer
{
    struct Job
    {
        Json info;
        std::string reference;
        bool cancelled = false;
    };
    struct Model
    {
        std::string path, arch;
    };
    using Speech = std::function<void(const Json &, const std::string &, Audio &)>;
    using Recognizer = std::function<std::string(const Json &, Audio &, int, int)>;
    std::function<Json()> asr_;
    Recognizer recognize_;
    using Encoder = std::function<std::string(const std::vector<float> &, int, int)>;
    fs::path root_;
    std::function<Json()> voice_;
    Speech synthesize_;
    Encoder encode_;
    std::map<std::string, Model> music_;
    Json models_ = Json::array();
    std::unique_ptr<rs_context_t, decltype(&rs_free)> ctx_{nullptr, rs_free};
    std::string loaded_;
    int threads_;
    bool gpu_;
    std::mutex mutex_, alignment_mutex_;
    std::map<std::string, Json> aligned_;
    std::condition_variable wake_;
    std::map<std::string, Job> jobs_;
    std::deque<std::string> queue_;
    bool stopping_ = false;
    std::thread worker_;

public:
    StudioServer(fs::path root, const std::vector<std::string> &paths, int threads, bool gpu,
                 std::function<Json()> voice, Speech speech, std::function<Json()> asr,
                 Recognizer recognize, Encoder encoder)
        : asr_(std::move(asr)), recognize_(std::move(recognize)), root_(std::move(root)),
          voice_(std::move(voice)), synthesize_(std::move(speech)),
          encode_(std::move(encoder)), threads_(threads), gpu_(gpu)
    {
        for (const auto &path : paths) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
                gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
            auto key = file ? gguf_find_key(file.get(), "general.architecture") : -1;
            if (key < 0 || gguf_get_kv_type(file.get(), key) != GGUF_TYPE_STRING)
                throw std::runtime_error("Invalid music GGUF: " + path);
            std::string arch = gguf_get_val_str(file.get(), key);
            if (arch != "ace-music-v1-flash" && arch != "yue2")
                throw std::runtime_error("Unsupported music model: " + arch);
            const auto name = fs::u8path(path).filename().u8string();
            if (!music_.emplace(name, Model{path, arch}).second)
                throw std::runtime_error("Duplicate music model name: " + name);
            Json model;
            model["name"] = name;
            model["arch"] = arch;
            models_.push_back(model);
        }
        fs::create_directories(root_);
        restore();
        worker_ = std::thread([this] { run(); });
    }

    ~StudioServer()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }

    void register_http(httplib::Server &http,
                       std::function<Json(const fs::path &, const std::string &)> align,
                       std::function<Json()> stream_model)
    {
        http.Get("/studio/?", [](const auto &, auto &res) {
            res.set_content(studio_assets::html, "text/html; charset=utf-8");
        });
        http.Get(R"(/studio/studio\.css)", [](const auto &, auto &res) {
            res.set_content(studio_assets::css, "text/css; charset=utf-8");
        });
        http.Get(R"(/studio/studio\.js)", [](const auto &, auto &res) {
            res.set_content(studio_assets::js, "text/javascript; charset=utf-8");
        });
        http.Get("/api/studio/models", [this, stream_model](const auto &, auto &res) {
            Json out;
            out["ttm"] = models_;
            out["tts"] = voice_();
            out["asr"] = asr_();
            out["stream"] = stream_model();
            reply(res, out);
        });
        http.Post("/api/studio/live", [this, stream_model](const auto &req, auto &res) {
            try {
                const Json model = stream_model();
                if (model.is_null()) return fail(res, 503, "Configure --asr-stream-model");
                const auto raw = req.get_file_value("params").content;
                const auto bytes = req.get_file_value("audio").content;
                if (raw.size() > 131072 || bytes.empty() || bytes.size() % 2 || bytes.size() > 16000 * 2 * 1800)
                    return fail(res, 400, "Invalid streaming recording");
                const Json input = rsjson::parse(raw);
                const auto title = input["title"].as_string();
                const auto text = input["text"].as_string();
                if (text.empty() || text.size() > 65536 || title.size() > 256 ||
                    input["model"].as_string() != model["name"].as_string())
                    return fail(res, 400, "Invalid live transcript or changed model");
                Audio audio;
                audio.rate = 16000;
                audio.backend = "X-ASR";
                audio.transcript = text;
                audio.pcm = decode_pcm(bytes);
                Json segment;
                segment["start"] = 0;
                segment["end"] = double(audio.pcm.size()) / audio.rate;
                segment["text"] = text;
                audio.segments.push_back(segment);
                Json params;
                params["title"] = title.empty() ? "流式识别" : title;
                params["type"] = "asr";
                params["stream"] = true;
                params["model"] = model["name"];
                params["arch"] = model["arch"];
                params["rate"] = audio.rate;
                std::unique_lock<std::mutex> lock(mutex_);
                auto &job = new_job(std::move(params), "saving");
                lock.unlock();
                try {
                    save(job, audio, 0);
                } catch (const std::exception &error) {
                    lock.lock();
                    job.info["status"] = "failed";
                    job.info["error"] = error.what();
                    return fail(res, 500, error.what());
                }
                lock.lock();
                reply(res, job.info, 201);
            } catch (const std::exception &error) {
                fail(res, 400, error.what());
            }
        });
        auto enqueue = [this](const auto &req, auto &res) {
            try {
                submit(req, res);
            } catch (const std::exception &error) {
                fail(res, 400, error.what());
            }
        };
        http.Post("/api/(ttm|tts)/generate", enqueue);
        http.Post("/api/(asr)/transcribe", enqueue);
        http.Get("/api/studio/library", [this](const auto &, auto &res) {
            Json items = Json::array();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = jobs_.rbegin(); it != jobs_.rend(); ++it) items.push_back(it->second.info);
            }
            reply(res, items);
        });
        http.Get("/api/studio/jobs/([0-9]+)", [this](const auto &req, auto &res) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = jobs_.find(req.matches[1].str());
            if (it == jobs_.end()) return fail(res, 404, "Unknown job");
            reply(res, it->second.info);
        });
        http.Post("/api/studio/jobs/([0-9]+)/cancel", [this](const auto &req, auto &res) {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto id = req.matches[1].str();
            auto it = jobs_.find(id);
            if (it == jobs_.end()) return fail(res, 404, "Unknown job");
            auto &job = it->second;
            const auto status = job.info["status"].as_string();
            if (status == "queued") {
                queue_.erase(std::find(queue_.begin(), queue_.end(), id));
                job.info["status"] = "cancelled";
                std::string{}.swap(job.reference);
            } else if (status == "running") {
                job.info["status"] = "cancelling";
            } else {
                return fail(res, 409, "Job is no longer cancellable");
            }
            job.cancelled = true;
            reply(res, job.info);
        });
        http.Get("/api/studio/lyrics/([0-9]+)", [this, align](const auto &req, auto &res) {
            const auto id = req.matches[1].str();
            std::string lyrics;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                const auto it = jobs_.find(id);
                if (it == jobs_.end() || it->second.info["status"].as_string() != "done")
                    return fail(res, 404, "Unknown song");
                const auto &info = it->second.info;
                lyrics = info["params"]["lyrics"].as_string();
                if (lyrics.empty() || info["duration"].as_number() > 600)
                    return reply(res, Json::array());
            }
            // Never block the player or library lock on inference.
            std::lock_guard<std::mutex> lock(alignment_mutex_);
            auto &cached = aligned_[id];
            if (cached.is_null()) cached = align(root_ / (id + ".wav"), lyrics);
            reply(res, cached);
        });
        http.Get("/api/studio/audio/([0-9]+)", [this](const auto &req, auto &res) {
            const auto id = req.matches[1].str();
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = jobs_.find(id);
            if (it == jobs_.end() || it->second.info["status"].as_string() != "done")
                return fail(res, 404, "Audio not ready");
            // This httplib version validates Range before opening set_file_content.
            // Supply a known length now and stream only the requested slice.
            auto file = std::make_shared<std::ifstream>(root_ / (id + ".wav"), std::ios::binary | std::ios::ate);
            if (!*file || file->tellg() <= 0) return fail(res, 404, "Audio not found");
            res.set_header("Accept-Ranges", "bytes");
            res.set_content_provider(size_t(file->tellg()), "audio/wav",
                [file](size_t offset, size_t length, httplib::DataSink &sink) {
                    std::array<char, 65536> buffer;
                    file->seekg(static_cast<std::streamoff>(offset));
                    const auto n = std::min(length, buffer.size());
                    return file->read(buffer.data(), n) && sink.write(buffer.data(), n);
                });
        });
    }

private:
    static void reply(Response &res, const Json &data, int status = 200)
    {
        res.status = status;
        res.set_header("Cache-Control", "no-store");
        res.set_content(data.dump(), "application/json");
    }

    static void fail(Response &res, int status, const std::string &message)
    {
        Json error;
        error["error"]["message"] = message;
        reply(res, error, status);
    }

    // SenseVoice prefixes language, emotion, event and ITN metadata.
    static std::string speech_text(const std::string &value)
    {
        size_t start = 0;
        while (value.compare(start, 2, "<|") == 0) {
            const auto end = value.find("|>", start + 2);
            if (end == std::string::npos || end - start > 64) break;
            start = end + 2;
        }
        return value.substr(start);
    }

    void restore()
    {
        for (const auto &entry : fs::directory_iterator(root_)) {
            const auto id = entry.path().stem().string();
            if (entry.path().extension() != ".json" || id.empty() ||
                id.find_first_not_of("0123456789") != std::string::npos) continue;
            try {
                if (entry.file_size() > 1048576 || !fs::is_regular_file(root_ / (id + ".wav"))) continue;
                std::ifstream input(entry.path(), std::ios::binary);
                Json info = rsjson::parse(std::string(std::istreambuf_iterator<char>(input), {}));
                if (info["params"]["type"].as_string() == "asr" &&
                    info["params"]["arch"].as_string() == "SenseVoiceSmall") {
                    std::string text;
                    for (auto &part : info["segments"].items()) {
                        const auto line = speech_text(part["text"].as_string());
                        part["text"] = line;
                        if (!text.empty()) text += "\n";
                        text += line;
                    }
                    info["text"] = text;
                }
                if (info["id"].as_string() == id && info["status"].as_string() == "done" &&
                    info["params"].is_object()) jobs_[id].info = std::move(info);
            } catch (const std::exception &) {
                // Ignore incomplete metadata from an interrupted save.
            }
        }
    }

    void submit(const httplib::Request &req, Response &res)
    {
        const bool multipart = req.is_multipart_form_data();
        auto body = multipart ? req.get_file_value("params").content : req.body;
        const bool asr = req.path == "/api/asr/transcribe";
        auto ref = multipart ? req.get_file_value(asr ? "audio" : "reference").content : std::string();
        if (body.size() > 65536 || (!asr && ref.size() > 30 * 24000 * 2) || ref.size() % 2)
            return fail(res, 400, "Invalid metadata or PCM16 audio size");
        const Json input = rsjson::parse(body);
        if (!input.is_object()) return fail(res, 400, "Expected an object");
        Json params;
        auto field = [&](const char *key, size_t limit, const std::string &fallback = "") {
            auto value = input[key].as_string(fallback);
            if (value.size() > limit || value.find('\0') != std::string::npos)
                throw std::invalid_argument(std::string("Invalid ") + key);
            params[key] = value;
            return value.find_first_not_of(" \r\t\n") != std::string::npos;
        };
        auto number = [&](const char *key, int low, int high, int fallback) {
            double value = input[key].as_number(fallback);
            if ((input.contains(key) && !input[key].is_number()) || !std::isfinite(value) ||
                value < low || value > high || value != std::floor(value))
                throw std::invalid_argument(std::string("Invalid ") + key);
            params[key] = int(value);
        };
        const auto type = req.matches[1].str();
        params["type"] = type;
        field("title", 256);
        if (!asr) {
            number("seed", 0, 2147483647, 42);
            params["normalize"] = input["normalize"].as_bool(true);
        }
        if (asr) {
            const Json model = asr_();
            if (model.is_null()) return fail(res, 503, "Configure --asr-model");
            const int rate = model["rate"].as_int();
            if (input["model"].as_string(model["name"].as_string()) != model["name"].as_string() ||
                input["rate"].as_number() != rate)
                return fail(res, 409, "Check model and sample rate");
            if (rate <= 0 || ref.empty() || ref.size() > size_t(rate) * 2 * 1800)
                return fail(res, 400, "Expected mono PCM16 audio up to 30 minutes");
            params["model"] = model["name"];
            params["arch"] = model["arch"];
            params["rate"] = rate;
            if (params["title"].as_string().empty()) params["title"] = "语音转录";
        } else if (type == "ttm") {
            if (music_.empty()) return fail(res, 503, "Configure --ttm-model");
            auto name = input["model"].as_string(models_.items().front()["name"].as_string());
            auto it = music_.find(name);
            if (it == music_.end()) return fail(res, 400, "Unknown music model");
            params["model"] = name;
            params["arch"] = it->second.arch;
            bool style = field("style", 8192);
            bool lyrics = field("lyrics", 16384);
            if (!style && !lyrics) return fail(res, 400, "Enter a style or lyrics");
            number("max_tokens", 2, 15000, 750);
            number("ode_steps", 1, 128, 16);
        } else {
            const Json model = voice_();
            if (model.is_null()) return fail(res, 503, "Configure --tts-model");
            if (input["model"].as_string(model["name"].as_string()) != model["name"].as_string())
                return fail(res, 409, "TTS model changed. Refresh the Studio.");
            params["model"] = model["name"];
            params["arch"] = model["arch"];
            if (model.contains("pack")) params["pack"] = model["pack"];
            if (!field("input", 8192)) return fail(res, 400, "Enter speech text");
            field("voice", 1024, "female");
            field("language", 64, "Chinese");
            number("n_steps", 1, 128, model["arch"].as_string() == "voxcpm2" ? 8 : 32);
            if (!ref.empty()) {
                if (model["arch"].as_string() != "OmniVoice" || ref.size() < 48000)
                    return fail(res, 400, "Use OmniVoice with a 1–30 second reference");
                params["reference"] = true;
                field("ref_text", 4096);
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.size() >= 16) return fail(res, 429, "Studio queue full");
        if (asr) {
            size_t pending = ref.size();
            for (const auto &queued : queue_) pending += jobs_.at(queued).reference.size();
            if (pending > 128 * 1024 * 1024) return fail(res, 429, "Audio queue full");
        }
        auto &job = new_job(std::move(params), "queued");
        job.reference = std::move(ref);
        queue_.push_back(job.info["id"].as_string());
        wake_.notify_one();
        reply(res, job.info, 202);
    }

    // Caller holds mutex_ while reserving an ID in the shared library.
    Job &new_job(Json params, const char *status)
    {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
        std::string id;
        do {
            id = std::to_string(stamp++);
        } while (jobs_.count(id) || fs::exists(root_ / (id + ".wav")) || fs::exists(root_ / (id + ".json")));
        auto &job = jobs_[id];
        job.info["params"] = std::move(params);
        job.info["created"] = int64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
        job.info["status"] = status;
        job.info["id"] = id;
        return job;
    }

    void progress(Job &job, const char *stage, int step = 0, int total = 0)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (job.cancelled || stopping_) throw std::runtime_error("Cancelled");
        job.info["stage"] = stage;
        job.info["step"] = step;
        job.info["total"] = total;
    }

    void compose(Job &job, const Json &p, Audio &audio)
    {
        const std::string name = p["model"].as_string();
        if (!ctx_ || loaded_ != name) {
            ctx_.reset();
            auto init = rs_default_params();
            init.model_path = music_.at(name).path.c_str();
            init.task_type = RS_TASK_T2M;
            init.n_threads = threads_;
            init.use_gpu = gpu_;
            ctx_.reset(rs_init_from_file(init));
            if (!ctx_) throw std::runtime_error(rs_get_last_error().message);
            loaded_ = name;
        }
        auto *ctx = ctx_.get();
        rs_reset(ctx);
        auto params = rs_default_music_params();
        params.seed = p["seed"].as_int();
        params.max_tokens = p["max_tokens"].as_int();
        params.ode_steps = p["ode_steps"].as_int();
        if (rs_set_music_params(ctx, &params) != RS_OK ||
            rs_push_music_input(ctx, p["style"].as_string().c_str(), p["lyrics"].as_string().c_str()) != RS_OK)
            throw std::runtime_error(rs_get_last_error().message);
        progress(job, "composing");
        ctx->processor->set_music_progress([this, &job](const char *stage, int step, int total) {
            progress(job, stage, step, total);
        });
        auto result = rs_generate_music(ctx);
        ctx->processor->set_music_progress({});
        if (result != RS_OK) throw std::runtime_error(rs_get_last_error().message);
        const auto meta = rs_get_model_meta(ctx);
        audio.rate = meta.audio_sample_rate;
        audio.channels = meta.audio_channels;
        audio.backend = rs_get_backend_name(ctx);
        float *samples = nullptr;
        int n = rs_get_audio_output(ctx, &samples);
        if (n > 0 && samples) audio.pcm.assign(samples, samples + n);
        rs_reset(ctx);
    }

    static std::vector<float> decode_pcm(const std::string &bytes)
    {
        const int n = int(bytes.size() / 2);
        std::vector<float> pcm(n);
        for (int i = 0; i < n; ++i) {
            const auto lo = static_cast<unsigned char>(bytes[2 * i]);
            const auto hi = static_cast<unsigned char>(bytes[2 * i + 1]);
            pcm[i] = static_cast<int16_t>(lo | (hi << 8)) / 32768.0f;
        }
        return pcm;
    }

    void transcribe(Job &job, const Json &params, const std::string &bytes, Audio &audio)
    {
        audio.rate = params["rate"].as_int();
        audio.pcm = decode_pcm(bytes);
        const int n = int(audio.pcm.size());
        // Prefer a low-energy 80 ms interval near each subtitle boundary.
        // Retain every sample and derive times from the exact chunk offsets.
        const int frame = std::max(1, audio.rate / 25);
        for (int start = 0; start < n;) {
            progress(job, "transcribing", start / audio.rate, (n + audio.rate - 1) / audio.rate);
            int end = n;
            if (n - start > 12 * audio.rate) {
                double best = std::numeric_limits<double>::max();
                for (int i = start + 6 * audio.rate; i + frame <= start + 11 * audio.rate; i += frame) {
                    double power = 0;
                    for (int j = i - frame; j < i + frame; ++j)
                        power += audio.pcm[j] * audio.pcm[j];
                    if (power <= best) {
                        best = power;
                        end = i;
                    }
                }
            }
            auto text = recognize_(params, audio, start, end - start);
            if (params["arch"].as_string() == "SenseVoiceSmall") text = speech_text(text);
            if (text.find_first_not_of(" \t\r\n") != std::string::npos) {
                Json segment;
                segment["start"] = double(start) / audio.rate;
                segment["end"] = double(end) / audio.rate;
                segment["text"] = text;
                audio.segments.push_back(segment);
                if (!audio.transcript.empty()) audio.transcript += "\n";
                audio.transcript += text;
            }
            start = end;
        }
        if (audio.transcript.empty()) throw std::runtime_error("未识别到语音");
    }

    static void write_file(const fs::path &path, const std::string &bytes)
    {
        std::ofstream file(path, std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        file.close();
        if (!file) throw std::runtime_error("Cannot write Studio output");
    }

    void save(Job &job, Audio &audio, double elapsed)
    {
        Json info;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (job.cancelled || stopping_) throw std::runtime_error("Cancelled");
            job.info["status"] = "saving";
            info = job.info;
        }
        auto &pcm = audio.pcm;
        if (pcm.empty() || audio.rate <= 0 || audio.channels < 1 || pcm.size() % audio.channels)
            throw std::runtime_error("Invalid audio output");
        std::array<float, 320> bins{};
        float peak = 0;
        for (size_t i = 0; i < pcm.size(); ++i) {
            if (!std::isfinite(pcm[i])) throw std::runtime_error("Non-finite audio");
            auto &bin = bins[i * bins.size() / pcm.size()];
            bin = std::max(bin, std::abs(pcm[i]));
            peak = std::max(peak, bin);
        }
        if (peak == 0) throw std::runtime_error("Silent audio output");
        for (auto value : bins) info["peaks"].push_back(int(std::round(255 * value / peak)));
        if (info["params"]["normalize"].as_bool()) {
            for (auto &sample : pcm) sample *= 0.95f / peak;
        }
        if (!audio.transcript.empty()) {
            info["text"] = audio.transcript;
            info["segments"] = std::move(audio.segments);
        }
        info["rate"] = audio.rate;
        info["channels"] = audio.channels;
        info["duration"] = double(pcm.size()) / audio.rate / audio.channels;
        info["elapsed"] = elapsed;
        info["backend"] = audio.backend;
        info["status"] = "done";
        auto id = info["id"].as_string();
        write_file(root_ / (id + ".wav"), encode_(pcm, audio.rate, audio.channels));
        write_file(root_ / (id + ".json"), info.dump());
        std::lock_guard<std::mutex> lock(mutex_);
        job.info = std::move(info);
    }

    void run()
    {
        while (true) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (stopping_) return;
            Job &job = jobs_.at(queue_.front());
            queue_.pop_front();
            job.info["status"] = "running";
            const Json params = job.info["params"];
            auto reference = std::move(job.reference);
            lock.unlock();
            try {
                const auto start = std::chrono::steady_clock::now();
                Audio audio;
                if (params["type"].as_string() == "ttm") {
                    progress(job, "loading");
                    compose(job, params, audio);
                } else if (params["type"].as_string() == "asr") {
                    transcribe(job, params, reference, audio);
                } else {
                    progress(job, "speaking");
                    synthesize_(params, reference, audio);
                }
                save(job, audio, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            } catch (const std::exception &error) {
                lock.lock();
                job.info["status"] = job.cancelled ? "cancelled" : "failed";
                if (!job.cancelled) job.info["error"] = error.what();
            }
        }
    }
};
} // namespace studio
