#pragma once

#include "httplib.h"
#include "rapidspeech.h"
#include "rs_json.h"
#include "rs_ws.h"

#include <atomic>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class JevServer
{
public:
    JevServer(const std::string &path, int threads, bool gpu, int frontend_workers, int cuda_workers,
              int batch_size, int batch_wait_ms)
        : model_(rs_jev_model_load_with_batch(path.c_str(), threads, gpu, frontend_workers, cuda_workers,
                                             batch_size, batch_wait_ms, &load_error_), rs_jev_model_free)
    {
        if (!model_) throw std::runtime_error(load_error_.message);
    }

    void register_http(httplib::Server &http, int ws_port, const std::string &web_root)
    {
        http.Get("/v1/audio/jev", [ws_port](const auto &, auto &res) {
            auto info = rsjson::Value::object();
            info["model"] = "qwen-audio-3.1-jev-tiny";
            info["sample_rate"] = RS_JEV_SAMPLE_RATE;
            info["chunk_samples"] = RS_JEV_CHUNK_SAMPLES;
            info["ws_port"] = ws_port;
            info["ws_path"] = "/audio/jev/stream";
            res.set_content(info.dump(), "application/json");
        });
        http.Post("/v1/audio/jev", [this](const auto &req, auto &res) { classify(req, res); });
        if (!web_root.empty()) {
            http.Get("/jev", [](const auto &, auto &res) { res.set_redirect("/jev/"); });
            // Let the redirect handle /jev before the browser resolves relative URLs.
            http.set_mount_point("/jev/", web_root);
        }
    }

    void register_ws(rsws::Server &ws)
    {
        ws.route("/audio/jev/stream", [this](rsws::Conn &conn) { stream(conn); });
    }

    static std::string find_web_root(const char *argv0)
    {
        namespace fs = std::filesystem;
        const auto executable_dir = fs::absolute(fs::u8path(argv0)).parent_path();
        for (const auto &root : {executable_dir / "jev-web",
                                executable_dir / "../share/rapidspeech/jev",
                                executable_dir / "../server/jev",
                                fs::path("examples/server/jev")}) {
            if (fs::is_regular_file(root / "index.html")) return root.u8string();
        }
        return {};
    }

private:
    using Value = rsjson::Value;
    rs_error_info_t load_error_{};
    std::unique_ptr<rs_jev_model_t, decltype(&rs_jev_model_free)> model_;
    std::atomic<int> streams_{0};

    static std::vector<float> pcm16(const std::string &bytes)
    {
        if (bytes.size() % 2 || bytes.size() > 2 * RS_JEV_SAMPLE_RATE * RS_JEV_CONTEXT_SECONDS) {
            throw std::invalid_argument("Expected signed little-endian 16 kHz mono PCM16");
        }
        std::vector<float> audio(bytes.size() / 2);
        for (size_t i = 0; i < audio.size(); ++i) {
            const int code = static_cast<unsigned char>(bytes[2 * i]) |
                             (static_cast<unsigned char>(bytes[2 * i + 1]) << 8);
            audio[i] = (code < 32768 ? code : code - 65536) / 32768.0f;
        }
        return audio;
    }

    static Value message(const char *type, const char *error = nullptr)
    {
        auto result = Value::object();
        result["type"] = type;
        if (error) result["error"] = error;
        return result;
    }

    void classify(const httplib::Request &req, httplib::Response &res)
    {
        try {
            if (!req.is_multipart_form_data() || !req.has_file("request") || !req.has_file("audio")) {
                throw std::invalid_argument("Expected multipart request JSON and one or two audio parts");
            }
            const auto config = req.get_file_value("request").content;
            if (config.size() > 65536) throw std::invalid_argument("Jev request JSON is too large");
            std::vector<std::vector<float>> clips;
            const auto range = req.files.equal_range("audio");
            for (auto it = range.first; it != range.second; ++it) {
                if (clips.size() == 2) throw std::invalid_argument("Jev supports up to two clips");
                clips.push_back(pcm16(it->second.content));
            }
            std::vector<rs_jev_audio_t> audio;
            for (const auto &clip : clips) audio.push_back({clip.data(), clip.size()});
            rs_error_info_t error{};
            const std::unique_ptr<char, decltype(&rs_jev_json_free)> out(
                rs_jev_classify(model_.get(), config.c_str(), audio.data(), audio.size(), &error), rs_jev_json_free);
            if (!out) {
                res.status = error.code == RS_ERR_INVALID_ARGS ? 400 : 500;
                res.set_content(message("error", error.message).dump(), "application/json");
                return;
            }
            res.set_content(out.get(), "application/json");
        } catch (const std::invalid_argument &error) {
            res.status = 400;
            res.set_content(message("error", error.what()).dump(), "application/json");
        }
    }

    void stream(rsws::Conn &conn)
    {
        struct Slot
        {
            std::atomic<int> &active;
            ~Slot() { --active; }
        };
        const int previous = streams_++;
        const Slot slot{streams_};
        if (previous >= 8) {
            conn.send_text(message("error", "All Jev stream slots are busy").dump());
            return;
        }
        try {
            int opcode = 0;
            std::string payload;
            if (!conn.recv(opcode, payload, 65536)) return;
            const auto start = opcode == rsws::OP_TEXT ? rsjson::parse(payload) : Value();
            if (start["type"].as_string() != "start" || !start["request"].is_object()) {
                throw std::invalid_argument("The first message must be a Jev start request");
            }
            rs_error_info_t error{};
            const std::unique_ptr<rs_jev_stream_t, decltype(&rs_jev_stream_free)> session(
                rs_jev_stream_start(model_.get(), start["request"].dump().c_str(), &error), rs_jev_stream_free);
            if (!session) throw std::runtime_error(error.message);
            if (!conn.send_text(message("ready").dump())) return;
            while (conn.recv(opcode, payload, 65536)) {
                const auto control = opcode == rsws::OP_TEXT ? rsjson::parse(payload) : Value();
                const bool finish = control["type"].as_string() == "finish";
                char *json = nullptr;
                if (finish) {
                    json = rs_jev_stream_finish(session.get(), &error);
                } else if (opcode == rsws::OP_BINARY) {
                    const auto samples = pcm16(payload);
                    json = rs_jev_stream_push(session.get(), samples.data(), samples.size(), &error);
                } else {
                    throw std::invalid_argument("Expected PCM16 binary data or a finish message");
                }
                const std::unique_ptr<char, decltype(&rs_jev_json_free)> out(json, rs_jev_json_free);
                if (!out) throw std::runtime_error(error.message);
                auto packet = message(finish ? "done" : "decisions");
                packet["steps"] = rsjson::parse(out.get());
                if (!conn.send_text(packet.dump()) || finish) return;
            }
        } catch (const std::exception &error) {
            conn.send_text(message("error", error.what()).dump());
        }
    }
};
