#include "../common/rs_cli_utf8.h"
#include "arch/audio_jev.h"
#include "rs_jev_internal.h"
#include "utils/rs_log.h"
#include "utils/rs_wav.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "rs_json.h"

namespace {

using rsjson::Value;
using rs::JevModel;
namespace fs = std::filesystem;

#ifdef RS_JEV_ONLINE
constexpr bool online = true;
constexpr const char *program = "audio-jev-online";
#else
constexpr bool online = false;
constexpr const char *program = "audio-jev-offline";
#endif

struct Request
{
    rs::JevRequest decision;
    std::vector<std::string> paths;
};

Request read_request(const std::string &path, const std::string &audio_override, bool pad_final)
{
    const auto file_path = fs::u8path(path);
    std::ifstream file(file_path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open request " + path);
    const Value data = rsjson::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    if (!data.is_object()) throw std::invalid_argument("Expected a JSON request object");

    Request result;
    const auto &paths = data["audio"];
    if (!audio_override.empty()) {
        result.paths.push_back(audio_override);
    } else if (paths.is_string()) {
        result.paths.push_back(paths.as_string());
    } else {
        for (const auto &item : paths.items()) result.paths.push_back(item.as_string());
    }
    for (auto &audio : result.paths) {
        if (audio == "-" && online) continue;
        if (audio.find_first_not_of(" \t\r\n\f\v") == std::string::npos ||
            audio.find("://") != std::string::npos || audio == "-") {
            throw std::invalid_argument("Expected a local WAV path");
        }
        auto input_path = fs::u8path(audio);
        if (audio_override.empty() && input_path.is_relative()) input_path = file_path.parent_path() / input_path;
        audio = input_path.u8string();
    }
    auto request = Value::object();
    for (const auto &entry : data.members()) {
        if (entry.first != "audio") request[entry.first] = entry.second;
    }
    result.decision = rs::parse_jev_request(request, result.paths.size(), online);
    if (pad_final) result.decision.pad_final = true;
    return result;
}

std::vector<float> read_wav(const std::string &path)
{
    std::vector<float> pcm;
    if (!load_wav_file_resampled(path.c_str(), pcm, JevModel::sample_rate) || pcm.empty()) {
        throw std::runtime_error("Cannot decode WAV " + path);
    }
    return pcm;
}

void run_offline(JevModel &model, const Request &request)
{
    std::vector<std::vector<float>> clips;
    for (const auto &path : request.paths) clips.push_back(read_wav(path));
    std::cout << rs::classify_jev(model, request.decision, clips).dump() << '\n';
}

void run_online(JevModel &model, const Request &request)
{
    rs::JevStream session(model, request.decision);
    std::vector<float> chunk(JevModel::chunk_samples);
    auto emit = [](const Value &events) {
        for (const auto &event : events.items()) std::cout << event.dump() << std::endl;
    };

    if (request.paths.front() != "-") {
        const auto pcm = read_wav(request.paths.front());
        if (pcm.size() > session.remaining_samples()) {
            throw std::invalid_argument("Jev streaming context exceeds 2048 tokens");
        }
        if (pcm.size() % chunk.size() && !request.decision.pad_final) {
            throw std::invalid_argument("Partial 160 ms chunk. Use --pad-final-chunk to process it");
        }
        for (size_t start = 0; start < pcm.size(); start += chunk.size()) {
            const auto count = std::min(chunk.size(), pcm.size() - start);
            emit(session.push(pcm.data() + start, count));
        }
    } else {
#ifdef _WIN32
        if (_setmode(_fileno(stdin), _O_BINARY) == -1) throw std::runtime_error("Cannot set stdin to binary mode");
#endif
        std::vector<unsigned char> bytes(2 * chunk.size());
        while (std::cin.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) || std::cin.gcount()) {
            const size_t count = std::cin.gcount();
            if (std::cin.bad() || count % 2) throw std::runtime_error("Invalid PCM16 input on stdin");
            for (size_t i = 0; i < count / 2; ++i) {
                const int sample = bytes[2 * i] | (int(bytes[2 * i + 1]) << 8);
                chunk[i] = (sample < 32768 ? sample : sample - 65536) / 32768.0f;
            }
            emit(session.push(chunk.data(), count / 2));
        }
        if (std::cin.bad()) throw std::runtime_error("Failed to read PCM16 input on stdin");
    }
    emit(session.finish());
}

void usage()
{
    std::cout << "Usage: " << program << " --model MODEL.gguf --input REQUEST.json"
              << " [--audio WAV" << (online ? "|-] [--pad-final-chunk]" : "]")
              << " [--backend auto|cpu|DEVICE] [--threads N]\n";
    if (online) std::cout << "--audio - reads raw mono signed 16-bit little-endian PCM at 16000 Hz.\n";
}

} // namespace

int main(int argc, char **argv)
{
    try {
        rs_log_set_level(RSLogLevel::RS_LOG_LEVEL_WARN);
        rs::cli::Utf8Args args(argc, argv);
        argv = args.argv();
        argc = args.argc();
        std::string model_path, input, audio, backend = "auto";
        int threads = 4;
        bool pad_final = false;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "-h" || option == "--help") {
                usage();
                return 0;
            }
            if (option == "--pad-final-chunk" && online) {
                pad_final = true;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + option);
            const std::string value = argv[++i];
            if (option == "-m" || option == "--model") model_path = value;
            else if (option == "--input") input = value;
            else if (option == "--audio") audio = value;
            else if (option == "--backend") backend = value;
            else if (option == "--threads") {
                size_t used = 0;
                threads = std::stoi(value, &used);
                if (used != value.size() || threads < 1) throw std::invalid_argument("Expected positive --threads");
            } else {
                throw std::invalid_argument("Unknown option " + option);
            }
        }
        if (model_path.empty() || input.empty()) {
            usage();
            return 1;
        }
        const auto request = read_request(input, audio, pad_final);
        JevModel model(model_path, backend, threads);
        if (online) run_online(model, request);
        else run_offline(model, request);
        return std::cout ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << program << ": " << error.what() << '\n';
        return 1;
    }
}
