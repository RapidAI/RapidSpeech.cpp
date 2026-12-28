#include "ace_music.h"
#include "ace_music/audio-decoder.h"
#include "ace_music/dit-generate.h"
#include "ace_music/lm.h"
#include "utils/rs_log.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ace_music
{
namespace
{
using Params = RSProcessor::MusicParams;
using Tokenizer = rstk::TiktokenTokenizer;
const std::string instruction = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

std::string trim(const std::string &s)
{
    auto first = s.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

struct Song
{
    std::string caption, lyrics, language, prompt;
    std::vector<int32_t> codes;
};

// The plan is a flat mapping. The model often wraps the caption on indented lines.
std::map<std::string, std::string> parse_fields(const std::string &plan)
{
    std::map<std::string, std::string> fields;
    std::istringstream lines(plan);
    std::string line, key;
    while (std::getline(lines, line)) {
        if (line.empty())
            continue;
        if (line.front() == ' ' && !key.empty()) {
            fields[key] += " " + trim(line);
        } else {
            auto colon = line.find(':');
            if (colon == std::string::npos)
                continue;
            key = line.substr(0, colon);
            fields[key] = trim(line.substr(colon + 1));
        }
    }
    for (auto &pair : fields) {
        auto &v = pair.second;
        if (v.size() >= 2 && (v.front() == '\'' || v.front() == '"') && v.front() == v.back()) {
            v = v.substr(1, v.size() - 2);
        }
    }
    return fields;
}

// The plan may omit the language or report "unknown". Avoid a Python
// language-identification dependency for the common CJK scripts.
std::string lyric_language(const std::string &lyrics, std::string planned)
{
    planned = trim(planned.substr(0, planned.find(',')));
    bool han = false;
    for (size_t i = 0; i + 3 <= lyrics.size(); ++i) {
        if ((static_cast<unsigned char>(lyrics[i]) & 0xf0) != 0xe0)
            continue;
        std::string_view c(lyrics.data() + i, 3);
        if (c >= u8"ぁ" && c <= u8"ヿ")
            return "ja";
        if (c >= u8"가" && c <= u8"힣")
            return "ko";
        han |= c >= u8"一" && c <= u8"鿿";
    }
    if (han && (planned.empty() || planned == "en" || planned == "und" || planned == "zxx"))
        return "zh";
    return planned.empty() || planned == "und" || planned == "zxx" ? "en" : planned;
}

Song compose(const ModelFile &file, const Tokenizer &tokenizer, const State &request, const Params &p,
             uint32_t seed)
{
    Song song;
    std::string caption = trim(request.style);
    if (caption.empty())
        caption = "A song with vocals";
    std::istringstream lines(request.lyrics);
    std::string line;
    bool words = false;
    while (std::getline(lines, line)) {
        line = trim(line);
        if (!line.empty() && (line.front() != '[' || line.back() != ']'))
            words = true;
        song.lyrics += line + "\n";
    }
    song.lyrics = trim(song.lyrics);
    auto user = "# Caption\n" + caption + "\n\n# Lyric\n" + (words ? song.lyrics : "[Instrumental]") + "\n";
    if (std::count_if(user.begin(), user.end(), [](unsigned char c) { return (c & 0xc0) != 0x80; }) > 4096) {
        throw std::runtime_error("ACE description and lyrics exceed 4096 characters");
    }
    auto chat = "<|im_start|>system\n" + instruction + "<|im_end|>\n<|im_start|>user\n" + user +
                "\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n";
    auto prefix = tokenizer.encode_with_specials(chat);
    if (p.progress) p.progress("planning", 0, 0);
    LanguageModel lm(file, int(prefix.size()) + p.max_tokens + 1056);
    std::mt19937 rng(seed);
    auto logits = lm.forward(prefix, false);
    std::vector<int32_t> plan_ids;
    for (int i = 0; i < 1024; ++i) {
        if (p.progress) p.progress("planning", i, 0);
        int id = sample(logits, rng, 1, 30, 0.9f);
        plan_ids.push_back(id);
        if (id == end_plan || id == end_message || id == end_text)
            break;
        logits = lm.forward({id}, false);
    }
    if (plan_ids.back() != end_plan) {
        throw std::runtime_error("ACE failed to finish the song plan. Try another seed.");
    }
    auto plan = tokenizer.decode(plan_ids);
    auto fields = parse_fields(plan);
    auto field = [&](const std::string &key, const std::string &fallback = "N/A") {
        const auto &v = fields[key];
        return v.empty() || v == "None" || v == "N/A" || v == "unknown" ? fallback : v;
    };
    song.caption = field("caption", caption);
    song.language = words ? lyric_language(song.lyrics, field("language", "")) : "zxx";
    double seconds = std::strtod(fields["duration"].c_str(), nullptr);
    if (!std::isfinite(seconds))
        seconds = 0;
    double duration = std::min(std::max(seconds, 30.0), p.max_tokens / 25.0);
    std::ostringstream time;
    time << duration;
    if (duration != seconds) {
        auto pos = plan.find("\nduration:");
        if (pos != std::string::npos) {
            plan.replace(pos + 1, plan.find('\n', pos + 1) - pos - 1, "duration: " + time.str());
        }
    }
    song.prompt = instruction + "\n\n# Caption\n" + song.caption + "\n\n# Metas\n- bpm: " + field("bpm") +
                  "\n- timesignature: " + field("timesignature") + "\n- keyscale: " + field("keyscale") +
                  "\n- duration: " + std::to_string(int(std::ceil(duration))) + " seconds\n<|endoftext|>\n";
    RS_LOG_INFO("ACE plan: %s BPM, %s, language %s, target %s seconds", field("bpm").c_str(),
                field("keyscale").c_str(), song.language.c_str(), time.str().c_str());

    // A changed duration invalidates every subsequent recurrent state.
    auto music_prefix = tokenizer.encode_with_specials(chat + plan + "\n\n");
    prefix.insert(prefix.end(), plan_ids.begin(), plan_ids.end() - 1);
    if (music_prefix.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), music_prefix.begin())) {
        logits = lm.forward(std::vector<int32_t>(music_prefix.begin() + prefix.size(), music_prefix.end()), true);
    } else {
        lm.reset();
        logits = lm.forward(music_prefix, true);
    }
    rng.seed(seed + 1);
    for (int i = 0; i < p.max_tokens; ++i) {
        if (p.progress) p.progress("composing", i, p.max_tokens);
        int id = sample(logits, rng, p.temperature, p.top_k, p.top_p, &song.codes, p.repetition_penalty);
        if (id < music_start)
            break;
        song.codes.push_back(id - music_start);
        if ((i + 1) % 250 == 0)
            RS_LOG_INFO("ACE generated %d music tokens", i + 1);
        if (i + 1 < p.max_tokens)
            logits = lm.forward({id}, true);
    }
    return song;
}

std::vector<float> render(const ModelFile &file, const Tokenizer &tokenizer, const Song &song, const Params &params,
                          uint32_t seed)
{
    if (params.progress) params.progress("rendering", 0, 0);
    Dit dit{};
    dit.sched = file.sched;
    dit.has_gpu = ggml_backend_dev_type(ggml_backend_get_device(file.backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    Context ctx(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}), ggml_free);
    if (!ctx)
        throw std::bad_alloc();
    dit.zero_state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 128, 128, 16, 1);
    Buffer state(ggml_backend_alloc_ctx_tensors(ctx.get(), file.backend), ggml_backend_buffer_free);
    if (!state)
        throw std::runtime_error("Cannot allocate ACE recurrent state");
    ggml_backend_buffer_clear(state.get(), 0);

    auto encode = [&](DitTower &tower, const std::string &name, const std::string &text) {
        auto ids = tokenizer.encode_with_specials(text);
        const size_t limit = name == "prompt" ? 512 : 2048;
        if (ids.size() > limit) {
            RS_LOG_WARN("ACE DiT truncating %s to %zu tokens", name.c_str(), limit);
            ids.resize(limit);
        }
        Weights weights(file);
        load_tower(file, weights, &tower, name);
        auto *table = weights.get(name + ".embed");
        weights.upload();
        return dit_encode_text(&dit, tower, table, ids.data(), int(ids.size()));
    };
    DitRequest request{};
    request.prompt = encode(dit.prompt, "prompt", song.prompt);
    request.lyric = encode(dit.lyric, "lyric",
                           "# Languages\n" + song.language + "\n\n# Lyric\n" + song.lyrics + "<|endoftext|>\n");
    request.steps = params.ode_steps;
    request.seed = seed;
    Weights backbone(file);
    dit_load(&dit, file, backbone);

    std::vector<float> latent;
    int total = int(song.codes.size());
    for (int start = 0; start < total; start += 512) {
        int end = std::min(total, start + 768);
        request.music_tokens.assign(song.codes.begin() + start, song.codes.begin() + end);
        request.reference.assign(latent.begin() + start * 128, latent.end());
        request.redo = start ? 16 : 0;
        int evaluation = 0;
        const int window_count = 1 + (std::max(0, total - 768) + 511) / 512;
        const int evaluations = request.steps * 2;
        request.checkpoint = [&] {
            if (params.progress) params.progress("rendering", (start / 512) * evaluations + ++evaluation,
                                                 window_count * evaluations);
        };
        auto chunk = dit_generate(&dit, request);
        latent.resize(end * 128);
        std::copy(chunk.begin(), chunk.end(), latent.begin() + start * 128);
        if (end == total)
            break;
    }
    return latent;
}
} // namespace

bool AceMusicModel::Load(const std::unique_ptr<rs_context_t> &ctx, ggml_backend_t backend)
{
    file_ = ctx->ctx_gguf;
    tensors_ = ctx->gguf_data;
    backend_ = backend;
    path_ = ctx->params.model_path;
    tokenizer_.pattern = rstk::TiktokenPattern::Qwen;
    tokenizer_.nfc_normalize = true;
    tokenizer_.key_prefix = "ace.tokenizer.";
    const ModelFile file{path_, file_, tensors_, backend_, ctx->sched};
    return file.integer("ace.version") == 1 && ggml_get_tensor(tensors_, "lm.embed") &&
           ggml_get_tensor(tensors_, "backbone.layer.23.refiner_key") &&
           ggml_get_tensor(tensors_, "decoder.output.weight") && tokenizer_.load_from_gguf(file_) &&
           tokenizer_.n_vocab == music_start;
}

std::vector<float> AceMusicModel::generate(const State &state, const Params &params, ggml_backend_sched_t sched)
{
    if (trim(state.style).empty() && trim(state.lyrics).empty())
        throw std::invalid_argument("Empty ACE music input");
    if (params.max_tokens < 2 || params.max_tokens > 15000 || params.ode_steps > 1000 ||
        !std::isfinite(params.temperature) || !std::isfinite(params.repetition_penalty) ||
        !std::isfinite(params.top_p) || params.top_p > 1) {
        throw std::invalid_argument("Invalid ACE params (2..15000 music tokens, up to 1000 midpoint steps)");
    }
    const ModelFile file{path_, file_, tensors_, backend_, sched};
    uint32_t seed = params.seed < 0 ? std::random_device{}() : uint32_t(params.seed);
    RS_LOG_INFO("ACE Music V1 Flash: composing with seed %u", seed);
    auto song = compose(file, tokenizer_, state, params, seed);
    RS_LOG_INFO("ACE rendering %zu tokens with %d midpoint steps", song.codes.size(), params.ode_steps);
    if (song.codes.size() < 2) throw std::runtime_error("Too few music tokens. Try another seed.");
    auto latent = render(file, tokenizer_, song, params, seed);
    if (params.progress) params.progress("decoding", 0, 0);
    AudioDecoder decoder{};
    Weights weights(file);
    audio_decoder_load(&decoder, file, weights);
    auto pcm = audio_decoder_decode(&decoder, latent.data(), int(song.codes.size()), 0, false);
    if (!std::all_of(pcm.begin(), pcm.end(), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("Non-finite ACE audio");
    }
    return pcm;
}

namespace
{
struct Register
{
    Register()
    {
        rs_register_model_arch("ace-music-v1-flash", [] { return std::make_shared<AceMusicModel>(); });
    }
} registration;
} // namespace
} // namespace ace_music
