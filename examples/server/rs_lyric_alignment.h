#pragma once

#include "arch/sensevoice.h"
#include "rs_json.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <utility>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace studio
{
// Match the supplied lyric sequence to SenseVoice CTC peaks. Skip tokens
// that were never sung and frames containing accompaniment or ad libs.
class LyricAlignment
{
    struct Token
    {
        int id, line;
    };
    std::vector<Token> tokens_;
    std::vector<double> times_;
    std::vector<float> scores_;
    std::vector<uint8_t> backtrack_;
    int lines_ = 0;

public:
    LyricAlignment(const std::string &lyrics, const SenseVoiceModel &model)
    {
        std::unordered_map<std::string, int> vocab;
        for (const auto &entry : model.GetIdToToken()) vocab[entry.second] = entry.first;
        std::istringstream input(lyrics);
        std::string line;
        while (std::getline(input, line)) {
            auto first = line.find_first_not_of(" \r\t");
            if (first == std::string::npos) continue;
            auto last = line.find_last_not_of(" \r\t");
            if (line[first] == '[' && line[last] == ']') continue;
            for (size_t i = first; i <= last;) {
                const auto c = static_cast<unsigned char>(line[i]);
                size_t end = i + 1;
                while (end <= last && (line[end] & 0xc0) == 0x80) ++end;
                if (c < 128 && std::isalpha(c)) {
                    while (end <= last && std::isalpha(static_cast<unsigned char>(line[end]))) ++end;
                }
                auto word = line.substr(i, end - i);
                i = end;
                if (c < 128 && !std::isalnum(c)) continue;
                if (word == "，" || word == "。" || word == "！" || word == "？" || word == "…") continue;
                auto it = vocab.find(word);
                if (c < 128 && std::isalpha(c)) {
                    std::transform(word.begin(), word.end(), word.begin(), [](unsigned char ch) {
                        return char(std::tolower(ch));
                    });
                    auto english = vocab.find("▁" + word);
                    if (english != vocab.end()) it = english;
                }
                if (it != vocab.end()) tokens_.push_back({it->second, lines_});
            }
            ++lines_;
        }
        scores_.resize(tokens_.size() + 1);
    }

    bool supported() const
    {
        return tokens_.size() >= 3 && tokens_.size() <= 4096;
    }

    void append(const float *log_probs, int frames, int vocab, double offset, double duration)
    {
        // Four prompt frames precede the audio. LFR advances 6 x 10 ms.
        const size_t width = tokens_.size() + 1;
        std::vector<float> next(width);
        for (int t = 4; t < frames; ++t) {
            double seconds = (t - 4) * 0.06;
            if (seconds >= duration) break;
            auto row = log_probs + size_t(t) * vocab;
            const auto index = backtrack_.size();
            backtrack_.resize(index + width);
            times_.push_back(offset + seconds);
            for (size_t j = 1; j < width; ++j) {
                const int id = tokens_[j - 1].id;
                const float prob = id >= 0 && id < vocab ? row[id] : -100.f;
                const float matched = scores_[j - 1] + 5.f + prob;
                next[j] = scores_[j];
                if (next[j - 1] > next[j]) {
                    next[j] = next[j - 1];
                    backtrack_[index + j] = 1;
                }
                if (std::isfinite(matched) && matched > next[j]) {
                    next[j] = matched;
                    backtrack_[index + j] = 2;
                }
            }
            next.swap(scores_);
        }
    }

    rsjson::Value result() const
    {
        std::vector<int> counts(lines_);
        for (const auto &token : tokens_) ++counts[token.line];
        std::vector<std::vector<std::pair<int, double>>> hits(lines_);
        for (size_t i = times_.size(), j = tokens_.size(); i && j;) {
            const auto step = backtrack_[(i - 1) * (tokens_.size() + 1) + j];
            if (step == 2) {
                const int line = tokens_[j - 1].line;
                int pos = 0;
                for (size_t k = j - 1; k && tokens_[k - 1].line == line; --k) ++pos;
                hits[line].push_back({pos, times_[i - 1]});
            }
            if (step != 1) --i;
            if (step != 0) --j;
        }
        auto anchors = rsjson::Value::array();
        for (int i = 0; i < lines_; ++i) {
            auto &line = hits[i];
            if (line.size() < 2 || int(line.size()) * 4 < counts[i]) continue;
            std::reverse(line.begin(), line.end());
            // Estimate the onset from multiple hits, ignoring isolated outliers.
            auto span = line.back().first - line.front().first;
            double pace = std::clamp((line.back().second - line.front().second) / span, 0.09, 0.55);
            std::vector<double> estimates;
            for (auto &hit : line) estimates.push_back(hit.second - pace * hit.first);
            std::sort(estimates.begin(), estimates.end());
            double start = estimates[(estimates.size() - 1) / 2];
            rsjson::Value anchor;
            anchor["line"] = i;
            anchor["start"] = std::max(0.0, start - 0.15);
            anchors.push_back(anchor);
        }
        return anchors;
    }
};
} // namespace studio
