#include "arch/dots_scribe_decode.h"
#include "arch/dots_scribe_mini.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace
{
class TestVocab
{
public:
    std::vector<int32_t> tokenize(const std::string &, bool) const { return {99}; }
    int32_t find_token_id(const std::string &digit) const { return digit[0] - '0'; }
};

bool check_layout(int frames, const std::vector<int> &times)
{
    const int slots = frames / 100 * 13 + (frames % 100 + 7) / 8;
    std::vector<int32_t> pre, post;
    auto rows = dots_scribe::build_prompt(TestVocab{}, frames, slots, pre, post);
    if (rows.empty() || rows.front() != 0 || post != std::vector<int32_t>{99}) return false;
    int audio = 0;
    std::vector<int> markers;
    std::string digits;
    for (size_t i = 1; i < rows.size(); ++i) {
        const int row = rows[i];
        if (row < 0) return false;
        if (row < (int)pre.size()) {
            markers.push_back(audio);
            digits += std::to_string(pre[row]);
        } else if (row != (int)pre.size() + audio++) {
            return false;
        }
    }
    return markers == times && audio == slots &&
           digits == std::string("0246810").substr(0, times.size());
}
} // namespace

int main()
{
    if (!check_layout(1, {0}) || !check_layout(200, {0}) ||
        !check_layout(201, {0}) || !check_layout(250, {0, 27}) ||
        !check_layout(1200, {0, 26, 52, 78, 104, 130, 130})) {
        std::cerr << "Invalid TM2S position or audio row order\n";
        return 1;
    }

    dots_scribe::TranscriptGrammar grammar;
    const std::string valid = R"({"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"你好\"!"},{"speaker":"speaker_1","start_s":2,"end_s":3.67,"text":"OK"}]})";
    for (char c : valid) {
        if (!grammar.consume(std::string_view(&c, 1))) return 2;
    }
    if (!grammar.complete() || grammar.consume("!")) return 3;
    dots_scribe::TranscriptGrammar silence;
    if (!silence.consume(R"({"speaker_count":0,"segments":[]})") || !silence.complete()) return 4;
    if (dots_scribe::TranscriptGrammar{}.consume(R"({"speaker_count":01)") ||
        dots_scribe::TranscriptGrammar{}.consume(R"({"speaker_count":1,"segments":[{"speaker":"bob)") ||
        dots_scribe::TranscriptGrammar{}.consume(R"({"unexpected":)")) return 5;

    std::vector<float> scores(3);
    dots_scribe::suppress_loops(scores, {1, 2, 1, 2, 1, 2});
    if (scores[1] != -50 || scores[2] != 0) return 6;
    return 0;
}
