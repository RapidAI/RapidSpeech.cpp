#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace dots_scribe
{
// Incremental compact JSON grammar for Mini. BPE pieces can span fields
// (e.g. "}],") or split one UTF-8 character between multiple tokens.
class TranscriptGrammar
{
public:
    bool complete() const { return field_ == Field::Done && literal_.empty(); }
    bool in_text() const { return field_ == Field::Text && literal_.empty(); }

    bool consume(std::string_view piece)
    {
        for (unsigned char c : piece) {
            if (!advance(c)) {
                return false;
            }
        }
        return !piece.empty();
    }

private:
    enum class Field { Count, Array, Speaker, Start, End, Text, Next, Done };
    Field field_ = Field::Count;
    std::string_view literal_ = R"({"speaker_count":)";
    int digits_ = 0;
    bool zero_ = false;
    bool fraction_ = false;
    bool escaped_ = false;
    int unicode_digits_ = 0;
    int continuation_ = 0;
    int low_ = 128;
    int high_ = 191;

    bool text_byte(unsigned char c)
    {
        if (continuation_) {
            if (c < low_ || c > high_) return false;
            low_ = 128;
            high_ = 191;
            --continuation_;
        } else if (unicode_digits_) {
            --unicode_digits_;
            return std::string_view("0123456789abcdefABCDEF").find(c) != std::string_view::npos;
        } else if (escaped_) {
            escaped_ = false;
            if (c == 'u') unicode_digits_ = 4;
            return std::string_view(R"("\/bfnrtu)").find(c) != std::string_view::npos;
        } else if (c == '\\') {
            escaped_ = true;
        } else if (c == '"') {
            literal_ = "}";
            field_ = Field::Next;
        } else if (c >= 128) {
            if (c < 194 || c > 244) return false;
            continuation_ = c < 224 ? 1 : c < 240 ? 2 : 3;
            if (c == 224) low_ = 160;
            if (c == 237) high_ = 159;
            if (c == 240) low_ = 144;
            if (c == 244) high_ = 143;
        }
        return c >= 32;
    }

    bool advance(unsigned char c)
    {
        if (!literal_.empty()) {
            if (c != literal_.front()) return false;
            literal_.remove_prefix(1);
            return true;
        }
        if (field_ == Field::Done) return false;
        if (field_ == Field::Text) return text_byte(c);
        if (field_ == Field::Array || field_ == Field::Next) {
            if (c == ']') {
                literal_ = "}";
                field_ = Field::Done;
                return true;
            }
            if (field_ == Field::Next) {
                if (c != ',') return false;
                literal_ = R"({"speaker":"speaker_)";
            } else {
                if (c != '{') return false;
                literal_ = R"("speaker":"speaker_)";
            }
            field_ = Field::Speaker;
            return true;
        }

        if (c >= '0' && c <= '9') {
            if (digits_ && zero_ && !fraction_) return false;
            if (field_ == Field::Speaker && digits_ == 2) return false;
            zero_ = digits_ == 0 && c == '0';
            ++digits_;
            return true;
        }
        if (!digits_) return false;
        digits_ = 0;
        if (c == '.' && !fraction_ && (field_ == Field::Start || field_ == Field::End)) {
            fraction_ = true;
            return true;
        }
        fraction_ = false;
        if (field_ == Field::Speaker) {
            literal_ = R"(,"start_s":)";
            field_ = Field::Start;
            return c == '"';
        }
        if (c != ',') return false;
        if (field_ == Field::Count) {
            literal_ = R"("segments":[)";
            field_ = Field::Array;
        } else if (field_ == Field::Start) {
            literal_ = R"("end_s":)";
            field_ = Field::End;
        } else {
            literal_ = R"("text":")";
            field_ = Field::Text;
        }
        return true;
    }
};

// Mini's text-only loop suppression (studio-dots-ai/dots.scribe,
// src/dots_scribe/mini_decoding.py). Repeated JSON keys are intentional.
inline void suppress_loops(std::vector<float> &scores, const std::vector<int32_t> &ids)
{
    const int n = (int)ids.size();
    auto end = ids.end();
    if (n >= 24) {
        for (auto it = end - 3; it != end; ++it) {
            if (std::find(it + 1, end, *it) == end &&
                std::count(end - std::min(n, 32), end, *it) >= 12) {
                scores[*it] -= 25;
            }
        }
    }
    for (int period = 1; period <= 16; ++period) {
        const int span = period * (period == 1 ? 4 : 3);
        if (n >= span && std::equal(end - span, end - period, end - span + period)) {
            scores[ids[n - period]] -= 50;
            break;
        }
    }
}

class TranscriptDecoder
{
public:
    bool complete() const { return grammar_.complete(); }

    template <class Vocab>
    int32_t select(std::vector<float> &scores, const Vocab &vocab)
    {
        suppress_loops(scores, text_ids_);
        // Usually the unconstrained argmax is valid. Only decode candidates
        // that can beat the best valid token found so far.
        int32_t best = -1;
        float score = -std::numeric_limits<float>::infinity();
        TranscriptGrammar next;
        auto check = [&](int32_t id) {
            if (!(scores[id] > score) || vocab.get_token(id).attr != 0) return;
            auto trial = grammar_;
            if (trial.consume(vocab.decode(id))) {
                next = trial;
                best = id;
                score = scores[id];
            }
        };
        check((int32_t)(std::max_element(scores.begin(), scores.end()) - scores.begin()));
        if (best < 0) {
            for (int32_t i = 0; i < (int32_t)scores.size(); ++i) check(i);
        }
        if (best >= 0) {
            if (grammar_.in_text() && next.in_text()) {
                text_ids_.push_back(best);
            } else {
                text_ids_.clear();
            }
            grammar_ = next;
        }
        return best;
    }

private:
    TranscriptGrammar grammar_;
    std::vector<int32_t> text_ids_;
};
} // namespace dots_scribe
