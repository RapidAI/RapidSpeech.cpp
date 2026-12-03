// YuE2 prompting / tokenization and the two AR stages.
//
// Mirrors yue2/protocol.py + pipeline.plan()/generate_semantic():
//
//   text   = f"{INSTRUCTIONS[cot]}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
//   base   = [EOD] + tokenize(text)
//   plan   : prompt = base + [ABC_START]                       -> ABC tokens
//   semantic: prompt = base + [ABC_START] + abc + [ABC_END, MUSIC_START]
//                                                              -> codec tokens
// Later stages rebuild the prefix from the *sampled* ABC ids, never by
// re-tokenizing the decoded ABC text (the two can disagree at the margins).

#include "yue2.h"
#include "../utils/rs_log.h"

#include <algorithm>

namespace yue2 {

namespace proto {

const char* InstructionText(const std::string& cot)
{
    if (cot == "off") {
        return "Generate music with codec tokens from the given conditions.";
    }
    if (cot == "melody") {
        return "Generate a melody-only ABC transcription without chord symbols, "
               "then generate music with codec tokens from the given conditions.";
    }
    // "full" (default)
    return "Generate a chord-annotated ABC transcription, "
           "then generate music with codec tokens from the given conditions.";
}

} // namespace proto

std::string YuE2Model::BuildPromptText(const std::string& cot,
                                       const std::string& style,
                                       const std::string& lyrics)
{
    std::string text = proto::InstructionText(cot);
    text += "\n[Tags]\n";
    text += style;
    text += "\n[Lyrics]\n";
    text += lyrics;
    text += "\n";
    return text;
}

// protocol.token_prefixes(): `abc_ids == nullptr` yields the planner prompt,
// an explicit (possibly empty) vector yields the semantic prompt.
std::vector<int> YuE2Model::TokenPrefixes(const std::string& cot,
                                          const std::vector<int>& abc_ids) const
{
    const std::string text = BuildPromptText(cot, style_text_, lyrics_text_);
    const std::vector<int32_t> base_ids = tokenizer_.encode(text);

    std::vector<int> ids;
    ids.reserve(base_ids.size() + abc_ids.size() + 4);
    ids.push_back(proto::kEod);
    for (int32_t t : base_ids) {
        ids.push_back((int)t);
    }
    if (cot == "off") {
        // No planner stage: the semantic prompt carries an empty score.
        ids.push_back(proto::kAbcStart);
        ids.push_back(proto::kAbcEnd);
        ids.push_back(proto::kMusicStart);
        return ids;
    }
    ids.push_back(proto::kAbcStart);
    for (int t : abc_ids) {
        if (t < 0 || t >= proto::kEod) {
            RS_LOG_ERR("TokenPrefixes: ABC token %d outside the text vocabulary", t);
            return {};
        }
        ids.push_back(t);
    }
    if (abc_ids.empty()) {
        return ids;  // planner prompt: stop right after ABC_START
    }
    ids.push_back(proto::kAbcEnd);
    ids.push_back(proto::kMusicStart);
    return ids;
}

// -----------------------------------------------------------------------------
// Stage 1 — plan: sample the ABC score (AR, ends on ABC_END)
// -----------------------------------------------------------------------------
std::string YuE2Model::GenerateABC(const std::string& style, const std::string& lyrics)
{
    abc_text_.clear();
    abc_tokens_.clear();

    if (gen_params_.cot == "off") {
        RS_LOG_INFO("plan stage skipped (cot=off)");
        return std::string();
    }

    const std::vector<int> prompt = TokenPrefixes(gen_params_.cot, {});
    if (prompt.empty()) {
        RS_LOG_ERR("plan stage: empty prompt");
        return std::string();
    }

    std::vector<int> ids = RunAR(prompt, gen_params_.abc, "abc");
    if (ids.empty()) {
        RS_LOG_ERR("plan stage: AR produced no ABC tokens");
        return std::string();
    }

    abc_tokens_ = ids;
    abc_text_ = tokenizer_.decode(ids);
    if (abc_text_.empty()) {
        RS_LOG_WARN("plan stage: ABC text decodes to nothing (%zu tokens)", ids.size());
    }
    RS_LOG_INFO("ABC score: %zu tokens, %zu bytes", ids.size(), abc_text_.size());
    return abc_text_;
}

// -----------------------------------------------------------------------------
// Stage 2 — semantic: sample the codec tokens (AR, ends on MUSIC_END)
// -----------------------------------------------------------------------------
bool YuE2Model::RunSemanticStage()
{
    semantic_tokens_.clear();

    const std::vector<int> prompt = TokenPrefixes(gen_params_.cot, abc_tokens_);
    if (prompt.empty()) {
        RS_LOG_ERR("semantic stage: empty prompt");
        return false;
    }

    std::vector<int> ids = RunAR(prompt, gen_params_.semantic, "semantic");
    if (ids.empty()) {
        RS_LOG_ERR("semantic stage: AR produced no codec tokens");
        return false;
    }

    semantic_tokens_.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        semantic_tokens_[i] = ids[i] - proto::kCodecOffset;
    }

    // The NAR prefix is exactly what the AR cache now holds: the semantic
    // prompt + codec tokens + MUSIC_END (RunAR feeds the end token last).
    ar_cache_len_ = kv_cache_.n_used;
    RS_LOG_INFO("semantic stage: %zu codec tokens (%.2f s at 25 fps), AR cache %d",
                semantic_tokens_.size(), semantic_tokens_.size() / 25.0, ar_cache_len_);
    return true;
}

} // namespace yue2
