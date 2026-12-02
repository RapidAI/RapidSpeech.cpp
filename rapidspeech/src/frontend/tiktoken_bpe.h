#pragma once

// Shared tiktoken BPE (byte-level, regex pre-split) for GGUF-backed models.
//
// The BPE itself is identical across models; two things vary and are
// configurable here:
//
//   * `pattern`  — the pre-split regex. Whisper uses `\p{N}{1,3}` (digit runs
//                  up to three) and is encoded with allowed_special="all";
//                  Qwen/cl100k uses `\p{N}` (one digit per run) and is encoded
//                  with encode_ordinary, so `<|...|>` stays plain text.
//   * `key_prefix` — where the rank table lives in the GGUF metadata.
//
// The rank table is stored base64-encoded (`<prefix>tokens_b64`, one entry per
// rank, rank == index) because most byte-level pieces are not valid UTF-8 and
// GGUF strings must be.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct gguf_context;

namespace rstk {

enum class TiktokenPattern
{
    Whisper,  // \p{N}{1,3}, specials parsed
    Qwen,     // \p{N},       specials not parsed (encode_ordinary)
};

struct TiktokenTokenizer
{
    // rank table: byte-string → id (ranks are 0..n_base-1 in file order)
    std::unordered_map<std::string, int32_t> ranks;
    std::vector<int32_t>                     special_ids;
    std::vector<std::string>                 special_tokens;
    int32_t                                  n_vocab = 0;
    int32_t                                  special_base = 0;
    bool                                     loaded = false;

    TiktokenPattern pattern = TiktokenPattern::Whisper;
    std::string     key_prefix = "indextts2.tokenizer.";

    // Normalize the input to Unicode NFC before the regex pre-split. The YuE2
    // reference tokenizer does `unicodedata.normalize("NFC", text)` up front;
    // IndexTTS-2's does not, and normalizing there would change its token ids
    // for decomposed input.
    bool nfc_normalize = false;

    // Lazy rank-id → byte-string inverse (cache for BPE merge keys).
    mutable std::vector<std::string>         bytes_by_rank;

    bool load_from_gguf(gguf_context *ctx_gguf);

    // Load a checkpoint-native merge file (e.g. qwen.tiktoken: one
    // `base64(bytes) rank` line per token). The rank column is the id, so the
    // table is self-contained; specials are left empty (the Qwen pattern never
    // parses them anyway).
    bool load_from_tiktoken_file(const std::string &path);

    std::vector<int32_t> encode(const std::string &text) const;
    std::vector<int32_t> encode_with_specials(const std::string &text) const;

    // Rank/special ids -> bytes (tiktoken decode). Unknown ids are skipped.
    std::string decode(const std::vector<int32_t> &ids) const;

private:
    // Pair -> (merge priority, resulting token ID) for HF BPE vocabularies.
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> pair_merges_;

    void encode_bytes(const char *bytes, size_t len,
                      std::vector<int32_t> &ids) const;
    std::string rank_bytes(int32_t rank) const;
};

} // namespace rstk
