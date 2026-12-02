// Shared tiktoken BPE — see tiktoken_bpe.h.
//
// Moved out of arch/indextts2_tokenizer.cpp unchanged apart from the two
// knobs documented in the header (pre-split pattern, GGUF key prefix) so that
// YuE2 can reuse it instead of growing a second copy of the same encoder.

#include "tiktoken_bpe.h"

#include "rs_nfc.h"
#include "gguf.h"
#include "utils/rs_log.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>
#include <fstream>

namespace rstk {

// ---------------------------------------------------------------------------
// Character classification (approximates the regex \p{L} / \p{N} / \s classes)
// ---------------------------------------------------------------------------
// Unicode class of one codepoint, matching what the pre-split patterns ask
// for: 0 = \p{L}, 1 = \p{N}, 2 = \s, 3 = everything else. The tables are an
// approximation of the real Unicode properties — they cover the scripts and
// symbols that show up in text/lyrics.
static int unicode_class(uint32_t cp) {
    // \s for str patterns: ASCII whitespace plus the Unicode space separators.
    if (cp < 0x80) {
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return 2;
        if (cp >= 0x1C && cp <= 0x1F) return 2;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 0;
        if (cp >= '0' && cp <= '9') return 1;
        return 3;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
        cp == 0x3000) {
        return 2;
    }
    // \p{N}: decimal digits plus the superscript/fraction/circled families.
    if ((cp >= 0xB2 && cp <= 0xB3) || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE) ||
        (cp >= 0x660 && cp <= 0x669) || (cp >= 0x6F0 && cp <= 0x6F9) ||
        (cp >= 0x966 && cp <= 0x96F) ||
        (cp >= 0x2070 && cp <= 0x2079) || (cp >= 0x2080 && cp <= 0x2089) ||
        (cp >= 0x2150 && cp <= 0x218F) || (cp >= 0x2460 && cp <= 0x24FF) ||
        (cp >= 0xFF10 && cp <= 0xFF19)) {
        return 1;
    }
    // \p{L}: letters in the scripts we expect to see (Latin/Greek/Cyrillic/
    // Hebrew/Arabic/Indic/CJK/kana/Hangul/fullwidth), plus the compat blocks.
    const bool letter =
        (cp >= 0xC0 && cp <= 0x24F) ||    // Latin-1 supp + Latin ext
        (cp >= 0x250 && cp <= 0x2AF) ||   // IPA
        (cp >= 0x370 && cp <= 0x3FF) ||   // Greek
        (cp >= 0x400 && cp <= 0x4FF) ||   // Cyrillic
        (cp >= 0x531 && cp <= 0x58F) ||   // Armenian
        (cp >= 0x5D0 && cp <= 0x5EA) ||   // Hebrew
        (cp >= 0x620 && cp <= 0x64A) ||   // Arabic
        (cp >= 0x671 && cp <= 0x6D3) ||   // Arabic supplement
        (cp >= 0x900 && cp <= 0x97F) ||   // Devanagari
        (cp >= 0xE01 && cp <= 0xE5B) ||   // Thai
        (cp >= 0x1E00 && cp <= 0x1FFF) || // Latin ext additional + Greek ext
        (cp >= 0x2C60 && cp <= 0x2C7F) || // Latin ext C
        (cp >= 0x3040 && cp <= 0x30FF) || // Hiragana + Katakana
        (cp >= 0x3100 && cp <= 0x312F) || // Bopomofo
        (cp >= 0x3130 && cp <= 0x318F) || // Hangul compat
        (cp >= 0x31A0 && cp <= 0x31BF) || // Bopomofo ext
        (cp >= 0x3400 && cp <= 0x4DBF) || // CJK ext A
        (cp >= 0x4E00 && cp <= 0x9FFF) || // CJK unified
        (cp >= 0xA000 && cp <= 0xA4CF) || // Yi
        (cp >= 0xAC00 && cp <= 0xD7AF) || // Hangul syllables
        (cp >= 0xF900 && cp <= 0xFAFF) || // CJK compat ideographs
        (cp >= 0xFF21 && cp <= 0xFF3A) || // fullwidth Latin caps
        (cp >= 0xFF41 && cp <= 0xFF5A) || // fullwidth Latin lower
        (cp >= 0xFF66 && cp <= 0xFF9F) || // halfwidth katakana
        (cp >= 0x20000 && cp <= 0x2FFFF);  // CJK ext B+
    return letter ? 0 : 3;
}

// Decode one UTF-8 codepoint at `i`; returns the byte length (>= 1).
static int utf8_decode(const std::string &s, size_t i, uint32_t &cp) {
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
        cp = c;
        return 1;
    }
    const size_t n = s.size();
    if ((c & 0xE0) == 0xC0 && i + 1 < n) {
        cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < n) {
        cp = ((uint32_t)(c & 0x0F) << 12) |
             ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
             (uint32_t)((unsigned char)s[i + 2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < n) {
        cp = ((uint32_t)(c & 0x07) << 18) |
             ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
             ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) |
             (uint32_t)((unsigned char)s[i + 3] & 0x3F);
        return 4;
    }
    cp = 0xFFFD;
    return 1;
}

// Packed (len * 4 + class) with the historical 3-way class code: 0 = letter,
// 1 = number, 2 = other. Used by the Whisper-pattern matcher below.
static int utf8_class_at(const std::string &s, size_t i) {
    uint32_t cp = 0;
    const int len = utf8_decode(s, i, cp);
    int cls = unicode_class(cp);
    if (cls == 0) cls = 0;
    else if (cls == 1) cls = 1;
    else cls = 2;  // \s and symbols both take the "other" branch there
    return len * 4 + cls;
}

// Byte-run iterator: yields (start, length) byte offsets of one regex match.
struct PatMatchIter {
    const std::string &s;
    size_t pos = 0;
    bool parse_specials = true;
    bool digit_runs = true;  // \p{N}{1,3} (Whisper) vs \p{N} (Qwen/cl100k)
    bool qwen_pattern = false;  // use the Qwen2/cl100k family matcher below

    explicit PatMatchIter(const std::string &s_in) : s(s_in) {}

    // Extend a run over consecutive letters (\p{L}+) from *end; returns true
    // if at least one char was consumed. Handles mixed ASCII/Unicode words
    // (e.g. "estás" — the ASCII isalpha loop alone would stop at 'á').
    bool extend_letters(size_t &end) {
        const size_t n = s.size();
        bool any = false;
        while (end < n) {
            const unsigned char c = (unsigned char)s[end];
            if (c < 0x80) {
                if (!isalpha(c)) break;
                ++end;
                any = true;
            } else {
                const int cls = utf8_class_at(s, end);
                if (cls % 4 != 0) break;
                end += cls / 4;
                any = true;
            }
        }
        return any;
    }

    // Extend a run over consecutive digits; same mixed handling. With
    // `digit_runs == false` (the Qwen/cl100k pattern) `\p{N}` matches exactly
    // one digit, so the caller must not extend at all.
    bool extend_digits(size_t &end) {
        if (!digit_runs) return false;
        const size_t n = s.size();
        bool any = false;
        while (end < n) {
            const unsigned char c = (unsigned char)s[end];
            if (c < 0x80) {
                if (!isdigit(c)) break;
                ++end;
                any = true;
            } else {
                const int cls = utf8_class_at(s, end);
                if (cls % 4 != 1) break;
                end += cls / 4;
                any = true;
            }
        }
        return any;
    }

    // Match the "'s" / "'t" / ... alternation at `from`; returns the token
    // length or 0.
    size_t match_contraction(size_t from) {
        static const char *pats[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
        for (const char *p : pats) {
            const size_t pl = strlen(p);
            if (s.size() - from >= pl && memcmp(s.data() + from, p, pl) == 0) {
                return pl;
            }
        }
        return 0;
    }

    // Same, ASCII case-insensitive — the Qwen pattern spells the group
    // `(?i:'s|'t|...)`, so "'S" and "'T" are contractions too.
    size_t match_contraction_ci(size_t from) {
        static const char *pats[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
        if (s[from] != '\'') return 0;
        for (const char *p : pats) {
            const size_t pl = strlen(p);
            if (s.size() - from < pl) continue;
            bool hit = true;
            for (size_t i = 0; i < pl && hit; ++i) {
                hit = tolower((unsigned char)s[from + i]) == (unsigned char)p[i];
            }
            if (hit) return pl;
        }
        return 0;
    }

    // Character-class flags for the Qwen/cl100k-family matcher.
    enum { C_LETTER = 1, C_DIGIT = 2, C_SPACE = 4, C_CRLF = 8, C_OTHER = 16 };

    static int char_flags(const std::string &s, size_t i, size_t *out_len = nullptr) {
        uint32_t cp = 0;
        const int len = utf8_decode(s, i, cp);
        if (out_len) *out_len = (size_t)len;
        int f;
        switch (unicode_class(cp)) {
            case 0:  f = C_LETTER; break;
            case 1:  f = C_DIGIT;  break;
            case 2:  f = C_SPACE;  break;
            default: f = C_OTHER;  break;
        }
        if (cp == '\r' || cp == '\n') f |= C_CRLF;
        return f;
    }

    // -----------------------------------------------------------------------
    // Qwen2/cl100k-family pattern — what YuE2's qwen.tiktoken is pre-split
    // with (tokenization_yue2.py, verbatim):
    //
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    // | [^\r\n\p{L}\p{N}]? \p{L}+
    // | \p{N}
    // | " ?" [^\s\p{L}\p{N}]+ [\r\n]*
    // | \s* [\r\n]+
    // | \s+ (?!\S)
    // | \s+
    //
    // Python's re is leftmost-first with greedy quantifiers, and the choice
    // between alternatives decides which bytes reach the BPE together, so it
    // decides the ids. Each branch below reproduces one alternative including
    // its backtracking behaviour; see scripts/ ... for the piece-level diff
    // against the reference (`regex.findall`).
    // -----------------------------------------------------------------------
    bool next_qwen(size_t &start, size_t &end) {
        const size_t n = s.size();
        while (pos < n) {
            start = pos;
            size_t len0 = 1;
            const int k0 = char_flags(s, pos, &len0);

            // (1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
            const size_t cl = match_contraction_ci(pos);
            if (cl) {
                end = pos + cl;
                pos = end;
                return true;
            }

            // (2) [^\r\n\p{L}\p{N}]? \p{L}+
            //     A letter starts a word run; any other char that is neither
            //     \r\n nor a letter/digit can prefix one letter run (so
            //     "-fi" / "[Tags" / " R" stay together as one piece).
            if (k0 & C_LETTER) {
                end = pos;
                extend_letters(end);
                pos = end;
                return true;
            }
            if (!(k0 & (C_LETTER | C_DIGIT | C_CRLF))) {
                const size_t j = pos + len0;
                if (j < n && (char_flags(s, j) & C_LETTER)) {
                    end = j;
                    extend_letters(end);
                    pos = end;
                    return true;
                }
            }

            // (3) \p{N} — exactly one digit (no `{1,3}` here).
            if (k0 & C_DIGIT) {
                end = pos + len0;
                pos = end;
                return true;
            }

            // (4) " ?" [^\s\p{L}\p{N}]+ [\r\n]*
            //     Optional single literal space, then a run of symbols. The
            //     choice of ` ?` is not a preference: with a space at `pos` the
            //     empty-prefix form cannot match either (a space is \s), so
            //     there is nothing to backtrack into.
            {
                size_t j = pos;
                if (s[pos] == ' ') j += 1;
                size_t e = j;
                while (e < n && (char_flags(s, e) & C_OTHER)) e += char_len(e);
                if (e > j) {
                    while (e < n && (char_flags(s, e) & C_CRLF)) e += char_len(e);
                    end = e;
                    pos = e;
                    return true;
                }
            }

            // (5) \s* [\r\n]+ — a whitespace run holding a newline. `\s*` is
            //     greedy and `[\r\n]+` must end the match, so the match is the
            //     run up to the end of its LAST newline run.
            if (k0 & C_SPACE) {
                size_t q = pos;
                while (q < n && (char_flags(s, q) & C_SPACE)) q += char_len(q);

                size_t e5 = pos;
                for (size_t i = pos; i < q;) {
                    if (!(char_flags(s, i) & C_CRLF)) {
                        i += char_len(i);
                        continue;
                    }
                    size_t j = i;
                    while (j < q && (char_flags(s, j) & C_CRLF)) j += char_len(j);
                    e5 = j;
                    i = j;
                }
                if (e5 > pos) {
                    end = e5;
                    pos = e5;
                    return true;
                }

                // (6) \s+ (?!\S) and (7) \s+ — whitespace without a newline.
                //     Greedy `\s+` backtracks until a non-\S char follows, so
                //     the run loses its last char unless the run is a single
                //     char or ends the string (end of input never is \S).
                size_t last = pos;
                for (size_t i = pos + len0; i < q;) {
                    last = i;
                    i += char_len(i);
                }
                if (q >= n || last == pos) {
                    end = q;
                    pos = q;
                    return true;
                }
                end = last;
                pos = last;
                return true;
            }

            // Every codepoint falls in one of the four classes above, so this
            // is only a safety net for malformed UTF-8.
            end = pos + len0;
            pos = end;
            return true;
        }
        return false;
    }

    size_t char_len(size_t i) const {
        size_t len = 1;
        char_flags(s, i, &len);
        return len;
    }

    // true if a run [pos, end) was produced.
    bool next(size_t &start, size_t &end) {
        if (qwen_pattern) return next_qwen(start, end);
        const size_t n = s.size();
        while (pos < n) {
            const unsigned char c = (unsigned char)s[pos];
            if (parse_specials && c == '<' && pos + 1 < n && s[pos + 1] == '|') {
                // Special token run: everything up to the closing "|>".
                size_t close = s.find("|>", pos + 2);
                if (close == std::string::npos) close = n - 1;
                start = pos;
                end = close + 2;
                pos = end;
                return true;
            }
            start = pos;
            if (c == ' ') {
                // Whitespace handling mirrors the pat alternation:
                //   trailing spaces (not followed by non-space) →
                //     `\s+(?!\S)` consumes the whole run;
                //   a SINGLE space before a word → absorbed by the
                //     ` ?\p{L}+` / ` ?\p{N}+` / ` ?[^...]+` variants;
                //   two or more spaces before a word → the first space is
                //     skipped (no alternative matches it; re.findall moves
                //     one position ahead), the rest starts the word run.
                size_t q = pos;
                while (q < n && s[q] == ' ') ++q;
                if (q >= n) { end = q; pos = q; return true; }
                if (q > pos + 1) { ++pos; continue; }
                pos = q; // single space: run starts at `start` (the space)
                // fall through to classify the char at the new pos.
                return consume_after_space(start, end);
            }
            if (c < 0x80) {
                if (c == '\'') {
                    const size_t pl = match_contraction(pos);
                    end = pos + (pl ? pl : 1);
                    pos = end;
                    return true;
                }
                if (isalpha(c)) {
                    end = pos + 1;
                    extend_letters(end);
                    pos = end;
                    return true;
                }
                if (isdigit(c)) {
                    end = pos + 1;
                    extend_digits(end);
                    pos = end;
                    return true;
                }
                end = pos + 1;
                while (end < n && (unsigned char)s[end] < 0x80 &&
                       !isalnum((unsigned char)s[end]) &&
                       s[end] != ' ' && s[end] != '\'' &&
                       !(parse_specials && s[end] == '<' && end + 1 < n && s[end + 1] == '|'))
                    ++end;
                pos = end;
                return true;
            }
            // Non-ASCII: \p{L}+ run if letter, else a single codepoint
            // ([^\s\p{L}\p{N}] matches exactly one non-ASCII char).
            {
                const int cls = utf8_class_at(s, pos);
                const int len = cls / 4;
                const int kind = cls % 4;
                end = pos + len;
                if (kind == 0) extend_letters(end);
                else if (kind == 1) extend_digits(end);
                pos = end;
                return true;
            }
        }
        return false;
    }

    // Classify the char at `pos` after a single absorbed space; the run
    // spans [run_start, end).
    bool consume_after_space(size_t run_start, size_t &end) {
        (void)run_start;
        const size_t n = s.size();
        const unsigned char c = (unsigned char)s[pos];
        if (c < 0x80) {
            if (c == '\'') {
                const size_t pl = match_contraction(pos);
                end = pos + (pl ? pl : 1);
                pos = end;
                return true;
            }
            if (isalpha(c)) {
                end = pos + 1;
                extend_letters(end);
                pos = end;
                return true;
            }
            if (isdigit(c)) {
                end = pos + 1;
                extend_digits(end);
                pos = end;
                return true;
            }
            end = pos + 1;
            while (end < n && (unsigned char)s[end] < 0x80 &&
                   !isalnum((unsigned char)s[end]) &&
                   s[end] != ' ' && s[end] != '\'' &&
                   !(parse_specials && s[end] == '<' && end + 1 < n && s[end + 1] == '|'))
                ++end;
            pos = end;
            return true;
        }
        {
            const int cls = utf8_class_at(s, pos);
            const int len = cls / 4;
            const int kind = cls % 4;
            end = pos + len;
            if (kind == 0) extend_letters(end);
            else if (kind == 1) extend_digits(end);
            pos = end;
            return true;
        }
    }
};

// ---------------------------------------------------------------------------
// GGUF loading
// ---------------------------------------------------------------------------
static uint64_t pair_key(int32_t left, int32_t right)
{
    return (uint64_t(uint32_t(left)) << 32) | uint32_t(right);
}

bool TiktokenTokenizer::load_from_gguf(gguf_context *ctx_gguf) {
    ranks.clear();
    special_tokens.clear();
    special_ids.clear();
    bytes_by_rank.clear();
    pair_merges_.clear();
    loaded = false;
    if (!ctx_gguf) return false;

    const int64_t k_tok = gguf_find_key(ctx_gguf, (key_prefix + "tokens_b64").c_str());
    const int64_t k_sp  = gguf_find_key(ctx_gguf, (key_prefix + "specials").c_str());
    const int64_t k_base = gguf_find_key(ctx_gguf, (key_prefix + "special_base").c_str());
    if (k_tok < 0 || k_sp < 0 || k_base < 0) return false;

    // Mergeable ranks, in file order — rank i is the i-th token. The bytes
    // are stored base64-encoded (ASCII-safe GGUF strings).
    const int64_t n = gguf_get_arr_n(ctx_gguf, k_tok);
    ranks.reserve((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        const std::string b64 = gguf_get_arr_str(ctx_gguf, k_tok, i);
        std::string bytes;
        bytes.reserve(b64.size() * 3 / 4);
        uint32_t acc = 0;
        int nbits = 0;
        for (unsigned char c : b64) {
            int v;
            if (c >= 'A' && c <= 'Z') v = c - 'A';
            else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
            else if (c >= '0' && c <= '9') v = c - '0' + 52;
            else if (c == '+') v = 62;
            else if (c == '/') v = 63;
            else if (c == '=') break;
            else continue;
            acc = (acc << 6) | v;
            nbits += 6;
            if (nbits >= 8) {
                nbits -= 8;
                bytes += (char)((acc >> nbits) & 0xFF);
            }
        }
        ranks.emplace(std::move(bytes), (int32_t)i);
    }

    special_base = (int32_t)gguf_get_val_u32(ctx_gguf, k_base);

    const int64_t ns = gguf_get_arr_n(ctx_gguf, k_sp);
    special_tokens.reserve((size_t)ns);
    special_ids.reserve((size_t)ns);
    for (int64_t i = 0; i < ns; ++i) {
        special_tokens.emplace_back(gguf_get_arr_str(ctx_gguf, k_sp, i));
        special_ids.push_back((int32_t)(special_base + i));
    }
    n_vocab = (int32_t)(n + ns);

    const int64_t merge_key = gguf_find_key(ctx_gguf, (key_prefix + "pair_merges").c_str());
    if (merge_key >= 0) {
        const size_t count = gguf_get_arr_n(ctx_gguf, merge_key);
        if (gguf_get_arr_type(ctx_gguf, merge_key) != GGUF_TYPE_INT32 || count % 3 != 0) {
            return false;
        }
        const auto *merges = static_cast<const int32_t *>(gguf_get_arr_data(ctx_gguf, merge_key));
        pair_merges_.reserve(count / 3);
        for (size_t i = 0; i < count; i += 3) {
            if (merges[i] < 0 || merges[i] >= n || merges[i + 1] < 0 || merges[i + 1] >= n ||
                merges[i + 2] < 0 || merges[i + 2] >= n) {
                return false;
            }
            pair_merges_.emplace(pair_key(merges[i], merges[i + 1]),
                                 std::make_pair(static_cast<int32_t>(i / 3), merges[i + 2]));
        }
    }

    RS_LOG_INFO("[tiktoken] loaded: %d ranks + %d specials (%d total)",
                (int)n, (int)ns, (int)n_vocab);
    loaded = true;
    return true;
}

// ---------------------------------------------------------------------------
// Raw qwen.tiktoken / *-merge-file loading (checkpoint-native BPE tables).
//
// One line per mergeable token: base64(bytes) rank. The rank column is the id,
// so the table is complete on its own; specials are the caller's business.
// ---------------------------------------------------------------------------
bool TiktokenTokenizer::load_from_tiktoken_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        RS_LOG_ERR("[tiktoken] cannot open %s", path.c_str());
        return false;
    }
    ranks.clear();
    special_tokens.clear();
    special_ids.clear();
    pair_merges_.clear();
    std::string line;
    int32_t max_rank = -1;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const std::string b64 = line.substr(0, sp);
        const int32_t rank = (int32_t)strtol(line.c_str() + sp + 1, nullptr, 10);
        std::string bytes;
        bytes.reserve(b64.size() * 3 / 4);
        uint32_t acc = 0;
        int nbits = 0;
        for (unsigned char c : b64) {
            int v;
            if (c >= 'A' && c <= 'Z') v = c - 'A';
            else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
            else if (c >= '0' && c <= '9') v = c - '0' + 52;
            else if (c == '+') v = 62;
            else if (c == '/') v = 63;
            else if (c == '=') break;
            else continue;
            acc = (acc << 6) | v;
            nbits += 6;
            if (nbits >= 8) {
                nbits -= 8;
                bytes += (char)((acc >> nbits) & 0xFF);
            }
        }
        if (rank > max_rank) max_rank = rank;
        ranks.emplace(std::move(bytes), rank);
    }
    special_base = max_rank + 1;
    n_vocab = special_base;
    bytes_by_rank.clear();
    loaded = !ranks.empty();
    RS_LOG_INFO("[tiktoken] %s: %zu ranks", path.c_str(), ranks.size());
    return loaded;
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------
std::vector<int32_t> TiktokenTokenizer::encode(const std::string &text) const {
    // The normalizer is a no-op for already-composed text, so this is only ever
    // a different token stream for input that arrived decomposed.
    const std::string normalized = nfc_normalize ? rs::Utf8NormalizeNfc(text) : std::string();
    const std::string &t = nfc_normalize ? normalized : text;

    std::vector<int32_t> ids;
    if (!loaded || ranks.empty()) {
        // Byte-level fallback (ids are clamped to the byte space).
        for (unsigned char c : t) ids.push_back((int32_t)c);
        return ids;
    }

    PatMatchIter it(t);
    it.parse_specials = (pattern == TiktokenPattern::Whisper);
    it.digit_runs = (pattern == TiktokenPattern::Whisper);
    it.qwen_pattern = (pattern == TiktokenPattern::Qwen);
    size_t start = 0, end = 0;
    while (it.next(start, end)) {
        const bool is_special =
            it.parse_specials &&
            (t[start] == '<' && start + 1 < t.size() && t[start + 1] == '|');
        if (is_special) {
            // Leftmost-longest special match.
            size_t best_len = 0;
            int32_t best_id = -1;
            for (size_t si = 0; si < special_tokens.size(); ++si) {
                const std::string &sp = special_tokens[si];
                if (sp.size() <= (end - start) &&
                    t.compare(start, sp.size(), sp) == 0 &&
                    sp.size() > best_len) {
                    best_len = sp.size();
                    best_id = special_ids[si];
                }
            }
            if (best_id >= 0) {
                ids.push_back(best_id);
                // Any remainder of the run past the matched special is
                // ordinary text — encode it with the BPE below.
                if (best_len < (end - start))
                    encode_bytes(t.data() + start + best_len,
                                 end - start - best_len, ids);
                continue;
            }
            // Unknown special → encode its bytes as ordinary text.
            encode_bytes(t.data() + start, end - start, ids);
            continue;
        }
        encode_bytes(t.data() + start, end - start, ids);
    }
    return ids;
}

std::vector<int32_t> TiktokenTokenizer::encode_with_specials(const std::string &text) const
{
    std::vector<int32_t> ids;
    size_t start = 0;
    while (start < text.size()) {
        size_t next = text.size();
        size_t length = 0;
        int32_t token = -1;
        for (size_t i = 0; i < special_tokens.size(); ++i) {
            const auto &special = special_tokens[i];
            if (special.empty()) continue;
            const size_t pos = text.find(special, start);
            if (pos < next || (pos == next && special.size() > length)) {
                next = pos;
                length = special.size();
                token = special_ids[i];
            }
        }
        const auto ordinary = encode(text.substr(start, next - start));
        ids.insert(ids.end(), ordinary.begin(), ordinary.end());
        if (token >= 0) ids.push_back(token);
        start = next + length;
    }
    return ids;
}

std::string TiktokenTokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0) continue;
        if (id >= special_base) {
            const size_t si = (size_t)(id - special_base);
            if (si < special_tokens.size()) out += special_tokens[si];
            continue;
        }
        out += rank_bytes(id);
    }
    return out;
}

void TiktokenTokenizer::encode_bytes(const char *bytes, size_t len,
                                     std::vector<int32_t> &ids) const {
    // Byte-level BPE over one regex run (tiktoken _byte_pair_merge):
    // each byte starts as its rank (NOT the byte value — the mergeable rank
    // table maps single bytes to arbitrary ranks, e.g. ' ' → 220), then
    // greedily merge the pair with the lowest rank until no merge applies.
    if (len == 0) return;
    std::vector<int32_t> parts;
    parts.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        const std::string b(1, bytes[i]);
        auto it = ranks.find(b);
        parts.push_back(it != ranks.end() ? it->second
                                          : (int32_t)(unsigned char)bytes[i]);
    }

    while (parts.size() > 1) {
        int32_t best_rank = INT32_MAX;
        int32_t best_token = -1;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            int32_t rank;
            int32_t token;
            if (!pair_merges_.empty()) {
                const auto hit = pair_merges_.find(pair_key(parts[i], parts[i + 1]));
                if (hit == pair_merges_.end()) continue;
                rank = hit->second.first;
                token = hit->second.second;
            } else {
                const std::string left = rank_bytes(parts[i]);
                const std::string right = rank_bytes(parts[i + 1]);
                if (left.empty() || right.empty()) continue;
                const auto hit = ranks.find(left + right);
                if (hit == ranks.end()) continue;
                rank = token = hit->second;
            }
            if (rank < best_rank) {
                best_rank = rank;
                best_token = token;
                best_idx = i;
            }
        }
        if (best_token < 0) break;
        parts[best_idx] = best_token;
        parts.erase(parts.begin() + best_idx + 1);
    }
    ids.insert(ids.end(), parts.begin(), parts.end());
}

std::string TiktokenTokenizer::rank_bytes(int32_t rank) const {
    // Invert the rank table for merge keys. Called O(len) times per merge,
    // so we lazily build the inverse once and cache it.
    if (bytes_by_rank.empty()) {
        bytes_by_rank.assign((size_t)n_vocab, std::string());
        for (const auto &kv : ranks) {
            if (kv.second >= 0 && kv.second < n_vocab)
                bytes_by_rank[kv.second] = kv.first;
        }
    }
    if (rank < 0 || rank >= (int32_t)bytes_by_rank.size()) return std::string();
    return bytes_by_rank[rank];
}

} // namespace rstk
