#include "rs_nfc.h"

#include "rs_nfc_tables.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rs {

namespace {

using namespace nfc_tables;

// -----------------------------------------------------------------------------
// UTF-8
// -----------------------------------------------------------------------------
// Strict decoding: overlong forms, surrogates and truncated sequences all fail,
// and the caller then leaves the text untouched.

bool Utf8Decode(const std::string &s, std::vector<uint32_t> &out)
{
    out.clear();
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = (unsigned char)s[i];
        uint32_t cp = 0;
        int extra = 0;
        if (b0 < 0x80) {
            cp = b0;
        } else if ((b0 & 0xE0) == 0xC0) {
            cp = b0 & 0x1Fu;
            extra = 1;
        } else if ((b0 & 0xF0) == 0xE0) {
            cp = b0 & 0x0Fu;
            extra = 2;
        } else if ((b0 & 0xF8) == 0xF0) {
            cp = b0 & 0x07u;
            extra = 3;
        } else {
            return false;
        }
        if (i + (size_t)extra >= n) {
            return false; // continuation bytes run past the end of the string
        }
        for (int k = 1; k <= extra; ++k) {
            const unsigned char bx = (unsigned char)s[i + (size_t)k];
            if ((bx & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (bx & 0x3Fu);
        }
        const uint32_t minimum = extra == 0 ? 0 : (extra == 1 ? 0x80u : (extra == 2 ? 0x800u : 0x10000u));
        if (cp < minimum || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            return false;
        }
        out.push_back(cp);
        i += (size_t)extra + 1;
    }
    return true;
}

void Utf8Encode(const std::vector<uint32_t> &cps, std::string &out)
{
    out.clear();
    out.reserve(cps.size() * 2 + 8);
    for (uint32_t cp : cps) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
}

// -----------------------------------------------------------------------------
// Table lookups (all tables are sorted for binary search)
// -----------------------------------------------------------------------------

const Decomp *FindDecomp(uint32_t cp)
{
    const Decomp *begin = DECOMP;
    const Decomp *end = DECOMP + DECOMP_COUNT;
    const Decomp *it = std::lower_bound(begin, end, cp,
                                        [](const Decomp &e, uint32_t v) { return e.cp < v; });
    return (it != end && it->cp == cp) ? it : nullptr;
}

int CombiningClass(uint32_t cp)
{
    const Ccc *begin = CCC;
    const Ccc *end = CCC + CCC_COUNT;
    const Ccc *it = std::lower_bound(begin, end, cp,
                                     [](const Ccc &e, uint32_t v) { return e.cp < v; });
    return (it != end && it->cp == cp) ? (int)it->value : 0;
}

// Hangul: SBase = AC00, LBase = 1100, VBase = 1161, TBase = 11A7, VCount = 21,
// TCount = 28, NCount = 588 — the algorithmic decomposition of UAX #15.
const uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
const int kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount;
const uint32_t kSCount = (uint32_t)kLCount * (uint32_t)kNCount;

bool DecomposeHangul(uint32_t cp, uint32_t out[3], int &n)
{
    if (cp < kSBase || cp >= kSBase + kSCount) {
        return false;
    }
    const uint32_t index = cp - kSBase;
    out[0] = kLBase + index / (uint32_t)kNCount;
    out[1] = kVBase + (index % (uint32_t)kNCount) / (uint32_t)kTCount;
    n = 2;
    const uint32_t t = index % (uint32_t)kTCount;
    if (t != 0) {
        out[2] = kTBase + t;
        n = 3;
    }
    return true;
}

bool FindComposition(uint32_t first, uint32_t second, uint32_t &composed)
{
    // Hangul: L + V and LV + T.
    if (first >= kLBase && first < kLBase + (uint32_t)kLCount &&
        second >= kVBase && second < kVBase + (uint32_t)kVCount) {
        composed = kSBase + ((first - kLBase) * (uint32_t)kVCount + (second - kVBase)) *
                            (uint32_t)kTCount;
        return true;
    }
    if (first >= kSBase && first < kSBase + kSCount && (first - kSBase) % (uint32_t)kTCount == 0 &&
        second > kTBase && second < kTBase + (uint32_t)kTCount) {
        composed = first + (second - kTBase);
        return true;
    }

    const Comp *begin = COMP;
    const Comp *end = COMP + COMP_COUNT;
    const Comp *it = std::lower_bound(begin, end, std::make_pair(first, second),
                                      [](const Comp &e, const std::pair<uint32_t, uint32_t> &v) {
                                          return e.first < v.first ||
                                                 (e.first == v.first && e.second < v.second);
                                      });
    if (it != end && it->first == first && it->second == second) {
        composed = it->composed;
        return true;
    }
    return false;
}

} // namespace

std::string Utf8NormalizeNfc(const std::string &text)
{
    std::vector<uint32_t> cps;
    if (!Utf8Decode(text, cps)) {
        return text;
    }

    // ---- 1. Full canonical decomposition (recursive, precomputed in the table) ----
    std::vector<uint32_t> decomposed;
    decomposed.reserve(cps.size() + 8);
    for (uint32_t cp : cps) {
        uint32_t hangul[3];
        int n = 0;
        if (DecomposeHangul(cp, hangul, n)) {
            decomposed.insert(decomposed.end(), hangul, hangul + n);
            continue;
        }
        const Decomp *entry = FindDecomp(cp);
        if (entry) {
            decomposed.insert(decomposed.end(), DECOMP_POOL + entry->offset,
                              DECOMP_POOL + entry->offset + entry->len);
        } else {
            decomposed.push_back(cp);
        }
    }

    // ---- 2. Canonical ordering: stable sort by combining class within each run ----
    for (size_t i = 0; i < decomposed.size();) {
        if (CombiningClass(decomposed[i]) == 0) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < decomposed.size() && CombiningClass(decomposed[j]) != 0) {
            ++j;
        }
        std::stable_sort(decomposed.begin() + i, decomposed.begin() + j,
                         [](uint32_t a, uint32_t b) {
                             return CombiningClass(a) < CombiningClass(b);
                         });
        i = j;
    }

    // ---- 3. Canonical composition ----
    // A character is blocked from the last starter when something with a smaller
    // combining class sits between them; `last_class` is the class of the last
    // character appended, which is exactly what the blocking rule tests.
    std::vector<uint32_t> composed;
    composed.reserve(decomposed.size());
    size_t starter = SIZE_MAX;
    int last_class = 0;
    for (uint32_t cp : decomposed) {
        const int cc = CombiningClass(cp);
        if (starter != SIZE_MAX) {
            uint32_t merged = 0;
            const bool not_blocked = (last_class == 0) || (last_class < cc);
            if (not_blocked && FindComposition(composed[starter], cp, merged)) {
                composed[starter] = merged;
                continue;
            }
        }
        if (cc == 0) {
            starter = composed.size();
        }
        last_class = cc;
        composed.push_back(cp);
    }

    std::string out;
    Utf8Encode(composed, out);
    return out;
}

} // namespace rs
