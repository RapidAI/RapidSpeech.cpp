// Unicode NFC normalization (canonical decomposition + ordering + composition).
//
// Text tokenizers that feed a BPE model must see the same normalized text the
// Python reference does; `yue2` for instance calls
// `unicodedata.normalize("NFC", text)` before `encode_ordinary`. This is the
// same operation, table-driven from rs_nfc_tables.h (regenerate with
// scripts/gen_nfc_tables.py), with Hangul handled algorithmically.

#pragma once

#include <string>

namespace rs {

// Returns the NFC form of `text`. Input that is not valid UTF-8 is returned
// unchanged, so byte-level tokenizers keep seeing the bytes they would have
// seen without normalization.
std::string Utf8NormalizeNfc(const std::string &text);

} // namespace rs
