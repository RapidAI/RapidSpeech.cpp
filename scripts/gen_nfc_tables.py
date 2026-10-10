#!/usr/bin/env python
"""Generate rapidspeech/src/frontend/rs_nfc_tables.h (Unicode NFC tables).

Derived from Python's unicodedata (the same UCD the Python reference
implementations normalize with), so no Unicode data files need to be vendored:

  kDecomp    full canonical decomposition of every character that has one
             (compatibility decompositions excluded, Hangul handled in code)
  kCcc       canonical combining class, only for the ~900 nonzero entries
  kComp      canonical composition pairs: the primary composites, derived by
             asking unicodedata.normalize('NFC', A + B) == C rather than by
             reimplementing the exclusion rules

    python scripts/gen_nfc_tables.py [output]
"""
import sys
import unicodedata
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           "rapidspeech/src/frontend/rs_nfc_tables.h")

HANGUL_S_BASE, HANGUL_S_LAST = 0xAC00, 0xD7A3


def is_hangul_syllable(cp):
    return HANGUL_S_BASE <= cp <= HANGUL_S_LAST


decomps = []      # [(cp, [full canonical decomposition])]
comps = []        # [(a, b, composed)]
ccc = []          # [(cp, value)]

for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF or is_hangul_syllable(cp):
        continue
    ch = chr(cp)
    d = unicodedata.decomposition(ch)
    if d and not d.startswith("<"):
        mapping = [int(x, 16) for x in d.split()]
        # A primary composite is exactly what NFC puts back together; asking the
        # normalizer keeps the composition-exclusion rules out of this script.
        if len(mapping) == 2 and unicodedata.normalize(
                "NFC", chr(mapping[0]) + chr(mapping[1])) == ch:
            comps.append((mapping[0], mapping[1], cp))
        decomps.append((cp, [ord(c) for c in unicodedata.normalize("NFD", ch)]))
    value = unicodedata.combining(ch)
    if value:
        ccc.append((cp, value))

# The composition table is searched with a binary search, so it is emitted
# sorted by (first, second) — the order the C++ lookup needs.
comps.sort()

# Hangul syllables are the bulk of the decompositions; algorithmic in C++.
pool = []
offsets = []
for cp, seq in decomps:
    offsets.append((cp, len(pool), len(seq)))
    pool.extend(seq)

lines = []
lines.append("// Auto-generated Unicode NFC tables (canonical decomposition,")
lines.append("// combining classes, canonical composition pairs).")
lines.append("// DO NOT EDIT MANUALLY. Regenerate via scripts/gen_nfc_tables.py.")
lines.append(f"// Unicode {unicodedata.unidata_version}: {len(offsets)} decompositions, "
             f"{len(comps)} compositions, {len(ccc)} combining classes.")
lines.append("#pragma once")
lines.append("")
lines.append("#include <cstdint>")
lines.append("")
lines.append("namespace rs {")
lines.append("namespace nfc_tables {")
lines.append("")
lines.append("struct Decomp { uint32_t cp; uint32_t offset; uint8_t len; };")
lines.append("struct Ccc { uint32_t cp; uint8_t value; };")
lines.append("struct Comp { uint32_t first; uint32_t second; uint32_t composed; };")
lines.append("")

lines.append(f"inline constexpr int DECOMP_COUNT = {len(offsets)};")
lines.append(f"inline constexpr int COMP_COUNT = {len(comps)};")
lines.append(f"inline constexpr int CCC_COUNT = {len(ccc)};")
lines.append("")

lines.append("inline constexpr uint32_t DECOMP_POOL[] = {")
for i in range(0, len(pool), 12):
    lines.append("    " + " ".join(f"0x{v:x}," for v in pool[i:i + 12]))
lines.append("};")
lines.append("")

lines.append("inline constexpr Decomp DECOMP[] = {")
for cp, offset, length in offsets:
    lines.append(f"    {{0x{cp:x}, {offset}, {length}}},")
lines.append("};")
lines.append("")

lines.append("inline constexpr Ccc CCC[] = {")
for cp, value in ccc:
    lines.append(f"    {{0x{cp:x}, {value}}},")
lines.append("};")
lines.append("")

lines.append("inline constexpr Comp COMP[] = {")
for a, b, c in comps:
    lines.append(f"    {{0x{a:x}, 0x{b:x}, 0x{c:x}}},")
lines.append("};")
lines.append("")

lines.append("} // namespace nfc_tables")
lines.append("} // namespace rs")
lines.append("")

OUT.write_text("\n".join(lines))
print(f"{OUT}: Unicode {unicodedata.unidata_version}, {len(offsets)} decompositions "
      f"({len(pool)} code points), {len(comps)} compositions, {len(ccc)} combining classes")
