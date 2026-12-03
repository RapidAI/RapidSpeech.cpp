#!/usr/bin/env python
"""Compare rs::Utf8NormalizeNfc with Python's unicodedata NFC over a corpus.

Builds the corpus, runs the standalone `nfc_parity` driver (compiled against
rapidspeech/src/frontend/rs_nfc.cpp) and diffs every entry:

    python scripts/yue2_ref/run_nfc_parity.py

Corpus: every Unicode code point, every composition pair from the generated
table, random combining-mark runs (incl. unordered ones), Hangul jamo
sequences, mixed-script text taken from the repo's own lyric/style fixtures,
and a set of invalid UTF-8 byte strings (which must pass through unchanged).
"""
import random
import struct
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "rapidspeech" / "src" / "frontend"
BIN = Path(tempfile.gettempdir()) / "rs_nfc_parity"


def composition_pairs():
    """(first, second) pairs — re-derived here so the corpus does not depend on
    the header layout, only on the same unicodedata."""
    pairs = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        d = unicodedata.decomposition(ch)
        if d and not d.startswith("<"):
            m = [int(x, 16) for x in d.split()]
            if len(m) == 2 and unicodedata.normalize("NFC", chr(m[0]) + chr(m[1])) == ch:
                pairs.append((m[0], m[1]))
    return pairs


def build_corpus():
    rng = random.Random(20261009)
    cases = []

    # 1. every code point on its own
    cases += [chr(cp).encode("utf-8") for cp in range(0x110000)
              if not (0xD800 <= cp <= 0xDFFF)]

    # 2. every composition pair, in both orders
    for a, b in composition_pairs():
        cases.append((chr(a) + chr(b)).encode("utf-8"))
        cases.append((chr(b) + chr(a)).encode("utf-8"))

    # 3. random combining-mark runs on a few starters
    marks = [cp for cp in range(0x110000)
             if not (0xD800 <= cp <= 0xDFFF) and unicodedata.combining(chr(cp))]
    starters = [0x41, 0x61, 0x4F, 0x55, 0x43, 0x63, 0x1100, 0xAC00, 0x0915, 0x05D0, 0x0645]
    for _ in range(40000):
        s = [rng.choice(starters)]
        s += [rng.choice(marks) for _ in range(rng.randint(1, 4))]
        rng.shuffle(s[1:])          # deliberately unordered input
        cases.append("".join(chr(c) for c in s).encode("utf-8"))

    # 4. Hangul: jamo sequences and precomposed syllables
    L = list(range(0x1100, 0x1113))
    V = list(range(0x1161, 0x1176))
    T = list(range(0x11A8, 0x11C3))
    for _ in range(20000):
        s = [rng.choice(L), rng.choice(V)] + ([rng.choice(T)] if rng.random() < 0.5 else [])
        s += [rng.choice(V) for _ in range(rng.randint(0, 2))]   # sometimes invalid
        cases.append("".join(chr(c) for c in s).encode("utf-8"))
    for _ in range(5000):
        cases.append(chr(rng.randrange(0xAC00, 0xD7A4)).encode("utf-8"))

    # 5. mixed text: ASCII + CJK + emoji + decomposed accents
    pool = ("abc 123 ABC" + "你好世界音乐" + "あいうえお" + "한국어"
            + "éàüñç" + "̧́̂̈" + "🎵🎸🎤" + "ω μ π λ")
    for _ in range(20000):
        n = rng.randint(1, 40)
        cases.append("".join(rng.choice(pool) for _ in range(n)).encode("utf-8"))

    # 6. the repo's own fixtures, if present
    for p in list((REPO / "examples").rglob("*.txt")) + list((REPO / "scripts").rglob("*.txt")):
        try:
            cases.append(p.read_bytes())
        except OSError:
            pass

    # 7. invalid UTF-8 — must be returned untouched
    cases += [b"\xff\xfe", b"\xc3", b"\xe4\xbd", b"\xc0\xaf", b"\xed\xa0\x80",
              b"abc\x80def", b"\xf5\x80\x80\x80", b"\xf8\x88\x80\x80\x80", b""]

    # dedupe, keep order
    seen = set()
    uniq = []
    for c in cases:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def expected(b):
    """What the C++ must return: NFC of the decoded text, or the bytes as-is
    when they are not valid UTF-8."""
    try:
        return unicodedata.normalize("NFC", b.decode("utf-8")).encode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return b


def frame(strings):
    out = bytearray()
    for s in strings:
        out += struct.pack("<I", len(s)) + s
    return bytes(out)


def unframe(blob):
    out = []
    pos = 0
    while pos + 4 <= len(blob):
        (n,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        out.append(blob[pos:pos + n])
        pos += n
    return out


def main():
    print(f"unicodedata {unicodedata.unidata_version}")
    src = FRONTEND / "rs_nfc.cpp"
    if not BIN.exists() or BIN.stat().st_mtime < src.stat().st_mtime:
        cmd = ["clang++", "-std=c++17", "-O2", f"-I{FRONTEND}", str(Path(__file__).parent / "nfc_parity.cpp"),
               str(src), "-o", str(BIN)]
        print("compiling:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    corpus = build_corpus()
    print(f"corpus: {len(corpus)} strings")
    with tempfile.TemporaryDirectory() as td:
        cin = Path(td) / "corpus.bin"
        cout = Path(td) / "out.bin"
        cin.write_bytes(frame(corpus))
        subprocess.run([str(BIN), str(cin), str(cout)], check=True)
        got = unframe(cout.read_bytes())

    if len(got) != len(corpus):
        print(f"FAIL: driver returned {len(got)} of {len(corpus)} strings", file=sys.stderr)
        return 1

    bad = 0
    for b, g in zip(corpus, got):
        e = expected(b)
        if e != g:
            bad += 1
            if bad <= 20:
                print(f"MISMATCH in={b!r}\n  py={e!r}\n  cpp={g!r}")
                print(f"  in  {[hex(ord(c)) for c in b.decode('utf-8', 'replace')]}")
                print(f"  py  {[hex(ord(c)) for c in e.decode('utf-8', 'replace')]}")
                print(f"  cpp {[hex(ord(c)) for c in g.decode('utf-8', 'replace')]}")
    if bad:
        print(f"FAIL: {bad}/{len(corpus)} mismatches", file=sys.stderr)
        return 1
    print(f"OK: {len(corpus)}/{len(corpus)} match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
