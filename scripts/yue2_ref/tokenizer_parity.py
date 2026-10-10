#!/usr/bin/env python3
"""Diff the C++ tiktoken port against the reference encoder (YuE2 = Qwen2 pattern).

The pre-split regex decides which bytes reach the BPE together, so it decides
the ids: the YuE2 pattern keeps `"-fi"`, `"[Tags"`, `" R"`, `"]\\n"` and the
last space of a run as single pieces. `tiktoken_bpe.cpp` reproduces those
alternatives and their backtracking; this script proves it case by case.

    python scripts/yue2_ref/tokenizer_parity.py [--merge-file qwen.tiktoken]
                                               [--dir /path/to/YuE2-3B] [--keep]

Needs `tiktoken` + `regex` (the reference) and clang++ (the harness). Exit code
1 if any case's ids differ.
"""
from __future__ import annotations

import argparse
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Verbatim from yue2/tokenization_yue2.py.
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>", "<S>", "<X>",
            "<mask>", "<sep>"] + [f"<extra_{i}>" for i in range(200)]
SPECIALS[204:206] = ["<abc>", "</abc>"]

INSTR_FULL = ("Generate a chord-annotated ABC transcription, then generate music with "
              "codec tokens from the given conditions.")


def build_reference(merge_file: Path):
    import tiktoken

    ranks = {base64.b64decode(t): int(r) for t, r in
             (line.split() for line in merge_file.read_bytes().splitlines() if line)}
    if len(ranks) != 151643:
        raise SystemExit(f"{merge_file}: expected 151643 ranks, got {len(ranks)}")
    return tiktoken.Encoding("YuE2", pat_str=PATTERN, mergeable_ranks=ranks,
                             special_tokens={s: i + len(ranks)
                                             for i, s in enumerate(SPECIALS)})


def corpus() -> list[str]:
    doc = [INSTR_FULL]
    styles = ["upbeat pop, female vocal", "lo-fi R&B (acoustic)", "国风, 古筝",
              "  spaced   out  ", "e.g. it's fine.", "3.14 42", "Über naïve – em—dash",
              "rock\nmetal"]
    lyrics = ["hello world", "don't stop 'til you get enough",
              "[Verse 1]\nhello\n\nworld\n", "中文测试 歌词\n第二行", "a  b   c",
              "tab\there", "·mixed· 【标注】", "emoji 🎵 ok"]
    # The prompts the model actually sees: <instr>\n[Tags]\n<style>\n[Lyrics]\n<lyrics>\n
    texts = [f"{i}\n[Tags]\n{s}\n[Lyrics]\n{l}\n" for i in doc for s in styles for l in lyrics]

    # Edge cases for each alternative of the pattern.
    texts += [
        "  abc", "   abc", "a  b", "[Verse 1]\nhello\n\nworld",
        "don't stop 'til you get enough", "3.14 42 x9", "\ttab\tx", "e.g. it's fine.",
        "?abc ==abc ---abc x'y", " \n\n  x  ", "])\n[", "Über naïve 中文测试",
        "DON'T STOP", "'S 'T 'RE 'VE 'M 'LL 'D", "‘curly’ “quotes” – dash … ellipsis",
        "n° 1⁄2 ① １２三", "IⅠ IIⅡ", "", " ", "\n", "a", "　ideographic space",
        "fullwidth Ａａ ０", "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=105\nK:D\n\"D\"d4z6f2e2d2|",
    ]
    # Decomposed spellings of the same text: the reference normalizes to NFC
    # before encoding, so the C++ encoder has to do the same (tokenizer_.nfc_normalize)
    # or these cases tokenize differently.
    texts += [
        unicodedata.normalize("NFD", "Über naïve café résumé ünïcödé"),
        unicodedata.normalize("NFD", "中文测试 ȩ́ å"),
        "ȩ́",                      # reorder + compose
        "Ǻ", "Á̊",     # two orders of the same marks
        "각",                 # Hangul jamo -> precomposed syllable
        "각", "각",             # precomposed / LV + T
        "é́",                      # repeated mark
        "q̣̇", "q̣̇",     # the UAX #15 canonical-order example
        "ḍ̇", "ḍ̇",
        "Å", "Ω", "̈́",         # singletons and a non-starter decomposition
        " ́",                            # mark with no starter to attach to
    ]
    # The reference always NFC-normalizes (tokenization_yue2.py), so that is
    # what the expected ids must come from; the C++ side gets the raw text.
    return texts, [unicodedata.normalize("NFC", t) for t in texts]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("RS_YUE2_DIR",
                                                    "/Volumes/z5_picture/resource/YuE2-3B"))
    ap.add_argument("--merge-file", default=None, help="default: <dir>/qwen.tiktoken")
    ap.add_argument("--keep", action="store_true", help="keep the temp dir")
    args = ap.parse_args()

    try:
        import tiktoken  # noqa: F401
        import regex     # noqa: F401
    except ImportError as e:
        raise SystemExit(f"pip install tiktoken regex ({e})")

    merge_file = Path(args.merge_file or Path(args.dir) / "qwen.tiktoken")
    if not merge_file.is_file():
        raise SystemExit(f"merge file not found: {merge_file}")

    enc = build_reference(merge_file)
    texts, norms = corpus()
    assert len(texts) == len(norms)

    tmp = Path(tempfile.mkdtemp(prefix="rs_tok_parity_"))
    cases, ref_ids = tmp / "cases.bin", tmp / "ref.ids"
    with cases.open("wb") as f:
        for t in texts:
            b = t.encode("utf-8")
            f.write(b"%d\n" % len(b))
            f.write(b)
            f.write(b"\n")
    with ref_ids.open("w") as f:
        for i, t in enumerate(norms):
            ids = enc.encode_ordinary(t)
            f.write("%d:%s\n" % (i, ",".join(str(x) for x in ids)))

    binary = tmp / "tiktoken_diff"
    cxx = os.environ.get("CXX", "clang++")
    cmd = [cxx, "-std=c++17", "-O1",
           f"-I{REPO / 'rapidspeech' / 'src'}", f"-I{REPO / 'include'}",
           f"-I{REPO / 'ggml' / 'include'}",
           str(Path(__file__).with_name("tiktoken_diff.cpp")),
           str(Path(__file__).with_name("tiktoken_diff_stubs.cpp")),
           str(REPO / "rapidspeech" / "src" / "frontend" / "tiktoken_bpe.cpp"),
           str(REPO / "rapidspeech" / "src" / "frontend" / "rs_nfc.cpp"),
           str(REPO / "rapidspeech" / "src" / "utils" / "rs_log.cpp"),
           "-o", str(binary)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    mine_ids = tmp / "mine.ids"
    subprocess.run([str(binary), str(merge_file), str(cases), str(mine_ids), "qwen+nfc"],
                   check=True, stdout=subprocess.DEVNULL)

    def load(p: Path) -> dict[int, list[int]]:
        out = {}
        for line in p.read_text().splitlines():
            if not line:
                continue
            k, _, v = line.partition(":")
            out[int(k)] = [int(x) for x in v.split(",")] if v else []
        return out

    ref, mine = load(ref_ids), load(mine_ids)
    bad = [k for k in sorted(ref) if ref[k] != mine.get(k)]
    print(f"{len(ref)} cases, {len(ref) - len(bad)} match, {len(bad)} mismatch")
    for k in bad[:10]:
        print(f"--- case {k}: {texts[k]!r}")
        print(f"    ref : {ref[k][:32]}")
        print(f"    mine: {mine.get(k, [])[:32]}")
    if args.keep:
        print(f"temp dir kept: {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
