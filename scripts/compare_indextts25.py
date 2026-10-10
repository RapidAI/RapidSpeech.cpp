#!/usr/bin/env python3
"""Compare IndexTTS-2.5 C++ parity dumps vs the PyTorch reference dump.

Usage:
  python3 scripts/compare_indextts25.py /tmp/idx25_ref_dump /tmp/idx25_cpp_dump

The C++ side writes .f32/.i32 files via RS_INDEXTTS2_DUMP_PROD_DIR (plus
codes.i32 / text_tokens.i32); the PT side writes .npy files (see
scripts/dump_indextts25_ref.py). Deterministic stages (spk_cond_emb, style,
ref_mel, prompt_condition, emovec, text_tokens) should be bit-close
(~90+ dB SNR); stochastic stages (codes, S_infer, cond, mel, wav) need the
C++ to run with the PT-injected codes/z0 overrides
(RS_INDEXTTS2_CODES_OVERRIDE / RS_INDEXTTS2_Z0_OVERRIDE).

Prints per-stage SNR (dB) and max abs diff.
"""

import os
import sys

import numpy as np


def load(path):
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".i32"):
        return np.fromfile(path, dtype=np.int32)
    return np.fromfile(path, dtype=np.float32)


def snr_db(ref, tst):
    ref = ref.astype(np.float64).ravel()
    tst = tst.astype(np.float64).ravel()
    if ref.shape != tst.shape:
        return None
    num = np.sum(ref * ref)
    den = np.sum((ref - tst) ** 2)
    if den == 0:
        return float("inf")
    if num == 0:
        return float("-inf") if den > 0 else float("inf")
    return 10 * np.log10(num / den)


def main():
    pt_dir = sys.argv[1]
    cpp_dir = sys.argv[2]

    # name -> deterministic
    stages = [
        ("spk_cond_emb", True),
        ("style", True),
        ("ref_mel", True),
        ("prompt_condition", True),
        ("emovec", True),
        ("text_tokens", True),
        ("codes", False),
        ("S_infer", False),
        ("cond", False),
        ("z0", False),
        ("mel", False),
        ("wav", False),
    ]
    for name, det in stages:
        pt_path = os.path.join(pt_dir, name + ".npy")
        cpp_path = os.path.join(cpp_dir, name + (".i32" if name in
                                                 ("codes", "text_tokens")
                                                 else ".f32"))
        if not os.path.exists(pt_path):
            print(f"{name:20s} PT MISSING")
            continue
        if not os.path.exists(cpp_path):
            print(f"{name:20s} CPP MISSING")
            continue
        pt = load(pt_path)
        cpp = load(cpp_path)
        if pt.size != cpp.size:
            print(f"{name:20s} SIZE MISMATCH pt={pt.size} cpp={cpp.size}")
            continue
        # .f32 dumps are flat — reinterpret with the PT shape for elementwise
        # comparison (C++ writes (T, C) C-fast = same flat order as .npy).
        cpp = cpp.reshape(pt.shape)
        if name in ("codes", "text_tokens"):
            n = min(len(pt), len(cpp))
            same = bool((pt[:n] == cpp[:n]).all()) and len(pt) == len(cpp)
            if same:
                print(f"{name:20s} IDENTICAL ({n})")
            else:
                d = np.where(pt[:n] != cpp[:n])[0]
                print(f"{name:20s} DIFFER at {d[:3]} (pt={len(pt)} cpp={len(cpp)})"
                      + ("  [stochastic]" if not det else "  [DETERMINISTIC — BUG]"))
        else:
            s = snr_db(pt, cpp)
            md = float(np.max(np.abs(pt - cpp))) if pt.size else 0.0
            verdict = "OK" if s >= 90 else ("WARN" if s >= 60 else "BAD")
            print(f"{name:20s} SNR={s:8.2f} dB  max|d|={md:.3e}  {verdict}"
                  + ("  [stochastic]" if not det else ""))


if __name__ == "__main__":
    main()
