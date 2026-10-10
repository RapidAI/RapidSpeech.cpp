#!/usr/bin/env python3
"""Quantization ladder verification for IndexTTS-2.5.

For each quantized GGUF: run rs-tts-offline with the same ref/text and the
PT codes/z0 overrides, dump the prod intermediates, and compare against the
f16 baseline dumps (same stage, same injected codes/z0). Reports per-stage
SNR so we can see where each quantization level starts to break.

Usage:
  python3 scripts/verify_indextts25_quant.py \
      --cli /Users/cenglingfan/Code/cpp-project/RapidSpeech.cpp/build/rs-tts-offline \
      --gguf-dir /Volumes/z5_picture/resource/indextts2_5_gguf \
      --bigvgan /Volumes/z5_picture/resource/indextts2_5_gguf/indextts2-bigvgan.gguf \
      --ref /tmp/idx25_ref.wav --text "欢迎大家来体验IndexTTS。今天天气很好。" \
      --lang zh --ref-dump /tmp/idx25_ref_dump --baseline /tmp/idx25_f16_dump \
      --levels q8_0 q5_k_m q4_k_m q3_k_m
"""

import argparse
import os
import subprocess
import sys

import numpy as np


def run_cli(cli, model, bigvgan, ref, text, lang, ref_dump, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env["RS_INDEXTTS2_DUMP_PROD_DIR"] = out_dir
    env["RS_INDEXTTS2_CODES_OVERRIDE"] = ref_dump
    env["RS_INDEXTTS2_Z0_OVERRIDE"] = ref_dump
    env["RS_INDEXTTS2_BIGVGAN_GGUF"] = bigvgan
    env["RS_WETEXT"] = "1"
    cmd = [cli, "-m", model, "-t", text, "--lang", lang, "--ref", ref,
           "-o", os.path.join(out_dir, "out.wav")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                       timeout=1800)
    if r.returncode != 0:
        print("  CLI FAILED:", r.stderr[-400:])
        return False
    return True


def snr_db(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    den = np.sum((a - b) ** 2)
    num = np.sum(a * a)
    if den == 0:
        return float("inf")
    return 10 * np.log10(num / den)


def compare_stage(name, base_dir, q_dir):
    base_path = os.path.join(base_dir, name + ".f32")
    q_path = os.path.join(q_dir, name + ".f32")
    if not os.path.exists(base_path) or not os.path.exists(q_path):
        return None
    base = np.fromfile(base_path, dtype=np.float32)
    q = np.fromfile(q_path, dtype=np.float32)
    if base.size != q.size:
        return "SIZE %d vs %d" % (base.size, q.size)
    return snr_db(base, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--bigvgan", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--ref-dump", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--levels", nargs="+", required=True)
    ap.add_argument("--out-base", default="/tmp/idx25_quant")
    args = ap.parse_args()

    stages = ["spk_cond_emb", "style", "ref_mel", "prompt_condition",
              "emovec", "S_infer", "cond", "mel_pred"]
    print(f"{'level':10s} " + " ".join(f"{s:>14s}" for s in stages))
    for lv in args.levels:
        model = os.path.join(args.gguf_dir, f"indextts2-{lv}.gguf")
        if not os.path.exists(model):
            print(f"{lv:10s} GGUF MISSING")
            continue
        out_dir = os.path.join(args.out_base, lv)
        ok = run_cli(args.cli, model, args.bigvgan, args.ref, args.text,
                     args.lang, args.ref_dump, out_dir)
        if not ok:
            print(f"{lv:10s} RUN FAILED")
            continue
        vals = []
        for s in stages:
            r = compare_stage(s, args.baseline, out_dir)
            vals.append(r)
        def fmt(v):
            if v is None:
                return f"{'-':>14s}"
            if isinstance(v, str):
                return f"{v:>14s}"
            if v >= 90:
                tag = "OK"
            elif v >= 60:
                tag = "WARN"
            else:
                tag = "BAD"
            return f"{v:8.2f}{tag:>6s}"
        print(f"{lv:10s} " + " ".join(fmt(v) for v in vals))


if __name__ == "__main__":
    main()
