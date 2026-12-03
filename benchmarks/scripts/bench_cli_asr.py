#!/usr/bin/env python3
"""ASR benchmark (C++ CLI surface): each run is a fresh `rs-asr-offline`
process, so every measurement includes model load. Parses the binary's own
timing summary and cross-checks the transcript against a reference.

Usage:
    python benchmarks/scripts/bench_cli_asr.py \
        --bin build/rs-asr-offline \
        --model ~/.cache/rapidspeech/models/funasr-nano-q4_k_m.gguf \
        --audio benchmarks/datasets/zh-news-15s.wav \
        --ref-text-file benchmarks/datasets/zh-news-15s.ref.txt \
        --runs 5 [--cpu] [--threads 4] [--label a100-cuda]

Reported metrics differ from the Python surface by design:
- proc_wall_s   full process wall time (load + inference + exit)
- infer_wall_s  the binary's own "Wall:" (inference only)
- rtf           the binary's own "Overall-RTF:"
There is no warm/cold split — the CLI surface is always cold.
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GpuSampler, capture_env, cer, summarize, write_result

CER_FAIL_THRESHOLD = 0.15

RE_SUMMARY = re.compile(
    r"Done\.\s+Segments:\s*\d+/\d+\s+Audio:\s*([\d.]+)s\s+Wall:\s*([\d.]+)s"
    r"\s+Overall-RTF:\s*([\d.]+)")
RE_TEXT = re.compile(r"^\[\d\d:\d\d\.\d+\s*→\s*\d\d:\d\d\.\d+\]\s*(.*)$",
                     re.MULTILINE)


def run_once(cmd):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    proc_wall = time.perf_counter() - t0
    out = p.stdout + p.stderr
    m = RE_SUMMARY.search(out)
    if p.returncode != 0 or not m:
        raise RuntimeError("cli failed (rc=%d): %s" % (
            p.returncode, out.strip().splitlines()[-1] if out.strip() else "no output"))
    text = " ".join(t.strip() for t in RE_TEXT.findall(out))
    return {
        "proc_wall_s": proc_wall,
        "audio_s": float(m.group(1)),
        "infer_wall_s": float(m.group(2)),
        "rtf": float(m.group(3)),
        "text": text,
    }


def main():
    ap = argparse.ArgumentParser(description="RapidSpeech ASR benchmark (C++ CLI surface)")
    ap.add_argument("--bin", default="build/rs-asr-offline")
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ref-text-file", default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()

    bin_path = Path(args.bin).resolve()
    if not bin_path.is_file():
        sys.exit("error: binary not found: %s (build the C++ CLIs first)" % bin_path)
    model = str(Path(args.model).expanduser())
    ref_text = (Path(args.ref_text_file).read_text(encoding="utf-8").strip()
                if args.ref_text_file else None)

    cmd = [str(bin_path), "-m", model, "-w", args.audio,
           "-t", str(args.threads), "--gpu", "false" if args.cpu else "true"]

    runs, texts, failures = [], [], []
    with GpuSampler() as gpu:
        for i in range(args.runs):
            try:
                r = run_once(cmd)
                runs.append(r)
                texts.append(r["text"])
            except Exception as e:
                failures.append({"run": i, "error": str(e)})

    if not runs:
        print("error: all runs failed: %s" % failures, file=sys.stderr)
        return 1

    audio_s = runs[0]["audio_s"]
    infer = summarize([r["infer_wall_s"] for r in runs])
    proc = summarize([r["proc_wall_s"] for r in runs])
    guard_cer = cer(ref_text, texts[0]) if (ref_text and texts) else None
    guard_pass = None if guard_cer is None else guard_cer <= CER_FAIL_THRESHOLD

    result = {
        "benchmark": "asr-offline",
        "surface": "cli",
        "env": capture_env(),
        "config": {
            "bin": bin_path.name,
            "model": Path(model).name,
            "model_bytes": Path(model).stat().st_size,
            "audio": Path(args.audio).name,
            "audio_seconds": audio_s,
            "threads": args.threads,
            "backend": "cpu" if args.cpu else "gpu",
            "runs": args.runs,
        },
        "metrics": {
            "proc_wall_s": proc,
            "infer_wall_s": infer,
            "rtf_median": round(infer["median"] / audio_s, 4),
            "rtf_p95": round(infer["p95"] / audio_s, 4),
            "peak_vram_mb": gpu.peak_mb,
            "output_stable": len(set(texts)) <= 1,
            "guard_cer": None if guard_cer is None else round(guard_cer, 4),
            "guard_pass": guard_pass,
        },
        "output_sample": texts[0],
        "failures": failures,
    }

    label = args.label or ("cpu" if args.cpu else "gpu")
    write_result(result, args.out_dir, "asr-cli-%s-%s-t%d" % (
        Path(model).stem, label, args.threads))

    guard = ("guard=%.1f%% %s" % (100 * guard_cer, "OK" if guard_pass else "FAIL")
             if guard_cer is not None else "guard=n/a")
    print("proc %.2fs | infer median %.2fs p95 %.2fs | RTF %.3f | %s | %d/%d ok" % (
        proc["median"], infer["median"], infer["p95"],
        result["metrics"]["rtf_median"], guard, len(runs), args.runs))
    if guard_pass is False:
        return 3   # guard FAIL (argparse owns rc=2)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
