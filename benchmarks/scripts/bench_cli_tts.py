#!/usr/bin/env python3
"""TTS benchmark (C++ CLI surface): each run is a fresh `rs-tts-offline`
process. Parses the binary's RTF line and audio-guards the output WAV
(silence / clipping / spike-only all count as FAIL, not as fast runs).

Usage:
    python benchmarks/scripts/bench_cli_tts.py \
        --bin build/rs-tts-offline \
        --model ~/.cache/rapidspeech/models/kokoro-v1_1-zh-q8_0.gguf \
        --voice ~/.cache/rapidspeech/models/kokoro-voice-zf_001.gguf \
        --text-file benchmarks/datasets/zh-sentences.txt \
        --runs 3 [--cpu] [--threads 4] [--label a100-cuda]

The kokoro G2P data dirs are exported automatically (same lookup as the
pip CLI); pass --voice for kokoro voice packs.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GpuSampler, audio_guard, capture_env, summarize, write_result

# "Generated 138624 samples (5.78 s) in 3 chunks, 2094 ms, RTF: 0.362"
RE_GEN = re.compile(
    r"Generated\s+\d+\s+samples\s+\(([\d.]+)\s*s\)\s+in\s+\d+\s+chunks?,"
    r"\s*([\d.]+)\s*ms,\s*RTF:\s*([\d.]+)")


def _export_g2p_env():
    try:
        from rapidspeech.python.cli import _export_kokoro_data_env
        return _export_kokoro_data_env()
    except Exception:
        return []


def read_wav(path):
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
    pcm = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
    return pcm, sr


def run_once(cmd, out_wav):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    proc_wall = time.perf_counter() - t0
    out = p.stdout + p.stderr
    if p.returncode != 0 or not Path(out_wav).is_file():
        raise RuntimeError("cli failed (rc=%d): %s" % (
            p.returncode, out.strip().splitlines()[-1] if out.strip() else "no output"))
    m = RE_GEN.search(out)
    pcm, _ = read_wav(out_wav)
    ok, rms = audio_guard(pcm)
    if not ok:
        raise RuntimeError("broken audio (rms=%.5f) — guard FAIL" % rms)
    return {
        "proc_wall_s": proc_wall,
        "audio_s": float(m.group(1)) if m else None,
        "synth_ms": float(m.group(2)) if m else None,
        "rtf": float(m.group(3)) if m else None,
        "rms": rms,
    }


def main():
    ap = argparse.ArgumentParser(description="RapidSpeech TTS benchmark (C++ CLI surface)")
    ap.add_argument("--bin", default="build/rs-tts-offline")
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice", default=None, help="kokoro voice pack GGUF")
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()

    bin_path = Path(args.bin).resolve()
    if not bin_path.is_file():
        sys.exit("error: binary not found: %s (build the C++ CLIs first)" % bin_path)
    missing = _export_g2p_env()
    if missing:
        sys.exit("error: G2P data not found: %s" % ", ".join(missing))

    model = str(Path(args.model).expanduser())
    sentences = [l.strip() for l in
                 Path(args.text_file).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]

    per_sentence, failures, all_rtf = [], [], []
    guard_failed = False
    with GpuSampler() as gpu, tempfile.TemporaryDirectory() as tmp:
        for si, text in enumerate(sentences):
            out_wav = str(Path(tmp) / ("s%d.wav" % si))
            cmd = [str(bin_path), "-m", model, "-t", text, "--lang", args.lang,
                   "--threads", str(args.threads),
                   "--gpu", "false" if args.cpu else "true", "-o", out_wav]
            if args.voice:
                cmd += ["--voice", str(Path(args.voice).expanduser())]
            times, rtfs, rmss, audio_s = [], [], [], None
            for r in range(args.runs):
                try:
                    res = run_once(cmd, out_wav)
                    times.append(res["proc_wall_s"])
                    if res["rtf"] is not None:
                        rtfs.append(res["rtf"])
                        audio_s = res["audio_s"]
                    rmss.append(res["rms"])
                except Exception as e:
                    failures.append({"sentence": si, "run": r, "error": str(e)})
                    if "guard FAIL" in str(e):
                        guard_failed = True
            if times:
                entry = {
                    "text_chars": len(text),
                    "audio_seconds": audio_s,
                    "proc_wall_s": summarize(times),
                    "rms": round(sum(rmss) / len(rmss), 5),
                }
                if rtfs:
                    entry["rtf_median"] = round(sorted(rtfs)[len(rtfs) // 2], 4)
                    all_rtf.append(entry["rtf_median"])
                per_sentence.append(entry)

    if not per_sentence:
        print("error: all runs failed: %s" % failures[:3], file=sys.stderr)
        return 1

    result = {
        "benchmark": "tts-offline",
        "surface": "cli",
        "env": capture_env(),
        "config": {
            "bin": bin_path.name,
            "model": Path(model).name,
            "model_bytes": Path(model).stat().st_size,
            "voice": Path(args.voice).name if args.voice else None,
            "text_file": Path(args.text_file).name,
            "sentences": len(sentences),
            "runs_per_sentence": args.runs,
            "threads": args.threads,
            "backend": "cpu" if args.cpu else "gpu",
            "lang": args.lang,
        },
        "metrics": {
            "rtf_overall": summarize(all_rtf),
            "peak_vram_mb": gpu.peak_mb,
            "guard_pass": not guard_failed,
        },
        "per_sentence": per_sentence,
        "failures": failures,
    }

    label = args.label or ("cpu" if args.cpu else "gpu")
    write_result(result, args.out_dir, "tts-cli-%s-%s-t%d" % (
        Path(model).stem, label, args.threads))

    rtf = result["metrics"]["rtf_overall"]
    print("RTF median %.3f p95 %.3f | guard=%s | %d sentences | %d failures" % (
        rtf["median"], rtf["p95"], "OK" if not guard_failed else "FAIL",
        len(per_sentence), len(failures)))
    if guard_failed:
        print("error: broken audio detected — RTF numbers for this combo are "
              "meaningless", file=sys.stderr)
        return 3   # guard FAIL (argparse owns rc=2)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
