#!/usr/bin/env python3
"""ASR benchmark (Python surface): cold start, first-inference latency,
warm latency/RTF, peak RAM/VRAM, output stability + correctness guard.

Usage:
    python benchmarks/scripts/bench_asr.py \
        --model ~/.cache/rapidspeech/models/funasr-nano-q4_k_m.gguf \
        --audio benchmarks/datasets/zh-news-15s.wav \
        --ref-text-file benchmarks/datasets/zh-news-15s.ref.txt \
        --runs 5 [--cpu] [--threads 4] [--label a100-cuda]

Timing protocol:
- cold_start_s   = context construction (model load + backend init)
- first_infer_s  = the very first process() — includes graph allocation and
                   kernel compilation (significant on CUDA/Metal)
- latency_s      = the following `--runs` warm inferences (median/p95)

Writes one raw-JSON result to benchmarks/results/. Report tables must be
generated from these files, never typed by hand.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (GpuSampler, capture_env, cer, peak_rss_bytes,
                    read_wav_mono_f32, resample_linear, summarize,
                    write_result)

CER_FAIL_THRESHOLD = 0.15   # >15% char errors vs reference -> guard FAIL


def main():
    ap = argparse.ArgumentParser(description="RapidSpeech ASR benchmark (Python surface)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ref-text-file", default=None,
                    help="reference transcript; enables the correctness guard")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--label", default=None, help="platform label for the filename")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    if args.runs < 5:
        print("warning: <5 runs violates the benchmark rules; use --runs 5+ "
              "for publishable numbers", file=sys.stderr)

    import rapidspeech

    model = str(Path(args.model).expanduser())
    ref_text = (Path(args.ref_text_file).read_text(encoding="utf-8").strip()
                if args.ref_text_file else None)

    with GpuSampler() as gpu:
        t0 = time.perf_counter()
        ctx = rapidspeech.asr_offline(model_path=model, n_threads=args.threads,
                                      use_gpu=not args.cpu)
        cold_start_s = time.perf_counter() - t0

        meta = ctx.get_model_meta()
        backend = ctx.get_backend_name()
        target_sr = meta["audio_sample_rate"]

        pcm, sr = read_wav_mono_f32(args.audio)
        pcm = resample_linear(pcm, sr, target_sr)
        audio_s = len(pcm) / target_sr

        def infer():
            ctx.reset()
            ctx.push_audio(pcm)
            t = time.perf_counter()
            ctx.process()
            return time.perf_counter() - t, ctx.get_text()

        # First inference — graph alloc + kernel compile; reported separately.
        try:
            first_infer_s, first_text = infer()
        except Exception as e:
            print("error: first inference failed: %s" % e, file=sys.stderr)
            return 1

        latencies, texts, failures = [], [], []
        for i in range(args.runs):
            try:
                dt, text = infer()
                latencies.append(dt)
                texts.append(text)
            except Exception as e:
                failures.append({"run": i, "error": str(e)})

    lat = summarize(latencies)
    guard_cer = cer(ref_text, texts[0]) if (ref_text and texts) else None
    guard_pass = None if guard_cer is None else guard_cer <= CER_FAIL_THRESHOLD

    result = {
        "benchmark": "asr-offline",
        "surface": "python",
        "env": capture_env(),
        "config": {
            "model": Path(model).name,
            "model_bytes": Path(model).stat().st_size,
            "audio": Path(args.audio).name,
            "audio_seconds": round(audio_s, 3),
            "threads": args.threads,
            "backend": backend,
            "arch": meta["arch_name"],
            "runs": args.runs,
        },
        "metrics": {
            "cold_start_s": round(cold_start_s, 3),
            "first_infer_s": round(first_infer_s, 3),
            "latency_s": lat,
            "rtf_median": round(lat["median"] / audio_s, 4) if lat else None,
            "rtf_p95": round(lat["p95"] / audio_s, 4) if lat else None,
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_vram_mb": gpu.peak_mb,
            "output_stable": len(set(texts)) <= 1,
            "distinct_outputs": len(set(texts)),
            "guard_cer": None if guard_cer is None else round(guard_cer, 4),
            "guard_pass": guard_pass,
        },
        "output_sample": texts[0] if texts else first_text,
        "failures": failures,
    }

    label = args.label or backend.lower()
    write_result(result, args.out_dir, "asr-%s-%s-t%d" % (
        Path(model).stem, label, args.threads))

    m = result["metrics"]
    guard = ("guard=%.1f%% %s" % (100 * m["guard_cer"],
             "OK" if m["guard_pass"] else "FAIL")
             if m["guard_cer"] is not None else "guard=n/a")
    print("cold %.2fs | first %.2fs | median %.2fs | p95 %.2fs | RTF %.3f | "
          "%s | %d/%d ok" % (
              m["cold_start_s"], m["first_infer_s"], lat["median"], lat["p95"],
              m["rtf_median"], guard, len(latencies), args.runs))
    if guard_pass is False:
        print("error: output diverges from the reference transcript — this "
              "backend/model combo is producing wrong text, not just slow text",
              file=sys.stderr)
        return 3   # guard FAIL (argparse owns rc=2)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
