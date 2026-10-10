#!/usr/bin/env python3
"""TTS benchmark (Python surface): model load, first-synthesis latency,
warm RTF, first-chunk latency (streaming), peak RAM/VRAM, audio guard.

Usage:
    RS_KOKORO_VOICE_PATH=~/.cache/rapidspeech/models/kokoro-voice-zf_001.gguf \
    python benchmarks/scripts/bench_tts.py \
        --model ~/.cache/rapidspeech/models/kokoro-v1_1-zh-q8_0.gguf \
        --text-file benchmarks/datasets/zh-sentences.txt \
        --runs 5 [--cpu] [--label a100-cuda]

The audio guard fails any run whose output RMS is below the silence floor —
this is exactly the kokoro-q4_k_m-on-Metal failure mode where RTF looks
great but the audio is silent. Silent output = FAIL, not a data point.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (GpuSampler, audio_guard, capture_env, peak_rss_bytes,
                    summarize, write_result)


def _export_g2p_env():
    try:
        from rapidspeech.python.cli import _export_kokoro_data_env
        return _export_kokoro_data_env()
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser(description="RapidSpeech TTS benchmark (Python surface)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-file", required=True,
                    help="one sentence per line; each line is one measurement")
    ap.add_argument("--runs", type=int, default=5,
                    help="repetitions per sentence")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--voice", default=None,
                    help="kokoro voice pack GGUF (sets RS_KOKORO_VOICE_PATH)")
    ap.add_argument("--no-streaming", action="store_true",
                    help="skip the first-chunk latency measurement")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()

    missing = _export_g2p_env()
    if missing:
        print("error: G2P data not found: %s" % ", ".join(missing), file=sys.stderr)
        return 1
    if args.voice:
        import os
        os.environ.setdefault("RS_KOKORO_VOICE_PATH",
                              str(Path(args.voice).expanduser()))

    import numpy as np
    import rapidspeech

    sentences = [l.strip() for l in
                 Path(args.text_file).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]
    model = str(Path(args.model).expanduser())

    with GpuSampler() as gpu:
        t0 = time.perf_counter()
        tts = rapidspeech.tts_synthesizer(model_path=model, n_threads=args.threads,
                                          use_gpu=not args.cpu)
        cold_start_s = time.perf_counter() - t0
        tts.set_params(language=args.lang, seed=42)
        backend = tts.get_backend_name()
        sr = tts.get_sample_rate()

        # First synthesis — graph alloc + kernel compile; kept out of warm stats.
        try:
            t0 = time.perf_counter()
            warm_pcm = tts.synthesize(sentences[0])
            first_synth_s = time.perf_counter() - t0
        except Exception as e:
            print("error: first synthesis failed: %s" % e, file=sys.stderr)
            return 1

        per_sentence, failures = [], []
        all_rtf, guard_failed = [], False
        for si, text in enumerate(sentences):
            times, durs, digests, rmss = [], [], [], []
            for r in range(args.runs):
                try:
                    t0 = time.perf_counter()
                    pcm = tts.synthesize(text)
                    dt = time.perf_counter() - t0
                    ok, rms = audio_guard(pcm)
                    if pcm is None or len(pcm) == 0:
                        raise RuntimeError("empty output")
                    if not ok:
                        raise RuntimeError("silent output (rms=%.5f)" % rms)
                    times.append(dt)
                    durs.append(len(pcm) / sr)
                    digests.append(hash(np.asarray(pcm).tobytes()))
                    rmss.append(rms)
                except Exception as e:
                    failures.append({"sentence": si, "run": r, "error": str(e)})
                    if "silent" in str(e):
                        guard_failed = True
            lat = summarize(times)
            if lat:
                rtf = lat["median"] / durs[0]
                all_rtf.append(rtf)
                per_sentence.append({
                    "text_chars": len(text),
                    "audio_seconds": round(durs[0], 3),
                    "synth_s": lat,
                    "rtf_median": round(rtf, 4),
                    "deterministic": len(set(digests)) == 1,
                    "rms": round(sum(rmss) / len(rmss), 5),
                })

        # First-chunk latency via the streaming API (time-to-first-audio).
        first_chunk_s = None
        if not args.no_streaming:
            try:
                t0 = time.perf_counter()
                chunks = tts.synthesize_streaming(sentences[0])
                # synthesize_streaming returns the chunk list; first-chunk
                # timing is only meaningful if the binding yields lazily.
                # If it returns everything at once this equals total time —
                # recorded as-is with that caveat in mind.
                first_chunk_s = time.perf_counter() - t0 if chunks else None
            except Exception:
                first_chunk_s = None

    rtf_overall = summarize(all_rtf)
    result = {
        "benchmark": "tts-offline",
        "surface": "python",
        "env": capture_env(),
        "config": {
            "model": Path(model).name,
            "model_bytes": Path(model).stat().st_size,
            "text_file": Path(args.text_file).name,
            "sentences": len(sentences),
            "runs_per_sentence": args.runs,
            "threads": args.threads,
            "backend": backend,
            "sample_rate": sr,
            "lang": args.lang,
        },
        "metrics": {
            "cold_start_s": round(cold_start_s, 3),
            "first_synth_s": round(first_synth_s, 3),
            "rtf_overall": rtf_overall,
            "first_chunk_s": None if first_chunk_s is None else round(first_chunk_s, 3),
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_vram_mb": gpu.peak_mb,
            "guard_pass": not guard_failed,
        },
        "per_sentence": per_sentence,
        "failures": failures,
    }

    label = args.label or backend.lower()
    write_result(result, args.out_dir, "tts-%s-%s-t%d" % (
        Path(model).stem, label, args.threads))

    if rtf_overall:
        print("cold %.2fs | first %.2fs | RTF median %.3f p95 %.3f | "
              "guard=%s | %d sentences | %d failures" % (
                  cold_start_s, first_synth_s, rtf_overall["median"],
                  rtf_overall["p95"], "OK" if not guard_failed else "FAIL",
                  len(per_sentence), len(failures)))
    if guard_failed:
        print("error: silent output detected — this backend/model combo is "
              "broken, RTF numbers are meaningless", file=sys.stderr)
        return 3   # guard FAIL (argparse owns rc=2)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
