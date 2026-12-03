#!/usr/bin/env python3
"""
RapidSpeech Streaming TTS Example

Synthesize text and consume the audio as a stream of chunks. Each chunk arrives
as soon as the model produces it (no need to wait for the full sentence), so
this is useful for low-latency playback or piping into another consumer.

The full PCM is also assembled and written to a WAV file for verification.

Usage:
    python tts-streaming.py --model omnivoice.gguf --text "Hello, streaming world"
    python tts-streaming.py --model omnivoice.gguf --text "你好世界" --lang Chinese --n-steps 16
"""

import argparse
import time
import wave

import numpy as np
import rapidspeech


def write_wav_pcm16(path: str, pcm: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(pcm, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(i16.tobytes())


def main():
    p = argparse.ArgumentParser(description="RapidSpeech Streaming TTS")
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--output", default="stream.wav")
    p.add_argument("--instruct", default="male")
    p.add_argument("--lang", default="English")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-steps", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gpu", type=int, default=1)
    args = p.parse_args()

    tts = rapidspeech.tts_synthesizer(
        model_path=args.model,
        n_threads=args.threads,
        use_gpu=bool(args.gpu),
    )
    sr = tts.get_sample_rate()
    print(f"Model: {tts.get_model_meta()['arch_name']} @ {sr} Hz "
          f"(backend={tts.get_backend_name()})")

    tts.set_params(instruct=args.instruct, language=args.lang, seed=args.seed)
    tts.set_diffusion_steps(args.n_steps)

    # ── Stream ─────────────────────────────────────────────────────
    print(f"Synthesizing (streaming): {args.text!r}")
    t_start = time.perf_counter()
    chunks = tts.synthesize_streaming(args.text)
    t_end = time.perf_counter()

    if not chunks:
        print("No audio produced.")
        return

    # Report chunk arrival pattern
    total = 0
    for i, c in enumerate(chunks):
        total += len(c)
        print(f"  chunk {i+1:2d}: {len(c):5d} samples  "
              f"({len(c)/sr*1000:6.1f} ms)  running total={total}")

    full = np.concatenate(chunks).astype(np.float32)
    duration = len(full) / sr
    elapsed = t_end - t_start
    rtf = elapsed / max(duration, 1e-9)
    print(f"Total: {len(full)} samples, {duration:.2f}s, "
          f"elapsed={elapsed:.2f}s, RTF={rtf:.3f}, chunks={len(chunks)}")

    write_wav_pcm16(args.output, full, sr)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
