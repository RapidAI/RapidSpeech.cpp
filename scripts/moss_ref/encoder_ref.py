#!/usr/bin/env python3
"""Numpy reference for the MOSS-Transcribe-Diarize audio path.

Reimplements WhisperFeatureExtractor + WhisperEncoder + 4x merge + VQAdaptor
from the safetensors weights, without torch/transformers, to cross-check the
C++ encoder in rapidspeech/src/arch/moss_transcribe.cpp (RS_MOSS_DEBUG=1
prints matching stats).

Usage:
  python scripts/moss_ref/encoder_ref.py \
      --hf-dir /Volumes/z5_picture/resource/MOSS-Transcribe-Diarize \
      --wav 65个字_16k.wav [--n-tokens 4]
"""

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_moss_transcribe_to_gguf import load_safetensors  # noqa: E402

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
CHUNK_SAMPLES = 480000
CHUNK_FRAMES = 3000
MERGE = 4


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR, f"expected 16 kHz, got {w.getframerate()}"
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16)
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return (data.astype(np.float32) / 32768.0)


def hz_to_mel_slaney(hz):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hz = np.asarray(hz, dtype=np.float64)
    mel = hz / f_sp
    log_region = hz >= min_log_hz
    mel = np.where(log_region, min_log_mel + np.log(hz / min_log_hz + 1e-30) / logstep, mel)
    return mel


def mel_to_hz_slaney(mel):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mel = np.asarray(mel, dtype=np.float64)
    hz = mel * f_sp
    log_region = mel >= min_log_mel
    hz = np.where(log_region, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)
    return hz


def mel_filters():
    n_bins = N_FFT // 2 + 1
    mel_lo = 0.0
    mel_hi = hz_to_mel_slaney(SR / 2.0)
    mel_pts = np.linspace(mel_lo, mel_hi, N_MELS + 2)
    hz_pts = mel_to_hz_slaney(mel_pts)
    fft_hz = np.arange(n_bins) * SR / N_FFT
    fb = np.zeros((N_MELS, n_bins))
    for m in range(N_MELS):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_hz - left) / (center - left)
        down = (right - fft_hz) / (right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down)) * (2.0 / (right - left))
    return fb.astype(np.float64)


def log_mel(chunk):
    """chunk: float32 [480000] -> [80, 3000] normalized log-mel."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic
    pad = N_FFT // 2
    padded = np.pad(chunk.astype(np.float64), (pad, pad), mode="reflect")
    n_frames = (len(padded) - N_FFT) // HOP + 1  # 3001
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_frames]
    spec = np.fft.rfft(frames * window, axis=1)
    power = (spec.real**2 + spec.imag**2)[: CHUNK_FRAMES]  # drop last frame
    mel = mel_filters() @ power.T  # [80, 3000]
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def encoder_forward(st, mel, token_len, n_layers=24, n_head=16):
    pre = "model.whisper_encoder."
    x = mel  # [80, 3000]
    # conv1 k3 s1 p1
    w1 = st[pre + "conv1.weight"].astype(np.float64)  # [1024, 80, 3]
    b1 = st[pre + "conv1.bias"].astype(np.float64)
    xp = np.pad(x, ((0, 0), (1, 1)))
    out = np.zeros((w1.shape[0], x.shape[1]))
    for k in range(3):
        out += w1[:, :, k] @ xp[:, k : k + x.shape[1]]
    x = gelu_erf(out + b1[:, None])
    # conv2 k3 s2 p1
    w2 = st[pre + "conv2.weight"].astype(np.float64)  # [1024, 1024, 3]
    b2 = st[pre + "conv2.bias"].astype(np.float64)
    xp = np.pad(x, ((0, 0), (1, 1)))
    T_out = x.shape[1] // 2
    out = np.zeros((w2.shape[0], T_out))
    for k in range(3):
        out += w2[:, :, k] @ xp[:, k : k + 2 * T_out : 2]
    x = gelu_erf(out + b2[:, None])
    x = x.T  # [1500, 1024]
    x = x + st[pre + "embed_positions.weight"].astype(np.float64)

    d = x.shape[1]
    hd = d // n_head
    for il in range(n_layers):
        p = f"{pre}layers.{il}."
        res = x
        h = layer_norm(x, st[p + "self_attn_layer_norm.weight"].astype(np.float64),
                       st[p + "self_attn_layer_norm.bias"].astype(np.float64))
        q = h @ st[p + "self_attn.q_proj.weight"].astype(np.float64).T + \
            st[p + "self_attn.q_proj.bias"].astype(np.float64)
        k = h @ st[p + "self_attn.k_proj.weight"].astype(np.float64).T
        v = h @ st[p + "self_attn.v_proj.weight"].astype(np.float64).T + \
            st[p + "self_attn.v_proj.bias"].astype(np.float64)
        T = h.shape[0]
        q = q.reshape(T, n_head, hd).transpose(1, 0, 2) / np.sqrt(hd)
        k = k.reshape(T, n_head, hd).transpose(1, 0, 2)
        v = v.reshape(T, n_head, hd).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1)
        scores -= scores.max(-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(-1, keepdims=True)
        ctxv = (probs @ v).transpose(1, 0, 2).reshape(T, d)
        h = ctxv @ st[p + "self_attn.out_proj.weight"].astype(np.float64).T + \
            st[p + "self_attn.out_proj.bias"].astype(np.float64)
        x = res + h
        res = x
        h = layer_norm(x, st[p + "final_layer_norm.weight"].astype(np.float64),
                       st[p + "final_layer_norm.bias"].astype(np.float64))
        h = gelu_erf(h @ st[p + "fc1.weight"].astype(np.float64).T +
                     st[p + "fc1.bias"].astype(np.float64))
        h = h @ st[p + "fc2.weight"].astype(np.float64).T + \
            st[p + "fc2.bias"].astype(np.float64)
        x = res + h

    x = layer_norm(x, st[pre + "layer_norm.weight"].astype(np.float64),
                   st[pre + "layer_norm.bias"].astype(np.float64))

    # slice valid frames, merge, adaptor
    x = x[: token_len * MERGE].reshape(token_len, MERGE * d)
    ap = "model.vq_adaptor.layers."
    h = x @ st[ap + "0.weight"].astype(np.float64).T + st[ap + "0.bias"].astype(np.float64)
    h = h * (1.0 / (1.0 + np.exp(-h)))  # silu
    h = h @ st[ap + "2.weight"].astype(np.float64).T + st[ap + "2.bias"].astype(np.float64)
    h = layer_norm(h, st[ap + "3.weight"].astype(np.float64),
                   st[ap + "3.bias"].astype(np.float64), eps=1e-6)
    return h  # [token_len, 1024]


def gelu_erf(x):
    from math import erf, sqrt
    flat = x.ravel()
    out = np.empty_like(flat)
    s = sqrt(2.0)
    for i in range(flat.size):
        out[i] = 0.5 * flat[i] * (1.0 + erf(flat[i] / s))
    return out.reshape(x.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--dump", help="optional .npy output of the embeddings")
    args = ap.parse_args()

    hf_dir = Path(args.hf_dir)
    st = load_safetensors(sorted(hf_dir.glob("model-*.safetensors"))[0])

    pcm = read_wav(args.wav)
    chunk = pcm[:CHUNK_SAMPLES]
    token_len = (len(chunk) - 1) // (HOP * 2 * MERGE) + 1
    chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
    print(f"samples={len(pcm)} token_len={token_len}")

    mel = log_mel(chunk)
    print(f"mel[0,:4]={mel[0,:4]}  mel stats mean={mel.mean():.4f}")

    emb = encoder_forward(st, mel, token_len)
    e0 = emb[0]
    print(f"embed[0] mean={e0.mean():.4f} rms={np.sqrt((e0**2).mean()):.4f} "
          f"first={{{e0[0]:.4f},{e0[1]:.4f},{e0[2]:.4f},{e0[3]:.4f}}}")
    if args.dump:
        np.save(args.dump, emb.astype(np.float32))
        print(f"saved {args.dump}")


if __name__ == "__main__":
    main()
