#!/usr/bin/env python3
"""Run the official X-ASR streaming ONNX (encoder/decoder/joiner) with
onnxruntime on a wav, using the same knf fbank as dump_offline.py.
Ground-truth check for fbank settings + decode loop, and per-chunk
reference dumps for the C++ streaming port.

Usage:
    python3 dump_onnx_streaming.py --wav ../../65个字_16k.wav [--out DIR] [--scale 1.0]
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_offline import compute_fbank, read_wav  # noqa: E402

MODEL_DIR = "/Volumes/z5_picture/resource/X-ASR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", default=None, help="dump per-chunk encoder_out here")
    ap.add_argument("--scale", type=float, default=1.0, help="extra fbank input scale test")
    ap.add_argument("--tokens", default=f"{MODEL_DIR}/tokens.txt")
    args = ap.parse_args()

    so = ort.SessionOptions()
    enc = ort.InferenceSession(f"{MODEL_DIR}/encoder-160ms.onnx", so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(f"{MODEL_DIR}/decoder-160ms.onnx", so, providers=["CPUExecutionProvider"])
    joi = ort.InferenceSession(f"{MODEL_DIR}/joiner-160ms.onnx", so, providers=["CPUExecutionProvider"])

    meta = enc.get_modelmeta().custom_metadata_map
    T_chunk = int(meta["T"])                    # 29
    decode_chunk_len = int(meta["decode_chunk_len"])  # 16

    samples = read_wav(args.wav)
    fbank = compute_fbank(samples) * args.scale
    print("fbank:", fbank.shape)

    # init states: zeros with shapes from the model inputs
    state_names = [i.name for i in enc.get_inputs()][1:]
    states = {}
    for i in enc.get_inputs()[1:]:
        shape = [1 if isinstance(d, str) else d for d in i.shape]
        dtype = np.int64 if "int64" in i.type else np.float32
        states[i.name] = np.zeros(shape, dtype=dtype)

    context_size, blank_id = 2, 0
    hyp = [blank_id] * context_size
    dec_out = dec.run(None, {"y": np.array([hyp], dtype=np.int64)})[0]  # (1,512)
    tokens = []

    enc_outs = []
    n = 0
    pos = 0
    while pos + T_chunk <= fbank.shape[0]:
        x = fbank[pos : pos + T_chunk][None].astype(np.float32)  # (1,29,80)
        pos += decode_chunk_len
        feeds = {"x": x}
        feeds.update(states)
        outs = enc.run(None, feeds)
        enc_out = outs[0]  # (1, T25, 512)
        out_names = [o.name for o in enc.get_outputs()]
        for name, val in zip(out_names[1:], outs[1:]):
            assert name.startswith("new_")
            states[name[len("new_"):]] = val
        enc_outs.append(enc_out[0])
        for t in range(enc_out.shape[1]):
            logits = joi.run(None, {"encoder_out": enc_out[:, t], "decoder_out": dec_out})[0]
            y = int(logits[0].argmax())
            if y != blank_id:
                hyp.append(y)
                tokens.append(y)
                dec_out = dec.run(None, {"y": np.array([hyp[-context_size:]], dtype=np.int64)})[0]
        n += 1

    print(f"chunks: {n}, tokens: {tokens}")
    id2tok = {}
    with open(args.tokens, encoding="utf-8") as f:
        for line in f:
            tok, idx = line.rstrip("\n").rsplit(" ", 1)
            id2tok[int(idx)] = tok
    text = "".join(id2tok[t] for t in tokens).replace("▁", " ").strip()
    print("text:", text)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        np.save(f"{args.out}/onnx_encoder_out.npy", np.concatenate(enc_outs, axis=0))
        np.save(f"{args.out}/onnx_tokens.npy", np.array(tokens, dtype=np.int64))


if __name__ == "__main__":
    main()
