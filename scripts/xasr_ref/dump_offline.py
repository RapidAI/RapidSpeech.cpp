#!/usr/bin/env python3
"""Offline (full-context) PyTorch reference forward for X-ASR; dumps
intermediate tensors as .npy for parity comparison with the C++ port.

Fbank uses kaldi_native_fbank with sherpa-onnx's exact settings
(snip_edges=False, high_freq=-400, dither=0, POVEY, [-1,1] samples).

Usage:
    python3 dump_offline.py --wav ../../65个字_16k.wav --out /tmp/xasr_ref_dump \
        [--ckpt /Volumes/z5_picture/resource/X-ASR/pretrained.pt] [--max-frames N]

Dumps (into --out):
    fbank.npy          [T, 80]
    embed_out.npy      [T', dim0]      after encoder_embed (50 Hz)
    stack{i}_out.npy   [T'/ds*ds, dim_i] output of encoder.encoders[i] (50 Hz)
    encoder_out.npy    [T25, 768]      after downsample_output (25 Hz)
    enc_proj.npy       [T25, 512]      joiner.encoder_proj(encoder_out)
    decoder_out0.npy   [512]           decoder([blank,blank]) -> decoder_proj'd? NO: raw decoder output
    dec_proj0.npy      [512]           joiner.decoder_proj(decoder_out0)
    logits0.npy        [5000]          joiner logits for frame 0 with blank context
    tokens.npy         [n]             greedy-search token ids
    layer_dumps: stack0 layer0 submodule outputs (attn_weights, ff1, na, ...)
"""
import argparse
import os
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_model import build_model  # noqa: E402


def read_wav(path):
    w = wave.open(path)
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
    data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def compute_fbank(samples):
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.remove_dc_offset = True
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.window_type = "povey"
    opts.frame_opts.round_to_power_of_two = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = -400.0
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, samples.tolist())
    fb.input_finished()
    frames = [fb.get_frame(i) for i in range(fb.num_frames_ready)]
    return np.stack(frames).astype(np.float32)


@torch.no_grad()
def greedy_search(model, encoder_out):
    """encoder_out: (T25, joiner-in dim) already through nothing; project inside.
    Mirrors icefall greedy_search (max_sym_per_frame=1 variant used by sherpa)."""
    device = encoder_out.device
    context_size = model.decoder.context_size
    blank_id = model.decoder.blank_id
    hyp = [blank_id] * context_size
    decoder_input = torch.tensor([hyp], dtype=torch.int64, device=device)
    decoder_out = model.decoder(decoder_input, need_pad=False)  # (1, 1, decoder_dim)
    dec_proj = model.joiner.decoder_proj(decoder_out.squeeze(1))  # (1, 512)
    enc_proj = model.joiner.encoder_proj(encoder_out)  # (T25, 512)
    tokens = []
    for t in range(enc_proj.shape[0]):
        logits = model.joiner(
            enc_proj[t : t + 1], dec_proj, project_input=False
        )  # (1, vocab)
        y = int(logits.argmax(dim=-1).item())
        if y != blank_id:
            hyp.append(y)
            tokens.append(y)
            decoder_input = torch.tensor(
                [hyp[-context_size:]], dtype=torch.int64, device=device
            )
            decoder_out = model.decoder(decoder_input, need_pad=False)
            dec_proj = model.joiner.decoder_proj(decoder_out.squeeze(1))
    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="deployed",
                    help="'deployed' (ONNX-extracted weights) or path to a .pt checkpoint")
    ap.add_argument("--max-frames", type=int, default=0, help="truncate fbank to N frames")
    ap.add_argument("--tokens", default="/Volumes/z5_picture/resource/X-ASR/tokens.txt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.ckpt == "deployed":
        from deployed_model import build_deployed_model
        model, cfg = build_deployed_model()
    else:
        model, cfg = build_model(args.ckpt)
    samples = read_wav(args.wav)
    fbank = compute_fbank(samples)
    if args.max_frames > 0:
        fbank = fbank[: args.max_frames]
    np.save(f"{args.out}/fbank.npy", fbank)
    print("fbank:", fbank.shape)

    x = torch.from_numpy(fbank).unsqueeze(0)  # (1, T, 80)
    x_lens = torch.tensor([fbank.shape[0]], dtype=torch.int64)

    dumps = {}

    def hook(name):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            dumps[name] = t.detach()
        return fn

    for i, enc in enumerate(model.encoder.encoders):
        enc.register_forward_hook(hook(f"stack{i}_out"))
    # stack0 layer0 submodules for fine-grained debugging
    l0 = model.encoder.encoders[0].layers[0]
    for sub in ("self_attn_weights", "feed_forward1", "nonlin_attention",
                "self_attn1", "conv_module1", "feed_forward2", "self_attn2",
                "conv_module2", "feed_forward3", "norm"):
        getattr(l0, sub).register_forward_hook(hook(f"s0l0_{sub}"))
    model.encoder.encoders[0].layers[0].register_forward_hook(hook("s0l0_out"))
    model.encoder.encoders[0].encoder_pos.register_forward_hook(hook("s0_pos_emb"))

    with torch.no_grad():
        embed_out, embed_lens = model.encoder_embed(x, x_lens)
        np.save(f"{args.out}/embed_out.npy", embed_out.squeeze(0).numpy())
        print("embed_out:", tuple(embed_out.shape))

        # (T', B, C) expected by encoder
        enc_in = embed_out.permute(1, 0, 2)
        src_key_padding_mask = None  # single utterance, no padding
        encoder_out, out_lens = model.encoder(enc_in, embed_lens, src_key_padding_mask)
        encoder_out = encoder_out.permute(1, 0, 2)  # (B, T25, C)
        np.save(f"{args.out}/encoder_out.npy", encoder_out.squeeze(0).numpy())
        print("encoder_out:", tuple(encoder_out.shape), "lens:", out_lens.tolist())

        for name, t in dumps.items():
            arr = t.squeeze(1).numpy() if t.ndim == 3 else t.numpy()
            np.save(f"{args.out}/{name}.npy", arr)
            print(f"{name}:", tuple(t.shape))

        eo = encoder_out.squeeze(0)
        enc_proj = model.joiner.encoder_proj(eo)
        np.save(f"{args.out}/enc_proj.npy", enc_proj.numpy())

        blank = model.decoder.blank_id
        ctx = torch.tensor([[blank, blank]], dtype=torch.int64)
        decoder_out0 = model.decoder(ctx, need_pad=False).squeeze(0).squeeze(0)
        np.save(f"{args.out}/decoder_out0.npy", decoder_out0.numpy())
        dec_proj0 = model.joiner.decoder_proj(decoder_out0)
        np.save(f"{args.out}/dec_proj0.npy", dec_proj0.numpy())
        logits0 = model.joiner(
            enc_proj[0:1], dec_proj0.unsqueeze(0), project_input=False
        ).squeeze(0)
        np.save(f"{args.out}/logits0.npy", logits0.numpy())

        tokens = greedy_search(model, eo)
        np.save(f"{args.out}/tokens.npy", np.array(tokens, dtype=np.int64))
        print("tokens:", tokens)
        if os.path.exists(args.tokens):
            id2tok = {}
            with open(args.tokens, encoding="utf-8") as f:
                for line in f:
                    tok, idx = line.rstrip("\n").rsplit(" ", 1)
                    id2tok[int(idx)] = tok
            text = "".join(id2tok[t] for t in tokens).replace("▁", " ").strip()
            print("text:", text)


if __name__ == "__main__":
    main()
