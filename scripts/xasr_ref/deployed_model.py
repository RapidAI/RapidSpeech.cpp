#!/usr/bin/env python3
"""Load the ONNX-extracted deployed weights (deployed_weights.npz) into the
icefall PT modules, and functionally verify against the official ONNX
encoder/decoder/joiner (zero-state first chunk + a second chunk).

Also exposes build_deployed_model() for dump_offline.py --deployed.
"""
import os
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "_stubs"))
sys.path.insert(0, _here)

NPZ = "/Volumes/z5_picture/resource/X-ASR/deployed_weights"


def npz_to_state_dict(npz_path=NPZ):
    import glob

    sd0 = {}
    if os.path.isdir(npz_path):
        for f in glob.glob(os.path.join(npz_path, "*.npy")):
            k = os.path.basename(f)[: -len(".npy")]
            sd0[k] = np.load(f)
    else:
        z = np.load(npz_path)
        sd0 = {k: z[k] for k in z.files}
    sd = {}
    for k, v in sd0.items():
        if k.endswith(".downsample.softmax_weight"):
            # PT SimpleDownsample stores raw bias; softmax(log w) == w
            sd[k.replace(".softmax_weight", ".bias")] = np.log(
                np.maximum(v, 1e-20)
            ).astype(np.float32)
        elif k == "encoder.downsample_output.softmax_weight":
            sd["encoder.downsample_output.bias"] = np.log(
                np.maximum(v, 1e-20)
            ).astype(np.float32)
        elif k.startswith(("encoder_proj.", "decoder_proj.", "output_linear.")):
            sd["joiner." + k] = v
        else:
            sd[k] = v
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}


def build_deployed_model(npz_path=NPZ):
    from build_model import XASRModel, derive_config
    from decoder import Decoder
    from joiner import Joiner
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    sd = npz_to_state_dict(npz_path)
    cfg = derive_config(sd)
    encoder_embed = Conv2dSubsampling(
        in_channels=cfg["feature_dim"],
        out_channels=cfg["encoder_dim"][0],
        layer1_channels=cfg["layer_channels"][0],
        layer2_channels=cfg["layer_channels"][1],
        layer3_channels=cfg["layer_channels"][2],
        dropout=0.1,
    )
    encoder = Zipformer2(
        output_downsampling_factor=2,
        downsampling_factor=cfg["downsampling_factor"],
        num_encoder_layers=cfg["num_encoder_layers"],
        encoder_dim=cfg["encoder_dim"],
        encoder_unmasked_dim=tuple(min(256, d) for d in cfg["encoder_dim"]),
        query_head_dim=cfg["query_head_dim"],
        pos_head_dim=cfg["pos_head_dim"],
        value_head_dim=cfg["value_head_dim"],
        pos_dim=cfg["pos_dim"],
        num_heads=cfg["num_heads"],
        feedforward_dim=cfg["feedforward_dim"],
        cnn_module_kernel=cfg["cnn_module_kernel"],
        dropout=0.1,
        warmup_batches=4000.0,
        causal=True,
        chunk_size=(-1,),
        left_context_frames=(-1,),
    )
    decoder = Decoder(
        vocab_size=cfg["vocab_size"],
        decoder_dim=cfg["decoder_dim"],
        blank_id=cfg["blank_id"],
        context_size=cfg["context_size"],
    )
    joiner = Joiner(
        encoder_dim=max(cfg["encoder_dim"]),
        decoder_dim=cfg["decoder_dim"],
        joiner_dim=cfg["joiner_dim"],
        vocab_size=cfg["vocab_size"],
    )
    model = XASRModel(encoder_embed, encoder, decoder, joiner)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [
        k for k in missing if not any(t in k for t in (".balancer", ".whiten"))
    ]
    # per-layer top-level bypass_scale is unused at inference but present in
    # the module; the ONNX release names it too, so it should load.
    real_missing = [k for k in real_missing if not k.endswith("bypass_scale") or True]
    assert not [k for k in real_missing if "bypass" not in k], real_missing
    if unexpected:
        print(f"[deployed] {len(unexpected)} unexpected keys: {unexpected[:8]}")
    if real_missing:
        print(f"[deployed] {len(real_missing)} missing keys: {real_missing[:8]}")
    model.eval()
    return model, cfg


def snr(ref, got):
    ref = np.asarray(ref, dtype=np.float64).ravel()
    got = np.asarray(got, dtype=np.float64).ravel()
    return 20 * np.log10(np.linalg.norm(ref) / (np.linalg.norm(ref - got) + 1e-300))


@torch.no_grad()
def verify(wav="/Users/cenglingfan/Code/cpp-project/RapidSpeech.cpp/65个字_16k.wav"):
    import onnxruntime as ort

    from dump_offline import compute_fbank, read_wav
    from icefall.utils import make_pad_mask

    model, cfg = build_deployed_model()
    model.encoder.left_context_frames = [96]

    samples = read_wav(wav)
    fbank = compute_fbank(samples)

    d = "/Volumes/z5_picture/resource/X-ASR"
    enc = ort.InferenceSession(f"{d}/encoder-160ms.onnx", providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(f"{d}/decoder-160ms.onnx", providers=["CPUExecutionProvider"])
    joi = ort.InferenceSession(f"{d}/joiner-160ms.onnx", providers=["CPUExecutionProvider"])

    # ---- ONNX two chunks ----
    feeds = {"x": fbank[:29][None].astype(np.float32)}
    for i in enc.get_inputs()[1:]:
        shape = [1 if isinstance(dd, str) else dd for dd in i.shape]
        feeds[i.name] = np.zeros(shape, dtype=np.int64 if "int64" in i.type else np.float32)
    out_names = [o.name for o in enc.get_outputs()]
    outs = enc.run(None, feeds)
    onnx_out1 = outs[0][0]
    feeds2 = {"x": fbank[16:45][None].astype(np.float32)}
    for name, val in zip(out_names[1:], outs[1:]):
        feeds2[name[len("new_"):]] = val
    onnx_out2 = enc.run(["encoder_out"], feeds2)[0][0]

    # ---- PT streaming, two chunks ----
    states = model.encoder.get_init_states(1)
    embed_states = model.encoder_embed.get_init_states(1)
    processed_lens = torch.zeros(1, dtype=torch.int64)
    pt_outs = []
    for pos in (0, 16):
        x = torch.from_numpy(fbank[pos : pos + 29][None])
        x_lens = torch.tensor([29])
        xe, xe_lens, embed_states = model.encoder_embed.streaming_forward(
            x, x_lens, embed_states
        )
        src = xe.permute(1, 0, 2)
        left = 96
        processed_mask = torch.arange(left).flip(0).unsqueeze(0)
        processed_mask = processed_lens.unsqueeze(1) <= processed_mask
        key_padding = torch.cat([processed_mask, make_pad_mask(xe_lens)], dim=1)
        eo, eo_lens, states = model.encoder.streaming_forward(
            src, xe_lens, states, key_padding
        )
        processed_lens = processed_lens + xe_lens
        pt_outs.append(model.joiner.encoder_proj(eo.permute(1, 0, 2)).squeeze(0).numpy())

    print(f"chunk1 encoder SNR: {snr(onnx_out1, pt_outs[0]):.1f} dB")
    print(f"chunk2 encoder SNR: {snr(onnx_out2, pt_outs[1]):.1f} dB")

    # ---- decoder / joiner ----
    y = np.array([[0, 0]], dtype=np.int64)
    dec_onnx = dec.run(None, {"y": y})[0]
    dec_pt = model.joiner.decoder_proj(
        model.decoder(torch.from_numpy(y), need_pad=False).squeeze(1)
    ).numpy()
    print(f"decoder(blank ctx) SNR: {snr(dec_onnx, dec_pt):.1f} dB")

    logits_onnx = joi.run(None, {"encoder_out": onnx_out1[:1], "decoder_out": dec_onnx})[0]
    logits_pt = model.joiner(
        torch.from_numpy(onnx_out1[:1]), torch.from_numpy(dec_onnx), project_input=False
    ).numpy()
    print(f"joiner logits SNR: {snr(logits_onnx, logits_pt):.1f} dB")


if __name__ == "__main__":
    verify()
