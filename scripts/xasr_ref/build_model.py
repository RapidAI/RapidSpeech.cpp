#!/usr/bin/env python3
"""Build the X-ASR Zipformer2 transducer from streaming_exp/pretrained.pt.

Constructs encoder_embed / Zipformer2 / Decoder / Joiner exactly as icefall's
train.py get_model() does, with the per-stack hyperparameters derived from the
checkpoint's tensor shapes, and loads the weights.  k2/icefall are stubbed
(see _stubs/) — only forward passes are supported.

Usage:
    from build_model import build_model, derive_config
    model, cfg = build_model("/Volumes/z5_picture/resource/X-ASR/pretrained.pt")
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "_stubs"))
sys.path.insert(0, _here)

import torch
import torch.nn as nn

DEFAULT_CKPT = "/Volumes/z5_picture/resource/X-ASR/pretrained.pt"


def load_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    # strip DDP prefix if present
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    return sd


def derive_config(sd):
    """Derive Zipformer2 constructor args from state_dict tensor shapes."""
    # number of stacks: encoder.encoders.{s}.
    stacks = set()
    for k in sd:
        if k.startswith("encoder.encoders."):
            stacks.add(int(k.split(".")[2]))
    num_stacks = max(stacks) + 1

    def stack_prefix(s):
        # stack 0 (ds=1) is Zipformer2Encoder; others are wrapped in
        # DownsampledZipformer2Encoder (keys go through ".encoder.")
        p = f"encoder.encoders.{s}."
        if p + "layers.0.norm.bias" in sd:
            return p, 1  # ds derived separately below; 1 marks "not wrapped"
        assert p + "encoder.layers.0.norm.bias" in sd, f"unexpected keys for stack {s}"
        return p + "encoder.", 0

    num_layers, encoder_dim, ff_dim, cnn_kernel = [], [], [], []
    num_heads, query_head_dim, pos_head_dim, value_head_dim = [], [], [], []
    downsampling = []
    pos_dim = None
    for s in range(num_stacks):
        pref, unwrapped = stack_prefix(s)
        nl = 0
        while f"{pref}layers.{nl}.norm.bias" in sd:
            nl += 1
        num_layers.append(nl)
        d = sd[f"{pref}layers.0.norm.bias"].shape[0]
        encoder_dim.append(d)
        # feed_forward2 hidden = feedforward_dim (ff1 = 3/4, ff3 = 5/4)
        ff_dim.append(sd[f"{pref}layers.0.feed_forward2.in_proj.weight"].shape[0])
        # causal ChunkCausalDepthwiseConv1d: chunkwise_conv weight (C, 1, kernel)
        cnn_kernel.append(
            sd[f"{pref}layers.0.conv_module1.depthwise_conv.chunkwise_conv.weight"].shape[-1]
        )
        # self_attn_weights.in_proj packs q,k,p: (2*query_head_dim + pos_head_dim)*num_heads
        # linear_pos: pos_dim -> pos_head_dim*num_heads
        # self_attn1.in_proj: value_head_dim*num_heads
        in_proj_out = sd[f"{pref}layers.0.self_attn_weights.in_proj.weight"].shape[0]
        lp_out = sd[f"{pref}layers.0.self_attn_weights.linear_pos.weight"].shape[0]
        pos_dim_s = sd[f"{pref}layers.0.self_attn_weights.linear_pos.weight"].shape[1]
        if pos_dim is None:
            pos_dim = pos_dim_s
        assert pos_dim == pos_dim_s
        val_out = sd[f"{pref}layers.0.self_attn1.in_proj.weight"].shape[0]
        # Solve num_heads: try common value_head_dim candidates, then check consistency.
        solved = False
        for vhd in (12, 16, 8, 24, 32):
            if val_out % vhd:
                continue
            h = val_out // vhd
            if lp_out % h or in_proj_out % h:
                continue
            phd = lp_out // h
            rem = in_proj_out // h - phd
            if rem <= 0 or rem % 2:
                continue
            qhd = rem // 2
            num_heads.append(h)
            query_head_dim.append(qhd)
            pos_head_dim.append(phd)
            value_head_dim.append(vhd)
            solved = True
            break
        assert solved, f"cannot solve head dims for stack {s}: {in_proj_out}, {lp_out}, {val_out}"
        # downsampling factor: SimpleDownsample has `bias` of shape (ds, 1, 1)
        dkey = f"encoder.encoders.{s}.downsample.bias"
        if dkey in sd:
            downsampling.append(sd[dkey].numel())
        else:
            assert unwrapped
            downsampling.append(1)

    # Conv2dSubsampling channel sizes (conv.0/4/7 are the three Conv2d in nn.Sequential
    # interleaved with ScaleGrad/Balancer/SwooshR; derive indices by scanning keys)
    conv_ws = sorted(
        (int(k.split(".")[2]), sd[k].shape[0]) for k in sd
        if k.startswith("encoder_embed.conv.") and k.endswith(".weight") and sd[k].ndim == 4
    )
    layer_channels = [c for _, c in conv_ws]  # e.g. [8, 32, 128]
    layer3_channels = layer_channels[-1]
    # out: Linear(out_width*layer3, encoder_dim0); out_width = ((feat-1)//2-1)//2
    out_in = sd["encoder_embed.out.weight"].shape[1]
    out_width = out_in // layer3_channels
    # invert out_width -> feature_dim (80 -> 19)
    feature_dim = None
    for f in (80, 128, 64):
        if (((f - 1) // 2) - 1) // 2 == out_width:
            feature_dim = f
            break
    assert feature_dim is not None, f"cannot infer feature_dim from out_width={out_width}"
    cfg = dict(
        num_stacks=num_stacks,
        downsampling_factor=tuple(downsampling),
        num_encoder_layers=tuple(num_layers),
        encoder_dim=tuple(encoder_dim),
        feedforward_dim=tuple(ff_dim),
        cnn_module_kernel=tuple(cnn_kernel),
        num_heads=tuple(num_heads),
        query_head_dim=tuple(query_head_dim),
        pos_head_dim=tuple(pos_head_dim),
        value_head_dim=tuple(value_head_dim),
        pos_dim=pos_dim,
        feature_dim=feature_dim,
        layer_channels=layer_channels,
        vocab_size=sd["decoder.embedding.weight"].shape[0],
        decoder_dim=sd["decoder.embedding.weight"].shape[1],
        joiner_dim=sd["joiner.output_linear.weight"].shape[1],
        context_size=sd["decoder.conv.weight"].shape[-1],
        blank_id=0,
    )
    return cfg


class XASRModel(nn.Module):
    def __init__(self, encoder_embed, encoder, decoder, joiner):
        super().__init__()
        self.encoder_embed = encoder_embed
        self.encoder = encoder
        self.decoder = decoder
        self.joiner = joiner


def build_model(ckpt_path=DEFAULT_CKPT, causal=True, chunk_size=(-1,), left_context_frames=(-1,)):
    from decoder import Decoder
    from joiner import Joiner
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    sd = load_state_dict(ckpt_path)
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
        causal=causal,
        chunk_size=chunk_size,
        left_context_frames=left_context_frames,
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

    model_sd = {k: v for k, v in sd.items() if not k.startswith(("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder"))}
    missing, unexpected = model.load_state_dict(model_sd, strict=False)
    # every parameter of our model must be provided by the checkpoint
    real_missing = [k for k in missing if not any(t in k for t in (".balancer", ".whiten", ".dropout"))]
    assert not real_missing, f"missing keys: {real_missing[:10]}"
    if unexpected:
        print(f"[build_model] ignored {len(unexpected)} checkpoint keys (train-only):")
        for k in unexpected[:20]:
            print("   ", k)
    model.eval()
    return model, cfg


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    sd = load_state_dict(ckpt)
    cfg = derive_config(sd)
    print("derived config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    n_params = sum(v.numel() for v in sd.values())
    print(f"total checkpoint params: {n_params/1e6:.1f}M")
    model, _ = build_model(ckpt)
    print("model built + weights loaded OK")
