#!/usr/bin/env python3
"""YuE2 Oobleck VAE decoder PyTorch reference dumper for C++ parity checks.

Loads YuE2-Vae (modeling_vae.py + model.safetensors), decodes a deterministic
latent batch with the upstream FP32 decoder and dumps every stage the C++
implementation (rapidspeech/src/arch/yue2_vae.cpp) can be compared against:

  latents.npy    [1,64,T]      decoder input
  latents.f32    raw f32 [T,64]  frame-major, feed to C++ YUE2_LATENT_LOAD
  in_conv.npy    [1,2048,T]    layers.0   (latent -> 2048, k=7, pad=3)
  stage{1..6}.npy              output of each DecoderBlock
  act_out.npy                  final SnakeBeta (64ch)
  final.npy      [1,2,1920*T]  output conv (bias=False, no tanh)

By default the weights are rounded to F16 exactly like the GGUF export does and
weight_norm is folded in F32 then re-rounded to F16, mirroring what yue2_vae.cpp
does at load time; conv_1d inputs are additionally rounded to F16 because ggml
runs them through im2col, which emits an F16 matrix. The residual difference
against the C++ run is then pure implementation error. Pass --fp32-weights to
skip that emulation, or --no-f16-activations to keep the F16 weights without
rounding the conv inputs.

Usage:
  RS_PY=/Users/cenglingfan/Code/python-project/miniconda3/envs/telespeech/bin/python
  $RS_PY scripts/yue2_ref/dump_yue2_vae_ref.py --out /tmp/yue2_ref_dump
  $RS_PY scripts/yue2_ref/dump_yue2_vae_ref.py --out /tmp/yue2_ref_dump \
      --latents /tmp/yue2_latents.npy --frames 64

Run the C++ side on the same latents (VAE only, AR/NAR skipped):
  YUE2_LATENT_LOAD=/tmp/yue2_ref_dump/latents.f32 YUE2_VAE_CPU=1 \
  YUE2_VAE_DUMP=/tmp/yue2_cpp.f32 \
    ./build/bin/rs-tts-offline -m yue2-3b-with-vae-f16.gguf -t "style: test" -o /tmp/yue2.wav
  $RS_PY scripts/yue2_ref/compare_yue2_vae.py /tmp/yue2_ref_dump /tmp/yue2_cpp.f32
"""

import argparse
import os
import sys

import numpy as np
import torch


def f16_round(x):
    return x.half().float()


def emulate_gguf_f16(model, snake_beta_cls, f16_activations=True):
    """Mirror the F16 GGUF export + the C++ weight-norm fold.

    convert_yue2_vae_to_gguf.py stores weight_g/weight_v, alpha/beta and biases
    as F16; yue2_vae.cpp folds w = g*v/||v|| in F32 and rounds the folded weight
    back to F16 when storing it. Reproduce that here so both sides see identical
    weights and any remaining difference is implementation error.

    With f16_activations, plain Conv1d inputs are rounded to F16 first: ggml's
    conv_1d runs through im2col, whose CPU kernel requires an F16 kernel and
    emits an F16 matrix, so every convolution input is rounded to F16 on the C++
    side. conv_transpose_1d takes F32 activations and is left alone.
    """
    n_folded = 0
    for module in model.decoder.modules():
        if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
            with torch.no_grad():
                g = f16_round(module.weight_g)
                v = f16_round(module.weight_v)
                flat = v.reshape(v.shape[0], -1)
                norm = flat.norm(dim=1).reshape(-1, *([1] * (v.dim() - 1)))
                w = f16_round(g * v / norm)
            torch.nn.utils.remove_weight_norm(module)
            with torch.no_grad():
                module.weight.copy_(w)
            n_folded += 1
        if isinstance(module, snake_beta_cls):
            with torch.no_grad():
                module.alpha.copy_(f16_round(module.alpha))
                module.beta.copy_(f16_round(module.beta))
        if isinstance(module, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)) \
                and module.bias is not None:
            with torch.no_grad():
                module.bias.copy_(f16_round(module.bias))
        if f16_activations and isinstance(module, torch.nn.Conv1d):
            module.register_forward_pre_hook(lambda m, args: (f16_round(args[0]),))
    return n_folded


def build_latents(args):
    if args.latents:
        if args.latents.endswith(".npy"):
            lat = np.load(args.latents).astype(np.float32)
        else:
            lat = np.fromfile(args.latents, dtype=np.float32)
            lat = lat.reshape(-1, 64).T
        if lat.ndim == 2:
            lat = lat[None]
        return torch.from_numpy(np.ascontiguousarray(lat))
    gen = torch.Generator().manual_seed(args.seed)
    return torch.randn(1, 64, args.frames, generator=gen) * args.latent_std


def stage_name(index):
    if index == 0:
        return "in_conv"
    if 1 <= index <= 6:
        return "stage%d" % index
    if index == 7:
        return "act_out"
    if index == 8:
        return "final"
    return None  # layers.9 = Identity (final_tanh=False)


def report(name, tensor):
    t = tensor.detach().float()
    print("  %-9s %-20s rms %8.4f  min %9.4f  max %9.4f"
          % (name, str(tuple(t.shape)), t.pow(2).mean().sqrt().item(),
             t.min().item(), t.max().item()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default="/Volumes/z5_picture/resource/YuE2-3B/YuE2-Vae",
                    help="YuE2-Vae directory (modeling_vae.py + model.safetensors)")
    ap.add_argument("--out", required=True, help="output dump directory")
    ap.add_argument("--frames", type=int, default=32, help="latent frames for random input")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latent-std", type=float, default=1.0)
    ap.add_argument("--latents", default=None,
                    help=".npy [64,T]/[1,64,T] or raw f32 [T,64] instead of random")
    ap.add_argument("--fp32-weights", action="store_true",
                    help="skip the F16 GGUF weight emulation (exact FP32 reference)")
    ap.add_argument("--no-f16-activations", action="store_true",
                    help="do not round conv_1d inputs to F16 (ggml im2col re-rounds them)")
    ap.add_argument("--tiled", action="store_true",
                    help="run decode_tiled (no per-stage dumps) instead of the full decoder")
    ap.add_argument("--core-frames", type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, args.vae)
    from modeling_vae import SnakeBeta, YuE2VAE

    model = YuE2VAE.from_pretrained(args.vae, decoder_only=True, device="cpu")
    model.eval()
    if not args.fp32_weights:
        f16_act = not args.no_f16_activations
        n = emulate_gguf_f16(model, SnakeBeta, f16_activations=f16_act)
        print("Emulated F16 GGUF weights: %d weight_norm folds re-rounded, "
              "conv1d inputs %s" % (n, "rounded to F16" if f16_act else "left F32"))

    latent = build_latents(args)
    print("Latents: %s (std %.4f)" % (tuple(latent.shape), latent.std().item()))

    os.makedirs(args.out, exist_ok=True)

    stages = {}
    with torch.inference_mode():
        if args.tiled:
            audio = model.decode_tiled(latent, core_frames=args.core_frames,
                                       output_device="cpu")
        else:
            h = latent
            for i, layer in enumerate(model.decoder.layers):
                h = layer(h)
                name = stage_name(i)
                if name:
                    stages[name] = h
            audio = h

    expected = model.natural_output_length(latent.shape[-1])
    print("Output: %s (natural length %d)" % (tuple(audio.shape), expected))

    np.save(os.path.join(args.out, "latents.npy"), latent.numpy())
    # C++ reads [T,64] frame-major for YUE2_LATENT_LOAD
    np.ascontiguousarray(latent[0].T).tofile(os.path.join(args.out, "latents.f32"))

    print("Dumps:")
    for name, tensor in stages.items():
        np.save(os.path.join(args.out, name + ".npy"), tensor.float().numpy())
        report(name, tensor)
    if "final" not in stages:
        np.save(os.path.join(args.out, "final.npy"), audio.float().numpy())
        report("final", audio)

    print("Wrote %d stage dumps to %s" % (len(stages) + 1, args.out))


if __name__ == "__main__":
    main()
