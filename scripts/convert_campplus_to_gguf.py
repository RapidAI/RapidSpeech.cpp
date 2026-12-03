#!/usr/bin/env python3
"""Convert a CAMPPlus 192-d speaker encoder to a standalone GGUF.

Inputs (one of):
  --pt-file FILE     PyTorch state_dict (.bin / .pt) — typically
                     ``campplus_cn_common.bin`` shipped with FunAudioLLM
                     CosyVoice2-0.5B / 3D-Speaker.
  --hf REPO[:FILE]   Pull a state_dict from Hugging Face Hub.

Output:
  --output FILE      target ``campplus.gguf`` path.

The GGUF tensor naming follows the chatterbox shorthand (head.* / xv.*),
which RapidSpeech's CAMPPlusModel will consume:

  head.conv1.weight                            F16  (kw=3, kh=3, in=1, out=32)
  head.bn1.{weight, bias, running_mean, running_var}    F32  (32,)
  head.layer{1,2}.{0,1}.{conv1,conv2}.weight   F16  (3, 3, 32, 32)
  head.layer{1,2}.{0,1}.{bn1,bn2}.{...}        F32  (32,)
  head.layer{1,2}.0.shortcut.0.weight          F16  (1, 1, 32, 32)
  head.layer{1,2}.0.shortcut.1.{...}           F32  (32,)
  head.conv2.weight                            F16  (3, 3, 32, 32)
  head.bn2.{...}                               F32  (32,)
  xv.tdnn.linear.weight                        F16  (kw=5, in=320, out=128)
  xv.tdnn.nl.bn.{...}                          F32  (128,)
  xv.block{1,2,3}.tdnnd{i}.nonl1.bn.{...}      F32
  xv.block{1,2,3}.tdnnd{i}.l1.weight           F16  (1, in_ch, 128)
  xv.block{1,2,3}.tdnnd{i}.nonl2.bn.{...}      F32  (128,)
  xv.block{1,2,3}.tdnnd{i}.cam.ll.weight       F16  (3, 128, 32)
  xv.block{1,2,3}.tdnnd{i}.cam.l{1,2}.{weight,bias}  F32
  xv.transit{1,2,3}.linear.weight              F16  (1, in, out)
  xv.transit{1,2,3}.nl.bn.{...}                F32
  xv.out_nl.bn.{...}                           F32  (512,)
  xv.dense.linear.weight                       F16  (1, 1024, 192)
  xv.dense.nl.bn.{running_mean, running_var}   F32  (192,)  # affine=False

Any of the four BN buffers (weight, bias, running_mean, running_var) absent
in the source state_dict is silently skipped (CAMPPlus's `dense.nonlinear.bn`
has `affine=False` and so lacks weight/bias).

The runtime expects ``general.architecture = "campplus"``.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    # Fall back to the bundled copy under ggml/python (matches voices script).
    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "..", "ggml", "python"))
    import gguf

import torch  # noqa: E402  pulled lazily after gguf so the error msg is clean


# ---------------------------------------------------------------------------
# State dict mapping
# ---------------------------------------------------------------------------

# Upstream PyTorch module path → GGUF tensor base name (no `.weight` suffix).
# `BN` lines below expand into 4 separate tensors (weight/bias/mean/var).
#
# CAMPPlus (modelscope/3D-Speaker) module structure:
#   head: FCM
#     conv1: Conv2d(1, 32, 3, padding=1)
#     bn1:   BatchNorm2d(32)
#     layer1: Sequential[BasicResBlock(32, 32, stride=2),
#                        BasicResBlock(32, 32)]
#     layer2: Sequential[BasicResBlock(32, 32, stride=2),
#                        BasicResBlock(32, 32)]
#     conv2: Conv2d(32, 32, 3, stride=(2,1), padding=1)
#     bn2:   BatchNorm2d(32)
#   xvector:
#     tdnn:     TDNNLayer(320, 128, 5, stride=2)
#     block1:   CAMDenseTDNNBlock(num_layers=12, in=128, growth=32, dilation=1)
#     transit1: TransitLayer(512, 256)
#     block2:   CAMDenseTDNNBlock(num_layers=24, in=256, growth=32, dilation=2)
#     transit2: TransitLayer(1024, 512)
#     block3:   CAMDenseTDNNBlock(num_layers=16, in=512, growth=32, dilation=2)
#     transit3: TransitLayer(1024, 512)
#     out_nonlinear: get_nonlinear  (BN(512) + ReLU)
#     dense:    DenseLayer(1024, 192, k=1, BN(affine=False))


def map_state_dict(sd: dict) -> dict:
    """Translate upstream module names → flat ``head.*`` / ``xv.*`` names.

    Returns a dict keyed by GGUF name with ``np.ndarray`` values. Any source
    keys we don't recognise are reported (best-effort) so users notice when a
    different CAMPPlus variant slips in.
    """
    out: dict[str, np.ndarray] = {}
    consumed: set[str] = set()

    def take(src: str, dst: str):
        if src not in sd:
            return False
        arr = sd[src]
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().float().numpy()
        out[dst] = np.ascontiguousarray(arr)
        consumed.add(src)
        return True

    def take_bn(src_prefix: str, dst_prefix: str):
        # BN may be `affine=False` so weight/bias may be missing.
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            take(f"{src_prefix}.{suffix}", f"{dst_prefix}.{suffix}")
        # Discard num_batches_tracked (scalar int64) silently.
        for suffix in ("num_batches_tracked",):
            if f"{src_prefix}.{suffix}" in sd:
                consumed.add(f"{src_prefix}.{suffix}")

    # --- Head -----------------------------------------------------------
    take("head.conv1.weight", "head.conv1.weight")
    take_bn("head.bn1", "head.bn1")
    take("head.conv2.weight", "head.conv2.weight")
    take_bn("head.bn2", "head.bn2")

    for layer_idx in (1, 2):
        for blk_idx in (0, 1):
            base_src = f"head.layer{layer_idx}.{blk_idx}"
            base_dst = f"head.layer{layer_idx}.{blk_idx}"
            take(f"{base_src}.conv1.weight", f"{base_dst}.conv1.weight")
            take_bn(f"{base_src}.bn1", f"{base_dst}.bn1")
            take(f"{base_src}.conv2.weight", f"{base_dst}.conv2.weight")
            take_bn(f"{base_src}.bn2", f"{base_dst}.bn2")
            # Shortcut only present when stride!=1 (1st block of each layer).
            if take(f"{base_src}.shortcut.0.weight",
                    f"{base_dst}.shortcut.0.weight"):
                take_bn(f"{base_src}.shortcut.1",
                        f"{base_dst}.shortcut.1")

    # --- xvector --------------------------------------------------------
    # tdnn / transit{1,2,3} / dense each wrap (linear + nonlinear[bn]).
    for unit_src, unit_dst in (
        ("xvector.tdnn", "xv.tdnn"),
        ("xvector.transit1", "xv.transit1"),
        ("xvector.transit2", "xv.transit2"),
        ("xvector.transit3", "xv.transit3"),
        ("xvector.dense", "xv.dense"),
    ):
        take(f"{unit_src}.linear.weight", f"{unit_dst}.linear.weight")
        # Bias is rare on these (linear: bias=False in CAMPPlus) but keep for safety.
        take(f"{unit_src}.linear.bias", f"{unit_dst}.linear.bias")
        take_bn(f"{unit_src}.nonlinear.batchnorm", f"{unit_dst}.nl.bn")

    # out_nonlinear is a bare get_nonlinear (BN + ReLU); BN at out_nl.bn.* directly.
    take_bn("xvector.out_nonlinear.batchnorm", "xv.out_nl.bn")

    # CAMDenseTDNN blocks: block{1,2,3}.tdnnd{i} where i is 1-based.
    block_specs = (
        (1, 12),
        (2, 24),
        (3, 16),
    )
    for block_idx, n_layers in block_specs:
        for li in range(1, n_layers + 1):
            src_base = f"xvector.block{block_idx}.tdnnd{li}"
            dst_base = f"xv.block{block_idx}.tdnnd{li}"
            take_bn(f"{src_base}.nonlinear1.batchnorm", f"{dst_base}.nonl1.bn")
            take(f"{src_base}.linear1.weight", f"{dst_base}.l1.weight")
            take_bn(f"{src_base}.nonlinear2.batchnorm", f"{dst_base}.nonl2.bn")
            take(f"{src_base}.cam_layer.linear_local.weight",
                 f"{dst_base}.cam.ll.weight")
            take(f"{src_base}.cam_layer.linear1.weight",
                 f"{dst_base}.cam.l1.weight")
            take(f"{src_base}.cam_layer.linear1.bias",
                 f"{dst_base}.cam.l1.bias")
            take(f"{src_base}.cam_layer.linear2.weight",
                 f"{dst_base}.cam.l2.weight")
            take(f"{src_base}.cam_layer.linear2.bias",
                 f"{dst_base}.cam.l2.bias")

    # Report any keys we didn't consume so users notice variant mismatches.
    leftover = sorted(set(sd.keys()) - consumed)
    if leftover:
        print(f"[warn] {len(leftover)} unmapped tensors (showing up to 12):",
              file=sys.stderr)
        for k in leftover[:12]:
            shape = tuple(sd[k].shape) if hasattr(sd[k], "shape") else "?"
            print(f"  - {k}  shape={shape}", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# State dict loaders
# ---------------------------------------------------------------------------

def load_pt_state_dict(path: str) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    # Some checkpoints wrap the dict under a top-level key.
    if isinstance(obj, dict) and "state_dict" in obj and not any(
            k.startswith(("head.", "xvector.")) for k in obj.keys()):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        sys.exit(f"Unexpected state_dict type {type(obj)}")
    return obj


def load_hf_state_dict(spec: str) -> dict:
    """Spec format: ``repo_id`` (default file ``campplus_cn_common.bin``)
    or ``repo_id:filename``."""
    from huggingface_hub import hf_hub_download
    if ":" in spec:
        repo, filename = spec.split(":", 1)
    else:
        repo, filename = spec, "campplus_cn_common.bin"
    print(f"  downloading {filename} from {repo}...", file=sys.stderr)
    path = hf_hub_download(repo_id=repo, filename=filename)
    return load_pt_state_dict(path)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

# F16 candidates: any conv weight (Conv1d/Conv2d). BN running stats and
# CAM 1×1 biases stay F32 because they go through BN folding inline at
# Load time and per-element precision matters.
F16_SUFFIXES = (
    ".conv1.weight",
    ".conv2.weight",
    ".shortcut.0.weight",
    ".linear.weight",
    ".l1.weight",
    ".cam.ll.weight",
    ".cam.l1.weight",
    ".cam.l2.weight",
)


def pick_dtype(name: str, arr: np.ndarray, force_f32: bool) -> np.dtype:
    if force_f32:
        return np.float32
    if any(name.endswith(s) for s in F16_SUFFIXES):
        return np.float16
    return np.float32


def write_gguf(weights: dict, output: str, *, force_f32: bool):
    writer = gguf.GGUFWriter(output, "campplus")
    writer.add_name("CAMPPlus-192d")
    writer.add_string("general.architecture", "campplus")

    writer.add_uint32("campplus.embed_dim", 192)
    writer.add_uint32("campplus.n_mels", 80)
    writer.add_uint32("campplus.sample_rate", 16000)
    writer.add_uint32("campplus.fcm_in_channels", 1)
    writer.add_uint32("campplus.fcm_out_channels", 32)
    writer.add_uint32("campplus.tdnn_in_channels", 320)
    writer.add_uint32("campplus.tdnn_out_channels", 128)
    writer.add_uint32("campplus.tdnn_kernel", 5)
    writer.add_uint32("campplus.tdnn_stride", 2)
    writer.add_uint32("campplus.growth_rate", 32)
    writer.add_uint32("campplus.bn_channels", 128)
    writer.add_uint32("campplus.cam_kernel", 3)
    writer.add_uint32("campplus.block1_layers", 12)
    writer.add_uint32("campplus.block1_dilation", 1)
    writer.add_uint32("campplus.block2_layers", 24)
    writer.add_uint32("campplus.block2_dilation", 2)
    writer.add_uint32("campplus.block3_layers", 16)
    writer.add_uint32("campplus.block3_dilation", 2)
    writer.add_uint32("campplus.transit1_out", 256)
    writer.add_uint32("campplus.transit2_out", 512)
    writer.add_uint32("campplus.transit3_out", 512)
    writer.add_uint32("campplus.stats_pool_dim", 1024)

    n_total = 0
    n_f16 = 0
    for name in sorted(weights.keys()):
        arr = weights[name]
        dtype = pick_dtype(name, arr, force_f32=force_f32)
        if dtype == np.float16:
            store = arr.astype(np.float16)
            n_f16 += 1
        else:
            store = arr.astype(np.float32)
        store = np.ascontiguousarray(store)
        writer.add_tensor(name, store)
        n_total += 1
        print(f"  + {name:60s} {list(store.shape)} "
              f"{'F16' if dtype == np.float16 else 'F32'}", file=sys.stderr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz = os.path.getsize(output)
    print(f"\n→ {output} ({sz/1e6:.2f} MB) — {n_total} tensors "
          f"({n_f16} F16 / {n_total - n_f16} F32)", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pt-file", help="local PyTorch state_dict (.bin/.pt)")
    src.add_argument("--hf",
                     help="HuggingFace ref like 'repo' or 'repo:filename' "
                          "(default filename: campplus_cn_common.bin)")
    ap.add_argument("--output", required=True, help="output campplus.gguf path")
    ap.add_argument("--f32", action="store_true",
                    help="store all tensors as F32 (default: convs in F16)")
    args = ap.parse_args()

    if args.pt_file:
        sd = load_pt_state_dict(args.pt_file)
    else:
        sd = load_hf_state_dict(args.hf)

    print(f"Loaded state_dict: {len(sd)} tensors", file=sys.stderr)
    weights = map_state_dict(sd)

    # Sanity: ensure the must-have anchors are present.
    required = [
        "head.conv1.weight",
        "head.conv2.weight",
        "xv.tdnn.linear.weight",
        "xv.dense.linear.weight",
        "xv.block1.tdnnd1.l1.weight",
        "xv.block2.tdnnd1.l1.weight",
        "xv.block3.tdnnd1.l1.weight",
        "xv.out_nl.bn.running_mean",
    ]
    missing = [k for k in required if k not in weights]
    if missing:
        sys.exit(f"Missing required tensors after mapping: {missing}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_gguf(weights, args.output, force_f32=args.f32)


if __name__ == "__main__":
    main()
