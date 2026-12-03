#!/usr/bin/env python3
"""Convert CosyVoice3 speech_tokenizer_v3.onnx → standalone GGUF.

Architecture (recovered from the ONNX graph at conversion time):

  16 kHz PCM → log-mel (n_fft=400, hop=160, n_mels=128, librosa Slaney,
                        log10 + Whisper-style global norm, drop-last-frame)
    → conv1 (128→1280, k=3, s=2, p=1) + GELU
    → conv2 (1280→1280, k=3, s=2, p=1) + GELU
    → (1280, T/4)
    → 12 × FSMN-attention block:
        attn_ln(gamma, beta) → Q/K/V proj (K has no bias)
        FSMN: Transpose → Pad(sym, 15/15) → DW Conv1d(k=31, g=1280) → Transpose
        + V residual → no RoPE → MultiHeadAttn(heads=20, head_dim=64)
        out_proj + bias  → + FSMN → residual
        mlp_ln → mlp.0 (1280→5120) + GELU → mlp.2 (5120→1280) → residual
    → quantizer:
        project_in: Linear(1280→8)
        FSQ:  h = tanh(h) * 0.999 → round → +1 → token = Σ 3^i · h_i
        codebook size = 3^8 = 6561

Tensor naming (clean schema; matches the CrispASR/chatterbox V2 layout
modulo block count for easy port reuse):

  encoder.conv1.{weight,bias}                     F16 / F32
  encoder.conv2.{weight,bias}                     F16 / F32
  enc.b.{i}.attn_ln.{weight,bias}                 F32   (i ∈ 0..11)
  enc.b.{i}.attn.query.{weight,bias}              F16 / F32
  enc.b.{i}.attn.key.weight                       F16          (no bias)
  enc.b.{i}.attn.value.{weight,bias}              F16 / F32
  enc.b.{i}.attn.fsmn.weight                      F16
  enc.b.{i}.attn.out.{weight,bias}                F16 / F32
  enc.b.{i}.mlp_ln.{weight,bias}                  F32
  enc.b.{i}.mlp.0.{weight,bias}                   F16 / F32
  enc.b.{i}.mlp.2.{weight,bias}                   F16 / F32
  quant.pd.{weight,bias}                          F16 / F32

KVs:
  cosyvoice3.tokenizer.depth         = 12
  cosyvoice3.tokenizer.dim           = 1280
  cosyvoice3.tokenizer.n_heads       = 20
  cosyvoice3.tokenizer.head_dim      = 64
  cosyvoice3.tokenizer.ff_dim        = 5120
  cosyvoice3.tokenizer.fsmn_kernel   = 31
  cosyvoice3.tokenizer.fsmn_pad_left = 15      (symmetric)
  cosyvoice3.tokenizer.fsmn_pad_right= 15
  cosyvoice3.tokenizer.codebook      = 6561
  cosyvoice3.tokenizer.proj_dim      = 8
  cosyvoice3.tokenizer.use_rope      = 0
  cosyvoice3.tokenizer.fsq_gain      = 0.9990000128746033
  cosyvoice3.tokenizer.attn_ln_eps   = 1e-6
  cosyvoice3.tokenizer.mlp_ln_eps    = 1e-5
"""

import argparse
import os
import sys

import numpy as np

try:
    import gguf
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                    "..", "ggml", "python"))
    import gguf

try:
    import onnx
except ImportError:
    print("onnx package required: pip install onnx", file=sys.stderr)
    raise


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def build_node_index(model):
    """Map ONNX node name → node object, and initializer name → ndarray."""
    return ({n.name: n for n in model.graph.node},
            {i.name: i for i in model.graph.initializer})


def find_init(model, init_by_name, node_name, init_input_idx=None, *,
              required=True, dtype=None):
    """Locate the initializer consumed by ONNX node `node_name`. When
    `init_input_idx` is None we scan every input slot for a DIRECT
    initializer (or a `Constant`-node value at slot itself, but we do NOT
    walk upstream into the data chain — that lets a downstream MatMul
    accidentally pick up a previous block's bias)."""
    node = next((n for n in model.graph.node if n.name == node_name), None)
    if node is None:
        if required:
            raise KeyError(f"missing ONNX node: {node_name}")
        return None
    node_by_output = {o: n for n in model.graph.node for o in n.output}
    slots = ([init_input_idx] if init_input_idx is not None
             else range(len(node.input)))
    for slot in slots:
        if slot >= len(node.input):
            continue
        inp_name = node.input[slot]
        init = init_by_name.get(inp_name)
        if init is not None:
            arr = onnx.numpy_helper.to_array(init)
            if dtype is not None and arr.dtype != dtype:
                arr = arr.astype(dtype)
            return arr
        # If the slot input is a single Constant node, pull its value.
        n2 = node_by_output.get(inp_name)
        if n2 is not None and n2.op_type == "Constant":
            for a in n2.attribute:
                if a.name == "value":
                    arr = onnx.numpy_helper.to_array(a.t)
                    if dtype is not None and arr.dtype != dtype:
                        arr = arr.astype(dtype)
                    return arr
    if required:
        raise KeyError(f"no initializer found at any input of {node_name}")
    return None


# ---------------------------------------------------------------------------
# Per-block extraction
# ---------------------------------------------------------------------------

def extract_block(model, init_by_name, i):
    """Return a flat dict {logical_name: ndarray} for FSMN-attn block `i`.

    MatMul weights are TRANSPOSED here so that the ggml `mul_mat(W, h)` shape
    convention (W.ne[0] == h.ne[0] = in_dim) holds. ONNX stores MatMul
    weights as (in, out) numpy shape; after our transpose they become
    (out, in) numpy → ggml ne = (in, out)."""
    prefix = f"/blocks.{i}"
    def W(suffix):
        # MatMul weight at slot 1.
        arr = find_init(model, init_by_name, prefix + suffix,
                        init_input_idx=1)
        return arr.T.copy() if arr.ndim == 2 else arr
    def B(suffix):
        # Bias / scale at whichever slot holds the initializer.
        return find_init(model, init_by_name, prefix + suffix)
    out = {}
    out["attn_ln.weight"] = B("/attn_ln/Mul")
    out["attn_ln.bias"]   = B("/attn_ln/Add_1")
    out["attn.query.weight"] = W("/attn/query/MatMul")
    out["attn.query.bias"]   = B("/attn/query/Add")
    out["attn.key.weight"]   = W("/attn/key/MatMul")
    # K has no bias in V3 (Whisper-style); no /attn/key/Add node exists.
    out["attn.value.weight"] = W("/attn/value/MatMul")
    out["attn.value.bias"]   = B("/attn/value/Add")
    out["attn.fsmn.weight"]  = find_init(model, init_by_name,
                                         prefix + "/attn/fsmn_block/Conv",
                                         init_input_idx=1)
    out["attn.out.weight"]   = W("/attn/out/MatMul")
    out["attn.out.bias"]     = B("/attn/out/Add")
    out["mlp_ln.weight"]     = B("/mlp_ln/Mul")
    out["mlp_ln.bias"]       = B("/mlp_ln/Add_1")
    out["mlp.0.weight"]      = W("/mlp/mlp.0/MatMul")
    out["mlp.0.bias"]        = B("/mlp/mlp.0/Add")
    out["mlp.2.weight"]      = W("/mlp/mlp.2/MatMul")
    out["mlp.2.bias"]        = B("/mlp/mlp.2/Add")
    return out


# ---------------------------------------------------------------------------
# Front-end and quantizer
# ---------------------------------------------------------------------------

def extract_frontend(model, init_by_name):
    out = {}
    # Conv nodes have explicit (data, weight, bias) slots — keep them fixed.
    out["encoder.conv1.weight"] = find_init(model, init_by_name,
                                            "/conv1/Conv", 1)
    out["encoder.conv1.bias"]   = find_init(model, init_by_name,
                                            "/conv1/Conv", 2)
    out["encoder.conv2.weight"] = find_init(model, init_by_name,
                                            "/conv2/Conv", 1)
    out["encoder.conv2.bias"]   = find_init(model, init_by_name,
                                            "/conv2/Conv", 2)
    return out


def extract_quantizer(model, init_by_name):
    out = {}
    # MatMul weight at slot 1; transpose for ggml mul_mat convention.
    w = find_init(model, init_by_name, "/quantizer/project_in/MatMul",
                  init_input_idx=1)
    out["quant.pd.weight"] = w.T.copy() if w.ndim == 2 else w
    out["quant.pd.bias"]   = find_init(model, init_by_name,
                                       "/quantizer/project_in/Add")
    return out


# ---------------------------------------------------------------------------
# GGUF write helpers
# ---------------------------------------------------------------------------

def is_norm_or_bias(name: str) -> bool:
    return (
        name.endswith(".bias")
        or "_ln.weight" in name
        or "_ln.bias" in name
    )


def write_tensor(writer, name, arr, *, force_f32):
    if arr is None:
        return None
    if not force_f32 and arr.ndim >= 2:
        data = np.ascontiguousarray(arr.astype(np.float16))
        dtype = "F16"
    else:
        data = np.ascontiguousarray(arr.astype(np.float32))
        dtype = "F32"
    writer.add_tensor(name, data)
    return dtype


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="speech_tokenizer_v3.onnx")
    ap.add_argument("--out", required=True,
                    help="Output cv3-speech-tokenizer.gguf")
    ap.add_argument("--depth", type=int, default=12)
    args = ap.parse_args()

    print(f"Loading ONNX from {args.src}", file=sys.stderr)
    model = onnx.load(args.src, load_external_data=True)
    _, init_by_name = build_node_index(model)

    writer = gguf.GGUFWriter(args.out, "cosyvoice3-speech-tokenizer")
    writer.add_name("CosyVoice3-SpeechTokenizer-V3")

    # Hparams.
    writer.add_uint32("cosyvoice3.tokenizer.depth",         args.depth)
    writer.add_uint32("cosyvoice3.tokenizer.dim",           1280)
    writer.add_uint32("cosyvoice3.tokenizer.n_heads",       20)
    writer.add_uint32("cosyvoice3.tokenizer.head_dim",      64)
    writer.add_uint32("cosyvoice3.tokenizer.ff_dim",        5120)
    writer.add_uint32("cosyvoice3.tokenizer.fsmn_kernel",   31)
    writer.add_uint32("cosyvoice3.tokenizer.fsmn_pad_left", 15)
    writer.add_uint32("cosyvoice3.tokenizer.fsmn_pad_right",15)
    writer.add_uint32("cosyvoice3.tokenizer.codebook",      6561)
    writer.add_uint32("cosyvoice3.tokenizer.proj_dim",      8)
    # V3 uses standard NEOX-style RoPE with theta=10000 and head_dim=64.
    # The ONNX graph bakes the cos/sin tables as constants (no Cos/Sin ops),
    # so the original Conv-based detection missed it. Confirmed via inspection
    # of Unsqueeze_7/8 (cos/sin tables) inside block 0 attention.
    writer.add_uint32 ("cosyvoice3.tokenizer.use_rope",     1)
    writer.add_float32("cosyvoice3.tokenizer.rope_theta",   10000.0)
    writer.add_uint32 ("cosyvoice3.tokenizer.rope_max_pos", 4096)
    writer.add_uint32("cosyvoice3.tokenizer.n_mels",        128)
    writer.add_uint32("cosyvoice3.tokenizer.n_fft",         400)
    writer.add_uint32("cosyvoice3.tokenizer.hop",           160)
    writer.add_uint32("cosyvoice3.tokenizer.sample_rate",   16000)
    writer.add_float32("cosyvoice3.tokenizer.fsq_gain",     0.9990000128746033)
    writer.add_float32("cosyvoice3.tokenizer.attn_ln_eps",  1e-6)
    writer.add_float32("cosyvoice3.tokenizer.mlp_ln_eps",   1e-5)

    n_written = n_f16 = n_f32 = 0

    def emit(name, arr):
        nonlocal n_written, n_f16, n_f32
        dtype = write_tensor(writer, name, arr,
                             force_f32=is_norm_or_bias(name))
        if dtype is None:
            return
        n_written += 1
        if dtype == "F16":
            n_f16 += 1
        else:
            n_f32 += 1

    # Front-end.
    fe = extract_frontend(model, init_by_name)
    for name, arr in fe.items():
        emit(name, arr)
    print(f"  front-end: {len(fe)} tensors", file=sys.stderr)

    # Per-block tensors.
    for i in range(args.depth):
        blk = extract_block(model, init_by_name, i)
        for k, arr in blk.items():
            emit(f"enc.b.{i}.{k}", arr)
    print(f"  blocks: {args.depth} × ~16 tensors", file=sys.stderr)

    # Quantizer.
    qz = extract_quantizer(model, init_by_name)
    for name, arr in qz.items():
        emit(name, arr)
    print(f"  quantizer: {len(qz)} tensors", file=sys.stderr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz = os.path.getsize(args.out)
    print(f"\n  → {args.out}  ({sz/1e6:.1f} MB, {n_written} tensors; "
          f"F16: {n_f16}, F32: {n_f32})", file=sys.stderr)


if __name__ == "__main__":
    main()
