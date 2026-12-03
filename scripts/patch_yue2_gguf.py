#!/usr/bin/env python3
"""Add the pieces the original YuE2 converter missed to a merged GGUF.

`convert_yue2_to_gguf.py` silently skipped two things the runtime needs:

  * `yue2.vae2llm.bias` — the NAR stage's latent->hidden projection bias.
    The converter only mapped `vae2llm.weight`.  The bias is *not* zero
    (|mean| ~= 0.055), so the NAR velocity is wrong without it.
  * the tokenizer.  `qwen.tiktoken` was never written, so the C++ runtime
    cannot turn the style/lyrics prompt into ids.

`latent_pos_embed.pe` is intentionally not stored: it is the textbook
sinusoidal table (`sin` on even columns, `cos` on odd), the runtime rebuilds
it.  Storing it would only add the bf16 rounding of the checkpoint.

The output is always a new file — nothing is overwritten in place.

Usage:
    python3 scripts/patch_yue2_gguf.py \
        --input  yue2-3b-with-vae-f16.gguf \
        --model-dir /path/to/YuE2-3B \
        --output yue2-3b-with-vae-f16-v2.gguf
"""

import argparse
import base64
import sys
from pathlib import Path

import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter

# `tokenization_yue2.py` YuE2TextTokenizer: ids 151643.. are these, in order.
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>", "<S>", "<X>",
            "<mask>", "<sep>"] + [f"<extra_{i}>" for i in range(200)]
SPECIALS[204:206] = ["<abc>", "</abc>"]
SPECIAL_BASE = 151643
EXPECTED_RANKS = 151643


def load_bf16_tensor(path, name):
    """Read one safetensors entry as fp32 (bf16/f16 inputs are upcast)."""
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        entry = header[name]
        start, end = entry["data_offsets"]
        f.seek(base + start)
        raw = f.read(end - start)
    dtype = entry["dtype"]
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        arr = (u16 << 16).view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
    else:
        raise ValueError(f"{name}: unsupported dtype {dtype}")
    return arr.reshape(list(reversed(entry["shape"])))


def load_ranks(tokenizer_path):
    """qwen.tiktoken -> list of base64 pieces in rank order."""
    pieces = {}
    for line in tokenizer_path.read_bytes().splitlines():
        if not line.strip():
            continue
        b64, rank = line.split()
        pieces[int(rank)] = b64.decode("ascii")
    if len(pieces) != EXPECTED_RANKS:
        raise ValueError(f"{tokenizer_path}: expected {EXPECTED_RANKS} ranks, "
                         f"got {len(pieces)}")
    missing = [r for r in range(EXPECTED_RANKS) if r not in pieces]
    if missing:
        raise ValueError(f"{tokenizer_path}: missing ranks {missing[:8]}...")
    return [pieces[r] for r in range(EXPECTED_RANKS)]


def patch(input_path, model_dir, output_path):
    st_path = model_dir / "model.safetensors"
    tok_path = model_dir / "qwen.tiktoken"
    for p in (st_path, tok_path):
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            return 1

    print(f"Reading {input_path}")
    reader = GGUFReader(input_path)
    arch_field = reader.get_field("general.architecture")
    arch = arch_field.contents() if arch_field is not None else "yue2"

    have_bias = any(t.name == "yue2.vae2llm.bias" for t in reader.tensors)
    have_tok = "yue2.tokenizer.tokens_b64" in reader.fields
    if have_bias and have_tok:
        print("Input already carries vae2llm.bias and the tokenizer; nothing to do.")
        return 0

    writer = GGUFWriter(str(output_path), arch)

    print("Copying metadata...")
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        if not field.types:
            continue
        vtype = field.types[0]
        sub_type = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        try:
            writer.add_key_value(field.name, field.contents(), vtype, sub_type)
        except Exception as e:  # noqa: BLE001 - keep going, the C++ reports what's missing
            print(f"  Error copying {field.name}: {e}")

    if not have_tok:
        print("Adding tokenizer...")
        ranks = load_ranks(tok_path)
        writer.add_string("yue2.tokenizer.pattern", "qwen")
        writer.add_uint32("yue2.tokenizer.special_base", SPECIAL_BASE)
        writer.add_array("yue2.tokenizer.specials", SPECIALS)
        writer.add_array("yue2.tokenizer.tokens_b64", ranks)
        print(f"  {len(ranks)} ranks + {len(SPECIALS)} specials")

    print(f"Copying {len(reader.tensors)} tensors...")
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data,
                          raw_shape=list(reversed(list(tensor.shape))),
                          raw_dtype=tensor.tensor_type)

    if not have_bias:
        print("Adding yue2.vae2llm.bias...")
        bias = load_bf16_tensor(st_path, "vae2llm.bias")
        print(f"  {bias.shape} F32  (|mean| {np.abs(bias).mean():.4f})")
        writer.add_tensor("yue2.vae2llm.bias", bias, raw_dtype=gguf.GGMLQuantizationType.F32)

    print(f"Writing {output_path}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = Path(output_path).stat().st_size
    print(f"Done: {output_path} ({size / (1024**3):.2f} GiB)")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path,
                        help="YuE2-3B directory (model.safetensors + qwen.tiktoken)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        print(f"Error: refusing to overwrite {args.output}", file=sys.stderr)
        return 1
    return patch(args.input, args.model_dir, args.output)


if __name__ == "__main__":
    sys.exit(main())
