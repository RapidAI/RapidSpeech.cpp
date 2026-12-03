#!/usr/bin/env python3
"""Convert YuE2-3B (AR-NAR music generation) to GGUF.

YuE2 is a 3B-parameter music generation model with AR–NAR architecture:
  1. AR stage: generates ABC notation score + semantic tokens
  2. NAR stage: flow matching generates acoustic latents (64-dim)
  3. VAE decoder: latents → 48kHz stereo audio

Architecture:
  - 28-layer Transformer (2048d, 16 heads, GQA with 8 KV heads)
  - Dual-path per layer: AR (causal) + NAR (bidirectional)
  - RoPE (theta=1M), RMSNorm, SwiGLU MLP
  - vocab_size=184704 (ABC notation + semantic tokens)
  - Flow matching with ODE solver (32 steps midpoint)

Inputs:
  --input PATH    Path to YuE2-3B model directory (containing model.safetensors)
  --outfile PATH  Output GGUF file (default: yue2-3b-f16.gguf)

Outputs:
  yue2-3b-f16.gguf with general.architecture = "yue2"

Note: VAE decoder is NOT included here. It must be converted separately from
      m-a-p/YuE2-Vae and loaded as a separate GGUF.

Usage:
  python3 scripts/convert_yue2_to_gguf.py \\
      --input /path/to/YuE2-3B \\
      --outfile yue2-3b-f16.gguf
"""

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ggml", "python"))
    import gguf


# BF16 to FP32 conversion
def bf16_to_fp32(bf16_arr):
    """Convert bfloat16 (as uint16) to float32."""
    uint16_arr = bf16_arr.view(np.uint16)
    uint32_arr = np.left_shift(uint16_arr.astype(np.uint32), 16)
    return uint32_arr.view(np.float32)


def load_safetensors_metadata(path):
    """Load safetensors metadata without loading full file."""
    with open(path, 'rb') as f:
        length_bytes = f.read(8)
        length = struct.unpack('<Q', length_bytes)[0]
        header_bytes = f.read(length)
        header = json.loads(header_bytes.decode('utf-8'))
        return header, 8 + length


def load_tensor_from_safetensors(path, tensor_name, data_offset, metadata):
    """Load a single tensor from safetensors file."""
    if tensor_name not in metadata:
        raise KeyError(f"Tensor {tensor_name} not found")

    info = metadata[tensor_name]
    dtype_str = info['dtype']
    shape = info['shape']
    data_offsets = info['data_offsets']

    dtype_map = {
        'F32': np.float32,
        'F16': np.float16,
        'BF16': np.uint16,
        'I32': np.int32,
        'I64': np.int64,
    }

    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype_str}")

    dtype = dtype_map[dtype_str]

    start = data_offset + data_offsets[0]
    end = data_offset + data_offsets[1]

    with open(path, 'rb') as f:
        f.seek(start)
        tensor_bytes = f.read(end - start)

    arr = np.frombuffer(tensor_bytes, dtype=dtype).reshape(shape)

    if dtype_str == 'BF16':
        arr = bf16_to_fp32(arr)

    return arr


# Tensor naming maps
DIRECT_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
    "llm2vae.weight": "yue2.llm2vae.weight",
    "llm2vae.bias": "yue2.llm2vae.bias",
    "vae2llm.weight": "yue2.vae2llm.weight",
    "time_embedder.mlp.0.weight": "yue2.time_embedder.mlp.0.weight",
    "time_embedder.mlp.0.bias": "yue2.time_embedder.mlp.0.bias",
    "time_embedder.mlp.2.weight": "yue2.time_embedder.mlp.2.weight",
    "time_embedder.mlp.2.bias": "yue2.time_embedder.mlp.2.bias",
    "latent_pos_embed.pos_embed": "yue2.latent_pos_embed.weight",
}

LAYER_PATTERNS = [
    # AR path (causal for autoregressive generation)
    (r"model\.layers\.(\d+)\.input_layernorm\.weight", "blk.{}.attn_norm.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight", "blk.{}.attn_q.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight", "blk.{}.attn_k.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight", "blk.{}.attn_v.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight", "blk.{}.attn_output.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.q_norm\.weight", "blk.{}.attn_q_norm.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.k_norm\.weight", "blk.{}.attn_k_norm.weight"),
    (r"model\.layers\.(\d+)\.post_attention_layernorm\.weight", "blk.{}.ffn_norm.weight"),
    (r"model\.layers\.(\d+)\.mlp\.gate_proj\.weight", "blk.{}.ffn_gate.weight"),
    (r"model\.layers\.(\d+)\.mlp\.up_proj\.weight", "blk.{}.ffn_up.weight"),
    (r"model\.layers\.(\d+)\.mlp\.down_proj\.weight", "blk.{}.ffn_down.weight"),
    # NAR path (bidirectional for flow matching)
    (r"model\.layers\.(\d+)\.nar_input_layernorm\.weight", "blk.{}.nar_attn_norm.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.q_proj\.weight", "blk.{}.nar_attn_q.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.k_proj\.weight", "blk.{}.nar_attn_k.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.v_proj\.weight", "blk.{}.nar_attn_v.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.o_proj\.weight", "blk.{}.nar_attn_output.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.q_norm\.weight", "blk.{}.nar_attn_q_norm.weight"),
    (r"model\.layers\.(\d+)\.nar_self_attn\.k_norm\.weight", "blk.{}.nar_attn_k_norm.weight"),
    (r"model\.layers\.(\d+)\.nar_pre_mlp_layernorm\.weight", "blk.{}.nar_ffn_norm.weight"),
    (r"model\.layers\.(\d+)\.nar_mlp\.gate_proj\.weight", "blk.{}.nar_ffn_gate.weight"),
    (r"model\.layers\.(\d+)\.nar_mlp\.up_proj\.weight", "blk.{}.nar_ffn_up.weight"),
    (r"model\.layers\.(\d+)\.nar_mlp\.down_proj\.weight", "blk.{}.nar_ffn_down.weight"),
]


def remap_tensor_name(hf_name):
    if hf_name in DIRECT_MAP:
        return DIRECT_MAP[hf_name]

    for pat, tmpl in LAYER_PATTERNS:
        m = re.match(pat, hf_name)
        if m:
            return tmpl.format(m.group(1))

    return None


def add_tensor(writer, name, data, *, force_f32=False):
    """Add tensor to GGUF with automatic dtype selection."""
    if force_f32 or "norm" in name or "bias" in name or data.ndim < 2:
        data = data.astype(np.float32)
    else:
        data = data.astype(np.float16)

    writer.add_tensor(name, data)
    print(f"  {name:60s} {str(list(data.shape)):30s} {data.dtype}")


def convert_yue2(model_dir, outfile):
    print(f"Loading YuE2-3B from {model_dir}")

    # Load config
    config_path = model_dir / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    print(f"Config: {config['num_hidden_layers']} layers, "
          f"{config['hidden_size']}d, {config['num_attention_heads']} heads")

    # Load safetensors metadata
    st_path = model_dir / "model.safetensors"
    print(f"Loading metadata from {st_path}")
    metadata, data_offset = load_safetensors_metadata(st_path)

    if '__metadata__' in metadata:
        del metadata['__metadata__']

    print(f"Found {len(metadata)} tensors")

    # Create GGUF writer
    writer = gguf.GGUFWriter(str(outfile), "yue2")

    # Add metadata
    writer.add_string("general.name", "YuE2-3B")
    writer.add_string("general.description", "YuE2-3B AR-NAR music generation model")
    writer.add_string("general.architecture", "yue2")
    writer.add_uint32("general.file_type", 1)

    # Add hyperparameters
    writer.add_uint32("yue2.context_length", config["max_position_embeddings"])
    writer.add_uint32("yue2.embedding_length", config["hidden_size"])
    writer.add_uint32("yue2.block_count", config["num_hidden_layers"])
    writer.add_uint32("yue2.feed_forward_length", config["intermediate_size"])
    writer.add_uint32("yue2.head_count", config["num_attention_heads"])
    writer.add_uint32("yue2.head_count_kv", config["num_key_value_heads"])
    writer.add_float32("yue2.attention.layer_norm_rms_epsilon", config["rms_norm_eps"])
    writer.add_float32("yue2.rope.freq_base", config["rope_theta"])
    writer.add_uint32("yue2.vocab_size", config["vocab_size"])
    writer.add_uint32("yue2.latent_dim", config["latent_dim"])
    writer.add_uint32("yue2.max_latent_frames", config["max_latent_frames"])
    writer.add_float32("yue2.timestep_shift", config["timestep_shift"])
    writer.add_string("yue2.latent_type", config["latent_type"])

    # Tokenizer metadata
    vocab_path = model_dir / "qwen.tiktoken"
    if vocab_path.exists():
        writer.add_string("tokenizer.ggml.model", "qwen")

    # Convert tensors
    print("\nConverting tensors:")
    mapped_count = 0
    skipped_count = 0

    for hf_name in sorted(metadata.keys()):
        gguf_name = remap_tensor_name(hf_name)

        if gguf_name is None:
            print(f"  [SKIP] {hf_name}")
            skipped_count += 1
            continue

        tensor = load_tensor_from_safetensors(st_path, hf_name, data_offset, metadata)

        force_f32 = ("norm" in gguf_name or "time_embedder" in gguf_name or "bias" in gguf_name)
        add_tensor(writer, gguf_name, tensor, force_f32=force_f32)
        mapped_count += 1

    print(f"\nMapped {mapped_count} tensors, skipped {skipped_count}")

    # Write output
    print(f"\nWriting {outfile}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size_mb = outfile.stat().st_size / (1024 * 1024)
    print(f"Done! Output: {outfile} ({file_size_mb:.1f} MB)")
    print(f"\nNote: This GGUF contains only the AR-NAR transformer.")
    print(f"      VAE decoder must be converted separately from m-a-p/YuE2-Vae")


def main():
    parser = argparse.ArgumentParser(description="Convert YuE2-3B to GGUF")
    parser.add_argument("--input", required=True, type=Path,
                       help="Path to YuE2-3B model directory")
    parser.add_argument("--outfile", type=Path, default=Path("yue2-3b-f16.gguf"),
                       help="Output GGUF file")

    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"Error: {args.input} is not a directory", file=sys.stderr)
        sys.exit(1)

    convert_yue2(args.input, args.outfile)


if __name__ == "__main__":
    main()
