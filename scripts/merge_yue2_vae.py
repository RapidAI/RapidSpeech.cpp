#!/usr/bin/env python3
"""
Merge YuE2-Vae decoder into YuE2-3B GGUF file.
"""

import sys
import struct
import argparse
from pathlib import Path

# Add parent directory for gguf module
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from safetensors import safe_open
import gguf


def load_vae_weights(vae_path):
    """Load VAE decoder weights from safetensors."""
    weights = {}

    with safe_open(vae_path / "model.safetensors", framework="numpy") as f:
        for key in f.keys():
            # Only load decoder weights (skip encoder)
            if key.startswith("decoder."):
                tensor = f.get_tensor(key)
                weights[key] = tensor
                print(f"Loaded {key}: {tensor.shape} {tensor.dtype}")

    return weights


def merge_vae_to_gguf(llm_gguf_path, vae_path, output_path):
    """Merge VAE decoder into LLM GGUF."""

    print(f"Loading LLM from: {llm_gguf_path}")
    print(f"Loading VAE from: {vae_path}")

    # Load VAE weights
    vae_weights = load_vae_weights(vae_path)
    print(f"\nLoaded {len(vae_weights)} VAE tensors")

    # Read original GGUF
    from gguf import GGUFReader
    reader = GGUFReader(llm_gguf_path)

    arch_field = reader.get_field("general.architecture")
    arch = arch_field.contents() if arch_field is not None else "yue2"

    # Create new GGUF writer; it sets general.architecture itself.
    writer = gguf.GGUFWriter(output_path, arch)

    # Copy all metadata from original.
    # ReaderField.contents() is the only decoding path that turns a STRING field
    # back into a real str -- field.parts holds raw bytes, so str() on it writes
    # the literal text "[121 117 101  50]" and the C++ then rejects the file with
    # "Unsupported architecture". add_key_value() also preserves the original
    # value type and, for arrays, the element sub-type.
    print("\nCopying metadata...")
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue  # GGUF. is internal; the architecture is already set
        if not field.types:
            continue
        vtype = field.types[0]
        sub_type = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        try:
            writer.add_key_value(field.name, field.contents(), vtype, sub_type)
        except Exception as e:
            print(f"  Error copying {field.name}: {e}")

    # Add VAE config metadata
    writer.add_uint32("yue2.vae.channels", 64)
    writer.add_uint32("yue2.vae.latent_dim", 64)
    writer.add_uint32("yue2.vae.out_channels", 2)
    writer.add_uint32("yue2.vae.sample_rate", 48000)
    writer.add_uint32("yue2.vae.downsampling_ratio", 1920)
    writer.add_array("yue2.vae.c_mults", [1, 2, 4, 8, 16, 32])
    writer.add_array("yue2.vae.strides", [2, 2, 4, 4, 5, 6])
    writer.add_bool("yue2.vae.use_snake", True)
    writer.add_string("yue2.vae.snake_type", "vanilla")

    # Copy all tensors from original LLM
    print("\nCopying LLM tensors...")
    for tensor in reader.tensors:
        print(f"  {tensor.name}: {tensor.shape} {tensor.tensor_type}")
        # GGUFWriter serializes reversed(raw_shape), so a shape read back by
        # GGUFReader (already in file/ggml order) must be passed reversed to
        # come out unchanged. Passing tensor.shape verbatim flips every tensor.
        # The dtype must be preserved per tensor: forcing F16 on the F32 norms
        # and biases keeps their byte count but declares half of it, so the
        # reader reinterprets the buffer as F16 and the values are destroyed.
        writer.add_tensor(
            tensor.name,
            tensor.data,
            raw_shape=list(reversed(list(tensor.shape))),
            raw_dtype=tensor.tensor_type
        )

    # Add VAE decoder tensors
    print("\nAdding VAE decoder tensors...")
    for name, tensor in vae_weights.items():
        # Convert name to GGUF convention
        gguf_name = name.replace("decoder.", "vae.decoder.")
        gguf_name = gguf_name.replace(".weight", ".weight")
        gguf_name = gguf_name.replace(".bias", ".bias")

        # Convert to float16
        if tensor.dtype == np.float32:
            tensor = tensor.astype(np.float16)

        print(f"  {gguf_name}: {tensor.shape} -> F16")

        # Add tensor with proper numpy array
        writer.add_tensor(
            gguf_name,
            tensor,
            raw_dtype=gguf.GGMLQuantizationType.F16
        )

    # Write output
    print(f"\nWriting merged GGUF to: {output_path}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"\n✓ Merged GGUF created successfully!")
    print(f"  LLM tensors: {len(list(reader.tensors))}")
    print(f"  VAE tensors: {len(vae_weights)}")
    print(f"  Total: {len(list(reader.tensors)) + len(vae_weights)}")


def main():
    parser = argparse.ArgumentParser(description="Merge YuE2-Vae into YuE2-3B GGUF")
    parser.add_argument("--llm", required=True, help="Path to YuE2-3B GGUF file")
    parser.add_argument("--vae", required=True, help="Path to YuE2-Vae directory")
    parser.add_argument("--output", required=True, help="Output merged GGUF file")

    args = parser.parse_args()

    llm_path = Path(args.llm)
    vae_path = Path(args.vae)
    output_path = Path(args.output)

    if not llm_path.exists():
        print(f"Error: LLM GGUF not found: {llm_path}")
        return 1

    if not vae_path.exists():
        print(f"Error: VAE directory not found: {vae_path}")
        return 1

    if not (vae_path / "model.safetensors").exists():
        print(f"Error: VAE safetensors not found: {vae_path / 'model.safetensors'}")
        return 1

    merge_vae_to_gguf(llm_path, vae_path, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
