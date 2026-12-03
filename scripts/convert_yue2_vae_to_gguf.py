#!/usr/bin/env python3
"""
Convert YuE2-Vae decoder to standalone GGUF file.

The safetensors tensors are written as plain numpy arrays, which gguf-py
serializes with the shape reversed (ggml order): a PyTorch Conv1d kernel
[OC, IC, K] lands in the GGUF as ne=[K, IC, OC] and a ConvTranspose1d kernel
[IC, OC, K] as ne=[K, OC, IC] -- exactly what yue2_vae.cpp's ggml_conv_1d /
ggml_conv_transpose_1d expect. Do NOT "fix" the shape by hand.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
from safetensors import safe_open
import gguf


def convert_vae_to_gguf(vae_path, output_path, dtype="f16"):
    """Convert YuE2-Vae decoder to GGUF."""

    print(f"Loading VAE from: {vae_path}")

    if dtype == "f32":
        np_dtype, gguf_dtype, dtype_name = np.float32, gguf.GGMLQuantizationType.F32, "F32"
    else:
        np_dtype, gguf_dtype, dtype_name = np.float16, gguf.GGMLQuantizationType.F16, "F16"

    # Load VAE weights
    vae_weights = {}
    with safe_open(vae_path / "model.safetensors", framework="numpy") as f:
        for key in f.keys():
            # Only load decoder weights
            if key.startswith("decoder."):
                tensor = f.get_tensor(key)
                vae_weights[key] = tensor
                print(f"Loaded {key}: {tensor.shape} {tensor.dtype}")

    print(f"\nLoaded {len(vae_weights)} VAE decoder tensors")

    # Create GGUF writer
    writer = gguf.GGUFWriter(output_path, "yue2-vae")

    # Add VAE config metadata
    writer.add_uint32("vae.channels", 64)
    writer.add_uint32("vae.latent_dim", 64)
    writer.add_uint32("vae.out_channels", 2)
    writer.add_uint32("vae.sample_rate", 48000)
    writer.add_uint32("vae.downsampling_ratio", 1920)
    writer.add_array("vae.c_mults", [1, 2, 4, 8, 16, 32])
    writer.add_array("vae.strides", [2, 2, 4, 4, 5, 6])
    writer.add_bool("vae.use_snake", True)
    writer.add_string("vae.snake_type", "vanilla")

    # Add VAE decoder tensors
    print("\nAdding VAE decoder tensors to GGUF...")
    for name, tensor in vae_weights.items():
        # Convert name to GGUF convention
        gguf_name = "vae." + name

        # Convert to the requested storage dtype
        if tensor.dtype != np_dtype:
            tensor = tensor.astype(np_dtype)

        print(f"  {gguf_name}: {tensor.shape} -> {dtype_name}")
        writer.add_tensor(gguf_name, np.ascontiguousarray(tensor), raw_dtype=gguf_dtype)

    # Write output
    print(f"\nWriting GGUF to: {output_path}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"\n✓ VAE GGUF created successfully!")
    print(f"  Total tensors: {len(vae_weights)}")


def main():
    parser = argparse.ArgumentParser(description="Convert YuE2-Vae to GGUF")
    parser.add_argument("--vae", required=True, help="Path to YuE2-Vae directory")
    parser.add_argument("--output", required=True, help="Output GGUF file")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16",
                        help="Weight storage dtype (default f16; f32 for parity checks)")

    args = parser.parse_args()

    vae_path = Path(args.vae)
    output_path = Path(args.output)

    if not vae_path.exists():
        print(f"Error: VAE directory not found: {vae_path}")
        return 1

    if not (vae_path / "model.safetensors").exists():
        print(f"Error: VAE safetensors not found: {vae_path / 'model.safetensors'}")
        return 1

    convert_vae_to_gguf(vae_path, output_path, args.dtype)
    return 0


if __name__ == "__main__":
    sys.exit(main())
