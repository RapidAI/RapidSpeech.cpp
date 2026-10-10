#!/usr/bin/env python3
"""
Merge YuE2 main model and VAE decoder into a single GGUF file.
"""

import argparse
import struct
from pathlib import Path
from gguf import GGUFReader, GGUFWriter, GGUFValueType


def merge_yue2_gguf(main_path: str, vae_path: str, output_path: str):
    """Merge YuE2 main model and VAE into one GGUF."""

    print(f"Reading main model: {main_path}")
    main_reader = GGUFReader(main_path)

    print(f"Reading VAE model: {vae_path}")
    vae_reader = GGUFReader(vae_path)

    print(f"Creating merged GGUF: {output_path}")
    writer = GGUFWriter(output_path, "yue2")

    # Copy only essential metadata from main model
    print("Copying metadata from main model...")
    essential_keys = [
        "general.name",
        "general.architecture",
        "general.file_type",
        "yue2.context_length",
        "yue2.embedding_length",
        "yue2.block_count",
        "yue2.feed_forward_length",
        "yue2.attention.head_count",
        "yue2.attention.head_count_kv",
        "yue2.attention.layer_norm_rms_epsilon",
        "yue2.rope.freq_base",
        "tokenizer.ggml.model",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
    ]

    for key in essential_keys:
        if key in main_reader.fields:
            field = main_reader.fields[key]
            try:
                # Handle different value types
                if field.types[0] == GGUFValueType.STRING:
                    value = str(bytes(field.parts[field.data[0]]), encoding='utf-8')
                elif field.types[0] == GGUFValueType.UINT32:
                    value = int(field.parts[field.data[0]][0]) if hasattr(field.parts[field.data[0]], '__len__') else int(field.parts[field.data[0]])
                elif field.types[0] == GGUFValueType.INT32:
                    value = int(field.parts[field.data[0]][0]) if hasattr(field.parts[field.data[0]], '__len__') else int(field.parts[field.data[0]])
                elif field.types[0] == GGUFValueType.FLOAT32:
                    value = float(field.parts[field.data[0]][0]) if hasattr(field.parts[field.data[0]], '__len__') else float(field.parts[field.data[0]])
                else:
                    # For arrays and other complex types, use raw data
                    value = field.parts[field.data[0]]

                writer.add_key_value(key, value, field.types[0])
            except Exception as e:
                print(f"  Warning: Skipping {key}: {e}")

    # Copy all tensors from main model
    print(f"Copying {len(main_reader.tensors)} tensors from main model...")
    for tensor in main_reader.tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            tensor.shape,
            tensor.tensor_type
        )

    # Copy all tensors from VAE model
    print(f"Copying {len(vae_reader.tensors)} tensors from VAE model...")
    for tensor in vae_reader.tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            tensor.shape,
            tensor.tensor_type
        )

    # Write the merged file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"✓ Merged GGUF created: {output_path}")
    print(f"  Main model tensors: {len(main_reader.tensors)}")
    print(f"  VAE tensors: {len(vae_reader.tensors)}")
    print(f"  Total tensors: {len(main_reader.tensors) + len(vae_reader.tensors)}")


def main():
    parser = argparse.ArgumentParser(description="Merge YuE2 main and VAE GGUF files")
    parser.add_argument("--main", required=True, help="Main model GGUF")
    parser.add_argument("--vae", required=True, help="VAE decoder GGUF")
    parser.add_argument("--output", required=True, help="Output merged GGUF")

    args = parser.parse_args()

    merge_yue2_gguf(args.main, args.vae, args.output)


if __name__ == "__main__":
    main()
