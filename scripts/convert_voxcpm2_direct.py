#!/usr/bin/env python3
"""
Direct safetensors to GGUF converter for VoxCPM2.
Reads safetensors file directly without framework dependencies.
"""

import argparse
import io
import json
import pickle
import struct
import sys
import os
import zipfile
from pathlib import Path

import numpy as np

# Minimal GGUF constants used by ggml.
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_I32 = 26

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


class GGUFWriter:
    """Small self-contained GGUF v3 writer for VoxCPM2 conversion."""

    def __init__(self, path, arch):
        self.path = path
        self.kv_data = []
        self.tensors = []
        self.add_string("general.architecture", arch)

    def add_string(self, key, value):
        self.kv_data.append(("string", key, str(value)))

    def add_uint32(self, key, value):
        self.kv_data.append(("uint32", key, int(value)))

    def add_int32(self, key, value):
        self.kv_data.append(("int32", key, int(value)))

    def add_float32(self, key, value):
        self.kv_data.append(("float32", key, float(value)))

    def add_bool(self, key, value):
        self.kv_data.append(("bool", key, bool(value)))

    def add_array(self, key, values):
        values = list(values)
        if not values:
            self.kv_data.append(("string_array", key, values))
        elif isinstance(values[0], str):
            self.kv_data.append(("string_array", key, values))
        elif isinstance(values[0], float):
            self.kv_data.append(("f32_array", key, [float(v) for v in values]))
        else:
            self.kv_data.append(("i32_array", key, [int(v) for v in values]))

    def add_tensor(self, name, data, raw_dtype=GGML_TYPE_F32):
        if raw_dtype == GGML_TYPE_F16:
            data = np.ascontiguousarray(data.astype(np.float16, copy=False))
        elif raw_dtype == GGML_TYPE_I32:
            data = np.ascontiguousarray(data.astype(np.int32, copy=False))
        else:
            data = np.ascontiguousarray(data.astype(np.float32, copy=False))

        ggml_shape = tuple(reversed(data.shape))
        self.tensors.append((name, ggml_shape, raw_dtype, data.tobytes()))

    @staticmethod
    def _write_string(f, value):
        raw = value.encode("utf-8")
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)

    def write(self):
        with open(self.path, "wb") as f:
            f.write(struct.pack("<I", GGUF_MAGIC))
            f.write(struct.pack("<I", GGUF_VERSION))
            f.write(struct.pack("<Q", len(self.tensors)))
            f.write(struct.pack("<Q", len(self.kv_data)))

            for kind, key, value in self.kv_data:
                self._write_string(f, key)
                if kind == "string":
                    f.write(struct.pack("<I", GGUF_TYPE_STRING))
                    self._write_string(f, value)
                elif kind == "uint32":
                    f.write(struct.pack("<I", GGUF_TYPE_UINT32))
                    f.write(struct.pack("<I", value))
                elif kind == "int32":
                    f.write(struct.pack("<I", GGUF_TYPE_INT32))
                    f.write(struct.pack("<i", value))
                elif kind == "float32":
                    f.write(struct.pack("<I", GGUF_TYPE_FLOAT32))
                    f.write(struct.pack("<f", value))
                elif kind == "bool":
                    f.write(struct.pack("<I", GGUF_TYPE_BOOL))
                    f.write(struct.pack("<B", 1 if value else 0))
                elif kind == "string_array":
                    f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
                    f.write(struct.pack("<I", GGUF_TYPE_STRING))
                    f.write(struct.pack("<Q", len(value)))
                    for item in value:
                        self._write_string(f, item)
                elif kind == "f32_array":
                    f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
                    f.write(struct.pack("<I", GGUF_TYPE_FLOAT32))
                    f.write(struct.pack("<Q", len(value)))
                    if value:
                        f.write(struct.pack(f"<{len(value)}f", *value))
                elif kind == "i32_array":
                    f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
                    f.write(struct.pack("<I", GGUF_TYPE_INT32))
                    f.write(struct.pack("<Q", len(value)))
                    if value:
                        f.write(struct.pack(f"<{len(value)}i", *value))
                else:
                    raise RuntimeError(f"Unknown GGUF KV kind: {kind}")

            data_offset = 0
            tensor_offsets = []
            for name, shape, dtype, raw in self.tensors:
                self._write_string(f, name)
                f.write(struct.pack("<I", len(shape)))
                for dim in shape:
                    f.write(struct.pack("<Q", dim))
                f.write(struct.pack("<I", dtype))
                aligned = (data_offset + 31) & ~31
                f.write(struct.pack("<Q", aligned))
                tensor_offsets.append(aligned)
                data_offset = aligned + len(raw)

            pos = f.tell()
            f.write(b"\x00" * ((-pos) % 32))
            data_base = f.tell()

            for i, (_, _, _, raw) in enumerate(self.tensors):
                target = data_base + tensor_offsets[i]
                pos = f.tell()
                if pos < target:
                    f.write(b"\x00" * (target - pos))
                f.write(raw)


def bfloat16_to_float32(bf16_bytes):
    """Convert bfloat16 bytes to float32 numpy array."""
    # bfloat16 is stored as uint16, representing upper 16 bits of float32
    uint16_data = np.frombuffer(bf16_bytes, dtype=np.uint16)
    # Shift left by 16 bits to reconstruct float32
    uint32_data = np.left_shift(uint16_data.astype(np.uint32), 16)
    float32_data = uint32_data.view(np.float32)
    return float32_data


def load_safetensors_direct(safetensors_path):
    """Load safetensors file directly, converting BF16 to F32."""
    tensors = {}

    with open(safetensors_path, "rb") as f:
        # Read header size (first 8 bytes, little-endian uint64)
        header_size = struct.unpack('<Q', f.read(8))[0]

        # Read and parse header JSON
        header_json = f.read(header_size).decode('utf-8')
        header = json.loads(header_json)

        # Extract metadata
        metadata = header.pop("__metadata__", {})

        print(f"Loading {len(header)} tensors from safetensors...")

        # Read tensors
        for i, (name, info) in enumerate(header.items()):
            dtype = info['dtype']
            shape = info['shape']
            data_offsets = info['data_offsets']

            # Seek to tensor data (relative to after header)
            offset = 8 + header_size + data_offsets[0]
            size = data_offsets[1] - data_offsets[0]

            f.seek(offset)
            raw_data = f.read(size)

            # Convert based on dtype
            if dtype == 'BF16':
                data = bfloat16_to_float32(raw_data)
            elif dtype == 'F32':
                data = np.frombuffer(raw_data, dtype=np.float32)
            elif dtype == 'F16':
                data = np.frombuffer(raw_data, dtype=np.float16)
            elif dtype == 'I32':
                data = np.frombuffer(raw_data, dtype=np.int32)
            elif dtype == 'I64':
                data = np.frombuffer(raw_data, dtype=np.int64)
            else:
                print(f"Warning: Unsupported dtype {dtype} for {name}, skipping")
                continue

            # Reshape
            data = data.reshape(shape)
            tensors[name] = data

            if (i + 1) % 100 == 0:
                print(f"  Loaded {i + 1}/{len(header)} tensors...")

        print(f"Successfully loaded {len(tensors)} tensors")

    return tensors, metadata


def load_tokenizer_json(model_dir, vocab_size):
    """Load VoxCPM2 tokenizer.json into GGUF string arrays."""
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"Warning: tokenizer.json not found at {tok_path}")
        return None, None

    with open(tok_path, "r", encoding="utf-8") as f:
        tok_json = json.load(f)

    model = tok_json.get("model", {})
    vocab = model.get("vocab", {})
    added = tok_json.get("added_tokens", [])

    tokens = [""] * int(vocab_size)
    for text, tid in vocab.items():
        if 0 <= int(tid) < len(tokens):
            tokens[int(tid)] = text
    for item in added:
        tid = int(item.get("id", -1))
        text = item.get("content", "")
        if 0 <= tid < len(tokens):
            tokens[tid] = text

    missing = sum(1 for t in tokens if t == "")
    if missing:
        print(f"Warning: tokenizer has {missing} empty token slots")

    merges = []
    for merge in model.get("merges", []):
        if isinstance(merge, str):
            merges.append(merge)
        elif isinstance(merge, (list, tuple)) and len(merge) == 2:
            merges.append(f"{merge[0]} {merge[1]}")

    print(f"Loaded tokenizer: {len(tokens)} tokens, {len(merges)} merges")
    return tokens, merges


class TorchStorageRef:
    def __init__(self, dtype, key, location, n_values):
        self.dtype = dtype
        self.key = str(key)
        self.location = location
        self.n_values = int(n_values)


class TorchTensorRef:
    def __init__(self, storage, storage_offset, size, stride):
        self.storage = storage
        self.storage_offset = int(storage_offset)
        self.size = tuple(int(x) for x in size)
        self.stride = tuple(int(x) for x in stride)


class TorchCheckpointUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_type, key, location, n_values = pid[1:5]
            dtype = getattr(storage_type, "__name__", str(storage_type))
            return TorchStorageRef(dtype, key, location, n_values)
        return pid

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            def rebuild_tensor(storage, storage_offset, size, stride, *rest):
                return TorchTensorRef(storage, storage_offset, size, stride)
            return rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad, backward_hooks: data
        if module.startswith("torch") and name.endswith("Storage"):
            return type(name, (), {})
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        return super().find_class(module, name)


def torch_storage_dtype(dtype_name):
    if dtype_name == "FloatStorage":
        return np.float32
    if dtype_name == "HalfStorage":
        return np.float16
    if dtype_name == "IntStorage":
        return np.int32
    if dtype_name == "LongStorage":
        return np.int64
    raise ValueError(f"Unsupported PyTorch storage dtype: {dtype_name}")


def tensor_ref_to_numpy(zip_file, root, ref):
    dtype = torch_storage_dtype(ref.storage.dtype)
    raw = zip_file.read(f"{root}/data/{ref.storage.key}")
    flat = np.frombuffer(raw, dtype=dtype)
    elem_strides = tuple(s * flat.dtype.itemsize for s in ref.stride)
    arr = np.lib.stride_tricks.as_strided(
        flat[ref.storage_offset:],
        shape=ref.size,
        strides=elem_strides,
    )
    return np.ascontiguousarray(arr)


def load_torch_zip_state_dict(pth_path):
    """Load a PyTorch zip checkpoint into numpy without importing torch."""
    tensors = {}
    with zipfile.ZipFile(pth_path, "r") as z:
        data_pkl = next((n for n in z.namelist() if n.endswith("/data.pkl")), None)
        if data_pkl is None:
            raise RuntimeError(f"{pth_path} is not a PyTorch zip checkpoint")
        root = data_pkl.rsplit("/", 1)[0]
        obj = TorchCheckpointUnpickler(io.BytesIO(z.read(data_pkl))).load()
        state_dict = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        for name, ref in state_dict.items():
            if not isinstance(ref, TorchTensorRef):
                continue
            tensors[name] = tensor_ref_to_numpy(z, root, ref)

    print(f"Loaded AudioVAE checkpoint: {len(tensors)} tensors")
    return tensors


def add_audio_vae_tensors(writer, model_dir, ftype):
    pth_path = os.path.join(model_dir, "audiovae.pth")
    if not os.path.exists(pth_path):
        print(f"Warning: audiovae.pth not found at {pth_path}")
        writer.add_bool("voxcpm2.audio_vae.weights_included", False)
        return 0

    tensors = load_torch_zip_state_dict(pth_path)
    n_written = 0
    for name, data in tensors.items():
        gguf_name = "audio_vae." + name
        if data.dtype == np.int32:
            writer.add_tensor(gguf_name, data, raw_dtype=GGML_TYPE_I32)
        else:
            out_type = GGML_TYPE_F16 if ftype == "f16" else GGML_TYPE_F32
            writer.add_tensor(gguf_name, data, raw_dtype=out_type)
        n_written += 1

    writer.add_string("voxcpm2.audio_vae.source", "audiovae.pth")
    writer.add_bool("voxcpm2.audio_vae.weights_included", n_written > 0)
    print(f"Added AudioVAE tensors: {n_written}")
    return n_written


def convert_voxcpm2_to_gguf(model_dir, output_path, ftype):
    """Convert VoxCPM2 model to GGUF format."""

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, 'r') as f:
        config = json.load(f)

    print("Model configuration:")
    print(f"  Architecture: {config.get('architecture', 'voxcpm2')}")
    print(f"  LM layers: {config['lm_config']['num_hidden_layers']}")
    print(f"  Hidden size: {config['lm_config']['hidden_size']}")
    print(f"  Vocab size: {config['lm_config']['vocab_size']}")

    # Load model weights
    safetensors_path = os.path.join(model_dir, "model.safetensors")
    tensors, metadata = load_safetensors_direct(safetensors_path)

    # Create GGUF writer
    writer = GGUFWriter(output_path, "voxcpm2")

    # Write metadata
    writer.add_string("general.name", "VoxCPM2")
    writer.add_string("general.description", "VoxCPM2 2B TTS Model")

    # LM config
    lm_cfg = config['lm_config']
    writer.add_uint32("voxcpm2.lm.num_hidden_layers", lm_cfg['num_hidden_layers'])
    writer.add_uint32("voxcpm2.lm.hidden_size", lm_cfg['hidden_size'])
    writer.add_uint32("voxcpm2.lm.num_attention_heads", lm_cfg['num_attention_heads'])
    writer.add_uint32("voxcpm2.lm.num_key_value_heads", lm_cfg['num_key_value_heads'])
    writer.add_uint32("voxcpm2.lm.intermediate_size", lm_cfg['intermediate_size'])
    writer.add_uint32("voxcpm2.lm.vocab_size", lm_cfg['vocab_size'])
    writer.add_uint32("voxcpm2.lm.max_position_embeddings", lm_cfg['max_position_embeddings'])
    writer.add_float32("voxcpm2.lm.rms_norm_eps", lm_cfg['rms_norm_eps'])
    writer.add_float32("voxcpm2.lm.rope_theta", lm_cfg['rope_theta'])

    # Audio VAE config
    vae_cfg = config['audio_vae_config']
    writer.add_uint32("voxcpm2.audio_vae.sample_rate", vae_cfg['sample_rate'])
    writer.add_uint32("voxcpm2.audio_vae.out_sample_rate", vae_cfg['out_sample_rate'])
    writer.add_uint32("voxcpm2.audio_vae.latent_dim", vae_cfg['latent_dim'])

    # Encoder config
    enc_cfg = config['encoder_config']
    writer.add_uint32("voxcpm2.encoder.hidden_dim", enc_cfg['hidden_dim'])
    writer.add_uint32("voxcpm2.encoder.num_layers", enc_cfg['num_layers'])
    writer.add_uint32("voxcpm2.encoder.num_heads", enc_cfg['num_heads'])

    # DiT config
    dit_cfg = config['dit_config']
    writer.add_uint32("voxcpm2.dit.hidden_dim", dit_cfg['hidden_dim'])
    writer.add_uint32("voxcpm2.dit.num_layers", dit_cfg['num_layers'])
    writer.add_uint32("voxcpm2.dit.num_heads", dit_cfg['num_heads'])

    # Other params
    writer.add_uint32("voxcpm2.patch_size", config['patch_size'])
    writer.add_uint32("voxcpm2.feat_dim", config['feat_dim'])

    # Tokenizer. VoxCPM2 uses a Llama/SentencePiece-style BPE tokenizer plus
    # custom CJK post-expansion in tokenization_voxcpm2.py. Store the raw token
    # table and merge ranks so the C++ runtime can reproduce that behavior.
    tokens, merges = load_tokenizer_json(model_dir, lm_cfg['vocab_size'])
    if tokens:
        writer.add_array("tokenizer.ggml.tokens", tokens)
        writer.add_uint32("tokenizer.n_vocab", len(tokens))
        writer.add_uint32("tokenizer.vocab_size", len(tokens))
        writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
        writer.add_uint32("tokenizer.ggml.eos_token_id", 2)
        writer.add_uint32("tokenizer.ggml.unknown_token_id", 0)
        special_ids = {
            "voxcpm2.audio_start_token": "<|audio_start|>",
            "voxcpm2.audio_end_token": "<|audio_end|>",
            "voxcpm2.ref_audio_start_token": "<|ref_audio_start|>",
            "voxcpm2.ref_audio_end_token": "<|ref_audio_end|>",
        }
        token_to_id = {tok: i for i, tok in enumerate(tokens)}
        for key, tok in special_ids.items():
            if tok in token_to_id:
                writer.add_uint32(key, token_to_id[tok])
    if merges:
        writer.add_array("tokenizer.ggml.merges", merges)

    # Convert and write tensors
    print(f"\nConverting tensors to {ftype}...")
    tensor_count = 0

    for name, data in tensors.items():
        # Determine output type
        if ftype == "f16":
            out_type = GGML_TYPE_F16
            out_data = data.astype(np.float16)
        else:
            out_type = GGML_TYPE_F32
            out_data = data.astype(np.float32)

        # Write tensor
        writer.add_tensor(name, out_data, raw_dtype=out_type)
        tensor_count += 1

        if tensor_count % 100 == 0:
            print(f"  Converted {tensor_count}/{len(tensors)} tensors...")

    rope_scaling = lm_cfg.get("rope_scaling", {})
    short_factors = np.asarray(
        rope_scaling.get("short_factor", []), dtype=np.float32)
    long_factors = np.asarray(
        rope_scaling.get("long_factor", []), dtype=np.float32)
    if short_factors.size:
        writer.add_tensor("base_lm.rope_short_factors", short_factors,
                          raw_dtype=GGML_TYPE_F32)
        tensor_count += 1
    if long_factors.size:
        writer.add_tensor("base_lm.rope_long_factors", long_factors,
                          raw_dtype=GGML_TYPE_F32)
        tensor_count += 1

    print(f"Total tensors converted: {tensor_count}")
    tensor_count += add_audio_vae_tensors(writer, model_dir, ftype)

    # Write to file
    print(f"\nWriting GGUF file: {output_path}")
    writer.write()

    # Print file size
    file_size = os.path.getsize(output_path)
    print(f"Model saved to: {output_path}")
    print(f"File size: {file_size / (1024**3):.2f} GB")


def main():
    parser = argparse.ArgumentParser(description="Convert VoxCPM2 model to GGUF (direct safetensors read)")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to VoxCPM2 model directory")
    parser.add_argument("--output", type=str, default="voxcpm2-f16.gguf",
                        help="Output GGUF file path")
    parser.add_argument("--ftype", type=str, default="f16",
                        choices=["f32", "f16"],
                        help="Output data type (default: f16)")

    args = parser.parse_args()

    convert_voxcpm2_to_gguf(args.input, args.output, args.ftype)
    print("\nConversion completed successfully!")


if __name__ == "__main__":
    main()
