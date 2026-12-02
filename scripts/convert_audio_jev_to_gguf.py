#!/usr/bin/env python3
"""Convert the Qwen-Audio-3.1-Jev-Tiny HF release to RapidSpeech GGUF."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def add_tokenizer(writer, path, tokenizer_config, manifest):
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"{path} is a Git LFS pointer. Supply the real tokenizer.json with --tokenizer.")
    for entry in manifest.get("files", []):
        if entry["file"] == "tokenizer.json" and hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("tokenizer.json does not match the checkpoint manifest")
    tokenizer = json.loads(data)
    model = tokenizer["model"]
    vocab = model["vocab"]
    if model["type"] != "BPE" or sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Unsupported Jev vocabulary")

    # Invert GPT-2's byte-to-Unicode encoding.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = visible.copy()
    extra_codepoint = 256
    for byte in range(256):
        if byte not in visible:
            codepoints.append(extra_codepoint)
            extra_codepoint += 1
            visible.append(byte)
    decode = {chr(code): byte for code, byte in zip(codepoints, visible)}
    tokens = [""] * len(vocab)
    for piece, token_id in vocab.items():
        tokens[token_id] = base64.b64encode(bytes(decode[c] for c in piece)).decode("ascii")

    # HF BPE orders pairs by the merge file, independently of vocabulary IDs.
    merges = []
    for entry in model["merges"]:
        left, right = entry.split(" ", 1) if isinstance(entry, str) else entry
        merges.extend((vocab[left], vocab[right], vocab[left + right]))
    added = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    for token_id, entry in tokenizer_config.get("added_tokens_decoder", {}).items():
        added[entry["content"]] = int(token_id)
    markers = ("<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>",
               "<decide>", "<decide_streaming>")
    if any(marker not in added for marker in markers):
        raise ValueError("Tokenizer is missing trained Jev decision or chat tokens")
    special_base = len(vocab)
    specials = [""] * (max(added.values()) - special_base + 1)
    for piece, token_id in added.items():
        if token_id >= special_base:
            specials[token_id - special_base] = piece

    prefix = "audio_jev.tokenizer."
    writer.add_array(prefix + "tokens_b64", tokens)
    writer.add_array(prefix + "specials", specials)
    writer.add_uint32(prefix + "special_base", special_base)
    writer.add_array(prefix + "pair_merges", merges)


def convert(root, tokenizer, output):
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "qwen_audio_jev" or config.get("variant") != "tiny":
        raise ValueError("Expected the Qwen-Audio-3.1-Jev-Tiny checkpoint")
    audio, decoder = config["audio_config"], config["text_config"]
    if audio["adaptor_num_layers"] != 0 or audio["adaptor_downsample_rate"] != 4:
        raise ValueError("Unsupported Tiny audio adaptor")

    manifest_path = root / "HF_EXPORT_COMPLETE.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    writer = gguf.GGUFWriter(output, "audio_jev")
    tokenizer_config = json.loads((root / "tokenizer_config.json").read_text())
    add_tokenizer(writer, tokenizer, tokenizer_config, manifest)
    writer.add_name("Qwen-Audio-3.1-Jev-Tiny")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    for key in ("input_size", "encoder_dim", "conv_dim", "attention_heads", "kv_heads",
                "head_dim", "intermediate_size", "num_blocks", "block_causal_size",
                "window_size", "adaptor_downsample_rate", "adaptor_ffn_dim"):
        writer.add_uint32("audio_jev.audio." + key, audio[key])
    for key in ("rms_norm_eps", "rope_theta"):
        writer.add_float32("audio_jev.audio." + key, audio[key])

    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "linear_conv_kernel_dim", "linear_key_head_dim",
                "linear_num_key_heads", "linear_value_head_dim", "linear_num_value_heads", "vocab_size"):
        writer.add_uint32("audio_jev.text." + key, decoder[key])
    rope = decoder["rope_parameters"]
    writer.add_float32("audio_jev.text.rms_norm_eps", decoder["rms_norm_eps"])
    writer.add_float32("audio_jev.text.rope_theta", rope["rope_theta"])
    writer.add_uint32("audio_jev.text.rotary_dim", int(decoder["head_dim"] * rope["partial_rotary_factor"]))
    writer.add_array("audio_jev.text.layer_types", decoder["layer_types"])

    with np.load(root / "mel_filters.npz") as filters:
        writer.add_tensor("mel_filters", np.ascontiguousarray(filters["mel_128"], dtype=np.float32))

    index = root / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
              if index.is_file() else ["model.safetensors"])
    for shard in shards:
        with (root / shard).open("rb") as source:
            header_size = int.from_bytes(source.read(8), "little")
            header = json.loads(source.read(header_size))
        with safe_open(root / shard, framework="numpy") as weights:
            for name in weights.keys():
                # get_tensor(framework="numpy") cannot represent BF16 on all NumPy versions.
                # Read raw BF16 as uint16 and expand exactly before choosing the GGUF dtype.
                weight = weights.get_slice(name)
                if weight.get_dtype() == "BF16":
                    shape = weight.get_shape()
                    offset = 8 + header_size + header[name]["data_offsets"][0]
                    raw = np.memmap(root / shard, dtype="<u2", mode="r", offset=offset, shape=tuple(shape))
                    value = (raw.astype(np.uint32) << 16).view(np.float32)
                else:
                    value = weights.get_tensor(name)
                if name.endswith(".linear_attn.conv1d.weight"):
                    value = value[:, 0, :].astype(np.float32)
                elif value.ndim == 1:
                    value = value.astype(np.float32)
                else:
                    value = value.astype(np.float16)
                writer.add_tensor(name, value)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Use a matching tokenizer.json outside the checkpoint")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        convert(args.checkpoint, args.tokenizer or args.checkpoint / "tokenizer.json", args.output)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
