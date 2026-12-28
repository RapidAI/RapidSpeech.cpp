#!/usr/bin/env python3
"""Pack ACE Music V1 Flash into a single RapidSpeech GGUF with a shared tokenizer.

Adapted from ACE-Music/ACE-Music-V1-Flash src/cpp/convert (Apache-2.0).
Modified for shared LM/DiT tower layout, loop injection and prepacked refiners.
See rapidspeech/src/arch/ace_music/LICENSE.apache.
"""

import argparse
import base64
import json
from pathlib import Path

import gguf
import numpy as np


def add_tokenizer(writer, root):
    tokenizer = json.loads((root / "lm/tokenizer.json").read_bytes())
    model = tokenizer["model"]
    vocab = model["vocab"]
    dit = json.loads((root / "dit/tokenizer/tokenizer.json").read_bytes())["model"]
    def pairs(m):
        return [entry.split(" ", 1) if isinstance(entry, str) else entry for entry in m["merges"]]

    if len(vocab) != 248044 or vocab != dit["vocab"] or pairs(model) != pairs(dit):
        raise ValueError("Expected the shared Flash BPE vocabulary and merges")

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
    if any(added.get(f"<|{i:05d}|>") != 248077 + i for i in range(32768)):
        raise ValueError("Invalid music token range")
    # Music codes are sampled numerically, never searched in the input text.
    by_id = {i: piece for piece, i in added.items()}
    specials = [by_id[i] for i in range(len(vocab), 248077)]
    special_base = len(vocab)
    prefix = "ace.tokenizer."
    writer.add_array(prefix + "tokens_b64", tokens)
    writer.add_array(prefix + "specials", specials)
    writer.add_uint32(prefix + "special_base", special_base)
    writer.add_array(prefix + "pair_merges", merges)


def open_safetensors(path):
    """Return ``get(name) -> float32 array`` over a safetensors file, without loading it."""
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    data = np.memmap(path, mode="r", offset=8 + length)

    def get(name):
        info = header[name]
        start, end = info["data_offsets"]
        if info["dtype"] == "BF16":
            # bfloat16 is the upper half of the float32 with the same value.
            values = (np.frombuffer(data[start:end], np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            values = np.frombuffer(data[start:end], np.float32)
        else:
            raise ValueError(f"Unexpected dtype for {name}")
        return values.reshape(info["shape"])

    return get, [name for name in header if name != "__metadata__"]


def add_transformers(writer, root):
    get, names = open_safetensors(root / "lm/model.safetensors")

    def matrix(name, values):
        writer.add_tensor(name, np.ascontiguousarray(values, np.float16))

    def plain(name, values):
        writer.add_tensor(name, np.ascontiguousarray(values, np.float32))

    def tower(target, source, norm, spec):
        """One stack of Qwen3.5 layers and its final norm."""
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_conv_kernel_dim",
        ):
            writer.add_uint32(f"dit.{target}.{key}", spec[key])
        rope = spec["rope_parameters"]
        writer.add_float32(f"dit.{target}.rope_theta", rope["rope_theta"])
        writer.add_uint32(f"dit.{target}.rope_dimensions", int(spec["head_dim"] * rope["partial_rotary_factor"]))
        writer.add_float32(f"dit.{target}.rms_norm_eps", spec["rms_norm_eps"])
        for index in range(spec["num_hidden_layers"]):
            layer, to = f"{source}layers.{index}.", f"{target}.layer.{index}."
            plain(to + "norm1", 1 + get(layer + "input_layernorm.weight"))
            plain(to + "norm2", 1 + get(layer + "post_attention_layernorm.weight"))
            for name in ("gate", "up", "down"):
                matrix(to + f"mlp.{name}", get(layer + f"mlp.{name}_proj.weight"))
            if layer + "self_attn.q_proj.weight" in names:
                for name in ("q", "k", "v", "o"):
                    matrix(to + f"attn.{name}", get(layer + f"self_attn.{name}_proj.weight"))
                plain(to + "attn.q_norm", 1 + get(layer + "self_attn.q_norm.weight"))
                plain(to + "attn.k_norm", 1 + get(layer + "self_attn.k_norm.weight"))
            else:
                gdn = layer + "linear_attn."
                for name in ("qkv", "z", "a", "b"):
                    matrix(to + f"gdn.{name}", get(gdn + f"in_proj_{name}.weight"))
                matrix(to + "gdn.out", get(gdn + "out_proj.weight"))
                plain(to + "gdn.conv", get(gdn + "conv1d.weight")[:, 0].T)  # [taps, channels]
                plain(to + "gdn.dt_bias", get(gdn + "dt_bias"))
                plain(to + "gdn.decay", -np.exp(get(gdn + "A_log")))
                plain(to + "gdn.norm", get(gdn + "norm.weight"))
        plain(f"{target}.norm", 1 + get(norm))

    print("Converting looped language model", flush=True)
    spec = json.loads((root / "lm/config.json").read_bytes())["text_config"]
    loop_spec = json.loads((root / "lm/loop/config.json").read_bytes())
    if loop_spec["layout"] != [8, 8, 8] or loop_spec["injection"] != "orthoinj":
        raise ValueError("Expected Flash 8/8/8 orthogonal loop injection")
    tower("lm", "model.language_model.", "model.language_model.norm.weight", spec)
    matrix("lm.embed", get("model.language_model.embed_tokens.weight"))
    loop, _ = open_safetensors(root / "lm/loop/weights.safetensors")
    step = np.logaddexp(0.0, loop("dt_bias").astype(np.float64))
    matrix("lm.projection", loop("projection.weight"))
    plain("lm.scale", step)
    plain("lm.decay", np.exp(-step * np.exp(loop("log_a").astype(np.float64))))
    writer.add_float32("lm.ortho_eps", loop_spec["ortho_eps"])
    table = root / "lm/loop/initial_state.safetensors"
    if table.is_file():
        initial = open_safetensors(table)[0]("initial_state")
    else:
        initial = np.random.default_rng(42).standard_normal((24576, len(step)), np.float32) / np.sqrt(len(step))
    plain("lm.initial", initial)

    print("Converting DiT and text encoders", flush=True)
    get, names = open_safetensors(root / "dit/weights.safetensors")
    config = json.loads((root / "dit/config.json").read_bytes())
    for index in range(18, 24):
        for field in ("refiner_key", "refiner_value", "refiner_scale"):
            data = get(f"model.transformer.layers.{index}.{field}")
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite refiner buffer at layer {index}: {field}")
            name = f"backbone.layer.{index}.{field}"
            if field == "refiner_scale":
                plain(name, data)
            else:
                dim = 256 if (index + 1) % 4 == 0 else 128
                matrix(name, data.reshape(16, -1, dim).transpose(1, 0, 2))
    tower("backbone", "model.transformer.", "model.final_norm.weight", config["tower"])
    for target, source in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
        tower(target, f"{source}.transformer.", f"{source}.norm.weight", config["text_tower"])
        # Looked up on the host, one row per token.
        matrix(f"{target}.embed", get(f"{source}.embed_tokens.weight"))
    writer.add_float32("dit.shift", config["sampler"]["shift"])

    hidden = config["tower"]["hidden_size"]
    for name in ("target_proj", "src_proj", "prompt_proj", "lyric_proj", "flow_head", "t_embed.mlp.0", "t_embed.mlp.2"):
        matrix(f"{name}.weight", get(f"model.{name}.weight"))
        plain(f"{name}.bias", get(f"model.{name}.bias"))
    proj_in = get("model.proj_in.weight")[:, :, 0]
    matrix("proj_in.target", proj_in[:, :hidden])
    matrix("proj_in.static", proj_in[:, hidden:])
    plain("proj_in.bias", get("model.proj_in.bias"))
    matrix("proj_out.weight", get("model.proj_out.weight")[:, :, 0].T)
    plain("proj_out.bias", get("model.proj_out.bias"))
    plain("mask_embed", get("model.embeddings.mask_embed.weight"))
    plain("time_embed", get("model.embeddings.time_embed.weight"))
    plain("ace_music_token_embed", get("model.embeddings.ace_music_token_embed.weight"))
    matrix("ace_music_token_proj", get("model.embeddings.ace_music_token_proj.weight"))
    plain("null_vocal", get("model.vocal_ref_encoder.null_token").reshape(-1))
    plain("silence", get("silence_latents")[0])


# (time stride, frequency stride) of the pre-split block and the seven stream blocks.
BLOCKS = [("pre_split_block", (1, 1))] + [
    (f"decoder_stream.{index}", stride)
    for index, stride in enumerate([(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)])
]


def conv_weight(stored):
    """Release layout (out, kernel_time, kernel_freq, in) to (out, in, kernel_time, kernel_freq)."""
    return np.ascontiguousarray(stored.transpose(0, 3, 1, 2))


def axis_taps(stride):
    """For one axis: (slot, [kernel index per tap]) for every phase of a transposed convolution."""
    if stride == 1:
        return [(0, [2, 1, 0])]  # kernel 3, padding 1: the flipped kernel
    pad = stride // 2
    return [
        (
            (phase + pad) % stride,
            [phase + pad + stride, phase + pad] if phase < pad else [phase + pad, phase + pad - stride],
        )
        for phase in range(stride)
    ]


def upsampling_kernel(stored, stride):
    """The convolution equal to one transposed convolution, one output channel per phase."""
    out, _, _, inputs = stored.shape
    time, freq = axis_taps(stride[0]), axis_taps(stride[1])
    kernel = np.empty((out * len(time) * len(freq), inputs, len(time[0][1]), len(freq[0][1])), np.float32)
    channel = np.arange(out)
    for slot_time, taps_time in time:
        for slot_freq, taps_freq in freq:
            rows = slot_freq + stride[1] * (slot_time + stride[0] * channel)
            for tap_time, index_time in enumerate(taps_time):
                for tap_freq, index_freq in enumerate(taps_freq):
                    kernel[rows, :, tap_time, tap_freq] = stored[:, index_time, index_freq, :]
    return kernel


def add_decoder(writer, root):
    print("Converting stereo decoder", flush=True)
    get, _ = open_safetensors(root / "decoder/weights.safetensors")
    config = json.loads((root / "decoder/config.json").read_bytes())
    for key in (
        "width",
        "latent_channels",
        "fft_size",
        "hop_size",
        "samples_per_latent",
        "chunk_frames",
        "chunk_overlap",
    ):
        writer.add_uint32(f"audio_decoder.{key}", config[key])

    def add(name, values, matrix=False):
        writer.add_tensor("decoder." + name, np.ascontiguousarray(values, np.float16 if matrix else np.float32))

    for name in ("act", "act2"):
        add(f"bottleneck.{name}.alpha", get(f"bottleneck_block.{name}.alpha"))
        add(f"bottleneck.{name}.inverse_beta", get(f"bottleneck_block.{name}.inverse_beta"))
    for name in ("conv1", "conv2", "shortcut"):
        add(f"bottleneck.{name}.weight", get(f"bottleneck_block.{name}.weight"), matrix=True)
        add(f"bottleneck.{name}.bias", get(f"bottleneck_block.{name}.bias"))

    for index, (source, stride) in enumerate(BLOCKS):
        name = f"block.{index}"
        add(f"{name}.alpha", get(f"{source}.act.alpha"))
        add(f"{name}.inverse_beta", get(f"{source}.act.inverse_beta"))
        add(f"{name}.conv1.weight", conv_weight(get(f"{source}.conv1.weight")), matrix=True)
        add(f"{name}.conv1.bias", get(f"{source}.conv1.bias"))
        add(
            f"{name}.upsample.weight",
            upsampling_kernel(get(f"{source}.transposed_conv.weight"), stride),
            matrix=True,
        )
        add(f"{name}.shortcut.weight", get(f"{source}.projection.weight")[:, :, None, None], matrix=True)
        add(f"{name}.bias", get(f"{source}.transposed_conv.bias") + get(f"{source}.projection.bias"))
    add("output.weight", conv_weight(get("output_conv.weight")), matrix=True)
    add("output.bias", get("output_conv.bias"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="ACE-Music-V1-Flash release directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new path.")
    arch = "ace-music-v1-flash"
    if json.loads((args.root / "config.json").read_bytes()).get("model") != arch:
        parser.error("Expected ACE-Music-V1-Flash")
    writer = gguf.GGUFWriter(args.output, arch, use_temp_file=True)
    writer.add_uint32("ace.version", 1)
    add_tokenizer(writer, args.root)
    add_transformers(writer, args.root)
    add_decoder(writer, args.root)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
