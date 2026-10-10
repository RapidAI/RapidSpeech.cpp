#!/usr/bin/env python3
"""Convert VoxCPM2 TTS model to GGUF format.

VoxCPM2 is a CPM-Bee based Text-to-Speech model from OpenBMB.

Architecture:
  - Text Encoder: CPM-Bee Transformer
  - Variance Adaptor: Duration/Pitch/Energy predictors
  - Acoustic Decoder: Transformer decoder
  - Vocoder: HiFi-GAN

Inputs:
  --input MODEL_PATH    Path to VoxCPM2 PyTorch checkpoint or HuggingFace repo
  --output OUTPUT_PATH  Output GGUF file path (default: voxcpm2-f16.gguf)

Tensor naming convention:
  encoder.embed_tokens.weight                    F16
  encoder.layers.K.self_attn.{q,k,v,o}_proj.{weight,bias}
  encoder.layers.K.mlp.{gate,up,down}_proj.weight
  encoder.layers.K.{input,post_attention}_layernorm.weight

  variance_adaptor.duration_predictor.{...}      F16/F32
  variance_adaptor.pitch_predictor.{...}
  variance_adaptor.energy_predictor.{...}

  decoder.embed_tokens.weight                    F16
  decoder.layers.K.{...}

  vocoder.conv_pre.{weight,bias}                 F16
  vocoder.ups.K.{weight,bias}
  vocoder.resblocks.K.convs.{...}

Metadata keys:
  voxcpm2.encoder.{n_layer, d_model, n_head, d_ff}
  voxcpm2.decoder.{n_layer, d_model, n_head, d_ff}
  voxcpm2.audio.{sample_rate, n_mels, hop_length, win_length}
  voxcpm2.{n_speakers, speaker_emb_dim}
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add ggml python bindings to path
script_dir = Path(__file__).parent
ggml_path = script_dir.parent / "ggml" / "python"
if ggml_path.exists():
    sys.path.insert(0, str(ggml_path))

try:
    import gguf
except ImportError:
    print("Error: gguf module not found. Please install ggml-python or check the path.")
    sys.exit(1)

try:
    from safetensors import safe_open
    HAVE_SAFETENSORS = True
except ImportError:
    HAVE_SAFETENSORS = False

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if not HAVE_TORCH and not HAVE_SAFETENSORS:
    print("Error: Neither PyTorch nor safetensors available. Install one of them.")
    sys.exit(1)


def bfloat16_to_float32(bf16_array):
    """Convert bfloat16 array to float32.

    bfloat16 uses the upper 16 bits of float32 format.
    """
    # Get raw bytes and interpret as uint16
    uint16_data = np.frombuffer(bf16_array.tobytes(), dtype=np.uint16)
    # Shift left by 16 bits to reconstruct float32
    uint32_data = np.left_shift(uint16_data.astype(np.uint32), 16)
    float32_data = uint32_data.view(np.float32)
    return float32_data.reshape(bf16_array.shape)


def load_model(model_path):
    """Load VoxCPM2 model from checkpoint or HuggingFace."""
    if os.path.isdir(model_path):
        # Try loading from directory
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            config = {}

        # Try safetensors first (preferred)
        st_path = os.path.join(model_path, "model.safetensors")
        if os.path.exists(st_path) and HAVE_SAFETENSORS:
            print(f"Loading safetensors: {st_path}")
            state_dict = {}
            with safe_open(st_path, framework="numpy") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    # Check dtype and convert if needed
                    dtype_str = str(tensor.dtype)
                    if 'bfloat16' in dtype_str or 'BFloat16' in dtype_str:
                        print(f"Converting {key} from bfloat16 to float32")
                        tensor = bfloat16_to_float32(tensor)
                    state_dict[key] = tensor
            return config, state_dict

        # Try PyTorch checkpoints
        if HAVE_TORCH:
            for ckpt_name in ["pytorch_model.bin", "model.pt", "model.pth"]:
                ckpt_path = os.path.join(model_path, ckpt_name)
                if os.path.exists(ckpt_path):
                    print(f"Loading checkpoint: {ckpt_path}")
                    state_dict_torch = torch.load(ckpt_path, map_location="cpu")
                    # Convert torch tensors to numpy
                    state_dict = {}
                    for k, v in state_dict_torch.items():
                        if hasattr(v, 'numpy'):
                            state_dict[k] = v.numpy()
                        else:
                            state_dict[k] = v
                    return config, state_dict

        raise FileNotFoundError(f"No checkpoint found in {model_path}")
    else:
        # Single file checkpoint
        if not HAVE_TORCH:
            raise RuntimeError("PyTorch required for single-file checkpoints")
        print(f"Loading checkpoint: {model_path}")
        checkpoint = torch.load(model_path, map_location="cpu")

        # Extract config and state_dict
        if "config" in checkpoint and "state_dict" in checkpoint:
            return checkpoint["config"], checkpoint["state_dict"]
        elif "model" in checkpoint:
            return {}, checkpoint["model"]
        else:
            return {}, checkpoint


def extract_config(config, state_dict):
    """Extract model configuration from config dict or infer from state_dict."""
    hparams = {
        # Encoder
        "encoder_n_layer": config.get("encoder_layers", 12),
        "encoder_d_model": config.get("encoder_hidden_size", 768),
        "encoder_n_head": config.get("encoder_attention_heads", 12),
        "encoder_d_ff": config.get("encoder_intermediate_size", 3072),

        # Decoder
        "decoder_n_layer": config.get("decoder_layers", 6),
        "decoder_d_model": config.get("decoder_hidden_size", 768),
        "decoder_n_head": config.get("decoder_attention_heads", 8),
        "decoder_d_ff": config.get("decoder_intermediate_size", 2048),

        # Audio
        "sample_rate": config.get("sample_rate", 16000),
        "n_mels": config.get("n_mels", 80),
        "hop_length": config.get("hop_length", 256),
        "win_length": config.get("win_length", 1024),
        "n_fft": config.get("n_fft", 1024),

        # Speaker
        "n_speakers": config.get("n_speakers", 1),
        "speaker_emb_dim": config.get("speaker_emb_dim", 256),

        # Tokenizer
        "vocab_size": config.get("vocab_size", 50000),
    }

    # Infer from state_dict if not in config
    for key in state_dict.keys():
        if "encoder.layers." in key:
            layer_num = int(key.split(".")[2])
            hparams["encoder_n_layer"] = max(hparams["encoder_n_layer"], layer_num + 1)
        if "decoder.layers." in key:
            layer_num = int(key.split(".")[2])
            hparams["decoder_n_layer"] = max(hparams["decoder_n_layer"], layer_num + 1)

    return hparams


def convert_to_gguf(config, state_dict, output_path, ftype=gguf.GGMLQuantizationType.F16):
    """Convert VoxCPM2 model to GGUF format."""

    hparams = extract_config(config, state_dict)

    print(f"Model configuration:")
    for k, v in hparams.items():
        print(f"  {k}: {v}")

    # Create GGUF writer
    writer = gguf.GGUFWriter(output_path, "voxcpm2")

    # Write metadata
    writer.add_string("general.architecture", "voxcpm2")
    writer.add_string("general.name", "VoxCPM2")
    writer.add_string("general.description", "VoxCPM2 TTS Model")

    # Encoder metadata
    writer.add_uint32("voxcpm2.encoder.n_layer", hparams["encoder_n_layer"])
    writer.add_uint32("voxcpm2.encoder.d_model", hparams["encoder_d_model"])
    writer.add_uint32("voxcpm2.encoder.n_head", hparams["encoder_n_head"])
    writer.add_uint32("voxcpm2.encoder.d_ff", hparams["encoder_d_ff"])

    # Decoder metadata
    writer.add_uint32("voxcpm2.decoder.n_layer", hparams["decoder_n_layer"])
    writer.add_uint32("voxcpm2.decoder.d_model", hparams["decoder_d_model"])
    writer.add_uint32("voxcpm2.decoder.n_head", hparams["decoder_n_head"])
    writer.add_uint32("voxcpm2.decoder.d_ff", hparams["decoder_d_ff"])

    # Audio metadata
    writer.add_uint32("voxcpm2.audio.sample_rate", hparams["sample_rate"])
    writer.add_uint32("voxcpm2.audio.n_mels", hparams["n_mels"])
    writer.add_uint32("voxcpm2.audio.hop_length", hparams["hop_length"])
    writer.add_uint32("voxcpm2.audio.win_length", hparams["win_length"])
    writer.add_uint32("voxcpm2.audio.n_fft", hparams["n_fft"])

    # Speaker metadata
    writer.add_uint32("voxcpm2.n_speakers", hparams["n_speakers"])
    writer.add_uint32("voxcpm2.speaker_emb_dim", hparams["speaker_emb_dim"])

    # Tokenizer metadata
    writer.add_uint32("voxcpm2.vocab_size", hparams["vocab_size"])

    # TODO: Add tokenizer vocabulary
    # writer.add_array("tokenizer.ggml.tokens", tokens)
    # writer.add_uint32("tokenizer.ggml.bos_token_id", bos_id)
    # writer.add_uint32("tokenizer.ggml.eos_token_id", eos_id)

    # Convert tensors
    tensor_count = 0
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue

        # Convert to numpy
        data = tensor.cpu().numpy()

        # Determine output type
        out_type = ftype
        if "bias" in name or "norm" in name:
            out_type = gguf.GGMLQuantizationType.F32

        # Convert data type
        if out_type == gguf.GGMLQuantizationType.F32:
            data = data.astype(np.float32)
        elif out_type == gguf.GGMLQuantizationType.F16:
            data = data.astype(np.float16)

        # Write tensor
        writer.add_tensor(name, data, raw_dtype=out_type)
        tensor_count += 1

        if tensor_count % 100 == 0:
            print(f"Converted {tensor_count} tensors...")

    print(f"Total tensors converted: {tensor_count}")

    # Write to file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Model saved to: {output_path}")

    # Print file size
    file_size = os.path.getsize(output_path)
    print(f"File size: {file_size / (1024**2):.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Convert VoxCPM2 model to GGUF")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to VoxCPM2 checkpoint or HuggingFace repo")
    parser.add_argument("--output", type=str, default="voxcpm2-f16.gguf",
                        help="Output GGUF file path")
    parser.add_argument("--ftype", type=str, default="f16",
                        choices=["f32", "f16"],
                        help="Output data type (default: f16)")

    args = parser.parse_args()

    # Load model
    print(f"Loading model from: {args.input}")
    config, state_dict = load_model(args.input)

    # Determine output type
    ftype = gguf.GGMLQuantizationType.F16
    if args.ftype == "f32":
        ftype = gguf.GGMLQuantizationType.F32

    # Convert to GGUF
    print(f"Converting to GGUF (ftype={args.ftype})...")
    convert_to_gguf(config, state_dict, args.output, ftype=ftype)

    print("Conversion completed successfully!")


if __name__ == "__main__":
    main()
