#!/usr/bin/env python3
"""
Convert XiaomiMiMo/MiMo-V2.5-ASR + XiaomiMiMo/MiMo-Audio-Tokenizer into a
single merged GGUF for RapidSpeech.cpp.

Output namespaces:
  general.architecture = "MiMoASR"
  mimo_asr.llm.*       — LLM hparams (hidden_size, num_layers, ...)
  mimo_asr.audio.*     — audio tower hparams (channels, group_size, ...)
  mimo_tok.*           — tokenizer hparams (encoder dims, codebook sizes, ...)
  tokenizer.ggml.*     — Qwen2 BPE tokens / merges / model_id
  Tensors:
    tok.conv1.{weight,bias}                     (encoder.conv1)
    tok.conv2.{weight,bias}                     (encoder.conv2)
    tok.blk.<N>.{attn_norm,ffn_norm,attn.q,
                 attn.k,attn.v,attn.o,fc1,fc2}.{weight,bias?}
    tok.norm.{weight,bias}                      (encoder.layer_norm)
    tok.down_proj.weight                        (encoder.down_sample_layer.0)
    tok.down_norm.{weight,bias}                 (encoder.down_sample_norm)
    tok.codebook.<N>.embed                      (encoder.quantizer.vq.layers.N._codebook.embed)
    audio.emb.<N>.weight                        (speech_embeddings.N)
    audio.group_proj.weight                     (speech_group_downcast)
    audio.norm.weight                           (input_local_transformer.norm)
    audio.blk.<N>.{attn_norm,ffn_norm,attn.q,
                   attn.k,attn.v,attn.o,
                   ffn.gate,ffn.up,ffn.down}.{weight,bias?}
    model.layers.<N>.{attn_norm,ffn_norm,attn.q,
                       attn.k,attn.v,attn.o,
                       ffn.gate,ffn.up,ffn.down}.{weight,bias?}
    llm.embed.weight                            (model.embed_tokens)
    llm.final_norm.weight                       (model.norm)
    llm.lm_head.weight                          (lm_head)

Tensors are kept in HF (PyTorch) C-order; the *declared* GGUF shape is
reversed (ravel().reshape(*reversed(shape))) so ggml's ne0-fastest reads
match PyTorch's row-major bytes. Mirrors convert_omnivoice/convert_qwen3_asr.

Usage:
  python scripts/convert_mimo_asr_to_gguf.py \
      --tokenizer-hf XiaomiMiMo/MiMo-Audio-Tokenizer \
      --asr-hf       XiaomiMiMo/MiMo-V2.5-ASR \
      --output       models/mimo-asr-f16.gguf \
      --f16
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    from gguf import GGUFWriter, GGMLQuantizationType
except ImportError:
    sys.exit("Please install gguf: pip install gguf")


# ---------------------------------------------------------------------------
# Tokenizer (mimo-audio-tokenizer) tensor name mapping
# ---------------------------------------------------------------------------

# Tensors we drop entirely (decoder + vocoder are TTS-only).
SKIP_TOK_PREFIXES = ("decoder.", "vocoder.")


def map_tokenizer_name(hf_name: str, n_enc_layers: int, n_codebooks: int) -> str | None:
    if any(hf_name.startswith(p) for p in SKIP_TOK_PREFIXES):
        return None
    n = hf_name

    # Conv stem
    if n == "encoder.conv1.weight":          return "tok.conv1.weight"
    if n == "encoder.conv1.bias":            return "tok.conv1.bias"
    if n == "encoder.conv2.weight":          return "tok.conv2.weight"
    if n == "encoder.conv2.bias":            return "tok.conv2.bias"

    # Final encoder LayerNorm (output of layer 31)
    if n == "encoder.layer_norm.weight":     return "tok.norm.weight"
    if n == "encoder.layer_norm.bias":       return "tok.norm.bias"

    # down_sample stack
    if n == "encoder.down_sample_layer.0.weight":
        return "tok.down_proj.weight"
    if n.startswith("encoder.down_sample_norm."):
        suffix = n.split("encoder.down_sample_norm.", 1)[1]
        return f"tok.down_norm.{suffix}"

    # 32-layer encoder
    if n.startswith("encoder.layers."):
        rest = n[len("encoder.layers."):]
        idx_str, suffix = rest.split(".", 1)
        try:
            il = int(idx_str)
        except ValueError:
            return None
        if il < 0 or il >= n_enc_layers:
            return None
        base = f"tok.blk.{il}."
        mapping = {
            "self_attn_layer_norm.weight":    base + "attn_norm.weight",
            "self_attn_layer_norm.bias":      base + "attn_norm.bias",
            "self_attn.q_proj.weight":        base + "attn.q.weight",
            "self_attn.q_proj.bias":          base + "attn.q.bias",
            "self_attn.k_proj.weight":        base + "attn.k.weight",
            "self_attn.v_proj.weight":        base + "attn.v.weight",
            "self_attn.v_proj.bias":          base + "attn.v.bias",
            "self_attn.out_proj.weight":      base + "attn.o.weight",
            "self_attn.out_proj.bias":        base + "attn.o.bias",
            "final_layer_norm.weight":        base + "ffn_norm.weight",
            "final_layer_norm.bias":          base + "ffn_norm.bias",
            "fc1.weight":                     base + "fc1.weight",
            "fc1.bias":                       base + "fc1.bias",
            "fc2.weight":                     base + "fc2.weight",
            "fc2.bias":                       base + "fc2.bias",
        }
        return mapping.get(suffix)

    # RVQ codebooks: encoder.quantizer.vq.layers.N._codebook.embed -> tok.codebook.N.embed
    if n.startswith("encoder.quantizer.vq.layers."):
        rest = n[len("encoder.quantizer.vq.layers."):]
        idx_str, suffix = rest.split(".", 1)
        try:
            il = int(idx_str)
        except ValueError:
            return None
        if il >= n_codebooks:
            return None
        if suffix == "_codebook.embed" or suffix == "codebook.embed":
            return f"tok.codebook.{il}.embed"
        return None

    return None


# ---------------------------------------------------------------------------
# ASR (mimo-v2.5-asr) tensor name mapping — same rename rules as the upstream
# convert script (`convert-mimo-asr-to-gguf.py`), kept here for self-containment.
# ---------------------------------------------------------------------------

def map_asr_name(hf_name: str) -> str:
    name = hf_name
    # Speech embeddings
    name = name.replace("speech_embeddings.", "audio.emb.")
    name = name.replace("speech_group_downcast.", "audio.group_proj.")
    name = name.replace("hidden_states_downcast.", "audio.hidden_proj.")
    # Input local transformer (audio processor, 6 layers)
    name = name.replace("input_local_transformer.layers.", "audio.blk.")
    name = name.replace("input_local_transformer.norm.", "audio.norm.")
    # TTS-direction trunk (we keep the rename so loader can skip cleanly)
    name = name.replace("local_transformer.layers.", "llm.blk.")
    name = name.replace("local_transformer.norm.", "llm.norm.")
    name = name.replace("local_transformer_lm_heads.", "llm.codebook_head.")
    # Main LLM (Qwen2, 36 layers) — keep model.layers.* prefix (matches upstream)
    name = name.replace("model.embed_tokens.", "llm.embed.")
    name = name.replace("model.norm.", "llm.final_norm.")
    name = name.replace("lm_head.", "llm.lm_head.")
    # Attention + MLP names
    name = name.replace(".self_attn.q_proj.", ".attn.q.")
    name = name.replace(".self_attn.k_proj.", ".attn.k.")
    name = name.replace(".self_attn.v_proj.", ".attn.v.")
    name = name.replace(".self_attn.o_proj.", ".attn.o.")
    name = name.replace(".mlp.gate_proj.", ".ffn.gate.")
    name = name.replace(".mlp.up_proj.", ".ffn.up.")
    name = name.replace(".mlp.down_proj.", ".ffn.down.")
    name = name.replace(".input_layernorm.", ".attn_norm.")
    name = name.replace(".post_attention_layernorm.", ".ffn_norm.")
    return name


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_dir(path_or_id: str) -> Path:
    p = Path(path_or_id)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Need huggingface_hub for remote download: pip install huggingface_hub")
    print(f"Downloading {path_or_id} from HuggingFace ...")
    path = snapshot_download(
        path_or_id,
        allow_patterns=["*.safetensors", "config.json", "tokenizer.json",
                        "tokenizer_config.json", "merges.txt"],
    )
    return Path(path)


def load_safetensors_handles(model_dir: Path):
    import safetensors  # noqa: F401 — for nicer error message
    from safetensors import safe_open
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        files = sorted(model_dir.glob("model-*.safetensors"))
    if not files:
        sys.exit(f"No .safetensors found in {model_dir}")
    handles = [safe_open(str(f), framework="pt") for f in files]
    name_to_idx = {}
    for i, h in enumerate(handles):
        for k in h.keys():
            name_to_idx[k] = i
    return handles, name_to_idx


def store(writer: GGUFWriter, name: str, arr: np.ndarray, dtype):
    """Reverse declared shape (PT C-order bytes -> ggml ne0-fast labels)."""
    if arr.ndim >= 2:
        arr = arr.ravel().reshape(*reversed(arr.shape))
    if dtype == GGMLQuantizationType.F16 and arr.dtype != np.float16:
        arr = arr.astype(np.float16)
    elif dtype == GGMLQuantizationType.F32 and arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    writer.add_tensor(name, np.ascontiguousarray(arr), raw_dtype=dtype)


def pick_dtype(name: str, ndim: int, use_f16: bool):
    """Keep 1-D / norm / bias / codebook tensors in F32; rest in F16/F32."""
    eff_ndim = ndim
    if eff_ndim < 2:
        return GGMLQuantizationType.F32
    if name.endswith(".bias"):
        return GGMLQuantizationType.F32
    if "norm" in name and name.endswith(".weight"):
        # LayerNorm gain / RMSNorm gain
        return GGMLQuantizationType.F32
    if name.startswith("tok.codebook."):
        # Keep codebook as F16 (matches upstream on-disk type)
        return GGMLQuantizationType.F16
    return GGMLQuantizationType.F16 if use_f16 else GGMLQuantizationType.F32


def to_numpy(t, target_np_dtype):
    """Convert a torch tensor to a contiguous numpy array of target dtype."""
    import torch
    if t.dtype == torch.bfloat16:
        t = t.to(torch.float32)
    if target_np_dtype == np.float16:
        t = t.to(torch.float16)
    elif target_np_dtype == np.float32:
        t = t.to(torch.float32)
    return np.ascontiguousarray(t.numpy())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-hf", required=True,
                    help="HF repo id or local dir for MiMo-Audio-Tokenizer")
    ap.add_argument("--asr-hf",       required=True,
                    help="HF repo id or local dir for MiMo-V2.5-ASR")
    ap.add_argument("--output",       required=True,
                    help="Output merged GGUF path")
    ap.add_argument("--f16", action="store_true",
                    help="Store 2-D weights as F16 (default F32)")
    args = ap.parse_args()

    use_f16 = args.f16
    target_np_dtype = np.float16 if use_f16 else np.float32

    tok_dir = resolve_dir(args.tokenizer_hf)
    asr_dir = resolve_dir(args.asr_hf)

    with open(tok_dir / "config.json") as f:
        tok_cfg = json.load(f)
    with open(asr_dir / "config.json") as f:
        asr_cfg = json.load(f)

    # Hparams ---------------------------------------------------------------
    n_enc_layers   = int(tok_cfg.get("encoder_layers", 32))
    n_quantizers   = int(tok_cfg.get("num_quantizers", 20))
    codebook_size  = tok_cfg.get("codebook_size", [1024, 1024] + [128] * 18)
    d_model        = int(tok_cfg.get("d_model", 1280))
    enc_heads      = int(tok_cfg.get("encoder_attention_heads", 20))
    enc_ffn        = int(tok_cfg.get("encoder_ffn_dim", 5120))
    sampling_rate  = int(tok_cfg.get("sampling_rate", 24000))
    hop_length     = int(tok_cfg.get("hop_length", 240))
    stride_size    = int(tok_cfg.get("stride_size", 2))
    avg_pooler     = int(tok_cfg.get("avg_pooler", 2))
    kernel_size    = int(tok_cfg.get("kernel_size", 3))
    n_fft          = int(tok_cfg.get("n_fft", 960))
    n_mels         = int(tok_cfg.get("num_mels", tok_cfg.get("n_mels", 128)))

    ac = asr_cfg.get("audio_config", {})
    asr_channels        = int(ac.get("audio_channels", 8))
    asr_group_size      = int(ac.get("group_size", 4))
    asr_audio_layers    = int(ac.get("input_local_layers", 6))
    asr_audio_dim       = int(ac.get("input_local_dim", 1024))
    asr_audio_heads     = int(ac.get("input_local_attn_heads", 64))
    asr_audio_head_dim  = int(ac.get("input_local_head_dim", 16))
    asr_audio_ff        = int(ac.get("input_local_intermediate_size", 4096))
    asr_audio_out_h     = int(ac.get("out_hidden_size", asr_cfg["hidden_size"]))
    speech_vocab_str    = ac.get("speech_vocab_size", "1025-1025-129-129-129-129-129-129")
    speech_vocab        = [int(x) for x in speech_vocab_str.split("-")]

    llm_hidden       = int(asr_cfg["hidden_size"])
    llm_layers       = int(asr_cfg["num_hidden_layers"])
    llm_heads        = int(asr_cfg["num_attention_heads"])
    llm_kv_heads     = int(asr_cfg.get("num_key_value_heads", llm_heads))
    llm_ff           = int(asr_cfg["intermediate_size"])
    llm_vocab        = int(asr_cfg["vocab_size"])
    llm_max_pos      = int(asr_cfg.get("max_position_embeddings", 8192))
    llm_rope_theta   = float(asr_cfg.get("rope_theta", 640000.0))
    llm_rms_eps      = float(asr_cfg.get("rms_norm_eps", 1e-6))

    print(f"Tokenizer: enc {n_enc_layers}L d={d_model} heads={enc_heads} ffn={enc_ffn} "
          f"sr={sampling_rate} hop={hop_length} mels={n_mels} fft={n_fft}")
    print(f"ASR LLM:   {llm_layers}L d={llm_hidden} h={llm_heads}/{llm_kv_heads} ff={llm_ff} "
          f"vocab={llm_vocab} rope={llm_rope_theta}")
    print(f"ASR audio: {asr_audio_layers}L d={asr_audio_dim} ch={asr_channels} gs={asr_group_size}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out), "MiMoASR", use_temp_file=True)
    writer.add_name("MiMo-V2.5-ASR (merged)")

    # Tokenizer hparams
    writer.add_uint32("mimo_tok.d_model",         d_model)
    writer.add_uint32("mimo_tok.encoder_layers",  n_enc_layers)
    writer.add_uint32("mimo_tok.encoder_heads",   enc_heads)
    writer.add_uint32("mimo_tok.encoder_ffn_dim", enc_ffn)
    writer.add_uint32("mimo_tok.num_quantizers",  n_quantizers)
    writer.add_uint32("mimo_tok.sampling_rate",   sampling_rate)
    writer.add_uint32("mimo_tok.hop_length",      hop_length)
    writer.add_uint32("mimo_tok.n_fft",           n_fft)
    writer.add_uint32("mimo_tok.n_mels",          n_mels)
    writer.add_uint32("mimo_tok.stride_size",     stride_size)
    writer.add_uint32("mimo_tok.avg_pooler",      avg_pooler)
    writer.add_uint32("mimo_tok.kernel_size",     kernel_size)
    writer.add_uint32("mimo_tok.encoder_skip_layer_id",
                      int(tok_cfg.get("encoder_skip_layer_id", 3)))
    writer.add_float32("mimo_tok.rope_theta",
                       float(tok_cfg.get("rope_theta", 10000.0)))
    for i, cs in enumerate(codebook_size[:n_quantizers]):
        writer.add_uint32(f"mimo_tok.codebook_size.{i}", int(cs))

    # ASR LLM hparams
    writer.add_uint32("mimo_asr.llm.hidden_size",            llm_hidden)
    writer.add_uint32("mimo_asr.llm.num_layers",             llm_layers)
    writer.add_uint32("mimo_asr.llm.num_heads",              llm_heads)
    writer.add_uint32("mimo_asr.llm.num_kv_heads",           llm_kv_heads)
    writer.add_uint32("mimo_asr.llm.intermediate_size",      llm_ff)
    writer.add_uint32("mimo_asr.llm.vocab_size",             llm_vocab)
    writer.add_uint32("mimo_asr.llm.max_position_embeddings", llm_max_pos)
    writer.add_float32("mimo_asr.llm.rope_theta",            llm_rope_theta)
    writer.add_float32("mimo_asr.llm.rms_norm_eps",          llm_rms_eps)

    # ASR audio tower hparams
    writer.add_uint32("mimo_asr.audio.channels",            asr_channels)
    writer.add_uint32("mimo_asr.audio.group_size",          asr_group_size)
    writer.add_uint32("mimo_asr.audio.input_layers",        asr_audio_layers)
    writer.add_uint32("mimo_asr.audio.input_dim",           asr_audio_dim)
    writer.add_uint32("mimo_asr.audio.input_heads",         asr_audio_heads)
    writer.add_uint32("mimo_asr.audio.input_head_dim",      asr_audio_head_dim)
    writer.add_uint32("mimo_asr.audio.input_intermediate",  asr_audio_ff)
    writer.add_uint32("mimo_asr.audio.out_hidden_size",     asr_audio_out_h)
    for i, v in enumerate(speech_vocab):
        writer.add_uint32(f"mimo_asr.audio.speech_vocab.{i}", v)

    # Tokenizer vocab (Qwen2 BPE) ------------------------------------------
    tok_json = asr_dir / "tokenizer.json"
    if tok_json.exists():
        with open(tok_json) as f:
            tj = json.load(f)
        vocab = tj.get("model", {}).get("vocab", {})
        added = tj.get("added_tokens", [])
        tokens = [f"[PAD{i}]" for i in range(llm_vocab)]
        for t, tid in vocab.items():
            if 0 <= tid < llm_vocab:
                tokens[tid] = t
        for entry in added:
            tid = entry.get("id")
            content = entry.get("content")
            if content and tid is not None and 0 <= tid < llm_vocab:
                tokens[tid] = content
        writer.add_tokenizer_model("gpt2")
        writer.add_token_list(tokens)
        print(f"  Tokenizer: {len(tokens)} tokens "
              f"({len(vocab)} BPE + {len(added)} added)")

        # Merges
        merges_file = asr_dir / "merges.txt"
        merges: list[str] = []
        if merges_file.exists():
            with open(merges_file, "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.rstrip("\n")
                    if s and not s.startswith("#"):
                        merges.append(s)
        else:
            for m in tj.get("model", {}).get("merges", []):
                if isinstance(m, list):
                    merges.append(" ".join(m))
                else:
                    merges.append(m)
        if merges:
            writer.add_token_merges(merges)
            print(f"  Merges: {len(merges)}")

    # Tensors --------------------------------------------------------------
    print("\nStreaming tokenizer tensors ...")
    tok_handles, tok_index = load_safetensors_handles(tok_dir)
    tok_count = 0
    for hf_name in sorted(tok_index.keys()):
        gguf_name = map_tokenizer_name(hf_name, n_enc_layers, n_quantizers)
        if gguf_name is None:
            continue
        t = tok_handles[tok_index[hf_name]].get_tensor(hf_name)
        ndim = t.ndim
        # codebooks stay F16; everything else uses the global rule
        dtype = pick_dtype(gguf_name, ndim, use_f16)
        # Downcast/upcast and convert to numpy
        target_dtype = np.float16 if dtype == GGMLQuantizationType.F16 else np.float32
        arr = to_numpy(t, target_dtype)
        store(writer, gguf_name, arr, dtype)
        tok_count += 1
        if tok_count % 100 == 0:
            print(f"  [tok {tok_count}] {gguf_name}")
        del t, arr

    print(f"  Tokenizer tensors: {tok_count}\n")

    print("Streaming ASR tensors ...")
    asr_handles, asr_index = load_safetensors_handles(asr_dir)
    asr_count = 0
    for hf_name in sorted(asr_index.keys()):
        gguf_name = map_asr_name(hf_name)
        t = asr_handles[asr_index[hf_name]].get_tensor(hf_name)
        ndim = t.ndim
        dtype = pick_dtype(gguf_name, ndim, use_f16)
        target_dtype = np.float16 if dtype == GGMLQuantizationType.F16 else np.float32
        arr = to_numpy(t, target_dtype)
        store(writer, gguf_name, arr, dtype)
        asr_count += 1
        if asr_count % 100 == 0:
            print(f"  [asr {asr_count}] {gguf_name}")
        del t, arr

    print(f"  ASR tensors:       {asr_count}")
    print(f"  Total tensors:     {tok_count + asr_count}\n")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_gb = out.stat().st_size / 1024 ** 3
    print(f"Written {out} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
