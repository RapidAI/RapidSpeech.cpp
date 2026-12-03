#!/usr/bin/env python3
"""Convert the IndexTTS-2 QwenEmotion model (qwen0.6bemo4-merge) to a
RapidSpeech-compatible Qwen3 GGUF.

The model is a llamafactory-finetuned Qwen3-0.6B text classifier. RapidSpeech's
`llm_model` loader (arch="qwen3") reads raw HF tensor names plus `qwen3.*`
metadata, so this emits:
  - general.architecture = "qwen3"
  - qwen3.* hparams (from config.json)
  - tokenizer.ggml.tokens / .merges / special tokens
  - tensors under raw HF names: model.embed_tokens.weight,
    model.layers.<N>.*, model.norm.weight, lm_head.weight
    (tie_word_embeddings → lm_head is a copy of embed_tokens)

Usage:
  python scripts/convert_qwen3_emotion_to_gguf.py \
      --model-dir <indextts2>/qwen0.6bemo4-merge \
      --output    models/indextts2-qwen-emo-f16.gguf \
      --out-type  f16

Then run TTS mode 3 with:
  --emo-text "<desc>" --qwen-emo-gguf models/indextts2-qwen-emo-f16.gguf
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
    from gguf import GGUFWriter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ggml" / "python"))
    import gguf
    from gguf import GGUFWriter


def _store(writer, name, t, use_f16):
    """Emit a tensor. gguf's add_tensor sets ggml ne = reversed(numpy.shape),
    so a PyTorch weight is stored AS-IS (no manual reversal): a Linear weight
    [out, in] → ggml ne [in, out] (ne0=in), exactly what mul_mat wants, and an
    embedding [vocab, embd] → ggml ne [embd, vocab] (ne0=embd) for get_rows."""
    eff_ndim = sum(1 for d in t.shape if d > 1)
    if use_f16 and eff_ndim >= 2 and not name.endswith(".bias") and \
            not name.endswith("norm.weight"):
        t = t.astype(np.float16)
    else:
        t = t.astype(np.float32)
    writer.add_tensor(name, t)


def _load_state_dict(hf_dir: Path):
    import safetensors.torch
    index = hf_dir / "model.safetensors.index.json"
    single = hf_dir / "model.safetensors"
    if index.exists():
        with open(index) as f:
            idx = json.load(f)
        state = {}
        for fn in sorted(set(idx["weight_map"].values())):
            print(f"  shard {fn}")
            state.update(safetensors.torch.load_file(str(hf_dir / fn), device="cpu"))
        return state
    if single.exists():
        return safetensors.torch.load_file(str(single), device="cpu")
    # PyTorch .bin fallback.
    import torch
    bin_single = hf_dir / "pytorch_model.bin"
    if bin_single.exists():
        return torch.load(str(bin_single), map_location="cpu")
    sys.exit(f"No model weights (.safetensors/.bin) found in {hf_dir}. The "
             f"qwen0.6bemo4-merge dir must contain the merged weights.")


def convert(hf_dir: Path, output: Path, use_f16: bool):
    cfg = json.load(open(hf_dir / "config.json"))
    n_layer   = int(cfg["num_hidden_layers"])
    n_embd    = int(cfg["hidden_size"])
    n_head    = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg.get("num_key_value_heads", n_head))
    n_ff      = int(cfg["intermediate_size"])
    head_dim  = int(cfg.get("head_dim", n_embd // n_head))
    n_vocab   = int(cfg["vocab_size"])
    rope_base = float(cfg.get("rope_theta", 1000000.0))
    rms_eps   = float(cfg.get("rms_norm_eps", 1e-6))
    n_ctx     = int(cfg.get("max_position_embeddings", 32768))
    bos       = int(cfg.get("bos_token_id", 151643))
    eos       = int(cfg.get("eos_token_id", 151643))
    tie       = bool(cfg.get("tie_word_embeddings", False))
    print(f"Qwen3 emotion: layers={n_layer} embd={n_embd} head={n_head} "
          f"kv={n_head_kv} head_dim={head_dim} ff={n_ff} vocab={n_vocab} tie={tie}")

    writer = GGUFWriter(str(output), "qwen3")
    writer.add_string("general.architecture", "qwen3")
    writer.add_string("general.name", "indextts2-qwen-emo")
    writer.add_int32("qwen3.block_count", n_layer)
    writer.add_int32("qwen3.embedding_length", n_embd)
    writer.add_int32("qwen3.attention.head_count", n_head)
    writer.add_int32("qwen3.attention.head_count_kv", n_head_kv)
    writer.add_int32("qwen3.attention.key_length", head_dim)
    writer.add_int32("qwen3.attention.value_length", head_dim)
    writer.add_float32("qwen3.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_int32("qwen3.feed_forward_length", n_ff)
    writer.add_int32("qwen3.context_length", n_ctx)
    writer.add_float32("qwen3.rope.freq_base", rope_base)
    writer.add_int32("qwen3.vocab_size", n_vocab)
    writer.add_int32("qwen3.bos_token_id", bos)
    writer.add_int32("qwen3.eos_token_id", eos)

    # ---- Tokenizer (tokens + merges + special ids) ----
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    id_to_token = {}
    for tok_text, tid in tok.get_vocab().items():
        id_to_token[int(tid)] = tok_text
    for tid, tt in tok.added_tokens_decoder.items():
        id_to_token[int(tid)] = tt.content if hasattr(tt, "content") else str(tt)
    max_id = max(id_to_token) if id_to_token else 0
    tokens = [id_to_token.get(i, "") for i in range(max(n_vocab, max_id + 1))]
    writer.add_int32("tokenizer.vocab_size", len(tokens))
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_string("tokenizer.unk_symbol", "<|endoftext|>")
    merges_file = hf_dir / "merges.txt"
    if merges_file.exists():
        with open(merges_file, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        writer.add_array("tokenizer.ggml.merges", lines)

    # ---- Tensors ----
    state = _load_state_dict(hf_dir)
    import torch
    n_w = 0
    embed = None
    for name in sorted(state.keys()):
        t = state[name].detach().to(torch.float32).cpu().numpy()
        # Strip a leading "model." stays as-is (loader matches "model.layers.N.").
        _store(writer, name, t, use_f16)
        n_w += 1
        if name == "model.embed_tokens.weight":
            embed = t
    # Tied embeddings → emit lm_head explicitly (build_lm_head needs it).
    if tie and "lm_head.weight" not in state and embed is not None:
        _store(writer, "lm_head.weight", embed, use_f16)
        n_w += 1
        print("  (tied) wrote lm_head.weight = embed_tokens")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {n_w} tensors → {output}")


def main():
    ap = argparse.ArgumentParser(description="Convert QwenEmotion to Qwen3 GGUF")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--out-type", choices=["f32", "f16"], default="f16")
    args = ap.parse_args()
    convert(Path(args.model_dir), Path(args.output), args.out_type == "f16")


if __name__ == "__main__":
    main()
