#!/usr/bin/env python3
"""Convert CosyVoice3-0.5B-2512 LLM (Qwen2 body + speech heads) to GGUF.

Outputs a single ``cosyvoice3-llm-f16.gguf`` consumed by RapidSpeech's
``CosyVoice3LMModel`` (general.architecture = "cosyvoice3-llm").

Inputs (one of):
  --input REPO_OR_DIR   HuggingFace repo id (e.g. ``FunAudioLLM/Fun-CosyVoice3-0.5B-2512``)
                        or a local snapshot directory containing ``llm.pt``
                        + ``CosyVoice-BlankEN/{config.json,vocab.json,merges.txt}``.

Tensor naming (llama-style, llama.cpp-compatible):
  token_embd.weight                       F16   (text vocab, d_model)
  output_norm.weight                      F32   (d_model,)
  output.weight                           F16   (text vocab, d_model)   # optional, unused at AR
  blk.K.attn_norm.weight                  F32
  blk.K.attn_q.weight / .bias             F16/F32
  blk.K.attn_k.weight / .bias             F16/F32
  blk.K.attn_v.weight / .bias             F16/F32
  blk.K.attn_output.weight                F16
  blk.K.ffn_norm.weight                   F32
  blk.K.ffn_{gate,up,down}.weight         F16
  cosyvoice3.speech_embd.weight           F16   (speech_vocab=6761, d_model)
  cosyvoice3.speech_lm_head.weight        F16   (speech_vocab=6761, d_model)

Hparams (read by RapidSpeech `load_hparams`):
  cosyvoice3.llm.{n_layers, d_model, n_heads, n_kv_heads, head_dim, ff_dim,
                  rope_theta, rms_norm_eps, vocab_size, max_pos,
                  speech_vocab_size, speech_token_codebook}

Tokenizer: gpt2 BPE (vocab.json + merges.txt from CosyVoice-BlankEN/).
"""

import argparse
import json
import os
import re
import sys

import numpy as np

try:
    import gguf
except ImportError:
    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "..", "ggml", "python"))
    import gguf

import torch  # noqa: E402


# ---------------------------------------------------------------------------
# Tensor naming
# ---------------------------------------------------------------------------

LLM_DIRECT = {
    "llm.model.model.embed_tokens.weight": "token_embd.weight",
    "llm.model.model.norm.weight":         "output_norm.weight",
    "llm.model.lm_head.weight":            "output.weight",
}

LLM_LAYER_PATTERNS = [
    (r"llm\.model\.model\.layers\.(\d+)\.input_layernorm\.weight",
     "blk.{}.attn_norm.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.q_proj\.weight",
     "blk.{}.attn_q.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.q_proj\.bias",
     "blk.{}.attn_q.bias"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.k_proj\.weight",
     "blk.{}.attn_k.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.k_proj\.bias",
     "blk.{}.attn_k.bias"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.v_proj\.weight",
     "blk.{}.attn_v.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.v_proj\.bias",
     "blk.{}.attn_v.bias"),
    (r"llm\.model\.model\.layers\.(\d+)\.self_attn\.o_proj\.weight",
     "blk.{}.attn_output.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.post_attention_layernorm\.weight",
     "blk.{}.ffn_norm.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.mlp\.gate_proj\.weight",
     "blk.{}.ffn_gate.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.mlp\.up_proj\.weight",
     "blk.{}.ffn_up.weight"),
    (r"llm\.model\.model\.layers\.(\d+)\.mlp\.down_proj\.weight",
     "blk.{}.ffn_down.weight"),
]


def remap_llm(hf_name: str):
    if hf_name in LLM_DIRECT:
        return LLM_DIRECT[hf_name]
    for pat, tmpl in LLM_LAYER_PATTERNS:
        m = re.match(pat, hf_name)
        if m:
            return tmpl.format(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Tensor add helpers
# ---------------------------------------------------------------------------

def to_np(t):
    t = t.detach()
    if t.dtype == torch.bfloat16:
        return t.float().numpy()
    return t.numpy()


def add_tensor(writer, name, t, *, force_f32=False):
    if not force_f32 and t.ndim >= 2:
        data = np.ascontiguousarray(t.astype(np.float16))
        dtype = "F16"
    else:
        data = np.ascontiguousarray(t.astype(np.float32))
        dtype = "F32"
    writer.add_tensor(name, data)
    return dtype


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert_llm(base: str, output_path: str):
    model_pt = os.path.join(base, "llm.pt")
    print(f"  Loading LLM state dict from {model_pt}", file=sys.stderr)
    sd = torch.load(model_pt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    print(f"  {len(sd)} tensors", file=sys.stderr)

    qwen_cfg_path = os.path.join(base, "CosyVoice-BlankEN", "config.json")
    with open(qwen_cfg_path) as f:
        qcfg = json.load(f)

    n_layers = int(qcfg["num_hidden_layers"])
    d_model = int(qcfg["hidden_size"])
    n_heads = int(qcfg["num_attention_heads"])
    n_kv_heads = int(qcfg["num_key_value_heads"])
    head_dim = int(qcfg.get("head_dim", d_model // n_heads))
    ff_dim = int(qcfg["intermediate_size"])
    text_vocab = int(qcfg["vocab_size"])
    max_pos = int(qcfg.get("max_position_embeddings", 32768))
    rope_theta = float(qcfg.get("rope_theta", 1e6))
    rms_eps = float(qcfg.get("rms_norm_eps", 1e-6))
    speech_vocab = int(sd["llm_decoder.weight"].shape[0])
    speech_codebook = 6561

    print(f"  Qwen2: layers={n_layers} d={d_model} heads={n_heads} "
          f"kv={n_kv_heads} hd={head_dim} ff={ff_dim} "
          f"vocab={text_vocab} speech_vocab={speech_vocab} "
          f"rope_theta={rope_theta:g} rms_eps={rms_eps:g}",
          file=sys.stderr)

    writer = gguf.GGUFWriter(output_path, "cosyvoice3-llm")
    writer.add_name("Fun-CosyVoice3-0.5B-2512-LLM")

    writer.add_uint32("cosyvoice3.llm.n_layers", n_layers)
    writer.add_uint32("cosyvoice3.llm.d_model",  d_model)
    writer.add_uint32("cosyvoice3.llm.n_heads",  n_heads)
    writer.add_uint32("cosyvoice3.llm.n_kv_heads", n_kv_heads)
    writer.add_uint32("cosyvoice3.llm.head_dim", head_dim)
    writer.add_uint32("cosyvoice3.llm.ff_dim",   ff_dim)
    writer.add_float32("cosyvoice3.llm.rope_theta", rope_theta)
    writer.add_float32("cosyvoice3.llm.rms_norm_eps", rms_eps)
    writer.add_uint32("cosyvoice3.llm.vocab_size", text_vocab)
    writer.add_uint32("cosyvoice3.llm.max_pos", max_pos)
    writer.add_uint32("cosyvoice3.llm.speech_vocab_size", speech_vocab)
    writer.add_uint32("cosyvoice3.llm.speech_token_codebook", speech_codebook)

    # Tokenizer (gpt2 BPE)
    blank_dir = os.path.join(base, "CosyVoice-BlankEN")
    with open(os.path.join(blank_dir, "vocab.json")) as f:
        vocab_map = json.load(f)
    n_tokens = max(vocab_map.values()) + 1
    tokens = [""] * n_tokens
    for s, i in vocab_map.items():
        if i < n_tokens:
            tokens[i] = s
    merges = []
    with open(os.path.join(blank_dir, "merges.txt")) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln or ln.startswith("#"):
                continue
            merges.append(ln)
    print(f"  tokenizer: {n_tokens} tokens, {len(merges)} merges",
          file=sys.stderr)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    if merges:
        writer.add_token_merges(merges)

    n_written = n_f16 = n_f32 = 0
    skipped = []

    def write(name, t, *, force_f32=False):
        nonlocal n_written, n_f16, n_f32
        dtype = add_tensor(writer, name, to_np(t), force_f32=force_f32)
        n_written += 1
        if dtype == "F16":
            n_f16 += 1
        else:
            n_f32 += 1

    # LLM body
    for hf_name in sorted(k for k in sd if k.startswith("llm.")):
        gguf_name = remap_llm(hf_name)
        if gguf_name is None:
            skipped.append(hf_name)
            continue
        is_norm_or_bias = ("norm" in gguf_name) or gguf_name.endswith(".bias")
        write(gguf_name, sd[hf_name], force_f32=is_norm_or_bias)

    if skipped:
        print(f"  WARN: {len(skipped)} unmapped llm.* tensors "
              f"(showing up to 8):", file=sys.stderr)
        for k in skipped[:8]:
            print(f"    - {k}", file=sys.stderr)

    # Speech-token heads
    write("cosyvoice3.speech_embd.weight",   sd["speech_embedding.weight"])
    write("cosyvoice3.speech_lm_head.weight", sd["llm_decoder.weight"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = os.path.getsize(output_path)
    print(f"  → {output_path}  ({size / 1e9:.2f} GB, {n_written} tensors; "
          f"F16: {n_f16}, F32: {n_f32})", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="HF repo id or local snapshot dir containing llm.pt + "
                         "CosyVoice-BlankEN/")
    ap.add_argument("--output", required=True,
                    help="Output cosyvoice3-llm-f16.gguf path")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        base = args.input
    else:
        from huggingface_hub import snapshot_download
        print(f"Downloading {args.input}", file=sys.stderr)
        base = snapshot_download(
            repo_id=args.input,
            allow_patterns=["llm.pt", "*.json", "*.txt",
                            "CosyVoice-BlankEN/*"])
    print(f"Loading from {base}", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    convert_llm(base, args.output)


if __name__ == "__main__":
    main()
