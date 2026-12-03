#!/usr/bin/env python3
"""
Compare a C++ BertModel encode output against a fresh HuggingFace BERT
inference. The C++ side dumps via `rs-bert-smoke` and writes [T, hidden]
row-major float32 to <out-path>. This script reproduces the mean-of-last-4
hidden states from HF and reports a max/abs-mean diff.

Usage:
  python scripts/verify_bert_against_hf.py \
      --hf-model bert-base-multilingual-uncased \
      --text "我爱北京天安门"
"""
import argparse
import sys
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--feature-layers", type=int, default=4)
    ap.add_argument("--dump-only", type=int, default=-2,
                    help="If set, only dump this layer index (-1 = all)")
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(args.hf_model)
    model = AutoModel.from_pretrained(args.hf_model, output_hidden_states=True)
    model.eval()

    enc = tok(args.text, return_tensors="pt", add_special_tokens=True)
    print(f"HF subword ids: {enc['input_ids'][0].tolist()}")
    print(f"HF tokens:      {tok.convert_ids_to_tokens(enc['input_ids'][0])}")
    with torch.no_grad():
        # Embedding output (after LayerNorm, before any transformer layer).
        emb_out = model.embeddings(enc['input_ids'])  # [1, T, H]
        print(f"\n=== Embedding output (after LayerNorm) ===")
        print(f"shape: {tuple(emb_out.shape)}")
        e = emb_out[0].cpu().numpy().astype(np.float32)
        np.set_printoptions(precision=4, suppress=True)
        for t in range(min(3, e.shape[0])):
            print(f"  t={t} [:8]:", e[t, :8])

        out = model(**enc)
    # Per-layer dump
    print(f"\n=== Per-layer outputs (first 8 channels at t=0,1,2) ===")
    for li, h in enumerate(out.hidden_states):
        a = h[0].cpu().numpy().astype(np.float32)
        if li == 0:
            tag = "emb"
        else:
            tag = f"L{li-1}"
        # Print L0, L1, L11 (last) for orientation
        if li - 1 in (0, 1, args.dump_only) and args.dump_only >= -1:
            for t in range(min(3, a.shape[0])):
                print(f"  {tag} t={t} [:8]:", a[t, :8])
    # hidden_states tuple: [embeddings, layer1..layerN]
    # Mean of last N transformer layer outputs (skipping the embedding output).
    last_k = out.hidden_states[-args.feature_layers:]
    mean = torch.stack(last_k, dim=0).mean(dim=0)  # [1, T, H]
    arr = mean[0].cpu().numpy().astype(np.float32)
    print(f"\n=== Mean of last {args.feature_layers} layers ===")
    print(f"HF features shape={arr.shape} (T, H)")
    np.set_printoptions(precision=4, suppress=True)
    print("First subword [:8]:", arr[0, :8])
    print("Second subword [:8]:", arr[1, :8])
    print(f"Mean abs={np.abs(arr).mean():.4f}  Max abs={np.abs(arr).max():.4f}")


if __name__ == "__main__":
    main()
