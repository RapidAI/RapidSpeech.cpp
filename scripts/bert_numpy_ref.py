#!/usr/bin/env python3
"""Run BERT layer 0 in numpy using weights from the GGUF, to verify
whether the issue is conversion-side or C++ graph-side."""
import argparse
import struct
import numpy as np
import sys


def read_gguf(path):
    """Minimal GGUF reader: just returns KV dict and {name: ndarray}."""
    f = open(path, "rb")
    magic, ver = struct.unpack("<II", f.read(8))
    assert magic == 0x46554747, f"bad magic {magic:x}"
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

    def rd_str():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    GGUF_TYPE = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
                 4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
                 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            elt, n = struct.unpack("<IQ", f.read(12))
            return [rd_val(elt) for _ in range(n)]
        fmt, sz = GGUF_TYPE[t]
        return struct.unpack("<" + fmt, f.read(sz))[0]

    kv = {}
    for _ in range(n_kv):
        k = rd_str()
        t, = struct.unpack("<I", f.read(4))
        kv[k] = rd_val(t)

    tensors_meta = []
    for _ in range(n_tensors):
        name = rd_str()
        nd, = struct.unpack("<I", f.read(4))
        shape = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        dtype, offset = struct.unpack("<IQ", f.read(12))
        tensors_meta.append((name, shape, dtype, offset))

    # align
    pos = f.tell()
    align = (pos + 31) & ~31
    f.seek(align)
    data_base = f.tell()

    tensors = {}
    for name, shape, dtype, offset in tensors_meta:
        np_dtype = np.float32 if dtype == 0 else np.float16
        # ggml ne order: ne[0] is innermost. numpy shape (slowest, ..., fastest) = reversed(ne).
        np_shape = list(reversed(shape))
        nel = 1
        for s in np_shape: nel *= s
        sz = nel * np.dtype(np_dtype).itemsize
        f.seek(data_base + offset)
        arr = np.frombuffer(f.read(sz), dtype=np_dtype).reshape(np_shape).astype(np.float32)
        tensors[name] = arr
    f.close()
    return kv, tensors


def layer_norm(x, w, b, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    return y * w + b


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    args = ap.parse_args()
    kv, t = read_gguf(args.gguf)
    H = kv["bert.hidden_size"]
    NH = kv["bert.num_heads"]
    HD = H // NH
    eps = kv["bert.layer_norm_eps"]
    print(f"H={H} NH={NH} HD={HD} eps={eps}")

    # Subwords for "我爱北京天安门" in mBERT.
    ids = [101, 3901, 5547, 2298, 1755, 2975, 3189, 9074, 102]
    T = len(ids)

    # Embedding stage. word_emb numpy shape after our reader is the original
    # PyTorch [V, H] (because we reversed back).
    we = t["embeddings.word.weight"]
    pe = t["embeddings.position.weight"]
    tt = t.get("embeddings.token_type.weight", None)
    ln_w = t["embeddings.LayerNorm.weight"]
    ln_b = t["embeddings.LayerNorm.bias"]
    print(f"word_emb shape={we.shape} pos_emb shape={pe.shape}")

    x = we[ids] + pe[np.arange(T)]
    if tt is not None:
        x = x + tt[np.zeros(T, dtype=np.int32)]
    x = layer_norm(x, ln_w, ln_b, eps)
    print(f"emb x[0,:8]={x[0,:8]}")

    # Layer 0
    qw = t["encoder.layer.0.attention.self.query.weight"]
    qb = t["encoder.layer.0.attention.self.query.bias"]
    kw = t["encoder.layer.0.attention.self.key.weight"]
    kb = t["encoder.layer.0.attention.self.key.bias"]
    vw = t["encoder.layer.0.attention.self.value.weight"]
    vb = t["encoder.layer.0.attention.self.value.bias"]
    ow = t["encoder.layer.0.attention.output.dense.weight"]
    ob = t["encoder.layer.0.attention.output.dense.bias"]
    ln_a_w = t["encoder.layer.0.attention.output.LayerNorm.weight"]
    ln_a_b = t["encoder.layer.0.attention.output.LayerNorm.bias"]

    print(f"qw shape={qw.shape}")  # expect [out=H, in=H] if numpy back

    # PyTorch-style: Linear(in, out), weight shape [out, in]. x @ W.T + b.
    q = x @ qw.T + qb
    k = x @ kw.T + kb
    v = x @ vw.T + vb
    print(f"q[0,:8]={q[0,:8]}")

    # multi-head
    q = q.reshape(T, NH, HD).transpose(1, 0, 2)  # [NH, T, HD]
    k = k.reshape(T, NH, HD).transpose(1, 0, 2)
    v = v.reshape(T, NH, HD).transpose(1, 0, 2)
    # scores
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(HD)  # [NH, T_q, T_k]
    # softmax over T_k
    s = scores - scores.max(axis=-1, keepdims=True)
    a = np.exp(s); a = a / a.sum(axis=-1, keepdims=True)
    attn = a @ v  # [NH, T_q, HD]
    attn = attn.transpose(1, 0, 2).reshape(T, H)  # [T, H]
    attn_out = attn @ ow.T + ob

    x_post_attn = layer_norm(x + attn_out, ln_a_w, ln_a_b, eps)
    print(f"after attn+LN x[0,:8]={x_post_attn[0,:8]}")
    print(f"after attn+LN x[1,:8]={x_post_attn[1,:8]}")
    print(f"after attn+LN x[2,:8]={x_post_attn[2,:8]}")

    # FFN
    w1 = t["encoder.layer.0.intermediate.dense.weight"]
    b1 = t["encoder.layer.0.intermediate.dense.bias"]
    w2 = t["encoder.layer.0.output.dense.weight"]
    b2 = t["encoder.layer.0.output.dense.bias"]
    ln_f_w = t["encoder.layer.0.output.LayerNorm.weight"]
    ln_f_b = t["encoder.layer.0.output.LayerNorm.bias"]
    ff = gelu_erf(x_post_attn @ w1.T + b1)
    ff = ff @ w2.T + b2
    out = layer_norm(x_post_attn + ff, ln_f_w, ln_f_b, eps)
    print(f"layer 0 out [0,:8]={out[0,:8]}")
    print(f"layer 0 out [1,:8]={out[1,:8]}")
    print(f"layer 0 out [2,:8]={out[2,:8]}")


if __name__ == "__main__":
    main()
