#!/usr/bin/env python3
"""
Convert Confucius4-R2T2 (netease-youdao) to a single GGUF file compatible with
RapidSpeech.cpp's Qwen3ASRModel (R2T2 variant).

R2T2 = Qwen3-ASR-1.7B fine-tuned for true streaming ASR with LSP decoding:

  * Audio tower (Whisper-style, "thinker.audio_tower"):
      conv2d1/2/3 (480ch stride-2 convs, GELU-erf after each), conv_out
      (7680 -> 1024), 24 pre-LN transformer layers (no q/k norm), ln_post
      LayerNorm, then proj1 (1024->1024 GELU) + proj2 (1024->2048).
  * LLM (thinker.model): Qwen3, 28 layers, hidden 2048, heads 16 / kv 8,
    head_dim 128, ff 6144, vocab 151936, GQA, no lm_head (tied embeddings),
    max_position_embeddings 65536 (rotary_emb flash-attn truncated — the
    deployed model never sees positions beyond 1536 = 3 * 512).
  * Streaming: input chunked in "chunk_length"=30 mel frames (300 ms);
    encoder runs per-chunk; LLM decodes incrementally with a rollback window
    (unfixed tokens); only the longest stable prefix (LSP) is committed.

Position embedding:
  The R2T2 checkpoint does NOT ship a position embedding table —
  Qwen3ASRAudioEncoder builds one on the fly (`SinusoidsPositionEmbedding`,
  persistent=False buffer, see Qwen3-ASR's modeling_qwen3_asr.py):

      length = max_source_positions (1500), channels = d_model (1024)
      inv_timescales[i] = exp(-log(10000)/(channels/2 - 1) * i), i < 512
      pos[t, i]        = sin(t * inv_timescales[i])       for i < 512
      pos[t, 512+i]    = cos(t * inv_timescales[i])       for i < 512

  The encoder slices `positional_embedding[: padded_embed.shape[1]]` where the
  per-chunk token length is tokens_per_chunk = 13 for full 100-frame chunks
  (padded to n_window*2).  We therefore precompute the first 13 rows into
  `a.position_embd.weight` so RapidSpeech's encoder can `ggml_repeat` them
  across chunks, bit-identical to the PyTorch table.

Usage:
  python scripts/convert_r2t2_to_gguf.py \
      --hf-dir /Volumes/z5_picture/resource/Confucius4-R2T2 \
      --output /Volumes/z5_picture/resource/confucius4-r2t2-f16.gguf

The conversion streams the 4 GB safetensors shard with numpy memmaps — no
torch needed (GGUF's own quantization handles the BF16 -> F16 path).
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

try:
    from gguf import GGUFWriter
except ImportError:
    print("Please install gguf: pip install gguf", file=sys.stderr)
    raise

# fmt: off
BYTE_TO_UNICODE = None


def _bytes_to_unicode():
    global BYTE_TO_UNICODE
    if BYTE_TO_UNICODE is not None:
        return BYTE_TO_UNICODE
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    BYTE_TO_UNICODE = dict(zip(bs, [chr(c) for c in cs]))
    return BYTE_TO_UNICODE


# ----------------------------------------------------------------------------
# Streaming safetensors reader (no torch): numpy memmap on the data buffer.
# ----------------------------------------------------------------------------

class SafeTensorsFile:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        self.header = hdr
        self.data_start = 8 + n
        # dtype string -> numpy dtype
        np_map = {
            "F32": np.float32, "F16": np.float16, "BF16": None,
            "F64": np.float64, "I64": np.int64, "I32": np.int32,
            "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_,
        }
        self.tensors = {}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            off = meta["data_offsets"]
            self.tensors[name] = (off, list(meta["shape"]), np_map[meta["dtype"]])

    def load(self, name: str) -> np.ndarray:
        off, shape, dtype = self.tensors[name]
        nbytes = off[1] - off[0]
        if dtype is None:  # BF16: reinterpret as uint16
            arr = np.memmap(self.path, dtype=np.uint16, mode="r",
                            offset=self.data_start + off[0],
                            shape=(nbytes // 2,))
            return arr.reshape(shape)
        arr = np.memmap(self.path, dtype=dtype, mode="r",
                        offset=self.data_start + off[0], shape=shape)
        return arr


# ----------------------------------------------------------------------------
# Name mapping (R2T2 HF naming -> RapidSpeech Qwen3ASR GGUF naming)
# ----------------------------------------------------------------------------

def encoder_name_map(hf_name: str, n_enc_layers: int):
    n = hf_name

    conv_map = {
        "thinker.audio_tower.conv2d1.weight": "a.conv2d.0.weight",
        "thinker.audio_tower.conv2d1.bias":   "a.conv2d.0.bias",
        "thinker.audio_tower.conv2d2.weight": "a.conv2d.1.weight",
        "thinker.audio_tower.conv2d2.bias":   "a.conv2d.1.bias",
        "thinker.audio_tower.conv2d3.weight": "a.conv2d.2.weight",
        "thinker.audio_tower.conv2d3.bias":   "a.conv2d.2.bias",
        "thinker.audio_tower.conv_out.weight": "a.conv_out.weight",
        "thinker.audio_tower.ln_post.weight":  "a.post_norm.weight",
        "thinker.audio_tower.ln_post.bias":    "a.post_norm.bias",
        # R2T2's projector: proj1 = first linear (1024->1024), proj2 = second
        # (1024->2048).  RapidSpeech's mm.a.mlp.{0,1} are linear1/linear2.
        "thinker.audio_tower.proj1.weight":    "mm.a.mlp.0.weight",
        "thinker.audio_tower.proj1.bias":      "mm.a.mlp.0.bias",
        "thinker.audio_tower.proj2.weight":    "mm.a.mlp.1.weight",
        "thinker.audio_tower.proj2.bias":      "mm.a.mlp.1.bias",
    }
    if n in conv_map:
        return conv_map[n]

    prefix = "thinker.audio_tower.layers."
    if n.startswith(prefix):
        rest = n[len(prefix):]
        idx_str, suffix = rest.split(".", 1)
        try:
            il = int(idx_str)
        except ValueError:
            return None
        if il < 0 or il >= n_enc_layers:
            return None
        base = f"a.blk.{il}."
        mapping = {
            "self_attn.q_proj.weight":          base + "attn_q.weight",
            "self_attn.q_proj.bias":            base + "attn_q.bias",
            "self_attn.k_proj.weight":          base + "attn_k.weight",
            "self_attn.k_proj.bias":            base + "attn_k.bias",
            "self_attn.v_proj.weight":          base + "attn_v.weight",
            "self_attn.v_proj.bias":            base + "attn_v.bias",
            "self_attn.out_proj.weight":        base + "attn_o.weight",
            "self_attn.out_proj.bias":          base + "attn_o.bias",
            "self_attn_layer_norm.weight":      base + "attn_norm.weight",
            "self_attn_layer_norm.bias":        base + "attn_norm.bias",
            "fc1.weight":                       base + "ffn_up.weight",
            "fc1.bias":                         base + "ffn_up.bias",
            "fc2.weight":                       base + "ffn_down.weight",
            "fc2.bias":                         base + "ffn_down.bias",
            "final_layer_norm.weight":          base + "ffn_norm.weight",
            "final_layer_norm.bias":            base + "ffn_norm.bias",
        }
        return mapping.get(suffix)
    return None


def llm_name_map(hf_name: str):
    # thinker.model.* -> llm.model.* (llm_model::map_tensors_qwen3 looks for
    # "llm.model.embed_tokens.weight", "llm.model.layers.N.*", etc.)
    if hf_name.startswith("thinker.model."):
        return "llm.model." + hf_name[len("thinker.model."):]
    return None


def _bf16_to_f32(t: np.ndarray) -> np.ndarray:
    """BF16 (stored as raw uint16) -> float32, bit-exact."""
    if t.dtype != np.uint16:
        return t
    return (t.astype(np.uint32) << 16).view(np.float32)


def _store(writer: GGUFWriter, name: str, t: np.ndarray, use_f16: bool,
           as_f16_all: bool):
    """Emit a tensor with its PyTorch (C-order) shape as-is.

    gguf-py's GGUFWriter.write_ti_data_to_file() already reverses the shape
    when serializing (`ti.shape[n_dims-1-j]`), so passing the PT shape
    verbatim yields the ggml [ne0-fastest] label set with unchanged bytes.
    Explicitly reversing here (as convert_qwen3_asr_to_gguf.py did) would
    double-reverse the labels.
    """
    eff_ndim = sum(1 for d in t.shape if d > 1)
    if use_f16 and eff_ndim >= 2 and not name.endswith(".bias") and \
            not name.endswith("norm.weight") and \
            not name.endswith("layer_norm.weight"):
        t = t.astype(np.float16)
    elif as_f16_all and eff_ndim >= 2:
        t = t.astype(np.float16)
    else:
        t = t.astype(np.float32)
    writer.add_tensor(name, t)


# ----------------------------------------------------------------------------
# Tokenizer (Qwen3 BPE + special tokens), transformer-free.
# ----------------------------------------------------------------------------

def _load_tokenizer(hf_dir: Path, tokenizer_dir=None):
    if tokenizer_dir is not None:
        import hashlib

        def read_asset(name):
            source = hf_dir / name
            data = source.read_bytes()
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                expected = data.split(b"oid sha256:")[1].split()[0].decode()
                data = (tokenizer_dir / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"{name} is an LFS pointer. Supply matching files via --tokenizer-dir")
            return data.decode("utf-8")

        added = json.loads((hf_dir / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
        tj = {"model": {"vocab": json.loads(read_asset("vocab.json")),
                        "merges": read_asset("merges.txt").splitlines()},
              "added_tokens": [dict(info, id=int(i)) for i, info in added.items()]}
    else:
        tj = json.loads((hf_dir / "tokenizer.json").read_bytes())
    model = tj["model"]
    vocab = model["vocab"]
    merges = model.get("merges", [])

    # Sorted by rank/id for byte-BPE vocab: vocab is {token: rank}.
    sorted_vocab = sorted(vocab.items(), key=lambda kv: kv[1])
    id_to_token = {}
    # decoder table: the reverse of _bytes_to_unicode
    b2u = _bytes_to_unicode()
    # added tokens may have their own "content" we should respect
    added_content = {}
    added_special = set()
    for at in tj.get("added_tokens", []):
        added_content[int(at["id"])] = at["content"]
        if at.get("special"):
            added_special.add(int(at["id"]))

    for token, rank in sorted_vocab:
        tid = rank
        if tid in added_content:
            id_to_token[tid] = added_content[tid]
            continue
        # Store the raw vocab key VERBATIM (e.g. "Ġhello"). RapidSpeech's
        # llm_vocab applies the GPT-2 byte-to-unicode codec itself
        # (encode_bytes on input, decode_bytes on token text), so the GGUF
        # must carry the same encoded form HF's tokenizer.json uses.
        # Prettifying here ("Ġ" -> " ") would double-decode into garbage.
        id_to_token[tid] = token

    # Added tokens live ABOVE the base vocab (e.g. <|endoftext|>=151643) and
    # must be merged into the table or the C++ side cannot find them.
    id_to_token.update(added_content)

    n_vocab = len(id_to_token)
    max_id = max(id_to_token)
    tokens = []
    special_flags = []
    for i in range(max(n_vocab, max_id + 1)):
        tokens.append(id_to_token.get(i, ""))
        special_flags.append(1 if i in added_special else 0)

    # strip the "#version: 0.2" header line if present; tokenizer.json stores
    # merges as token pairs, so join them into "a b" strings.
    clean_merges = []
    for m in merges:
        if isinstance(m, str):
            if m and not m.startswith("#version:"):
                clean_merges.append(m)
        else:
            clean_merges.append(" ".join(m))
    return tokens, clean_merges, special_flags


# ----------------------------------------------------------------------------
# Main conversion
# ----------------------------------------------------------------------------

def convert(hf_dir: Path, output: Path, use_f16: bool, *, dots=False, tokenizer_dir=None):
    print(f"Loading config from {hf_dir}")
    with open(hf_dir / "config.json") as f:
        cfg = json.load(f)
    thinker_cfg = cfg["thinker_config"]
    audio_cfg = thinker_cfg["audio_config"]
    text_cfg = thinker_cfg["text_config"]

    with open(hf_dir / "preprocessor_config.json") as f:
        pre_cfg = json.load(f)

    # --- audio tower hparams (Qwen3-ASR-1.7B) ---
    n_mels        = int(audio_cfg.get("num_mel_bins", 128))
    n_fft         = int(pre_cfg.get("n_fft", 400))
    hop_length    = int(pre_cfg.get("hop_length", 160))
    sample_rate   = int(pre_cfg.get("sampling_rate", 16000))
    enc_d_model   = int(audio_cfg.get("d_model", 1024))
    enc_n_head    = int(audio_cfg.get("encoder_attention_heads", 16))
    enc_n_layer   = int(audio_cfg.get("encoder_layers", 24))
    enc_ffn_dim   = int(audio_cfg.get("encoder_ffn_dim", 4096))
    enc_max_pos   = int(audio_cfg.get("max_source_positions", 1500))
    enc_norm_eps  = float(audio_cfg.get("layer_norm_eps", 1e-5))
    n_window      = int(audio_cfg.get("n_window", 50))
    n_window_infer = int(audio_cfg.get("n_window_infer", 800))
    # Streaming chunk: Qwen3-ASR's encoder pads mel frames into chunks of
    # n_window * 2 = 100 frames (llama.cpp hardcodes the same).  The
    # preprocessor's chunk_length=30 is in *seconds* (WhisperFeatureExtractor
    # mel padding for batched decode) and is unrelated.
    chunk_size    = n_window * 2

    # --- LLM hparams ---
    n_llm_layer = int(text_cfg.get("num_hidden_layers", 28))
    n_llm_embd  = int(text_cfg.get("hidden_size", 2048))
    n_llm_head  = int(text_cfg.get("num_attention_heads", 16))
    n_llm_head_kv = int(text_cfg.get("num_key_value_heads", 8))
    head_dim    = int(text_cfg.get("head_dim", n_llm_embd // n_llm_head))
    n_llm_vocab = int(text_cfg.get("vocab_size", 151936))
    n_llm_ff    = int(text_cfg.get("intermediate_size", 6144))
    rope_base   = float(text_cfg.get("rope_theta", 1000000.0))
    rms_eps     = float(text_cfg.get("rms_norm_eps", 1e-6))
    n_ctx_train = int(text_cfg.get("max_position_embeddings", 65536))
    bos = text_cfg.get("bos_token_id") or 151643
    eos = text_cfg.get("eos_token_id") or 151645

    # projector dims: enc_d_model -> n_llm_embd (proj2 out is 2048)
    mm_in_dim  = enc_d_model
    mm_out_dim = n_llm_embd

    print(f"Audio tower: d_model={enc_d_model} n_head={enc_n_head} "
          f"n_layer={enc_n_layer} ffn={enc_ffn_dim} mels={n_mels} "
          f"chunk={chunk_size} (n_window={n_window}, infer={n_window_infer})")
    print(f"LLM: n_layer={n_llm_layer} n_embd={n_llm_embd} n_head={n_llm_head} "
          f"kv={n_llm_head_kv} head_dim={head_dim} vocab={n_llm_vocab}")

    arch = "DotsScribeMini" if dots else "R2T2"
    writer = GGUFWriter(str(output), arch)

    # --- metadata ---
    # GGUFWriter already emits general.architecture.
    writer.add_string("general.name", "dots.scribe-mini" if dots else "Confucius4-R2T2")
    writer.add_string("qwen3a.variant", "dots.scribe-mini" if dots else "r2t2")

    # Encoder
    writer.add_int32("qwen3a.encoder.n_mels", n_mels)
    writer.add_int32("qwen3a.encoder.n_fft", n_fft)
    writer.add_int32("qwen3a.encoder.hop_length", hop_length)
    writer.add_int32("qwen3a.encoder.sample_rate", sample_rate)
    writer.add_int32("qwen3a.encoder.chunk_size", chunk_size)
    writer.add_int32("qwen3a.encoder.d_model", enc_d_model)
    writer.add_int32("qwen3a.encoder.n_head", enc_n_head)
    writer.add_int32("qwen3a.encoder.n_layer", enc_n_layer)
    writer.add_int32("qwen3a.encoder.ffn_dim", enc_ffn_dim)
    writer.add_int32("qwen3a.encoder.max_source_positions", enc_max_pos)
    writer.add_float32("qwen3a.encoder.layer_norm_eps", enc_norm_eps)
    writer.add_int32("qwen3a.encoder.n_window", n_window)
    writer.add_int32("qwen3a.encoder.n_window_infer", n_window_infer)
    writer.add_int32("qwen3a.encoder.use_position_embd", 0)  # synthesized
    writer.add_int32("qwen3a.mm.in_dim", mm_in_dim)
    writer.add_int32("qwen3a.mm.out_dim", mm_out_dim)

    # LLM (Qwen3) hparams — keys consumed by llm_model::load_hparams
    writer.add_int32("qwen3.block_count", n_llm_layer)
    writer.add_int32("qwen3.embedding_length", n_llm_embd)
    writer.add_int32("qwen3.attention.head_count", n_llm_head)
    writer.add_int32("qwen3.attention.head_count_kv", n_llm_head_kv)
    writer.add_int32("qwen3.attention.key_length", head_dim)
    writer.add_int32("qwen3.attention.value_length", head_dim)
    writer.add_float32("qwen3.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_int32("qwen3.feed_forward_length", n_llm_ff)
    writer.add_int32("qwen3.context_length", n_ctx_train)
    writer.add_float32("qwen3.rope.freq_base", rope_base)
    writer.add_int32("qwen3.bos_token_id", bos)
    writer.add_int32("qwen3.eos_token_id", eos)

    # --- tokenizer ---
    tokens, merges, special_flags = _load_tokenizer(hf_dir, (tokenizer_dir or hf_dir) if dots else None)
    # Pad the token table to the model's configured vocab size (151936) —
    # embedding rows beyond the tokenizer's own entries decode as "".
    while len(tokens) < n_llm_vocab:
        tokens.append("")
        special_flags.append(0)
    writer.add_int32("tokenizer.vocab_size", len(tokens))
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_string("tokenizer.unk_symbol", "<|endoftext|>")
    if special_flags:
        writer.add_array("tokenizer.ggml.token_type", special_flags)
    if merges:
        writer.add_array("tokenizer.ggml.merges", merges)

    # --- tensors ---
    sf = SafeTensorsFile(hf_dir / "model.safetensors")
    if dots and "thinker.lm_head.weight" not in sf.tensors:
        raise ValueError("dots.scribe-mini requires an untied LM head")
    converted_enc = 0
    converted_llm = 0
    skipped = 0

    for name in sorted(sf.tensors.keys()):
        gguf_name = encoder_name_map(name, enc_n_layer)
        if gguf_name is not None:
            t = _bf16_to_f32(sf.load(name))
            _store(writer, gguf_name, t, use_f16, False)
            converted_enc += 1
            continue
        gguf_name = llm_name_map(name)
        if dots and name == "thinker.lm_head.weight":
            gguf_name = "llm.lm_head.weight"
        if gguf_name is not None:
            t = _bf16_to_f32(sf.load(name))
            _store(writer, gguf_name, t, use_f16, False)
            converted_llm += 1
            continue
        skipped += 1

    # --- synthesized sinusoidal position embedding (13 x d_model) ---
    # Bit-identical to Qwen3ASRAudioEncoder's SinusoidsPositionEmbedding for
    # the first tokens_per_chunk rows. tokens_per_chunk = 13 for the standard
    # n_window=50 chunking (100 mel frames -> (100-1)//2+1=50 -> 25 -> 13).
    # Store as F32 — the sinusoid table is exact in f32 and tiny.
    n_pos_rows = 13
    pos_embd = np.zeros((n_pos_rows, enc_d_model), dtype=np.float32)
    half = enc_d_model // 2
    inv = np.exp(-np.log(10000.0) / (half - 1) * np.arange(half, dtype=np.float64))
    t = np.arange(n_pos_rows, dtype=np.float64)[:, None]
    ang = t * inv[None, :]  # [13, half]
    pos_embd[:, :half] = np.sin(ang)
    pos_embd[:, half:] = np.cos(ang)
    print(f"Synthesizing a.position_embd.weight ({n_pos_rows} x {enc_d_model}) "
          "from the SinusoidsPositionEmbedding schedule")
    _store(writer, "a.position_embd.weight", pos_embd, False, False)

    print(f"Encoder/projector tensors: {converted_enc}")
    print(f"LLM tensors:               {converted_llm}")
    print(f"Skipped (unmapped) tensors: {skipped}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"\nWritten {output} ({output.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", required=True,
                        help="Local R2T2 checkpoint directory")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--f16", action="store_true",
                        help="Store 2-D weights as F16 (default F32)")
    args = parser.parse_args()
    hf_dir = Path(args.hf_dir).expanduser()
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    convert(hf_dir, output, args.f16)
