#!/usr/bin/env python3
"""
Convert Stable Audio 3 (small-music) MLX weights into one GGUF for RapidSpeech.

Ingests the optimized MLX .npz files (HF: stabilityai/stable-audio-3-optimized),
whose flattened key names already match the C++ binders in stable_audio3.cpp.
Each file's keys are namespaced (dit. / same. / cond.) and conv weights are
de-permuted back to PyTorch [out,in,k] layout for ggml.

Usage:
  python convert_stable_audio3_to_gguf.py \
    --dit-npz  MLX/dit_sm-music_f16.npz \
    --same-npz MLX/same_s_decoder_f32.npz \
    --t5-npz   MLX/t5gemma_f16.npz \
    [--cond-npz cond_tensors.npz] \
    --output stable-audio3-small-music.gguf [--f16]

Requires `pip install sentencepiece` when --t5-npz is given (vocab extraction).

  # inspect the (prefixed) key set first:
  python convert_stable_audio3_to_gguf.py --dit-npz ... --same-npz ... \
    --output /dev/null --list-keys

Requirements: pip install numpy

NOTE: T5Gemma (cross-attn text cond) is a separate npz and not wired yet — the
C++ runs unconditional until the encoder lands. cond.* (seconds_total +
padding_embedding) is optional via --cond-npz for duration conditioning.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# GGUF constants (same minimal writer used by convert_omnivoice_to_gguf.py)
# ---------------------------------------------------------------------------
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

ARCH = "stable-audio3"

# ---------------------------------------------------------------------------
# Defaults — override from the checkpoint config when available.
# TODO(weights): confirm against config.json for small-music / small-sfx.
# ---------------------------------------------------------------------------
# Keys MUST match StableAudio3Model::LoadHParams (GGUF prefix "stable-audio3.").
DEFAULT = dict(
    latent_dim=256,
    audio_sample_rate=44100,
    audio_channels=2,
    patch_size=256,
    same_downsample=4096,
    dit_embed_dim=1024,
    dit_depth=20,
    dit_n_head=16,
    dit_head_dim=64,
    dit_rope_dims=32,
    dit_ff_inner=4096,
    dit_n_memory=64,
    cond_token_dim=768,
    same_dim=768,
    same_depth=6,
    same_n_head=12,
    same_head_dim=64,
    same_rope_dims=32,
    same_ff_inner=2304,
    same_out_ch=512,
    same_stride=16,
    n_sample_steps=8,
    cfg_scale=7.0,
)


class GGUFWriter:
    """Minimal GGUF writer (mirrors the OmniVoice converter)."""

    def __init__(self):
        self.kv_data = []
        self.tensors = []

    def add_string(self, key, value):
        self.kv_data.append(("string", key, value))

    def add_int32(self, key, value):
        self.kv_data.append(("int32", key, int(value)))

    def add_float32(self, key, value):
        self.kv_data.append(("float32", key, float(value)))

    def add_string_array(self, key, values):
        self.kv_data.append(("string_array", key, list(values)))

    def add_f32_array(self, key, values):
        self.kv_data.append(("f32_array", key, list(values)))

    def add_tensor(self, name, data, dtype=GGML_TYPE_F32):
        if dtype == GGML_TYPE_F16:
            data = data.astype(np.float16)
        else:
            data = data.astype(np.float32)
        self.tensors.append((name, list(data.shape), dtype, data.tobytes()))

    def _write_string(self, f, s):
        b = s.encode("utf-8")
        f.write(struct.pack("<Q", len(b)))
        f.write(b)

    def write(self, path):
        with open(path, "wb") as f:
            f.write(struct.pack("<I", GGUF_MAGIC))
            f.write(struct.pack("<I", GGUF_VERSION))
            f.write(struct.pack("<Q", len(self.tensors)))
            f.write(struct.pack("<Q", len(self.kv_data)))
            for typ, key, val in self.kv_data:
                self._write_string(f, key)
                if typ == "string":
                    f.write(struct.pack("<I", 8))  # GGUF_TYPE_STRING
                    self._write_string(f, val)
                elif typ == "int32":
                    f.write(struct.pack("<I", 5))  # GGUF_TYPE_INT32
                    f.write(struct.pack("<i", val))
                elif typ == "float32":
                    f.write(struct.pack("<I", 6))  # GGUF_TYPE_FLOAT32
                    f.write(struct.pack("<f", val))
                elif typ == "string_array":
                    f.write(struct.pack("<I", 9))  # GGUF_TYPE_ARRAY
                    f.write(struct.pack("<I", 8))  # subtype STRING
                    f.write(struct.pack("<Q", len(val)))
                    for s in val:
                        self._write_string(f, s)
                elif typ == "f32_array":
                    f.write(struct.pack("<I", 9))  # GGUF_TYPE_ARRAY
                    f.write(struct.pack("<I", 6))  # subtype FLOAT32
                    f.write(struct.pack("<Q", len(val)))
                    f.write(struct.pack(f"<{len(val)}f", *val))
            # Tensor info
            offset = 0
            infos = []
            for name, shape, dtype, raw in self.tensors:
                infos.append((name, shape, dtype, offset, raw))
                # 32-byte alignment
                nbytes = len(raw)
                pad = (-nbytes) % 32
                offset += nbytes + pad
            for name, shape, dtype, off, raw in infos:
                self._write_string(f, name)
                f.write(struct.pack("<I", len(shape)))
                for d in reversed(shape):  # GGUF stores ne in reverse
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<I", dtype))
                f.write(struct.pack("<Q", off))
            # Align to 32 then write tensor data
            pos = f.tell()
            f.write(b"\x00" * ((-pos) % 32))
            for name, shape, dtype, off, raw in infos:
                f.write(raw)
                f.write(b"\x00" * ((-len(raw)) % 32))


def load_npz(path: Path, prefix: str):
    """Load an MLX-exported .npz and prefix every key (dit./same./txt./cond.).

    The MLX npz files already use the flattened key names that the C++ binders
    (LoadDiT / LoadSameDecoder) expect; we just namespace them. Conv weights are
    kept in PyTorch [out,in,k] layout for ggml — MLX stored `mapping.weight` as
    [out,k,in], so we undo that permute here.
    """
    z = np.load(path)
    out = {}
    _conv_keys = ("mapping.weight", "preprocess_conv.weight", "postprocess_conv.weight")
    _skip = ("META", "TOKENIZER_MODEL", "rope_inv_freq")  # blobs / derivable
    for k in z.files:
        if k in _skip:
            continue
        arr = z[k]
        if k in _conv_keys and arr.ndim == 3:
            arr = arr.transpose(0, 2, 1)   # MLX [out,k,in] -> torch [out,in,k] (ggml ne=[k,in,out])
        # T5Gemma layer norms are stored bare in MLX (no .weight suffix) but the
        # C++ binder expects ...layernorm.weight; normalize here for txt.* keys.
        key = prefix + k
        if prefix == "txt." and key.endswith("_layernorm") :
            key += ".weight"
        if prefix == "txt." and key in ("txt.norm",):
            key += ".weight"
        out[key] = arr
    return out


def extract_spm(t5_npz: Path):
    """Pull SentencePiece (pieces, scores) out of the t5gemma npz TOKENIZER_MODEL.

    Returns (tokens: list[str], scores: list[float]) for GGUF arrays
    (tokenizer.ggml.tokens / tokenizer.ggml.scores)."""
    import sentencepiece as spm
    z = np.load(t5_npz)
    if "TOKENIZER_MODEL" not in z.files:
        return None, None
    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(z["TOKENIZER_MODEL"].tobytes())
    n = sp.GetPieceSize()
    toks = [sp.IdToPiece(i) for i in range(n)]
    scores = [float(sp.GetScore(i)) for i in range(n)]
    return toks, scores


# ---------------------------------------------------------------------------
# Names: the MLX npz files already use the flattened keys the C++ binders
# expect; load_npz() prefixes them (dit./same./cond.), which is exactly what
# LoadDiT / LoadSameDecoder / LoadConditioner look up. So no per-key remap is
# needed beyond the conv-layout fix in load_npz().
#
# Conditioner weights are not in the DiT npz; pass them via --cond-npz once a
# small extraction (sa3_pipeline.load_conditioner_from_sa3_ckpt) is exported, or
# omit for unconditional bring-up.
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="Convert SA3 small MLX npz weights into one GGUF for RapidSpeech.")
    ap.add_argument("--dit-npz", required=True, help="MLX/dit_sm-music_f16.npz")
    ap.add_argument("--same-npz", required=True, help="MLX/same_s_decoder_f32.npz")
    ap.add_argument("--t5-npz", default=None, help="MLX/t5gemma_f16.npz (text encoder)")
    ap.add_argument("--cond-npz", default=None,
                    help="optional: conditioner tensors (cond.* keys)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--f16", action="store_true")
    ap.add_argument("--list-keys", action="store_true")
    args = ap.parse_args()

    sd = {}
    sd.update(load_npz(Path(args.dit_npz), "dit."))
    sd.update(load_npz(Path(args.same_npz), "same."))
    if args.t5_npz:
        sd.update(load_npz(Path(args.t5_npz), "txt."))
    if args.cond_npz:
        sd.update(load_npz(Path(args.cond_npz), "cond."))

    if args.list_keys:
        for k in sorted(sd.keys()):
            print(f"{k}\t{tuple(np.asarray(sd[k]).shape)}")
        return

    w = GGUFWriter()
    w.add_string("general.architecture", ARCH)
    # SentencePiece vocab for the T5Gemma tokenizer (GGUF arrays).
    if args.t5_npz:
        toks, scores = extract_spm(Path(args.t5_npz))
        if toks is not None:
            w.add_string_array("tokenizer.ggml.tokens", toks)
            w.add_f32_array("tokenizer.ggml.scores", scores)
            print(f"  + tokenizer: {len(toks)} pieces")
    for key, val in DEFAULT.items():
        if isinstance(val, float):
            w.add_float32(f"{ARCH}.{key}", val)
        else:
            w.add_int32(f"{ARCH}.{key}", val)

    dtype = GGML_TYPE_F16 if args.f16 else GGML_TYPE_F32
    n = 0
    for name, arr in sd.items():
        arr = np.asarray(arr)
        # Keep 1-D norm/scalar params and biases in F32 for stability.
        td = GGML_TYPE_F32 if arr.ndim < 2 else dtype
        w.add_tensor(name, arr, td)
        n += 1

    w.write(args.output)
    print(f"Wrote {args.output}: {n} tensors, {len(w.kv_data)} KVs")


if __name__ == "__main__":
    main()
