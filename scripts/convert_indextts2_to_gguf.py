#!/usr/bin/env python3
"""Convert IndexTTS-2 / IndexTTS-2.5 (IndexTeam/IndexTTS-2[.5]) to GGUF.

Produces two GGUF files (per RapidSpeech convention):
  - <out>/indextts2.gguf         (gpt + conformer/perceiver + emo + s2mel
                                  + codec + campplus + tokenizer + matrices)
  - <out>/indextts2-bigvgan.gguf (BigVGAN-v2 vocoder only)

For IndexTTS-2.0 the codec is the MaskGCT semantic_codec (amphion/MaskGCT)
and the tokenizer is the SentencePiece BPE (`bpe.model`).
For IndexTTS-2.5 the codec is `codec.pth` (EnhancedCodec: ConvNeXt/Vocos
backbone + ResidualVQ) and the tokenizer is the tiktoken model
(`multilingual_zh_ja_yue_char_del.tiktoken`, whisper-style specials).

The version is auto-detected from config.yaml (`version: 2.5`) or the
presence of codec.pth; override with `--version 2.0|2.5`.

The Qwen3-0.6B emotion-instruction model (qwen0.6bemo4-merge/) is **not**
packed here — use scripts/convert_hf_to_gguf.py separately and pass the
result with `RS_INDEXTTS2_QWEN_EMO_GGUF=<path>` at runtime.

Source layout expected (downloaded via `hf download`):

  <indextts2_dir>/
      config.yaml
      bpe.model                (2.0 only)
      multilingual_zh_ja_yue_char_del.tiktoken   (2.5 only)
      gpt.pth                  (3.5G)
      s2mel.pth                (1.2G)
      codec.pth                (2.5 only; EnhancedCodec checkpoint)
      feat1.pt                 (spk_matrix; 2.0: 80×1280, 2.5: 73×192)
      feat2.pt                 (emo_matrix, 8 groups × emo_num × 1280)
      wav2vec2bert_stats.pt    (mean/var for w2v-bert-2.0 features)

Auxiliary directories:
  --bigvgan-dir   <nvidia/bigvgan_v2_22khz_80band_256x>/bigvgan_generator.pt
  --maskgct-dir   <amphion/MaskGCT>/semantic_codec/model.safetensors (2.0 only)
  --campplus-bin  <funasr/campplus>/campplus_cn_common.bin
  --w2v-bert-dir  <facebook/w2v-bert-2.0>

Usage (2.0):
  python3 convert_indextts2_to_gguf.py \\
      --indextts2-dir /Volumes/z5_picture/resource/indextts2 \\
      --bigvgan-dir   /Volumes/z5_picture/resource/bigvgan_v2_22khz \\
      --maskgct-dir   /Volumes/z5_picture/resource/maskgct \\
      --campplus-bin  /Volumes/z5_picture/resource/indextts2_aux/campplus_cn_common.bin \\
      --w2v-bert-dir  /Volumes/z5_picture/resource/w2v-bert-2.0 \\
      --output-dir    /Volumes/z5_picture/resource/indextts2_gguf \\
      --dtype f16

Usage (2.5):
  python3 convert_indextts2_to_gguf.py \\
      --indextts2-dir /Volumes/z5_picture/resource/IndexTTS-2.5 \\
      --bigvgan-dir   /Volumes/z5_picture/resource/bigvgan_v2_22khz \\
      --campplus-bin  /Volumes/z5_picture/resource/indextts2_aux/campplus_cn_common.bin \\
      --w2v-bert-dir  /Volumes/z5_picture/resource/w2v-bert-2.0 \\
      --output-dir    /Volumes/z5_picture/resource/indextts2_5_gguf \\
      --dtype f16
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

import numpy as np

try:
    import gguf
except ImportError:
    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "..", "ggml", "python"))
    import gguf  # noqa: E402

import torch  # noqa: E402


# ---------------------------------------------------------------------------
# Tensor add helpers
# ---------------------------------------------------------------------------

def torch_to_numpy(t: torch.Tensor) -> np.ndarray:
    t = t.detach().to(torch.float32).cpu().contiguous()
    return t.numpy()


def pick_dtype(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "f16":
        return arr.astype(np.float16)
    if dtype == "f32":
        return arr.astype(np.float32)
    raise ValueError(f"unknown dtype {dtype}")


def add_tensor(writer: "gguf.GGUFWriter", name: str, arr: np.ndarray,
               dtype: str = "f16", force_f32_keys=("norm", "embedding",
               "ln_", "bias")) -> None:
    """Add a tensor to the writer. Norm/bias-like tensors stay in f32."""
    # Heuristic: small 1-D parameters (norms, biases) are kept in f32.
    keep_f32 = arr.ndim < 2 or any(k in name for k in force_f32_keys)
    if keep_f32:
        arr_q = arr.astype(np.float32)
    else:
        arr_q = pick_dtype(arr, dtype)
    writer.add_tensor(name, arr_q)


# ---------------------------------------------------------------------------
# GPT-2 + Conformer + Perceiver + emo  (from gpt.pth)
# ---------------------------------------------------------------------------
# State-dict tree (top-level keys you can expect in gpt.pth, from
# indextts/gpt/model_v2.py:UnifiedVoice):
#
#   text_embedding.weight                       [12001, 1280]
#   mel_embedding.weight                        [8194,  1280]
#   text_pos_embedding.emb.weight               [602,   1280]
#   mel_pos_embedding.emb.weight                [1818,  1280]
#   (text_layer_pos_embedding / mel_layer_pos_embedding are LearnedPositionEmb
#    used during training only; HF GPT2 has no per-layer positions at inference)
#
#   conditioning_encoder.*                      ConformerEncoder, 6 blocks
#   perceiver_encoder.*                         PerceiverResampler, depth=2,
#                                               num_latents=32, dim=1280
#   emo_conditioning_encoder.*                  ConformerEncoder, 4 blocks
#   emo_perceiver_encoder.*                     PerceiverResampler, depth=2,
#                                               num_latents=1,  dim=1024
#
#   emovec_layer.{weight,bias}                  [1024, 1280]
#   emo_layer.{weight,bias}                     [1280, 1280]
#   speed_emb.weight                            [2, 1280]
#
#   gpt.h.<L>.ln_1.{weight,bias}                LayerNorm
#   gpt.h.<L>.attn.c_attn.{weight,bias}         Conv1D (3 * d_model)
#   gpt.h.<L>.attn.c_proj.{weight,bias}         Conv1D (d_model)
#   gpt.h.<L>.ln_2.{weight,bias}                LayerNorm
#   gpt.h.<L>.mlp.c_fc.{weight,bias}            Conv1D (4 * d_model)
#   gpt.h.<L>.mlp.c_proj.{weight,bias}          Conv1D (d_model)
#   gpt.ln_f.{weight,bias}                      final LayerNorm (HF GPT2)
#
#   final_norm.{weight,bias}                    LayerNorm  (IndexTTS-specific)
#   mel_head.{weight,bias}                      Linear → number_mel_codes
#   text_head.{weight,bias}                     Linear → number_text_tokens
#
# IndexTTS-2 follows IndexTTS-1.5's GPT-2-style state_dict literally.

GPT_PASSTHROUGH_KEY_PREFIXES = (
    "text_embedding.",
    "mel_embedding.",
    "text_pos_embedding.",
    "mel_pos_embedding.",
    "conditioning_encoder.",
    "perceiver_encoder.",
    "emo_conditioning_encoder.",
    "emo_perceiver_encoder.",
    "emovec_layer.",
    "emo_layer.",
    "speed_emb.",
    "gpt.",
    "final_norm.",
    "mel_head.",
    "text_head.",
    # IndexTTS-2.5 (campplus-style speaker conditioning + language embedding)
    "spk_emb_proj.",
    "lang_embedding.",
)

GPT_SKIP_SUFFIXES = (
    # Layer-wise positional embeddings are only used during training.
    "mel_layer_pos_embedding.emb.weight",
    "text_layer_pos_embedding.emb.weight",
    # solo embeddings are zero/unused at inference for IndexTTS-2 (we still
    # include them when present — they are tiny).
)

# HF GPT-2 Conv1D stores [in, out] (transpose of nn.Linear). Transpose to
# [out, in] at conversion so ggml_mul_mat(w, x) works with the standard
# nn.Linear operand order on the C++ side.
_GPT2_CONV1D_WEIGHT_SUFFIXES = (
    ".attn.c_attn.weight",
    ".attn.c_proj.weight",
    ".mlp.c_fc.weight",
    ".mlp.c_proj.weight",
)


def emit_gpt_section(writer: "gguf.GGUFWriter", state: Dict[str, torch.Tensor],
                     dtype: str) -> int:
    """Walk gpt.pth state_dict and write tensors with the 'gpt.' GGUF prefix
    (matches what indextts2.cpp will look up)."""
    n_written = 0
    for k, v in state.items():
        if any(k.endswith(suf) for suf in GPT_SKIP_SUFFIXES):
            continue
        if not any(k.startswith(p) for p in GPT_PASSTHROUGH_KEY_PREFIXES):
            # Unknown keys: warn but include them so the C++ side can pick
            # them up by name if it needs to.
            if "running_mean" in k or "running_var" in k or "num_batches" in k:
                # BN buffers — skip.
                continue
            print(f"  [gpt] unknown key kept verbatim: {k} {tuple(v.shape)}",
                  file=sys.stderr)
        # IndexTTS GPT-2 follows HF GPT2 convention where the linear weights
        # inside the GPT blocks are stored as Conv1D[in,out]. ggml_mul_mat(w,x)
        # needs ne[0]==in_dim, which (after GGUF's NumPy→ne reversal) means
        # the NumPy array must be [out, in]. Transpose Conv1D weights here so
        # the C++ forward can use the same mul_mat operand order as ordinary
        # nn.Linear layers (see CrispASR convert-indextts-to-gguf.py).
        if any(k.endswith(suf) for suf in _GPT2_CONV1D_WEIGHT_SUFFIXES):
            v = v.t().contiguous()
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.gpt." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# S2Mel  (from s2mel.pth)
# ---------------------------------------------------------------------------
# Top-level structure (`MyModel` in indextts/s2mel/modules/commons.py):
#   models.cfm.*                                CFM (flow-matching wrapper)
#       estimator.*                             DiT depth=13 hidden=512 heads=8
#                                               wavenet head (8 layers, K=5)
#   models.length_regulator.*                   InterpolateRegulator
#   models.gpt_layer.0.{weight,bias}            Linear 1280 → 256
#   models.gpt_layer.1.{weight,bias}            Linear  256 → 128
#   models.gpt_layer.2.{weight,bias}            Linear  128 → 1024


def emit_s2mel_section(writer: "gguf.GGUFWriter",
                       state: Dict[str, torch.Tensor], dtype: str) -> int:
    # IndexTTS-2 s2mel.pth saves checkpoint as {net: {cfm: {...},
    # length_regulator: {...}, gpt_layer: {...}}, optimizer, ...}. Flatten
    # net.* into a single flat dict keyed as "<module>.<rest>".
    flat: Dict[str, torch.Tensor] = {}
    if "net" in state and isinstance(state["net"], dict):
        for module_name, sub in state["net"].items():
            if isinstance(sub, dict):
                for k, v in sub.items():
                    flat[f"{module_name}.{k}"] = v
            elif torch.is_tensor(sub):
                flat[module_name] = sub
    else:
        for k, v in state.items():
            if k.startswith("models."):
                flat[k[len("models."):]] = v

    # Fuse weight_norm: `w = g * v / ||v||_along_other_dims`. The s2mel DiT
    # estimator (x_embedder, final_layer.linear, wavenet.{cond_layer,in_layers,
    # res_skip_layers}.conv.conv, etc.) keeps the weight_norm split in the
    # checkpoint. Upstream applies the reparametrization at every forward call;
    # fusing once at convert time gives the same numerics with a much simpler
    # runtime.
    fused: Dict[str, torch.Tensor] = {}
    handled = set()
    g_keys = [k for k in flat if k.endswith(".weight_g")]
    for gk in g_keys:
        base = gk[: -len(".weight_g")]
        vk = base + ".weight_v"
        if vk not in flat:
            continue
        g = flat[gk].float()
        v = flat[vk].float()
        other_dims = tuple(range(1, v.ndim))
        norm = v.pow(2).sum(dim=other_dims, keepdim=True).clamp_min(1e-12).sqrt()
        fused[base + ".weight"] = (g / norm) * v
        handled.add(gk); handled.add(vk)

    n_written = 0
    for k, v in flat.items():
        if k in handled:
            continue
        if "running_mean" in k or "running_var" in k or "num_batches" in k:
            continue
        if not torch.is_tensor(v):
            continue
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.s2mel." + k, arr, dtype=dtype)
        n_written += 1
    for k, v in fused.items():
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.s2mel." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# MaskGCT semantic_codec  (from amphion/MaskGCT/semantic_codec/model.safetensors)
# ---------------------------------------------------------------------------
# We only need the inference paths:
#   quantizer.codebook (8192 × 8)            — used by quantize() and vq2emb()
#   quantizer.in_proj / out_proj              — 1024 ↔ 8 projection
#   encoder.*                                 — vocos-style 12L (dim=384)
#                                              maps w2v-bert (1024) → 1024
#   decoder.*                                 — vocos-style 12L
# At RapidSpeech inference time we only need encoder + quantizer (codes are
# emitted by the GPT, so decoder is unused). We still pack the decoder for
# safety — it's small.

def emit_semantic_codec_section(writer: "gguf.GGUFWriter",
                                state: Dict[str, torch.Tensor],
                                dtype: str) -> int:
    n_written = 0
    for k, v in state.items():
        if "running_mean" in k or "running_var" in k or "num_batches" in k:
            continue
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.semantic_codec." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# EnhancedCodec  (IndexTTS-2.5, from codec.pth)
# ---------------------------------------------------------------------------
# State-dict layout (indextts/codec/models.py:EnhancedCodec):
#   down.{weight,bias}                Conv1d(1024→1024, K=3, stride=2, pad=1)
#   up.{weight,bias}                  Conv1d(1024→1024, K=3, pad=1)
#   encoder.0.{embed,norm,convnext.<i>.*,final_layer_norm}   VocosBackbone
#   encoder.1.{weight,bias}           Linear 384 → 1024
#   decoder.0.* / decoder.1.*         same structure
#   quantizer.quantizers.0.in_project.{weight_g,weight_v,bias}   WNConv1d
#   quantizer.quantizers.0.out_project.{weight_g,weight_v,bias}
#   quantizer.quantizers.0.codebook.weight                        [8192, 8]
#
# The weight_norm Conv1d splits (in_project / out_project) are fused at
# convert time exactly like the BigVGAN section: w = g * v / ||v||.
#
# The runtime only needs encoder + quantizer (S_ref residual) + decoder
# (S_infer reconstruction); we pack everything.

_ENHANCED_CODEC_WN_SUFFIXES = (".in_project.", ".out_project.")


def emit_enhanced_codec_section(writer: "gguf.GGUFWriter",
                                state: Dict[str, torch.Tensor],
                                dtype: str) -> int:
    fused: Dict[str, torch.Tensor] = {}
    handled = set()
    for gk, g in state.items():
        if not gk.endswith(".weight_g"):
            continue
        base = gk[: -len(".weight_g")]
        vk = base + ".weight_v"
        if vk not in state:
            continue
        g = g.float()
        v = state[vk].float()
        # PyTorch weight_norm on Conv1d normalizes over dims != 0.
        other_dims = tuple(range(1, v.ndim))
        norm = v.pow(2).sum(dim=other_dims, keepdim=True).clamp_min(1e-12).sqrt()
        fused[base + ".weight"] = (g / norm) * v
        handled.add(gk); handled.add(vk)

    n_written = 0
    for k, v in state.items():
        if k in handled:
            continue
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.enhanced_codec." + k, arr, dtype=dtype)
        n_written += 1
    for k, v in fused.items():
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.enhanced_codec." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# Tiktoken BPE  (IndexTTS-2.5, multilingual_zh_ja_yue_char_del.tiktoken)
# ---------------------------------------------------------------------------
# Upstream (indextts/utils/tokenizer.py:get_encoding) loads the tiktoken file
# as base64 mergeable_ranks and appends whisper-style special tokens with
# consecutive ids starting at len(ranks), in this exact order:
#   <|endoftext|>, <|startoftranscript|>, <|{lang}|> × 107,
#   <|{audio_event}|> × 11, <|{emotion}|> × 4, <|translate|>, <|transcribe|>,
#   <|startoflm|>, <|startofprev|>, <|nospeech|>, <|notimestamps|>,
#   <|SPECIAL_TOKEN_{i}|> × 30, TTS vocal tokens × 19, <|{speed}|> × 1501
# The lang list must mirror upstream LANGUAGES (tokenizer.py) EXACTLY — its
# insertion order defines the ids, and IndexTTS-2.5's lang_embedding was
# trained against those indices.

_TIKTOKEN_LANGUAGES = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca",
    "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms",
    "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
    "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
    "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
    "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
    "ba", "jw", "su", "yue", "minnan", "wuyu", "dialect", "zh/en", "en/zh",
    "common",
]

_TIKTOKEN_AUDIO_EVENTS = [
    "ASR", "AED", "SER", "Speech", "/Speech", "BGM", "/BGM", "Laughter",
    "/Laughter", "Applause", "/Applause",
]

_TIKTOKEN_EMOTIONS = ["HAPPY", "SAD", "ANGRY", "NEUTRAL"]

_TIKTOKEN_TTS_VOCAL = [
    "TTS/B", "TTS/O", "TTS/Q", "TTS/A", "TTS/CO", "TTS/CL", "TTS/H",
] + [f"TTS/SP{i:02d}" for i in range(1, 14)]

# Upstream whisper pat_str (tokenizer.py get_encoding) — must match exactly.
_TIKTOKEN_PAT = (r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def emit_tiktoken(writer: "gguf.GGUFWriter", tiktoken_path: str) -> None:
    """Emit the tiktoken mergeable ranks + specials as tokenizer.ggml.* KVs.

    The C++ runtime (indextts2_tokenizer.cpp) re-implements the whisper pat
    regex + byte-level BPE, so all it needs are the rank table (as utf-8
    strings) and the special-token ids derived below.
    """
    import base64

    ranks = {}
    rank_order: List[bytes] = []
    with open(tiktoken_path, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            token_b64, rank_str = line.split()
            token_bytes = base64.b64decode(token_b64)
            ranks[token_bytes] = int(rank_str)
            rank_order.append(token_bytes)
    n_vocab = len(ranks)

    specials: List[str] = ["<|endoftext|>", "<|startoftranscript|>"]
    specials += [f"<|{lang}|>" for lang in _TIKTOKEN_LANGUAGES[:99]]
    specials += [f"<|{e}|>" for e in _TIKTOKEN_AUDIO_EVENTS]
    specials += [f"<|{e}|>" for e in _TIKTOKEN_EMOTIONS]
    specials += ["<|translate|>", "<|transcribe|>", "<|startoflm|>",
                 "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]
    specials += [f"<|SPECIAL_TOKEN_{i}|>" for i in range(1, 31)]
    specials += [f"<|{t}|>" for t in _TIKTOKEN_TTS_VOCAL]
    specials += [f"<|{i * 0.02:.2f}|>" for i in range(1501)]

    # Emit token bytes as their original base64 strings (pure ASCII, so GGUF
    # strings round-trip losslessly); the C++ side decodes them. Display tokens
    # are decoded with replacement for logging/debug use only.
    tokens: List[str] = []
    for b in rank_order:
        tokens.append(b.decode("utf-8", errors="replace"))

    import numpy as np
    writer.add_array("indextts2.tokenizer.tokens_b64",
                     [base64.b64encode(b).decode("ascii") for b in rank_order])
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("indextts2.tokenizer.specials", specials)
    writer.add_uint32("indextts2.tokenizer.special_base", n_vocab)
    writer.add_uint32("indextts2.tokenizer.n_vocab", n_vocab + len(specials))
    writer.add_string("indextts2.tokenizer.pat", _TIKTOKEN_PAT)
    writer.add_string("indextts2.tokenizer.type", "tiktoken")
    writer.add_string("indextts2.tokenizer.filename",
                      os.path.basename(tiktoken_path))
    print(f"  [tiktoken] {n_vocab} mergeable ranks + {len(specials)} specials "
          f"({n_vocab + len(specials)} total)", file=sys.stderr)


# ---------------------------------------------------------------------------
# CAMPPlus  (from funasr/campplus/campplus_cn_common.bin)
# ---------------------------------------------------------------------------
# This is the same checkpoint used by CosyVoice3. The state_dict is a flat
# Python dict of torch tensors. We pack with a "indextts2.campplus." prefix
# so the C++ side can reuse `rapidspeech/src/arch/campplus.cpp` loaders.

def emit_campplus_section(writer: "gguf.GGUFWriter",
                          state: Dict[str, torch.Tensor], dtype: str) -> int:
    # Reuse the canonical rename map from convert_campplus_to_gguf.py — it
    # handles all the tdnnd / cam_layer / out_nonlinear quirks beyond simple
    # xvector→xv and nonlinear.batchnorm→nl.bn substitution. Output is the
    # head.* / xv.* convention that arch/campplus.cpp already loads (shared
    # with CosyVoice3). We only add the indextts2.campplus. prefix here.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "convert_campplus_to_gguf",
        os.path.join(os.path.dirname(__file__), "convert_campplus_to_gguf.py"))
    cp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp_mod)

    mapped = cp_mod.map_state_dict(state)
    n_written = 0
    for k, arr in mapped.items():
        add_tensor(writer, "indextts2.campplus." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# Static matrices (feat1.pt = spk_matrix, feat2.pt = emo_matrix)
# ---------------------------------------------------------------------------

def emit_static_matrices(writer: "gguf.GGUFWriter", spk_matrix: torch.Tensor,
                         emo_matrix: torch.Tensor) -> int:
    add_tensor(writer, "indextts2.spk_matrix",
               torch_to_numpy(spk_matrix), dtype="f32")
    add_tensor(writer, "indextts2.emo_matrix",
               torch_to_numpy(emo_matrix), dtype="f32")
    return 2


# ---------------------------------------------------------------------------
# w2v-bert stats (mean / std normalisation applied to layer-17 hidden states)
# ---------------------------------------------------------------------------

def emit_w2v_stats(writer: "gguf.GGUFWriter", stats_path: str) -> int:
    obj = torch.load(stats_path, map_location="cpu", weights_only=False)
    # IndexTTS-2 uses {'mean': tensor, 'var': tensor}. Earlier MaskGCT forks
    # used {'mean', 'std'}, and some others save plain tensors. Normalise.
    mean = std = None
    if isinstance(obj, dict):
        if "mean" in obj and "std" in obj:
            mean, std = obj["mean"], obj["std"]
        elif "mean" in obj and "var" in obj:
            mean = obj["mean"]
            std = torch.sqrt(obj["var"].float()).to(mean.dtype)
    elif torch.is_tensor(obj):
        mean = obj
        std = torch.ones_like(obj)
    if mean is None or std is None:
        raise RuntimeError(
            f"unexpected w2v stats layout: {type(obj)} keys="
            f"{list(obj.keys()) if isinstance(obj, dict) else None}")
    add_tensor(writer, "indextts2.w2v.mean", torch_to_numpy(mean), dtype="f32")
    add_tensor(writer, "indextts2.w2v.std",  torch_to_numpy(std),  dtype="f32")
    return 2


# ---------------------------------------------------------------------------
# W2V-BERT 2.0  (facebook/w2v-bert-2.0 — HF Wav2Vec2BertModel)
# ---------------------------------------------------------------------------
# Upstream IndexTTS-2 only reads hidden_states[17] (the 18th encoder layer's
# output) from this model, so we ship layers 0..17 + feature_projection only,
# trimming the GGUF by ~25 % of the W2V-BERT weights. The runtime
# `arch/w2v_bert.cpp` Conformer encoder mirrors the HF layout.
#
# State-dict layout (per layer):
#   encoder.layers.<L>.ffn1_layer_norm.{w,b}                  (1024,)
#   encoder.layers.<L>.ffn1.intermediate_dense.{w,b}          (4096,1024)
#   encoder.layers.<L>.ffn1.output_dense.{w,b}                (1024,4096)
#   encoder.layers.<L>.self_attn_layer_norm.{w,b}             (1024,)
#   encoder.layers.<L>.self_attn.linear_{q,k,v,out}.{w,b}     (1024,1024)
#   encoder.layers.<L>.self_attn.distance_embedding.weight    (73, 64)
#   encoder.layers.<L>.conv_module.layer_norm.{w,b}           (1024,)
#   encoder.layers.<L>.conv_module.pointwise_conv1.weight     (2048,1024,1)
#   encoder.layers.<L>.conv_module.depthwise_conv.weight      (1024,1,31)
#   encoder.layers.<L>.conv_module.depthwise_layer_norm.{w,b} (1024,)
#   encoder.layers.<L>.conv_module.pointwise_conv2.weight     (1024,1024,1)
#   encoder.layers.<L>.ffn2_layer_norm.{w,b}                  (1024,)
#   encoder.layers.<L>.ffn2.intermediate_dense.{w,b}          (4096,1024)
#   encoder.layers.<L>.ffn2.output_dense.{w,b}                (1024,4096)
#   encoder.layers.<L>.final_layer_norm.{w,b}                 (1024,)
# Module-level:
#   feature_projection.layer_norm.{w,b}                       (160,)
#   feature_projection.projection.{w,b}                       (1024,160)
# Total layers emitted: 18  (hidden_states[17] is the 18th layer's output).
W2V_BERT_LAYERS_NEEDED = 18

def emit_w2v_bert_section(writer: "gguf.GGUFWriter", w2v_dir: str,
                          dtype: str) -> int:
    """Emit W2V-BERT 2.0 layers 0..17 + feature_projection into
    `indextts2.w2v_bert.*`."""
    sd_path = os.path.join(w2v_dir, "model.safetensors")
    if not os.path.exists(sd_path):
        raise FileNotFoundError(
            f"w2v-bert model.safetensors not found at {sd_path}")
    state = load_safetensors(sd_path)

    def emit(name_src: str, name_dst: str, dt: str = dtype):
        if name_src not in state:
            raise KeyError(f"w2v-bert tensor missing: {name_src}")
        add_tensor(writer, "indextts2.w2v_bert." + name_dst,
                   torch_to_numpy(state[name_src]), dtype=dt)

    n_written = 0
    # feature_projection
    emit("feature_projection.layer_norm.weight", "fp.ln.weight", "f32")
    emit("feature_projection.layer_norm.bias",   "fp.ln.bias",   "f32")
    emit("feature_projection.projection.weight", "fp.proj.weight")
    emit("feature_projection.projection.bias",   "fp.proj.bias",  "f32")
    n_written += 4

    # 18 conformer layers
    for L in range(W2V_BERT_LAYERS_NEEDED):
        src = f"encoder.layers.{L}."
        dst = f"layers.{L}."

        # FFN1 (Macaron 1/2 residual)
        emit(src + "ffn1_layer_norm.weight",        dst + "ffn1_ln.weight", "f32")
        emit(src + "ffn1_layer_norm.bias",          dst + "ffn1_ln.bias",   "f32")
        emit(src + "ffn1.intermediate_dense.weight", dst + "ffn1.fc1.weight")
        emit(src + "ffn1.intermediate_dense.bias",   dst + "ffn1.fc1.bias", "f32")
        emit(src + "ffn1.output_dense.weight",       dst + "ffn1.fc2.weight")
        emit(src + "ffn1.output_dense.bias",         dst + "ffn1.fc2.bias", "f32")
        n_written += 6

        # Self-attention (relative-key with distance_embedding[73, head_dim])
        emit(src + "self_attn_layer_norm.weight", dst + "attn_ln.weight", "f32")
        emit(src + "self_attn_layer_norm.bias",   dst + "attn_ln.bias",   "f32")
        emit(src + "self_attn.linear_q.weight",   dst + "attn.q.weight")
        emit(src + "self_attn.linear_q.bias",     dst + "attn.q.bias",   "f32")
        emit(src + "self_attn.linear_k.weight",   dst + "attn.k.weight")
        emit(src + "self_attn.linear_k.bias",     dst + "attn.k.bias",   "f32")
        emit(src + "self_attn.linear_v.weight",   dst + "attn.v.weight")
        emit(src + "self_attn.linear_v.bias",     dst + "attn.v.bias",   "f32")
        emit(src + "self_attn.linear_out.weight", dst + "attn.o.weight")
        emit(src + "self_attn.linear_out.bias",   dst + "attn.o.bias",   "f32")
        # distance_embedding is small (73 × 64 = 4672 floats); keep f32.
        emit(src + "self_attn.distance_embedding.weight",
             dst + "attn.dist_emb.weight", "f32")
        n_written += 11

        # Conv module (pre-LN, pointwise-1, GLU, depthwise k=31 + LN + SiLU,
        # pointwise-2). depthwise_conv: [1024, 1, 31]; pointwise_conv*: [Out, In, 1].
        emit(src + "conv_module.layer_norm.weight",
             dst + "conv.ln.weight", "f32")
        emit(src + "conv_module.layer_norm.bias",
             dst + "conv.ln.bias",   "f32")
        emit(src + "conv_module.pointwise_conv1.weight",
             dst + "conv.pw1.weight")
        emit(src + "conv_module.depthwise_conv.weight",
             dst + "conv.dw.weight")
        emit(src + "conv_module.depthwise_layer_norm.weight",
             dst + "conv.dw_ln.weight", "f32")
        emit(src + "conv_module.depthwise_layer_norm.bias",
             dst + "conv.dw_ln.bias",   "f32")
        emit(src + "conv_module.pointwise_conv2.weight",
             dst + "conv.pw2.weight")
        n_written += 7

        # FFN2 (Macaron 1/2 residual)
        emit(src + "ffn2_layer_norm.weight",        dst + "ffn2_ln.weight", "f32")
        emit(src + "ffn2_layer_norm.bias",          dst + "ffn2_ln.bias",   "f32")
        emit(src + "ffn2.intermediate_dense.weight", dst + "ffn2.fc1.weight")
        emit(src + "ffn2.intermediate_dense.bias",   dst + "ffn2.fc1.bias", "f32")
        emit(src + "ffn2.output_dense.weight",       dst + "ffn2.fc2.weight")
        emit(src + "ffn2.output_dense.bias",         dst + "ffn2.fc2.bias", "f32")
        n_written += 6

        # Final per-block LayerNorm.
        emit(src + "final_layer_norm.weight", dst + "final_ln.weight", "f32")
        emit(src + "final_layer_norm.bias",   dst + "final_ln.bias",   "f32")
        n_written += 2

    return n_written


# ---------------------------------------------------------------------------
# BPE model
# ---------------------------------------------------------------------------

def emit_bpe(writer: "gguf.GGUFWriter", bpe_path: str) -> None:
    """Emit SentencePiece-unigram vocab + scores as tokenizer.ggml.* KVs so the
    C++ Viterbi tokenizer can decode without a SentencePiece library link."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.Load(bpe_path)
    vocab_size = sp.GetPieceSize()
    tokens: List[str] = []
    scores: List[float] = []
    for i in range(vocab_size):
        tokens.append(sp.IdToPiece(i))
        scores.append(float(sp.GetScore(i)))
    writer.add_array("tokenizer.ggml.tokens", tokens)
    # GGUFWriter.add_array auto-detects float arrays; force float32 via list.
    import numpy as np
    writer.add_array("tokenizer.ggml.scores",
                     np.asarray(scores, dtype=np.float32).tolist())
    writer.add_string("indextts2.bpe.model_filename", os.path.basename(bpe_path))
    print(f"  [bpe] tokenizer.ggml.tokens × {vocab_size} pieces "
          f"({sum(len(t) for t in tokens)} bytes total)", file=sys.stderr)


# ---------------------------------------------------------------------------
# BigVGAN-v2  (from bigvgan_v2_22khz_80band_256x/bigvgan_generator.pt)
# ---------------------------------------------------------------------------
# State-dict structure (BigVGAN class in nvidia/bigvgan_v2):
#   conv_pre.{weight,bias}      Conv1d(80 → 1536, K=7)
#   ups.<i>.0.{weight,bias}     ConvTranspose1d (6 stages, [4,4,2,2,2,2])
#   resblocks.<i>.convs1.<j>.{weight,bias}   Conv1d K∈{3,7,11}, dilation 1/3/5
#   resblocks.<i>.convs2.<j>.{weight,bias}   Conv1d K∈{3,7,11}, dilation 1
#   resblocks.<i>.activations.<j>.act.{alpha,beta}    snakebeta α, β
#   activation_post.act.{alpha,beta}
#   conv_post.{weight,bias}     Conv1d(C → 1, K=7, no bias)
# Weight-norm has been removed (`bigvgan.remove_weight_norm()` in infer_v2).

def emit_bigvgan_section(writer: "gguf.GGUFWriter",
                         state: Dict[str, torch.Tensor], dtype: str) -> int:
    # BigVGAN-v2 checkpoint still has weight_norm split (`weight_g` + `weight_v`).
    # Upstream `infer_v2.py` calls `bigvgan.remove_weight_norm()` before inference;
    # do the same fusion here so the runtime only sees plain `weight`.
    #
    # PyTorch weight_norm reparameterization (dim=0):
    #   w = g * v / ||v||_along_other_dims_per_dim0
    # Works for both Conv1d (Cout=dim0) and ConvTranspose1d (Cin=dim0).
    fused: Dict[str, torch.Tensor] = {}
    g_keys = {k for k in state if k.endswith(".weight_g")}
    handled = set()
    for gk in g_keys:
        base = gk[: -len(".weight_g")]
        vk = base + ".weight_v"
        if vk not in state:
            continue
        g = state[gk].float()
        v = state[vk].float()
        # Norm of v along all dims except 0, broadcast back via g's shape.
        other_dims = tuple(range(1, v.ndim))
        norm = v.pow(2).sum(dim=other_dims, keepdim=True).clamp_min(1e-12).sqrt()
        fused[base + ".weight"] = (g / norm) * v
        handled.add(gk); handled.add(vk)

    n_written = 0
    for k, v in state.items():
        if k in handled:
            continue
        if "running_mean" in k or "running_var" in k or "num_batches" in k:
            continue
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.bigvgan." + k, arr, dtype=dtype)
        n_written += 1
    for k, v in fused.items():
        arr = torch_to_numpy(v)
        add_tensor(writer, "indextts2.bigvgan." + k, arr, dtype=dtype)
        n_written += 1
    return n_written


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_pt(path: str) -> Dict[str, torch.Tensor]:
    print(f"  loading {path}", file=sys.stderr)
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    except Exception as e:
        # Some checkpoints contain non-tensor objects → fall back.
        print(f"  weights_only=True failed ({e}); retrying", file=sys.stderr)
        obj = torch.load(path, map_location="cpu", weights_only=False)
    # Unwrap common containers.
    if isinstance(obj, dict):
        for k in ("model", "state_dict", "module", "net_g", "generator"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    if not isinstance(obj, dict):
        raise RuntimeError(f"{path} does not contain a state_dict")
    return obj


def load_safetensors(path: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    print(f"  loading {path}", file=sys.stderr)
    return load_file(path)


# ---------------------------------------------------------------------------
# Version detection
# ---------------------------------------------------------------------------

def detect_version(indextts2_dir: str, override: Optional[str]) -> str:
    """Return "2.0" or "2.5" for the checkpoint dir."""
    if override:
        if override not in ("2.0", "2.5"):
            raise ValueError(f"--version must be 2.0 or 2.5, got {override}")
        return override
    cfg_path = os.path.join(indextts2_dir, "config.yaml")
    if os.path.exists(cfg_path):
        try:
            import yaml
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            ver = str(cfg.get("version", "")).strip()
            if ver == "2.5":
                return "2.5"
            if ver == "2.0" or ver.startswith("2"):
                return "2.0"
        except Exception as e:
            print(f"  [warn] config.yaml parse failed ({e})", file=sys.stderr)
    # Fall back to checkpoint fingerprints.
    if os.path.exists(os.path.join(indextts2_dir, "codec.pth")):
        return "2.5"
    return "2.0"


def write_main_gguf(args):
    version = detect_version(args.indextts2_dir, args.version)
    out_path = os.path.join(args.output_dir, "indextts2.gguf")
    writer = gguf.GGUFWriter(out_path, "indextts2")
    writer.add_string("general.name", f"IndexTTS-{version}")
    writer.add_string("general.version", version)

    # --- hparams (mirrors config.yaml; values populated from the file) ---
    import yaml
    cfg_path = os.path.join(args.indextts2_dir, "config.yaml")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    gpt_cfg = cfg.get("gpt", {}) or {}
    s2mel_cfg = cfg.get("s2mel", {}) or {}
    sc_cfg = cfg.get("semantic_codec", {}) or {}
    sp_cfg = (s2mel_cfg.get("preprocess_params", {}) or {})
    spec_cfg = (sp_cfg.get("spect_params", {}) or {})

    def cfg_get(node, key, dflt):
        return node.get(key, dflt)

    writer.add_uint32("indextts2.gpt.n_layer", cfg_get(gpt_cfg, "layers", 24))
    writer.add_uint32("indextts2.gpt.n_embd",  cfg_get(gpt_cfg, "model_dim", 1280))
    writer.add_uint32("indextts2.gpt.n_head",  cfg_get(gpt_cfg, "heads", 20))
    writer.add_uint32("indextts2.gpt.max_text_tokens", cfg_get(gpt_cfg, "max_text_tokens", 600))
    writer.add_uint32("indextts2.gpt.max_mel_tokens",  cfg_get(gpt_cfg, "max_mel_tokens", 1815))
    writer.add_uint32("indextts2.gpt.text_vocab", cfg_get(gpt_cfg, "number_text_tokens", 12000))
    writer.add_uint32("indextts2.gpt.mel_codes",  cfg_get(gpt_cfg, "number_mel_codes", 8194))
    writer.add_uint32("indextts2.gpt.start_mel",  cfg_get(gpt_cfg, "start_mel_token", 8192))
    writer.add_uint32("indextts2.gpt.stop_mel",   cfg_get(gpt_cfg, "stop_mel_token", 8193))
    writer.add_uint32("indextts2.gpt.start_text", cfg_get(gpt_cfg, "start_text_token", 0))
    writer.add_uint32("indextts2.gpt.stop_text",  cfg_get(gpt_cfg, "stop_text_token", 1))
    # 2.5 lang_embedding rows: 107 languages + 1 pad; unknown lang → "common".
    writer.add_uint32("indextts2.gpt.lang_vocab", 108)
    writer.add_uint32("indextts2.gpt.lang_fallback", 106)

    cond_mod = gpt_cfg.get("condition_module", {}) or {}
    emo_mod = gpt_cfg.get("emo_condition_module", {}) or {}
    writer.add_uint32("indextts2.gpt.cond_blocks", cfg_get(cond_mod, "num_blocks", 6))
    writer.add_uint32("indextts2.gpt.cond_heads",  cfg_get(cond_mod, "attention_heads", 8))
    writer.add_uint32("indextts2.gpt.cond_dim",    cfg_get(cond_mod, "output_size", 512))
    writer.add_uint32("indextts2.gpt.cond_ff",     cfg_get(cond_mod, "linear_units", 2048))
    writer.add_uint32("indextts2.gpt.emo_blocks", cfg_get(emo_mod, "num_blocks", 4))
    writer.add_uint32("indextts2.gpt.emo_heads",  cfg_get(emo_mod, "attention_heads", 4))
    writer.add_uint32("indextts2.gpt.emo_ff",     cfg_get(emo_mod, "linear_units", 1024))
    writer.add_uint32("indextts2.gpt.emo_dim",    cfg_get(emo_mod, "output_size", 512))
    writer.add_uint32("indextts2.gpt.cond_latents", 32)

    writer.add_uint32("indextts2.s2mel.sr",     cfg_get(sp_cfg, "sr", 22050))
    writer.add_uint32("indextts2.s2mel.n_fft",  cfg_get(spec_cfg, "n_fft", 1024))
    writer.add_uint32("indextts2.s2mel.hop",    cfg_get(spec_cfg, "hop_length", 256))
    writer.add_uint32("indextts2.s2mel.win",    cfg_get(spec_cfg, "win_length", 1024))
    writer.add_uint32("indextts2.s2mel.n_mels", cfg_get(spec_cfg, "n_mels", 80))
    dit_cfg = s2mel_cfg.get("DiT", {}) or {}
    wn_cfg = s2mel_cfg.get("wavenet", {}) or {}
    lr_cfg = s2mel_cfg.get("length_regulator", {}) or {}
    st_cfg = s2mel_cfg.get("style_encoder", {}) or {}
    writer.add_uint32("indextts2.s2mel.dit_depth",  cfg_get(dit_cfg, "depth", 13))
    writer.add_uint32("indextts2.s2mel.dit_hidden", cfg_get(dit_cfg, "hidden_dim", 512))
    writer.add_uint32("indextts2.s2mel.dit_heads",  cfg_get(dit_cfg, "num_heads", 8))
    writer.add_uint32("indextts2.s2mel.wavenet_layers", cfg_get(wn_cfg, "num_layers", 8))
    writer.add_uint32("indextts2.s2mel.wavenet_kernel", cfg_get(wn_cfg, "kernel_size", 5))
    writer.add_uint32("indextts2.s2mel.lr_channels",    cfg_get(lr_cfg, "channels", 512))
    writer.add_uint32("indextts2.s2mel.lr_in_channels", cfg_get(lr_cfg, "in_channels", 1024))
    writer.add_uint32("indextts2.s2mel.style_dim",      cfg_get(st_cfg, "dim", 192))

    writer.add_uint32("indextts2.semantic_codec.vocab",        cfg_get(sc_cfg, "codebook_size", 8192))
    writer.add_uint32("indextts2.semantic_codec.hidden",       cfg_get(sc_cfg, "hidden_size", 1024))
    writer.add_uint32("indextts2.semantic_codec.codebook_dim", cfg_get(sc_cfg, "codebook_dim", 8))
    writer.add_uint32("indextts2.semantic_codec.codebook_size", cfg_get(sc_cfg, "codebook_size", 8192))
    writer.add_uint32("indextts2.semantic_codec.vocos_dim",     cfg_get(sc_cfg, "vocos_dim", 384))
    writer.add_uint32("indextts2.semantic_codec.intermediate",  cfg_get(sc_cfg, "vocos_intermediate_dim", 2048))
    writer.add_uint32("indextts2.semantic_codec.num_layers",    cfg_get(sc_cfg, "vocos_num_layers", 12))

    # W2V-BERT 2.0 — we only ship layers 0..17 (need hidden_states[17]).
    writer.add_uint32("indextts2.w2v_bert.n_layers", W2V_BERT_LAYERS_NEEDED)
    writer.add_uint32("indextts2.w2v_bert.hidden", 1024)
    writer.add_uint32("indextts2.w2v_bert.n_heads", 16)
    writer.add_uint32("indextts2.w2v_bert.head_dim", 64)
    writer.add_uint32("indextts2.w2v_bert.intermediate", 4096)
    writer.add_uint32("indextts2.w2v_bert.conv_kernel", 31)
    writer.add_uint32("indextts2.w2v_bert.left_max_pos", 64)
    writer.add_uint32("indextts2.w2v_bert.right_max_pos", 8)
    writer.add_uint32("indextts2.w2v_bert.fp_input_dim", 160)

    writer.add_array("indextts2.emo_num", [3, 17, 2, 8, 4, 5, 10, 24])

    # --- tensors ---
    gpt_pth = os.path.join(args.indextts2_dir, "gpt.pth")
    if os.path.exists(gpt_pth):
        print("[gpt] loading gpt.pth", file=sys.stderr)
        gpt_state = load_pt(gpt_pth)
        n = emit_gpt_section(writer, gpt_state, args.dtype)
        print(f"  wrote {n} gpt tensors", file=sys.stderr)
    else:
        print(f"[gpt] SKIP — {gpt_pth} not present (loader will tolerate zero "
              f"GPT tensors but AR forward will be a no-op)", file=sys.stderr)

    print("[s2mel] loading s2mel.pth", file=sys.stderr)
    s2mel_state = load_pt(os.path.join(args.indextts2_dir, "s2mel.pth"))
    n = emit_s2mel_section(writer, s2mel_state, args.dtype)
    print(f"  wrote {n} s2mel tensors", file=sys.stderr)

    print("[semantic_codec] loading codec", file=sys.stderr)
    if version == "2.5":
        codec_state = load_pt(os.path.join(args.indextts2_dir, "codec.pth"))
        if "model" in codec_state and isinstance(codec_state["model"], dict):
            codec_state = codec_state["model"]
        n = emit_enhanced_codec_section(writer, codec_state, args.dtype)
        print(f"  wrote {n} enhanced_codec tensors", file=sys.stderr)
    else:
        sc_state = load_safetensors(os.path.join(
            args.maskgct_dir, "semantic_codec", "model.safetensors"))
        n = emit_semantic_codec_section(writer, sc_state, args.dtype)
        print(f"  wrote {n} semantic_codec tensors", file=sys.stderr)

    print("[campplus] loading CAMPPlus", file=sys.stderr)
    cp_state = load_pt(args.campplus_bin)
    n = emit_campplus_section(writer, cp_state, args.dtype)
    print(f"  wrote {n} campplus tensors", file=sys.stderr)

    print("[static] loading spk/emo matrices + w2v stats", file=sys.stderr)
    spk_matrix = torch.load(os.path.join(args.indextts2_dir, "feat1.pt"),
                            map_location="cpu", weights_only=False)
    emo_matrix = torch.load(os.path.join(args.indextts2_dir, "feat2.pt"),
                            map_location="cpu", weights_only=False)
    if not torch.is_tensor(spk_matrix):
        # feat*.pt may be lists of tensors per group — concatenate.
        if isinstance(spk_matrix, (list, tuple)):
            spk_matrix = torch.cat([t for t in spk_matrix], dim=0)
    if not torch.is_tensor(emo_matrix):
        if isinstance(emo_matrix, (list, tuple)):
            emo_matrix = torch.cat([t for t in emo_matrix], dim=0)
    emit_static_matrices(writer, spk_matrix, emo_matrix)
    emit_w2v_stats(writer, os.path.join(args.indextts2_dir,
                                         "wav2vec2bert_stats.pt"))

    print("[w2v-bert] loading w2v-bert-2.0 (first 18 conformer layers)",
          file=sys.stderr)
    n = emit_w2v_bert_section(writer, args.w2v_bert_dir, args.dtype)
    print(f"  wrote {n} w2v_bert tensors", file=sys.stderr)

    if version == "2.5":
        emit_tiktoken(writer, os.path.join(
            args.indextts2_dir, "multilingual_zh_ja_yue_char_del.tiktoken"))
    else:
        emit_bpe(writer, os.path.join(args.indextts2_dir, "bpe.model"))

    print(f"[write] {out_path}", file=sys.stderr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"  done", file=sys.stderr)


def write_bigvgan_gguf(args):
    out_path = os.path.join(args.output_dir, "indextts2-bigvgan.gguf")
    writer = gguf.GGUFWriter(out_path, "indextts2-bigvgan")
    writer.add_string("general.name", "BigVGAN-v2 22kHz 80band 256x")

    # BigVGAN-v2 hparams (from config.json)
    writer.add_uint32("indextts2.bigvgan.sr", 22050)
    writer.add_uint32("indextts2.bigvgan.n_mels", 80)
    writer.add_uint32("indextts2.bigvgan.initial_channel", 1536)
    writer.add_array("indextts2.bigvgan.upsample_rates",        [4, 4, 2, 2, 2, 2])
    writer.add_array("indextts2.bigvgan.upsample_kernel_sizes", [8, 8, 4, 4, 4, 4])
    writer.add_array("indextts2.bigvgan.resblock_kernel_sizes", [3, 7, 11])
    writer.add_array("indextts2.bigvgan.resblock_dilations",
                     [1, 3, 5, 1, 3, 5, 1, 3, 5])
    writer.add_string("indextts2.bigvgan.activation", "snakebeta")
    writer.add_uint32("indextts2.bigvgan.snake_logscale", 1)
    writer.add_uint32("indextts2.bigvgan.use_tanh_at_final", 0)
    writer.add_uint32("indextts2.bigvgan.use_bias_at_final",  0)

    bv_state = load_pt(os.path.join(args.bigvgan_dir, "bigvgan_generator.pt"))
    n = emit_bigvgan_section(writer, bv_state, args.dtype)
    print(f"  wrote {n} bigvgan tensors", file=sys.stderr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[write] {out_path}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indextts2-dir", required=True,
                   help="IndexTeam/IndexTTS-2 download dir")
    p.add_argument("--bigvgan-dir", required=True,
                   help="nvidia/bigvgan_v2_22khz_80band_256x dir")
    p.add_argument("--maskgct-dir", default=None,
                   help="amphion/MaskGCT (semantic_codec/) dir — 2.0 only")
    p.add_argument("--campplus-bin", required=True,
                   help="funasr/campplus/campplus_cn_common.bin")
    p.add_argument("--w2v-bert-dir", required=True,
                   help="facebook/w2v-bert-2.0 dir (model.safetensors + config.json)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dtype", default="f16", choices=("f16", "f32"))
    p.add_argument("--version", default=None, choices=("2.0", "2.5"),
                   help="checkpoint version (auto-detected from config.yaml / "
                        "codec.pth when omitted)")
    p.add_argument("--bigvgan-only", action="store_true")
    p.add_argument("--main-only", action="store_true")
    args = p.parse_args()

    version = detect_version(args.indextts2_dir, args.version)
    if version == "2.0" and not args.maskgct_dir and not args.bigvgan_only:
        p.error("--maskgct-dir is required for IndexTTS-2.0")

    os.makedirs(args.output_dir, exist_ok=True)
    if not args.bigvgan_only:
        write_main_gguf(args)
    if not args.main_only:
        write_bigvgan_gguf(args)


if __name__ == "__main__":
    main()
