#!/usr/bin/env python3
"""Convert CosyVoice3-0.5B-2512 (LLM + Flow + HiFT) to a single unified GGUF.

Outputs ``cosyvoice3-unified-f16.gguf`` consumed by RapidSpeech's
``CosyVoice3Model`` (general.architecture = "cosyvoice3"). Successor to
``convert_cosyvoice3_llm_to_gguf.py`` (LLM-only).

Inputs (one of):
  --input REPO_OR_DIR   HuggingFace repo id (e.g. ``FunAudioLLM/Fun-CosyVoice3-0.5B-2512``)
                        or a local snapshot directory containing
                        ``llm.pt`` + ``flow.pt`` + ``hift.pt`` +
                        ``CosyVoice-BlankEN/{config.json,vocab.json,merges.txt}``.

Tensor naming
-------------
LLM (llama-style, llama.cpp-compatible; consumed by
``llm_model.cpp:map_tensors_qwen2``):
  token_embd.weight                       F16
  output_norm.weight                      F32
  output.weight                           F16
  blk.K.attn_{norm,q,k,v,output}.{weight,bias}
  blk.K.ffn_{norm,gate,up,down}.weight
  cosyvoice3.speech_embd.weight           F16
  cosyvoice3.speech_lm_head.weight        F16

Flow (raw PyTorch names under ``flow.`` prefix; consumed by
``cosyvoice3_flow.cpp``):
  flow.input_embedding.weight             F16   (codebook=6561, mel_dim=80)
  flow.spk_embed_affine_layer.{weight,bias}
  flow.pre_lookahead_layer.conv{1,2}.{weight,bias}
  flow.decoder.estimator.time_embed.time_mlp.{0,2}.{weight,bias}
  flow.decoder.estimator.input_embed.proj.{weight,bias}
  flow.decoder.estimator.input_embed.conv_pos_embed.conv{1,2}.0.{weight,bias}
  flow.decoder.estimator.rotary_embed.inv_freq
  flow.decoder.estimator.transformer_blocks.K.{...}
  flow.decoder.estimator.norm_out.linear.{weight,bias}
  flow.decoder.estimator.proj_out.{weight,bias}

HiFT (raw PyTorch names under ``hift.`` prefix; weight-norm parametrizations
folded; consumed by ``cosyvoice3_hift.cpp``):
  hift.conv_pre.{weight,bias}             F16/F32
  hift.conv_post.{weight,bias}
  hift.ups.{0,1,2}.{weight,bias}
  hift.resblocks.{0..8}.convs{1,2}.{0,1,2}.{weight,bias}
  hift.resblocks.{0..8}.activations{1,2}.{0,1,2}.alpha
  hift.source_downs.{0,1,2}.{weight,bias}
  hift.source_resblocks.{0,1,2}.convs{1,2}.{0,1,2}.{weight,bias}
  hift.source_resblocks.{0,1,2}.activations{1,2}.{0,1,2}.alpha
  hift.f0_predictor.condnet.{0,2,4,6,8}.{weight,bias}
  hift.f0_predictor.classifier.{weight,bias}
  hift.m_source.l_linear.{weight,bias}

Hparams
-------
  cosyvoice3.llm.{n_layers, d_model, n_heads, n_kv_heads, head_dim, ff_dim,
                  rope_theta, rms_norm_eps, vocab_size, max_pos,
                  speech_vocab_size, speech_token_codebook}
  cosyvoice3.flow.{depth, dim, n_heads, head_dim, ff_dim, mel_dim,
                   token_mel_ratio, pre_lookahead_len, inference_cfg_rate,
                   spk_emb_dim}
  cosyvoice3.hift.{sample_rate, upsample_rates, num_kernels, nb_harmonics,
                   nsf_alpha, nsf_sigma, nsf_voiced_threshold,
                   lrelu_slope, audio_limit, n_fft, hop_len,
                   conv_pre_kernel, conv_post_kernel}

Default voice tuple is currently NOT baked; runtime callers must supply a
reference wav via ``--ref`` until the optional ``--ref-wav`` bake path lands
(needs onnxruntime + the two encoder ONNXs).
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
# LLM tensor naming (unchanged from convert_cosyvoice3_llm_to_gguf.py)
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


def is_norm_or_bias_or_alpha(name: str) -> bool:
    """1-D tensors (bias, layernorm weight, snake alpha, etc.) stay F32."""
    return (
        ".bias" in name
        or "_norm" in name
        or "norm." in name
        or name.endswith(".alpha")
        or ".activations" in name
        or "rotary_embed.inv_freq" in name
    )


# ---------------------------------------------------------------------------
# Weight-norm fold (HiFT-side)
# ---------------------------------------------------------------------------
#
# PyTorch ``nn.utils.parametrizations.weight_norm`` stores two tensors per
# parametrised weight:
#   ``parametrizations.weight.original0`` (``g`` — magnitude, shape [out,1,...])
#   ``parametrizations.weight.original1`` (``v`` — direction, original shape)
# We materialize ``w = g * (v / ||v||_dim=0)`` where the norm is over every
# dim except dim 0 (the default ``dim=0`` of weight_norm).

def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    other_dims = [d for d in range(v.ndim) if d != 0]
    vnorm = v.norm(p=2, dim=other_dims, keepdim=True)
    return g * (v / vnorm)


# ---------------------------------------------------------------------------
# LLM conversion (slightly trimmed from convert_cosyvoice3_llm_to_gguf.py)
# ---------------------------------------------------------------------------

def emit_llm(writer, base, sd_llm, write):
    """Emit LLM tensors + cosyvoice3.llm.* hparams + tokenizer."""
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
    speech_vocab = int(sd_llm["llm_decoder.weight"].shape[0])
    speech_codebook = 6561

    print(f"  LLM Qwen2: layers={n_layers} d={d_model} heads={n_heads} "
          f"kv={n_kv_heads} hd={head_dim} ff={ff_dim} "
          f"vocab={text_vocab} speech_vocab={speech_vocab} "
          f"rope_theta={rope_theta:g} rms_eps={rms_eps:g}",
          file=sys.stderr)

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

    skipped = []
    for hf_name in sorted(k for k in sd_llm if k.startswith("llm.")):
        gguf_name = remap_llm(hf_name)
        if gguf_name is None:
            skipped.append(hf_name)
            continue
        force_f32 = ("norm" in gguf_name) or gguf_name.endswith(".bias")
        write(gguf_name, sd_llm[hf_name], force_f32=force_f32)

    if skipped:
        print(f"  WARN: {len(skipped)} unmapped llm.* tensors "
              f"(showing up to 8):", file=sys.stderr)
        for k in skipped[:8]:
            print(f"    - {k}", file=sys.stderr)

    write("cosyvoice3.speech_embd.weight",   sd_llm["speech_embedding.weight"])
    write("cosyvoice3.speech_lm_head.weight", sd_llm["llm_decoder.weight"])


# ---------------------------------------------------------------------------
# Flow conversion
# ---------------------------------------------------------------------------

def emit_flow(writer, sd_flow, write):
    """Emit Flow tensors (with ``flow.`` prefix) + cosyvoice3.flow.* hparams."""
    # Derive hparams from tensor shapes so they stay correct if the upstream
    # model is retrained at a different size.
    block_keys = [k for k in sd_flow
                  if k.startswith("decoder.estimator.transformer_blocks.")]
    depth = 1 + max(int(k.split(".")[3]) for k in block_keys)
    dim = sd_flow[
        "decoder.estimator.transformer_blocks.0.attn.to_q.weight"
    ].shape[0]
    ff_dim = sd_flow[
        "decoder.estimator.transformer_blocks.0.ff.ff.0.0.weight"
    ].shape[0]
    mel_dim = sd_flow["decoder.estimator.proj_out.weight"].shape[0]
    spk_dim_in = sd_flow["spk_embed_affine_layer.weight"].shape[1]

    # The remaining flow hparams aren't recoverable from tensor shapes; pin
    # them to upstream CosyVoice3-0.5B values. n_heads and head_dim are tied:
    # n_heads=16, head_dim=64, dim=1024 for the 0.5B model.
    n_heads = 16
    head_dim = dim // n_heads
    pre_lookahead_len = 3
    token_mel_ratio = 2
    inference_cfg_rate = 0.7

    print(f"  Flow DiT: depth={depth} dim={dim} ff={ff_dim} "
          f"mel_dim={mel_dim} n_heads={n_heads} head_dim={head_dim} "
          f"spk_in={spk_dim_in} cfg_rate={inference_cfg_rate}",
          file=sys.stderr)

    writer.add_uint32("cosyvoice3.flow.depth", depth)
    writer.add_uint32("cosyvoice3.flow.dim", dim)
    writer.add_uint32("cosyvoice3.flow.n_heads", n_heads)
    writer.add_uint32("cosyvoice3.flow.head_dim", head_dim)
    writer.add_uint32("cosyvoice3.flow.ff_dim", ff_dim)
    writer.add_uint32("cosyvoice3.flow.mel_dim", mel_dim)
    writer.add_uint32("cosyvoice3.flow.spk_emb_dim", spk_dim_in)
    writer.add_uint32("cosyvoice3.flow.pre_lookahead_len", pre_lookahead_len)
    writer.add_uint32("cosyvoice3.flow.token_mel_ratio", token_mel_ratio)
    writer.add_float32("cosyvoice3.flow.inference_cfg_rate",
                       inference_cfg_rate)

    for k in sorted(sd_flow):
        out_name = f"flow.{k}"
        write(out_name, sd_flow[k], force_f32=is_norm_or_bias_or_alpha(k))


# ---------------------------------------------------------------------------
# HiFT conversion (folds weight_norm parametrisations)
# ---------------------------------------------------------------------------

def emit_hift(writer, sd_hift, write):
    """Emit HiFT tensors (with ``hift.`` prefix) + cosyvoice3.hift.* hparams.

    Folds ``parametrizations.weight.original{0,1}`` pairs into a single
    ``.weight`` tensor matching the PyTorch ``Conv1d`` semantics.
    """
    # Upsample tower channel widths drive the rates; derive from ups.K.weight
    # shapes (kernel = stride*2 for the standard NSF-HiFiGAN recipe).
    upsample_rates = []
    for i in range(99):
        kkey = f"ups.{i}.parametrizations.weight.original1"
        if kkey not in sd_hift:
            break
        # ups.K.weight is a ConvTranspose1d with shape [in_ch, out_ch, k].
        # The upsample rate equals stride = k // 2 in the upstream impl.
        kernel = sd_hift[kkey].shape[-1]
        upsample_rates.append(kernel // 2)
    assert len(upsample_rates) == 3, (
        f"expected 3 upsample stages, got {len(upsample_rates)}: "
        f"{upsample_rates}")
    num_kernels = 3  # 3 resblocks per upsample stage (HiFiGAN convention)
    # Sanity check: total resblocks == num_kernels * len(upsample_rates).
    n_resblocks = sum(
        1 for k in sd_hift
        if re.fullmatch(r"resblocks\.\d+\.convs1\.0\.bias", k))
    assert n_resblocks == num_kernels * len(upsample_rates), (
        f"resblock count {n_resblocks} != {num_kernels} * "
        f"{len(upsample_rates)}")

    sample_rate = 24000
    nb_harmonics = 8
    nsf_alpha = 0.1
    nsf_sigma = 0.003
    nsf_voiced_threshold = 10
    lrelu_slope = 0.1
    audio_limit = 0.99
    n_fft = 16
    hop_len = 4
    conv_pre_kernel = sd_hift[
        "conv_pre.parametrizations.weight.original1"].shape[-1]
    conv_post_kernel = sd_hift[
        "conv_post.parametrizations.weight.original1"].shape[-1]

    print(f"  HiFT: upsample_rates={upsample_rates} num_kernels={num_kernels} "
          f"sr={sample_rate} n_fft={n_fft} hop={hop_len} "
          f"conv_pre_k={conv_pre_kernel} conv_post_k={conv_post_kernel}",
          file=sys.stderr)

    writer.add_uint32("cosyvoice3.hift.sample_rate", sample_rate)
    writer.add_array("cosyvoice3.hift.upsample_rates", upsample_rates)
    writer.add_uint32("cosyvoice3.hift.num_kernels", num_kernels)
    writer.add_uint32("cosyvoice3.hift.nb_harmonics", nb_harmonics)
    writer.add_float32("cosyvoice3.hift.nsf_alpha", nsf_alpha)
    writer.add_float32("cosyvoice3.hift.nsf_sigma", nsf_sigma)
    writer.add_uint32("cosyvoice3.hift.nsf_voiced_threshold",
                      nsf_voiced_threshold)
    writer.add_float32("cosyvoice3.hift.lrelu_slope", lrelu_slope)
    writer.add_float32("cosyvoice3.hift.audio_limit", audio_limit)
    writer.add_uint32("cosyvoice3.hift.n_fft", n_fft)
    writer.add_uint32("cosyvoice3.hift.hop_len", hop_len)
    writer.add_uint32("cosyvoice3.hift.conv_pre_kernel", int(conv_pre_kernel))
    writer.add_uint32("cosyvoice3.hift.conv_post_kernel", int(conv_post_kernel))

    # Fold weight_norm parametrisations and collect a flat name -> tensor dict.
    folded = {}
    parametrized_prefixes = set()
    for k in sd_hift:
        if "parametrizations.weight.original0" in k:
            prefix = k.replace(".parametrizations.weight.original0", "")
            parametrized_prefixes.add(prefix)
    for prefix in parametrized_prefixes:
        g = sd_hift[f"{prefix}.parametrizations.weight.original0"]
        v = sd_hift[f"{prefix}.parametrizations.weight.original1"]
        folded[f"{prefix}.weight"] = fold_weight_norm(g, v)

    for k in sd_hift:
        if "parametrizations" in k:
            continue
        folded[k] = sd_hift[k]

    print(f"  HiFT: {len(parametrized_prefixes)} weight-norm convs folded; "
          f"{len(folded)} tensors emitted", file=sys.stderr)

    for k in sorted(folded):
        out_name = f"hift.{k}"
        write(out_name, folded[k], force_f32=is_norm_or_bias_or_alpha(k))


# ---------------------------------------------------------------------------
# Top-level conversion
# ---------------------------------------------------------------------------

def convert(base: str, output_path: str, *,
            include_flow: bool = True,
            include_hift: bool = True):
    writer = gguf.GGUFWriter(output_path, "cosyvoice3")
    writer.add_name("Fun-CosyVoice3-0.5B-2512")

    n_written = n_f16 = n_f32 = 0

    def write(name, t, *, force_f32=False):
        nonlocal n_written, n_f16, n_f32
        dtype = add_tensor(writer, name, to_np(t), force_f32=force_f32)
        n_written += 1
        if dtype == "F16":
            n_f16 += 1
        else:
            n_f32 += 1

    llm_pt = os.path.join(base, "llm.pt")
    print(f"  Loading LLM from {llm_pt}", file=sys.stderr)
    sd_llm = torch.load(llm_pt, map_location="cpu", weights_only=False)
    if isinstance(sd_llm, dict) and "state_dict" in sd_llm:
        sd_llm = sd_llm["state_dict"]
    emit_llm(writer, base, sd_llm, write)

    if include_flow:
        flow_pt = os.path.join(base, "flow.pt")
        print(f"  Loading Flow from {flow_pt}", file=sys.stderr)
        sd_flow = torch.load(flow_pt, map_location="cpu", weights_only=True)
        if isinstance(sd_flow, dict) and "state_dict" in sd_flow:
            sd_flow = sd_flow["state_dict"]
        emit_flow(writer, sd_flow, write)

    if include_hift:
        hift_pt = os.path.join(base, "hift.pt")
        print(f"  Loading HiFT from {hift_pt}", file=sys.stderr)
        sd_hift = torch.load(hift_pt, map_location="cpu", weights_only=True)
        if isinstance(sd_hift, dict) and "state_dict" in sd_hift:
            sd_hift = sd_hift["state_dict"]
        emit_hift(writer, sd_hift, write)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = os.path.getsize(output_path)
    print(f"\n  -> {output_path}  ({size / 1e9:.2f} GB, {n_written} tensors; "
          f"F16: {n_f16}, F32: {n_f32})", file=sys.stderr)


def verify_against(produced_path: str, reference_path: str):
    """Informational diff vs a shipped reference GGUF.

    LLM tensor names will differ (we use llama-style ``blk.K.*`` while the
    upstream shipped file uses raw ``layers.K.*``) — the diff is for
    flow.*/hift.* parity only.
    """
    from gguf import GGUFReader
    r_out = GGUFReader(produced_path)
    r_ref = GGUFReader(reference_path)

    out_names = {t.name: tuple(t.shape) for t in r_out.tensors}
    ref_names = {t.name: tuple(t.shape) for t in r_ref.tensors}

    def filtered(d, prefix_strip):
        return {k[len(prefix_strip):]: v for k, v in d.items()
                if k.startswith(prefix_strip)}

    # Flow comparison: our names = "flow.<x>", ref = "<x>" for x in flow.*
    flow_out = filtered(out_names, "flow.")
    flow_ref = {k: v for k, v in ref_names.items()
                if k.startswith("decoder.")
                or k.startswith("pre_lookahead_layer.")
                or k.startswith("spk_embed_affine_layer.")
                or k == "input_embedding.weight"}
    only_out = set(flow_out) - set(flow_ref)
    only_ref = set(flow_ref) - set(flow_out)
    shape_diff = [
        (k, flow_out[k], flow_ref[k])
        for k in set(flow_out) & set(flow_ref) if flow_out[k] != flow_ref[k]
    ]
    print(f"\n  flow comparison: ours={len(flow_out)} ref={len(flow_ref)} "
          f"only_ours={len(only_out)} only_ref={len(only_ref)} "
          f"shape_diff={len(shape_diff)}", file=sys.stderr)
    for k in sorted(only_out)[:5]:
        print(f"    only-ours: {k}", file=sys.stderr)
    for k in sorted(only_ref)[:5]:
        print(f"    only-ref:  {k}", file=sys.stderr)
    for k, s_o, s_r in shape_diff[:5]:
        print(f"    shape:     {k} ours={s_o} ref={s_r}", file=sys.stderr)

    # HiFT comparison: ours = "hift.<x>", ref = "<x>"
    hift_out = filtered(out_names, "hift.")
    hift_ref = {
        k: v for k, v in ref_names.items()
        if k.startswith("conv_pre")
        or k.startswith("conv_post")
        or k.startswith("ups.")
        or k.startswith("resblocks.")
        or k.startswith("source_downs.")
        or k.startswith("source_resblocks.")
        or k.startswith("f0_predictor.")
        or k.startswith("m_source.")
    }
    only_out = set(hift_out) - set(hift_ref)
    only_ref = set(hift_ref) - set(hift_out)
    shape_diff = [
        (k, hift_out[k], hift_ref[k])
        for k in set(hift_out) & set(hift_ref) if hift_out[k] != hift_ref[k]
    ]
    print(f"  hift comparison: ours={len(hift_out)} ref={len(hift_ref)} "
          f"only_ours={len(only_out)} only_ref={len(only_ref)} "
          f"shape_diff={len(shape_diff)}", file=sys.stderr)
    for k in sorted(only_out)[:5]:
        print(f"    only-ours: {k}", file=sys.stderr)
    for k in sorted(only_ref)[:5]:
        print(f"    only-ref:  {k}", file=sys.stderr)
    for k, s_o, s_r in shape_diff[:5]:
        print(f"    shape:     {k} ours={s_o} ref={s_r}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="HF repo id or local snapshot dir containing "
                         "llm.pt + flow.pt + hift.pt + CosyVoice-BlankEN/")
    ap.add_argument("--output", required=True,
                    help="Output cosyvoice3-unified-f16.gguf path")
    ap.add_argument("--skip-flow", action="store_true",
                    help="Don't pack flow.pt (for debugging the LLM head)")
    ap.add_argument("--skip-hift", action="store_true",
                    help="Don't pack hift.pt (for debugging the LLM head)")
    ap.add_argument("--verify-against", default=None,
                    help="Optional path to a reference unified GGUF to "
                         "diff against (informational; does not gate the "
                         "build).")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        base = args.input
    else:
        from huggingface_hub import snapshot_download
        print(f"Downloading {args.input}", file=sys.stderr)
        base = snapshot_download(
            repo_id=args.input,
            allow_patterns=["llm.pt", "flow.pt", "hift.pt",
                            "*.json", "*.txt", "CosyVoice-BlankEN/*"])
    print(f"Loading from {base}", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    convert(base, args.output,
            include_flow=not args.skip_flow,
            include_hift=not args.skip_hift)

    if args.verify_against:
        if not os.path.exists(args.verify_against):
            print(f"  WARN: --verify-against path missing: "
                  f"{args.verify_against}", file=sys.stderr)
        else:
            verify_against(args.output, args.verify_against)


if __name__ == "__main__":
    main()
