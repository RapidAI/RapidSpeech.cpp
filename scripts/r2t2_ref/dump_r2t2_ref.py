#!/usr/bin/env python3
"""PyTorch reference dumps for Confucius4-R2T2 (offline mode).

Loads the R2T2 checkpoint with the official qwen_asr transformers backend and
dumps every stage of the offline pipeline so the C++ side (rapidspeech) can
be compared stage by stage:

  stage 00: raw PCM (16k mono float32)
  stage 01: mel input_features (WhisperFeatureExtractor output)
  stage 02: feature_attention_mask
  stage 03: input_ids (full prompt incl. audio_pad tokens)
  stage 04: audio tower output (last_hidden_state of audio_tower)
  stage 05: prefill input embeddings (with audio scattered in)
  stage 06: prefill logits (last position)
  stage 07: generated token IDs (greedy, full sequence)
  stage 08: decoded text

Usage:
  python scripts/r2t2_ref/dump_r2t2_ref.py \
      --model /Volumes/z5_picture/resource/Confucius4-R2T2 \
      --wav /path/to/16k.wav \
      --out /tmp/r2t2_dump

Requires: qwen-asr (PyPI), transformers, torch, librosa
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen3asr_ref.configuration_qwen3_asr import (  # noqa: E402
    Qwen3ASRConfig,
    Qwen3ASRAudioEncoderConfig,
)
from qwen3asr_ref.modeling_qwen3_asr import (  # noqa: E402
    Qwen3ASRForConditionalGeneration,
)
from qwen3asr_ref.processing_qwen3_asr import Qwen3ASRProcessor  # noqa: E402

from transformers import AutoConfig, AutoModel, AutoProcessor  # noqa: E402

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.mean(axis=1), orig_sr=sr, target_sr=16000)
        data = data[:, None]
    else:
        data = data.mean(axis=1, keepdims=True)
    return data[:, 0].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", default="/tmp/r2t2_dump")
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--context", default="")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] loading model from {args.model} ...")
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model = model.to(args.device).eval()
    print(f"  model dtype: {next(model.parameters()).dtype}")

    print(f"[2/5] loading processor ...")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    print(f"[3/5] loading audio {args.wav} ...")
    pcm = load_wav(args.wav)
    print(f"  {len(pcm)} samples @ 16k = {len(pcm)/16000:.2f}s")

    # Build the exact prompt the transformers backend uses (mirrors
    # Qwen3ASRModel._build_text_prompt):
    #   system: context (or "")
    #   user: audio
    #   generation prompt: assistant, plus "language X<asr_text>" when forced
    msgs = [
        {"role": "system", "content": args.context or ""},
        {"role": "user", "content": [{"type": "audio", "audio": (pcm, 16000)}]},
    ]
    prompt = processor.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=False
    )
    if args.language:
        prompt = prompt + f"language {args.language}<asr_text>"
    print(f"  prompt: {prompt!r}")

    print(f"[4/5] processor ...")
    # qwen_asr's transformers backend passes a list of raw 16k arrays.
    inputs = processor(
        text=prompt, audio=[pcm], return_tensors="pt", padding=True
    )
    inputs = {k: v.to(args.device) for k, v in inputs.items()}
    for k, v in inputs.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")

    input_ids = inputs["input_ids"][0].cpu().numpy()
    in_features = inputs["input_features"][0].cpu().numpy()
    feat_mask = inputs["feature_attention_mask"][0].cpu().numpy()
    np.save(out / "stage_01_mel.npy", in_features.astype(np.float32))
    np.save(out / "stage_02_feat_mask.npy", feat_mask.astype(np.int64))
    np.save(out / "stage_03_input_ids.npy", input_ids.astype(np.int64))
    np.save(out / "stage_00_pcm.npy", pcm.astype(np.float32))

    # audio tower internals
    print(f"[5/5] forward ...")
    audio_tower = model.thinker.audio_tower
    feature_lens = torch.sum(
        inputs["feature_attention_mask"], dim=1, dtype=torch.long
    )
    # audio_tower.forward expects the HF mel layout [n_mels, n_frames]
    # (unbatched; it pads/ chunks internally), with a 1-D feature_lens.
    mel_in = inputs["input_features"][0][:, : feature_lens[0].item()]
    with torch.no_grad():
        audio_out = audio_tower(
            mel_in,
            feature_lens=feature_lens,
        )
    audio_feat = audio_out.last_hidden_state.cpu().numpy().astype(np.float32)
    np.save(out / "stage_04_audio_tower.npy", audio_feat)
    print(f"  audio tower out: {audio_feat.shape}")

    # greedy generate (eos = 151645 / 151643 per generation_config).
    # NOTE 1: run generate BEFORE the manual forward below — Qwen3ASR caches
    # rope_deltas on the module and a manual forward pollutes it.
    # NOTE 2: the outer Qwen3ASRForConditionalGeneration.generate() splits
    # kwargs oddly and returns nothing useful; drive the thinker directly
    # (exactly what the outer wrapper does internally).
    model.thinker.rope_deltas = None
    with torch.no_grad():
        gen = model.thinker.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=[151645, 151643],
            pad_token_id=151643,
        )
    gen_ids = gen[0].cpu().numpy()
    np.save(out / "stage_07_gen_ids.npy", gen_ids.astype(np.int64))
    new_ids = gen_ids[inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(
        [torch.tensor(new_ids)],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    print(f"  generated: {text!r}")
    with open(out / "stage_08_text.txt", "w") as f:
        f.write(text)

    # prefill embeddings + logits: replicate the forward, keeping the logits
    model.thinker.rope_deltas = None
    with torch.no_grad():
        fwd_out = model.thinker(**inputs, output_hidden_states=False)
        logits = fwd_out.logits
        np.save(out / "stage_06_prefill_logits.npy",
                logits[0, -1].cpu().numpy().astype(np.float32))
        print(f"  prefill logits: {tuple(logits.shape)}")

    # per-stage audio tower internals (conv, layer outputs) — hook-based
    hooks = {}
    def make_hook(name):
        def hook(module, args_, output):
            if isinstance(output, tuple):
                output = output[0]
            hooks[name] = output.detach().cpu().numpy().astype(np.float32)
        return hook

    handles = [
        audio_tower.conv2d1.register_forward_hook(make_hook("conv2d1_out")),
        audio_tower.conv2d2.register_forward_hook(make_hook("conv2d2_out")),
        audio_tower.conv2d3.register_forward_hook(make_hook("conv2d3_out")),
        audio_tower.layers[0].register_forward_hook(make_hook("layer0_out")),
        audio_tower.layers[-1].register_forward_hook(make_hook("layer_last_out")),
        audio_tower.ln_post.register_forward_hook(make_hook("ln_post_out")),
    ]
    with torch.no_grad():
        audio_tower(
            mel_in,
            feature_lens=feature_lens,
        )
    for h in handles:
        h.remove()
    for name, arr in hooks.items():
        np.save(out / f"stage_04_{name}.npy", arr)
        print(f"  {name}: {arr.shape}")

    print(f"\ndumps written to {out}/")


if __name__ == "__main__":
    main()
