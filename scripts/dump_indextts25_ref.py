#!/usr/bin/env python3
"""IndexTTS-2.5 PyTorch reference dumper for C++ parity checks.

Runs the upstream infer_v2_5 pipeline (from the index-tts repo checkout) on a
prompt wav + text and dumps every stage the C++ runtime can compare against:

  spk_cond_emb.npy      [T_sc, 1024]  normalized W2V-BERT hidden[17]
  style.npy             [192]         CAMPPlus embedding (kaldi fbank path)
  ref_mel.npy           [T_prompt, 80]  mel_fn(ref@22k), C-fast
  emovec.npy            [1280]        merged emotion vector (mode/alpha aware)
  text_tokens.npy       [L]           tokenizer ids (lang prefix included, +stop)
  codes.npy             [T_mel]       AR mel codes
  S_infer.npy           [T_sinfer, 1024]  codec.decode(codes)
  cond.npy              [T_out, 512]  length_regulator(S_infer, 1.72*factor)
  prompt_condition.npy  [T_prompt, 512]  length_regulator(spk_cond_emb)
  mel.npy               [T_out, 80]   CFM output (prompt region stripped)
  wav.npy               [N]           BigVGAN waveform (f32, 22050)

The C++ side writes the same names via RS_INDEXTTS2_DUMP_PROD_DIR; compare
with scripts/xasr_ref/compare_snr.py (or a plain np.allclose on the .f32
files).

Requires: torch, transformers, modelscope, tiktoken, librosa, torchaudio,
omegaconf, safetensors, and an `index-tts` checkout whose `indextts/` is on
sys.path. Uses the telespeech conda env (torch 2.13, CPU/MPS).

Usage:
  RS_PY=/Users/cenglingfan/Code/python-project/miniconda3/envs/telespeech/bin/python
  $RS_PY scripts/dump_indextts25_ref.py \
      --repo /tmp/index-tts-ref \
      --model-dir /Volumes/z5_picture/resource/IndexTTS-2.5 \
      --prompt /tmp/idx25_ref.wav \
      --text "欢迎大家来体验IndexTTS。" --lang ZH \
      --out /tmp/idx25_ref_dump
"""

import argparse
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/tmp/index-tts-ref")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="ZH")
    ap.add_argument("--duration-factor", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from indextts.infer_v2_5 import IndexTTS2

    os.makedirs(args.out, exist_ok=True)
    out = args.out if args.out.endswith("/") else args.out + "/"

    tts = IndexTTS2(
        cfg_path=os.path.join(args.model_dir, "config.yaml"),
        model_dir=args.model_dir,
        use_bf16=False,          # f32 → matches the C++ f16/f32 ggml path
        use_qwen_emo=False,
    )

    @torch.no_grad()
    def dump_intermediates():
        import torchaudio
        import librosa

        # --- speaker conditioning (mirror infer_generator cache path) ---
        audio, sr = librosa.load(args.prompt, sr=None)
        audio_t = torch.tensor(audio).unsqueeze(0)
        audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio_t)
        audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio_t)

        inputs = tts.extract_features(audio_16k, sampling_rate=16000,
                                      return_tensors="pt")
        input_features = inputs["input_features"]
        attention_mask = inputs["attention_mask"]
        spk_cond_emb = tts.get_emb(input_features, attention_mask)
        np.save(out + "spk_cond_emb.npy", spk_cond_emb[0].float().numpy())

        ref_mel = tts.mel_fn(audio_22k.float())
        np.save(out + "ref_mel.npy",
                ref_mel[0].T.contiguous().float().numpy())  # [T, 80] C-fast
        ref_target_lengths = torch.LongTensor([ref_mel.size(2)])

        feat = torchaudio.compliance.kaldi.fbank(
            audio_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        style = tts.campplus_model(feat.unsqueeze(0))
        np.save(out + "style.npy", style[0].float().numpy())

        prompt_condition = tts.s2mel.models["length_regulator"](
            spk_cond_emb, ylens=ref_target_lengths, n_quantizers=3, f0=None)[0]
        np.save(out + "prompt_condition.npy",
                prompt_condition[0].contiguous().float().numpy())

        # --- emotion (mode 0: from speaker, alpha=1) ---
        emovec = tts.gpt.merge_emovec(
            spk_cond_emb, spk_cond_emb,
            torch.tensor([spk_cond_emb.shape[-1]]),
            torch.tensor([spk_cond_emb.shape[-1]]), alpha=1.0)
        np.save(out + "emovec.npy", emovec[0].float().numpy())

        # --- text ---
        lang_prefix = f"<|{args.lang.lower()}|> "
        text = args.text
        if args.lang.lower() in ["zh", "zhen", "en"]:
            text = tts.text_process.normalize(text)
        if args.lang.lower() in ["ja", "zh", "zhen", "en"]:
            text = text.lower()
        toks = tts.tokenizer.encode(lang_prefix + text, allowed_special="all")
        text_tokens = torch.IntTensor(toks).unsqueeze(0)
        text_tokens = torch.nn.functional.pad(text_tokens, (0, 1), value=1)
        np.save(out + "text_tokens.npy", text_tokens[0].numpy().astype(np.int32))
        lang_id = torch.LongTensor([1 if args.lang.lower() in ("zh", "zhen")
                                    else 0])

        # --- AR ---
        codes, _ = tts.gpt.inference_speech(
            spk_cond_emb, text_tokens, lang_id, spk_cond_emb,
            cond_lengths=torch.tensor([spk_cond_emb.shape[-1]]),
            emo_cond_lengths=torch.tensor([spk_cond_emb.shape[-1]]),
            emo_vec=emovec, campplus_embedding=style,
            do_sample=True, top_p=0.8, top_k=30, temperature=0.8,
            repetition_penalty=10.0, max_generate_length=1500)
        # Strip at stop token.
        code_row = codes[0]
        stop_idx = (code_row == tts.stop_mel_token).nonzero(as_tuple=False)
        if len(stop_idx) > 0:
            code_row = code_row[: stop_idx[0].item()]
        np.save(out + "codes.npy", code_row.cpu().numpy().astype(np.int32))
        codes_trim = code_row.unsqueeze(0).to(codes.device)

        # --- S2Mel ---
        S_infer = tts.semantic_codec.decode(codes_trim)
        np.save(out + "S_infer.npy",
                S_infer[0].T.contiguous().float().numpy())  # [T, 1024]
        target_lengths = torch.LongTensor(
            [int(S_infer.shape[1] * 1.72 * args.duration_factor)])
        cond = tts.s2mel.models["length_regulator"](
            S_infer, ylens=target_lengths, n_quantizers=3, f0=None)[0]
        np.save(out + "cond.npy", cond[0].contiguous().float().numpy())

        cat_condition = torch.cat([prompt_condition, cond], dim=1)
        vc_target = tts.s2mel.models["cfm"].inference(
            cat_condition, torch.LongTensor([cat_condition.size(1)]),
            ref_mel, style, None, 25, inference_cfg_rate=0.7)
        vc_target = vc_target[:, :, ref_mel.size(-1):]
        np.save(out + "mel.npy",
                vc_target[0].T.contiguous().float().numpy())  # [T, 80]

        # --- vocoder ---
        wav = tts.bigvgan(vc_target.float()).squeeze(0)
        np.save(out + "wav.npy", wav.cpu().float().numpy())
        print(f"dumped intermediates to {out}")

    dump_intermediates()
    print("done")


if __name__ == "__main__":
    main()
