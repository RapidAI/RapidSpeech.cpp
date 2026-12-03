#!/usr/bin/env python
"""Reference-side velocity probes for bisecting the YuE2 NAR.

Replicates CachedNAR.velocity() with dumps at the same points the C++ port
writes under YUE2_PROBE_DIR (first chunk, first evaluation: state = noise,
raw_t = +20). Comparing stage by stage localizes a divergence to one term:

    nar_probe_emb       vae2llm(x_pad) + time_embedder(t) + latent_pos_embed
    nar_probe_l0        hidden state after layer 0
    nar_probe_vel_full  llm2vae(norm(x)) for all n_frames+2 rows
    nar_ar_k0/nar_ar_v0 AR-prefix K/V of layer 0 (first kv head)

    yue2_nar_probe.py <abc.txt> <semantic.ids> <noise.f32> <outdir>

Then compare with scripts/compare_yue2_nar.py.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WHL = os.environ.get("YUE2_WHL", "/private/tmp/yue2_whl")
MODEL = Path(os.environ.get("YUE2_MODEL", "/Volumes/z5_picture/resource/YuE2-3B"))
sys.path.insert(0, WHL)

from yue2.nar import CachedNAR, song_chunks          # noqa: E402
from yue2.pipeline import SongRequest, YuE2Pipeline  # noqa: E402
from yue2.protocol import CONTEXT, token_prefixes    # noqa: E402

STYLE = os.environ.get("YUE2_STYLE", "upbeat pop, female vocal")
LYRICS = os.environ.get("YUE2_LYRICS", "hello world")
SEED = int(os.environ.get("YUE2_SEED", "831001"))

abc_text = Path(sys.argv[1]).read_text()
codec = [int(x) for x in Path(sys.argv[2]).read_text().split()]
noise_f32 = np.fromfile(sys.argv[3], dtype=np.float32).reshape(len(codec), 64)
outdir = Path(sys.argv[4])
outdir.mkdir(parents=True, exist_ok=True)

pipe = YuE2Pipeline(MODEL, MODEL / "YuE2-Vae", device="mps", progress=False,
                    verify_hashes=False)
req = SongRequest(style=STYLE, lyrics=LYRICS, seed=SEED)
prefix = token_prefixes(req, pipe.tokenizer, pipe.tokenizer.encode(abc_text))
model = pipe._load_model(for_nar=True)

chunk = song_chunks(prefix, codec, SEED, CONTEXT)[0]
chunk.noise = torch.from_numpy(noise_f32.copy())   # the exact tensor C++ was handed
eng = CachedNAR(model, chunk)
print(f"ar_length {eng.ar_length} nar_length {eng.nar_length}", flush=True)


def save(name, arr, dtype=np.float32):
    a = arr.detach().float().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr)
    a.astype(dtype).tofile(outdir / f"{name}.bin")
    print(f"  {name}: {a.shape} rms {np.sqrt((a.astype(np.float64) ** 2).mean()):.6f}",
          flush=True)


@torch.inference_mode()
def velocity_probe(self, state, raw_t):
    dtype = self.dtype
    x_nar = F.pad(state, (0, 0, 1, 1))
    shifted = self.model._shift_t_value(raw_t, self.device, dtype)

    # TimestepEmbedder's sinusoid: arange(half)/half (step 1, unlike the audio
    # position table, which steps by 2).
    half = self.model.time_embedder.frequency_embedding_size // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32,
                                                      device=self.device) / half)
    args = shifted.float().unsqueeze(-1) * freqs.unsqueeze(0)
    t_sin = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    x = self.model.vae2llm(x_nar[None])
    x = x + self.model.time_embedder(shifted.expand(self.nar_length))[None]
    x = x + self.pos_emb
    save("nar_time_emb", t_sin)
    save("nar_probe_emb", x[0])
    save("nar_ar_k0", self.cache[0][0][:, 0, :], np.float16)
    save("nar_ar_v0", self.cache[0][1][:, 0, :], np.float16)

    for index, (layer, (ar_k, ar_v)) in enumerate(zip(self.model.model.layers, self.cache)):
        q, k, v = layer.nar_self_attn.project_qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
        k, v = torch.cat((ar_k, k[0])), torch.cat((ar_v, v[0]))
        h = self._attention(q[0], k, v)
        x = x + layer.nar_self_attn.o_proj(h.flatten(1)[None])
        x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
        if index == 0:
            save("nar_probe_l0", x[0])

    full = self.model.llm2vae(self.model.model.norm(x))
    save("nar_probe_vel_full", full[0])
    return full[0, 1:-1]


state = eng.chunk.noise.to(device=eng.device, dtype=eng.dtype)
raw = torch.logit(torch.tensor(1.0, dtype=torch.float64)).clamp(-20, 20).item()
print(f"raw_t {raw}", flush=True)
import yue2.nar as nar_mod                      # noqa: E402
nar_mod.CachedNAR.velocity = velocity_probe     # bind the probe as the method
with torch.inference_mode():
    v = eng.velocity(state, raw)
save("nar_velocity", v)
