#!/usr/bin/env python
"""Reference (PyTorch) YuE2 NAR flow matching, for parity against the C++ port.

Rebuilds the protocol prefix for a fixed request, then solves the 32-step
midpoint ODE with the reference implementation and saves the latents. Use with
`YUE2_SEMANTIC_LOAD=<ids>` on the C++ side so both see the same codec tokens,
and `YUE2_NOISE_LOAD=<noise.f32>` so both start from the same noise.

    yue2_nar_ref.py <abc.txt> <semantic.ids> <out-prefix> [steps ...]

Reference environment (the wheel is not on PyPI):
    YUE2_WHL=/path/to/extracted/yue2_infer wheel   (default /private/tmp/yue2_whl)
    YUE2_MODEL=/path/to/YuE2-3B                     (default /Volumes/.../YuE2-3B)
    python: the telespeech conda env has torch with MPS support
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

WHL = os.environ.get("YUE2_WHL", "/private/tmp/yue2_whl")
MODEL = Path(os.environ.get("YUE2_MODEL", "/Volumes/z5_picture/resource/YuE2-3B"))
sys.path.insert(0, WHL)

from yue2.nar import synthesize                    # noqa: E402
from yue2.pipeline import SongRequest, YuE2Pipeline  # noqa: E402
from yue2.protocol import token_prefixes           # noqa: E402

STYLE = os.environ.get("YUE2_STYLE", "upbeat pop, female vocal")
LYRICS = os.environ.get("YUE2_LYRICS", "hello world")
SEED = int(os.environ.get("YUE2_SEED", "831001"))

abc_text = Path(sys.argv[1]).read_text()
codec = [int(x) for x in Path(sys.argv[2]).read_text().split()]
out_prefix = sys.argv[3]
steps_list = [int(s) for s in sys.argv[4:]] or [32]

pipe = YuE2Pipeline(MODEL, MODEL / "YuE2-Vae", device="mps", progress=False,
                    verify_hashes=False)
req = SongRequest(style=STYLE, lyrics=LYRICS, seed=SEED)
abc_ids = pipe.tokenizer.encode(abc_text)
prefix = token_prefixes(req, pipe.tokenizer, abc_ids)
print(f"abc {len(abc_ids)} ids, prefix {len(prefix)} tokens, codec {len(codec)}", flush=True)

model = pipe._load_model(for_nar=True)
noise_path = os.environ.get("YUE2_NOISE_LOAD")
for steps in steps_list:
    lat = synthesize(model, prefix, codec, SEED, steps=steps)
    arr = lat.detach().float().cpu().numpy()
    np.save(f"{out_prefix}.steps{steps}.npy", arr)
    if noise_path:
        noise = np.fromfile(noise_path, dtype=np.float32).reshape(arr.shape)
    else:
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        noise = torch.randn((len(codec), 64), dtype=torch.float32, generator=gen).numpy()
    print(f"[ref {steps} steps] rms {np.sqrt((arr ** 2).mean()):.4f} "
          f"corr(noise) {np.corrcoef(noise.ravel(), arr.ravel())[0, 1]:+.4f} "
          f"disp {np.sqrt(((noise - arr) ** 2).mean()):.4f}", flush=True)
