#!/usr/bin/env python
"""Reference YuE2 AR logits after a forced token sequence.

The C++ AR must agree with the reference on the sampling distribution for the
same context; this prints the top-20 ids/logits so a step can be diffed against
a run with RS_YUE2_DUMP_LOGITS=<path> (which dumps the same table from the C++
sampler before any masking).

    yue2_ar_logits_ref.py <abc.txt> <out.json> [codec-token ...]

Tokens are codec ids without CODEC_OFFSET, as in the semantic token files.
"""
import json
import os
import sys
from pathlib import Path

import torch

WHL = os.environ.get("YUE2_WHL", "/private/tmp/yue2_whl")
MODEL = Path(os.environ.get("YUE2_MODEL", "/Volumes/z5_picture/resource/YuE2-3B"))
sys.path.insert(0, WHL)

from yue2.modeling_yue2 import StaticKVCache  # noqa: E402
from yue2.pipeline import SongRequest, YuE2Pipeline  # noqa: E402
from yue2.protocol import CODEC_OFFSET, token_prefixes  # noqa: E402

STYLE = os.environ.get("YUE2_STYLE", "upbeat pop, female vocal")
LYRICS = os.environ.get("YUE2_LYRICS", "hello world")
SEED = int(os.environ.get("YUE2_SEED", "831001"))
TOPK = 20

abc_text = Path(sys.argv[1]).read_text()
out_path = sys.argv[2]
forced = [int(t) for t in sys.argv[3:]]

pipe = YuE2Pipeline(MODEL, MODEL / "YuE2-Vae", device="mps", progress=False,
                    verify_hashes=False)
model = pipe._load_model()
config = model.config
dev = next(model.parameters()).device
dtype = next(model.parameters()).dtype

req = SongRequest(style=STYLE, lyrics=LYRICS, seed=SEED)
prefix = token_prefixes(req, pipe.tokenizer, pipe.tokenizer.encode(abc_text))
print(f"prefix {len(prefix)} tokens", flush=True)

cache = StaticKVCache(num_layers=config.num_hidden_layers, batch_size=1,
                      num_kv_heads=config.num_key_value_heads,
                      max_seq_len=len(prefix) + 64, head_dim=config.head_dim,
                      dtype=dtype, device=dev)
with torch.inference_mode():
    logits = model(torch.tensor([prefix], device=dev), past_key_values=cache,
                   use_cache=True, logits_to_keep=1).logits[:, -1, :]

    def top(logits):
        vals, ids = torch.topk(logits[0].float(), TOPK)
        return [[int(i), float(v)] for v, i in zip(vals, ids)]

    steps = [{"step": 0, "top": top(logits)}]
    for k, tok in enumerate(forced):
        with torch.inference_mode():
            logits = model(torch.tensor([[tok + CODEC_OFFSET]], device=dev),
                           past_key_values=cache, use_cache=True,
                           logits_to_keep=1).logits[:, -1, :]
        steps.append({"step": k + 1, "forced": tok, "top": top(logits)})
        print(f"step {k+1} (after {tok}): top1 {steps[-1]['top'][0]}", flush=True)

Path(out_path).write_text(json.dumps(steps, indent=1))
print(f"wrote {out_path}", flush=True)
