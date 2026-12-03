#!/usr/bin/env python
"""Compare C++ YuE2 NAR dumps against the reference.

    compare_yue2_nar.py <cpp-latents.f32> <ref-latents.npy> [cpp-probe-dir ref-probe-dir]

Latents are compared with correlation and relative RMSE. With the two probe
directories it also prints the per-stage velocity comparison (embedding, layer 0,
full velocity, AR-prefix K/V), which localizes a divergence to a single term.
Reference dumps come from scripts/yue2_nar_probe.py, C++ dumps from a run with
YUE2_PROBE_DIR=<dir>.
"""
import sys

import numpy as np

COLS = {                         # probe name -> columns per row
    # nar_time_emb is reference-only: it is a 1 KB graph input on the C++ side,
    # and input buffers do not survive the compute they were uploaded for.
    "nar_probe_emb": 2048,
    "nar_probe_l0": 2048,
    "nar_probe_vel_full": 64,
    "nar_ar_k0": 128,
    "nar_ar_v0": 128,
}


def report(name, a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        print(f"{name:20s} SHAPE {a.shape} vs {b.shape}")
        return
    err = a - b
    rms = np.sqrt((err ** 2).mean())
    ref = np.sqrt((b ** 2).mean())
    print(f"{name:20s} corr {np.corrcoef(a.ravel(), b.ravel())[0, 1]:+.6f}  "
          f"rel_rmse {rms / ref:.5f}  ref_rms {ref:.5f}")


cpp_lat, ref_lat = sys.argv[1], sys.argv[2]
a = np.fromfile(cpp_lat, np.float32).reshape(-1, 64)
b = np.load(ref_lat).astype(np.float32).reshape(-1, 64)
report("LATENTS", a, b)

if len(sys.argv) > 4:
    cpp_dir, ref_dir = sys.argv[3], sys.argv[4]
    for name, cols in COLS.items():
        try:
            ra = np.fromfile(f"{ref_dir}/{name}.bin",
                             np.float16 if name.startswith("nar_ar") else np.float32)
            ca = np.fromfile(f"{cpp_dir}/{name}.bin",
                             np.float16 if name.startswith("nar_ar") else np.float32)
        except OSError:
            continue
        rows = ra.size // cols             # the reference sets the row count
        report(name, ca.reshape(rows, cols), ra.reshape(rows, cols))
