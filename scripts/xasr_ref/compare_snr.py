#!/usr/bin/env python3
"""Compare C++ dumps (RS_XASR_DUMP_DIR .bin: i32 ndims, i32 ne[4], f32 data)
against PT reference .npy dumps.

Usage: python3 compare_snr.py /tmp/xasr_cpp_dump /tmp/xasr_ref_dump
"""
import os
import struct
import sys

import numpy as np


def load_bin(path):
    with open(path, "rb") as f:
        nd = struct.unpack("<i", f.read(4))[0]
        ne = struct.unpack("<4i", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.float32)
    # ggml ne0 innermost -> numpy shape reversed
    shape = tuple(reversed(ne[:nd]))
    return data.reshape(shape)


def snr(ref, got):
    ref = ref.astype(np.float64).ravel()
    got = got.astype(np.float64).ravel()
    return 20 * np.log10(np.linalg.norm(ref) / (np.linalg.norm(ref - got) + 1e-300))


def main():
    cpp_dir, ref_dir = sys.argv[1], sys.argv[2]
    names = sorted(
        f[: -len(".bin")] for f in os.listdir(cpp_dir) if f.endswith(".bin")
    )
    for name in names:
        ref_path = os.path.join(ref_dir, name + ".npy")
        if not os.path.exists(ref_path):
            print(f"{name:24s} (no reference)")
            continue
        got = load_bin(os.path.join(cpp_dir, name + ".bin"))
        ref = np.load(ref_path)
        # PT dumps are (T, C) or (T, 1, C); C++ [C, T] -> loaded as (T, C)
        ref = ref.squeeze()
        got = got.squeeze()
        if ref.shape != got.shape:
            if ref.T.shape == got.shape:
                got = got.T
            else:
                n = min(ref.shape[0], got.shape[0])
                print(f"{name:24s} shape ref={ref.shape} got={got.shape}")
                ref, got = ref[:n], got[:n]
        print(f"{name:24s} SNR {snr(ref, got):7.2f} dB   "
              f"maxabs {np.abs(ref - got).max():.6f}  ref_rms {ref.std():.4f}")


if __name__ == "__main__":
    main()
