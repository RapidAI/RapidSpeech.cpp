#!/usr/bin/env python3
"""Compare YuE2 VAE C++ dumps against the PyTorch reference dump.

Usage:
  python3 scripts/yue2_ref/compare_yue2_vae.py <ref_dir> <cpp_file_or_dir> [options]

<ref_dir>  output of scripts/yue2_ref/dump_yue2_vae_ref.py (.npy per stage)
<cpp>      the raw f32 file written by YUE2_VAE_DUMP, or a directory holding
           <stage>.f32 / <stage>.npy files matching the reference stage names

The C++ side writes raw ggml tensor buffers, whose memory order is ne[0]-fastest
(i.e. reversed w.r.t. the .npy shape), so a dump of a [T,C] tensor is read back
as (C,T). --cpp-layout time-channel instead reshapes the flat buffer in C order,
for dumps whose layout already matches the reference.

Options:
  --cpp-layout channel-time|time-channel   (default channel-time)
  --ref-name NAME    stage compared in single-file mode (default final)
"""

import os
import sys

import numpy as np


def snr_db(ref, tst):
    ref = ref.astype(np.float64).ravel()
    tst = tst.astype(np.float64).ravel()
    num = np.sum(ref * ref)
    den = np.sum((ref - tst) ** 2)
    if den == 0:
        return float("inf")
    if num == 0:
        return float("-inf")
    return 10 * np.log10(num / den)


def as_ref_shape(arr, ref_shape, layout):
    """Give a flat C++ dump the reference layout (ne[0]-fastest -> reversed)."""
    if arr.shape == ref_shape:
        return arr
    if arr.size != int(np.prod(ref_shape)):
        return arr
    return arr.reshape(ref_shape if layout == "channel-time"
                       else tuple(reversed(ref_shape)))


def compare_file(name, ref_path, cpp_path, layout):
    ref = np.squeeze(np.load(ref_path))
    arr = np.load(cpp_path) if cpp_path.endswith(".npy") \
        else np.fromfile(cpp_path, dtype=np.float32)
    if arr.size != ref.size:
        print("%-9s length mismatch: ref=%s (%d) cpp=%s (%d)" %
              (name, ref.shape, ref.size, arr.shape, arr.size))
        return False
    arr = as_ref_shape(arr, ref.shape, layout)
    if arr.shape != ref.shape:
        print("%-9s shape mismatch: ref=%s cpp=%s" % (name, ref.shape, arr.shape))
        return False
    db = snr_db(ref, arr)
    print("%-9s %-14s SNR %7.2f dB   maxabs %.6f   ref_rms %.4f  cpp_rms %.4f"
          % (name, str(ref.shape), db, np.abs(ref - arr).max(), ref.std(), arr.std()))
    if db < 20.0 and ref.ndim == 2 and ref.shape[1] > 8:
        for shift in (6, 4, 2, 1, -1, -2, -4, -6):
            print("            cpp shifted by %+d samples -> SNR %7.2f dB"
                  % (shift, snr_db(ref, np.roll(arr, shift, axis=1))))
    return True


def main():
    argv = sys.argv[1:]
    opts = {"--cpp-layout": "channel-time", "--ref-name": "final"}
    for key in list(opts):
        if key in argv:
            i = argv.index(key)
            opts[key] = argv[i + 1]
            del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 1
    ref_dir, cpp = argv[0], argv[1]

    if os.path.isdir(cpp):
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(ref_dir)
                       if f.endswith(".npy"))
        for name in names:
            for ext in (".f32", ".bin", ".npy"):
                path = os.path.join(cpp, name + ext)
                if os.path.exists(path):
                    compare_file(name, os.path.join(ref_dir, name + ".npy"),
                                 path, opts["--cpp-layout"])
                    break
            else:
                print("%-9s (no C++ dump)" % name)
    else:
        name = opts["--ref-name"]
        ref_path = os.path.join(ref_dir, name + ".npy")
        if not os.path.exists(ref_path):
            print("reference %s not found" % ref_path)
            return 1
        compare_file(name, ref_path, cpp, opts["--cpp-layout"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
