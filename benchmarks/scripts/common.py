#!/usr/bin/env python3
"""Shared benchmark harness: environment capture, timing rules, JSON output.

Rules (docs/PROJECT-REMEDIATION-CN.md §6.3):
- record hardware, OS, versions;
- separate cold start (model load) from warm inference;
- >= 5 runs per measurement; report median and p95, never just the best;
- fixed inputs and seeds;
- failures are recorded, not discarded;
- raw JSON is the source of truth — report tables are generated from it.
"""

import datetime
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path


def capture_env():
    env = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    if platform.system() == "Darwin":
        try:
            env["cpu"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5).stdout.strip()
            env["mem_bytes"] = int(subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5).stdout.strip())
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        env["cpu"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    try:
        import rapidspeech
        env["rapidspeech"] = rapidspeech.version()
    except Exception as e:
        env["rapidspeech"] = "unavailable: %s" % e
    env["gpu"] = _nvidia_info()
    return env


def _nvidia_info():
    """GPU name/driver/VRAM via nvidia-smi; None when absent (CPU/Metal box)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        name, driver, mem = [s.strip() for s in out.stdout.splitlines()[0].split(",")]
        return {"name": name, "driver": driver, "vram_total_mb": int(mem)}
    except Exception:
        return None


class GpuSampler:
    """Background poll of nvidia-smi memory.used; no-op without a GPU.

    Usage:
        with GpuSampler() as g: ...timed work...
        g.peak_mb   # int or None
    """

    def __init__(self, interval=0.5):
        self.interval = interval
        self.peak_mb = None
        self._stop = None
        self._thread = None

    def __enter__(self):
        if _nvidia_info() is None:
            return self
        import threading
        self._stop = threading.Event()

        def poll():
            while not self._stop.is_set():
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5)
                    used = int(out.stdout.splitlines()[0].strip())
                    if self.peak_mb is None or used > self.peak_mb:
                        self.peak_mb = used
                except Exception:
                    pass
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *a):
        if self._stop:
            self._stop.set()
            self._thread.join(timeout=2)


# ── correctness guards ────────────────────────────────────────────────
import re as _re

_TAG_RE = _re.compile(r"<\|[^|]*\|>")           # sense-voice <|zh|><|NEUTRAL|>…
_PUNCT_RE = _re.compile(r"[\s，。、？！；：""''\"'．,.!?;:·…—\-()（）]")


def normalize_text(s):
    """Strip model tags, punctuation and whitespace; lowercase latin.
    Makes CER compare linguistic content, not punctuation style."""
    s = _TAG_RE.sub("", s or "")
    s = _PUNCT_RE.sub("", s)
    return s.lower()


def cer(ref, hyp):
    """Character error rate of normalized hyp vs normalized ref (0.0 = exact)."""
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return None
    # classic DP edit distance
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(r)


def audio_guard(pcm, min_rms=5e-3):
    """Catch broken TTS output. Three observed failure modes:
    - silence (near-zero everywhere),
    - spike-only (near-zero + one huge transient; peak-normalizing hides it),
    - full clipping (all samples saturated at ±1, q3_k_m-on-Metal mode).
    Returns (passed, rms)."""
    import numpy as np
    pcm = np.asarray(pcm, dtype="float32")
    if len(pcm) == 0:
        return False, 0.0
    peak = float(np.abs(pcm).max())
    if peak > 1.0:                      # pre-normalization output
        pcm = pcm / peak
    a = np.abs(pcm)
    rms = float(np.sqrt((pcm ** 2).mean()))
    if rms < min_rms:                   # silent
        return False, rms
    if float((a > 0.985).mean()) > 0.2:  # saturated square-wave
        return False, rms
    if float(np.median(a)) < 1e-4:      # all energy in a few spikes
        return False, rms
    return True, rms


def summarize(values):
    """Median / p95 / min / max over successful runs."""
    if not values:
        return None
    s = sorted(values)
    return {
        "n": len(values),
        "median": statistics.median(s),
        "p95": s[min(len(s) - 1, int(round(0.95 * len(s))) - 1)] if len(s) > 1 else s[0],
        "min": s[0],
        "max": s[-1],
    }


def peak_rss_bytes():
    """Peak RSS of this process so far (macOS reports bytes, Linux KiB)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if platform.system() == "Darwin" else peak * 1024
    except Exception:
        return None


def write_result(result, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / ("%s-%s.json" % (name, stamp))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("wrote %s" % path, file=sys.stderr)
    return path


def read_wav_mono_f32(path):
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        nch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / (1 << 31)
    else:
        raise ValueError("benchmark inputs must be 16/32-bit PCM WAV")
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), sr


def resample_linear(pcm, src_sr, dst_sr):
    import math
    import numpy as np
    if src_sr == dst_sr:
        return pcm
    n_out = int(math.ceil(len(pcm) * dst_sr / src_sr))
    x_src = np.arange(len(pcm), dtype=np.float64)
    x_dst = np.arange(n_out, dtype=np.float64) * (src_sr / dst_sr)
    return np.interp(x_dst, x_src, pcm).astype(np.float32)
