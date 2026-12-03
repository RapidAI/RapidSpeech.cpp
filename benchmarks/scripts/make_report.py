#!/usr/bin/env python3
"""Generate a markdown report table from raw benchmark JSON files.

    python benchmarks/scripts/make_report.py benchmarks/results/*.json \
        > benchmarks/reports/latest.md

Report tables in README/docs must come from this script, never typed by hand.
Rows are grouped by task, then model, then surface (python/cli), backend and
threads — so a CPU thread sweep reads as consecutive rows.
"""

import json
import sys
from pathlib import Path


def row(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    env, cfg, m = d["env"], d["config"], d["metrics"]
    surface = d.get("surface", "python")
    base = {
        "task": "ASR" if d["benchmark"].startswith("asr") else "TTS",
        "model": cfg["model"],
        "surface": surface,
        "backend": cfg["backend"],
        "threads": cfg.get("threads"),
        "machine": env.get("cpu", "?"),
        "gpu": (env.get("gpu") or {}).get("name"),
        "vram_mb": m.get("peak_vram_mb"),
        "guard": m.get("guard_pass"),
        "file": Path(path).name,
        "failures": len(d.get("failures", [])),
    }
    if base["task"] == "ASR":
        lat = m.get("latency_s") or m.get("infer_wall_s") or {}
        base.update({
            "cold_s": m.get("cold_start_s"),
            "first_s": m.get("first_infer_s"),
            "rtf_median": m.get("rtf_median"),
            "rtf_p95": m.get("rtf_p95"),
            "runs": lat.get("n", 0),
            "rss_mb": round((m.get("peak_rss_bytes") or 0) / 1e6) or None,
        })
    else:
        rtf = m.get("rtf_overall") or {}
        base.update({
            "cold_s": m.get("cold_start_s"),
            "first_s": m.get("first_synth_s"),
            "rtf_median": rtf.get("median"),
            "rtf_p95": rtf.get("p95"),
            "runs": cfg.get("sentences", 0) * cfg.get("runs_per_sentence", 0),
            "rss_mb": round((m.get("peak_rss_bytes") or 0) / 1e6) or None,
        })
    return base


def fmt(v, spec="%.3f", dash="—"):
    if v is None:
        return dash
    if isinstance(v, bool):
        return "OK" if v else "**FAIL**"
    if isinstance(v, float):
        return spec % v
    return str(v)


def main(argv):
    if not argv:
        print(__doc__, file=sys.stderr)
        return 1
    rows = [row(p) for p in argv]
    rows.sort(key=lambda r: (r["task"], r["model"], r["surface"],
                             r["backend"], r["threads"] or 0))

    print("| Task | Model | Surface | Backend | Thr | Cold | First | RTF med | RTF p95 | RSS | VRAM | Guard | Runs | Fail | Raw |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | [json](../results/%s) |" % (
            r["task"], r["model"], r["surface"], r["backend"],
            fmt(r["threads"], "%d"),
            fmt(r["cold_s"], "%.2fs"), fmt(r["first_s"], "%.2fs"),
            fmt(r["rtf_median"]), fmt(r["rtf_p95"]),
            fmt(r["rss_mb"], "%dMB") if r["rss_mb"] else "—",
            fmt(r["vram_mb"], "%dMB") if r["vram_mb"] else "—",
            fmt(r["guard"]), r["runs"], r["failures"], r["file"]))

    machines = sorted({(r["machine"], r["gpu"]) for r in rows})
    print()
    print("Environment: %s. Cold = model load; First = first inference "
          "(graph alloc + kernel compile); RTF over warm runs, lower is "
          "faster. Guard = output correctness (ASR: CER vs reference; TTS: "
          "audio silence/clipping check) — a FAIL row's RTF is meaningless."
          % "; ".join("%s%s" % (c, " + " + g if g else "") for c, g in machines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
