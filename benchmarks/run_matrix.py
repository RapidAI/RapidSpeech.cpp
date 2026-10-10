#!/usr/bin/env python3
"""Run the benchmark matrix (models × backends × threads × surfaces).

Each combination runs in its own subprocess so peak-RSS numbers are honest
and one crash can't take down the sweep. Models are pulled through the
registry first (resumable, sha256-verified).

    # macOS laptop (Metal + CPU), both surfaces
    python benchmarks/run_matrix.py --machine m1pro --backends metal,cpu

    # CUDA server
    python benchmarks/run_matrix.py --machine a100 --backends cuda,cpu

    # only the Python surface, only ASR, quick pass
    python benchmarks/run_matrix.py --machine dev --backends cpu \
        --surfaces python --filter funasr --quick

Copy benchmarks/results/*.json between machines and regenerate the report:
    python benchmarks/scripts/make_report.py benchmarks/results/*.json
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks" / "scripts"
RESULTS = ROOT / "benchmarks" / "results"


def sh(cmd, **kw):
    print("  $ %s" % " ".join(str(c) for c in cmd), file=sys.stderr)
    return subprocess.run([str(c) for c in cmd], **kw)


def model_path(spec):
    """Resolve+download a registry model spec, return the local path."""
    sys.path.insert(0, str(ROOT))
    from rapidspeech.python import download as dl
    from rapidspeech.python import registry as reg
    r = reg.load_registry()
    return str(dl.ensure_file(r.resolve(spec))), r


def voice_path(registry, model_id, voice):
    from rapidspeech.python import download as dl
    name = registry.split_spec(model_id)[0]
    return str(dl.ensure_file(registry.resolve_voice(name, voice)))


def threads_for(backend, entry, defaults):
    if backend in ("cpu",):
        return entry.get("cpu_threads", defaults["cpu_threads"])
    return defaults["gpu_threads"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--machine", required=True,
                    help="machine label baked into result filenames (e.g. m1pro, a100)")
    ap.add_argument("--backends", required=True,
                    help="comma list from: cpu, metal, cuda (metal/cuda = whatever GPU the build has)")
    ap.add_argument("--surfaces", default="python,cli",
                    help="comma list from: python, cli (default both)")
    ap.add_argument("--filter", default=None,
                    help="substring filter on model id (e.g. 'kokoro')")
    ap.add_argument("--config", default=str(ROOT / "benchmarks" / "configs" / "matrix.json"))
    ap.add_argument("--asr-bin", default=str(ROOT / "build" / "rs-asr-offline"))
    ap.add_argument("--tts-bin", default=str(ROOT / "build" / "rs-tts-offline"))
    ap.add_argument("--quick", action="store_true",
                    help="2 runs / first thread count only — protocol check, not publishable")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    defaults = cfg["defaults"]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    py = sys.executable

    jobs = []          # (description, argv)
    for task in ("asr", "tts"):
        for entry in cfg.get(task, []):
            mid = entry["id"]
            if args.filter and args.filter not in mid:
                continue
            for backend in backends:
                gpu = backend != "cpu"
                tlist = threads_for(backend, entry, defaults)
                if args.quick:
                    tlist = tlist[:1]
                for threads in tlist:
                    label = "%s-%s" % (args.machine, backend)
                    for surface in surfaces:
                        runs_key = "runs_%s" % task
                        runs = entry.get(runs_key, defaults[runs_key])
                        if surface == "cli" and task == "tts":
                            runs = entry.get("runs_tts_cli", defaults["runs_tts_cli"])
                        if args.quick:
                            runs = 2
                        if task == "asr":
                            script = "bench_asr.py" if surface == "python" else "bench_cli_asr.py"
                            argv = [py, str(SCRIPTS / script),
                                    "--model", "@%s" % mid,
                                    "--audio", str(ROOT / entry["audio"]),
                                    "--ref-text-file", str(ROOT / entry["ref_text"]),
                                    "--runs", str(runs),
                                    "--threads", str(threads),
                                    "--label", label]
                            if surface == "cli":
                                argv += ["--bin", args.asr_bin]
                        else:
                            script = "bench_tts.py" if surface == "python" else "bench_cli_tts.py"
                            argv = [py, str(SCRIPTS / script),
                                    "--model", "@%s" % mid,
                                    "--text-file", str(ROOT / entry["text_file"]),
                                    "--lang", entry.get("lang", "zh"),
                                    "--runs", str(runs),
                                    "--threads", str(threads),
                                    "--label", label]
                            if surface == "cli":
                                argv += ["--bin", args.tts_bin]
                            if entry.get("voice"):
                                argv += ["--voice-id", entry["voice"]]
                        if not gpu:
                            argv += ["--cpu"]
                        jobs.append(("%s %s %s t%d %s" % (task, mid, backend, threads, surface), argv))

    print("matrix: %d combinations on machine=%s" % (len(jobs), args.machine),
          file=sys.stderr)
    if args.dry_run:
        for desc, _ in jobs:
            print("  " + desc)
        return 0

    # Resolve models (downloads once, then cache) and rewrite @spec args.
    registry = None
    resolved = {}
    for desc, argv in jobs:
        for i, a in enumerate(argv):
            if isinstance(a, str) and a.startswith("@"):
                spec = a[1:]
                if spec not in resolved:
                    print("resolving %s ..." % spec, file=sys.stderr)
                    resolved[spec], registry = model_path(spec)
                argv[i] = resolved[spec]
            if a == "--voice-id":
                # replace the flag pair with the resolved voice pack path
                vid = argv[i + 1]
                mid = desc.split()[1]
                argv[i] = "--voice"
                argv[i + 1] = voice_path(registry, mid, vid)

    failed = []
    for n, (desc, argv) in enumerate(jobs, 1):
        print("\n[%d/%d] %s" % (n, len(jobs), desc), file=sys.stderr)
        r = sh(argv)
        if r.returncode == 3:
            print("  GUARD FAIL — recorded, continuing", file=sys.stderr)
            failed.append((desc, "guard"))
        elif r.returncode != 0:
            print("  FAILED (rc=%d) — continuing" % r.returncode, file=sys.stderr)
            failed.append((desc, "rc=%d" % r.returncode))

    print("\ndone: %d/%d ok, results in %s" % (
        len(jobs) - len(failed), len(jobs), RESULTS), file=sys.stderr)
    for desc, why in failed:
        print("  FAILED: %s (%s)" % (desc, why), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
