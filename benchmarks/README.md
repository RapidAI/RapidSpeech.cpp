# RapidSpeech Benchmarks

Reproducible performance measurements. Every number published in the README
or docs must trace back to a raw JSON file in `results/` produced by these
scripts on named hardware.

## Two measurement surfaces

The same workload is measured through both user-facing surfaces; they are
reported separately, never mixed in one row:

| Surface | What it measures | Scripts |
| --- | --- | --- |
| `python` | the pip package (pybind + numpy overhead); warm/cold split, first-inference latency | `bench_asr.py`, `bench_tts.py` |
| `cli` | the native C++ binaries; every run is a fresh process (always cold) | `bench_cli_asr.py`, `bench_cli_tts.py` |

## Correctness guards

A fast wrong answer is a failure, not a data point:

- **ASR**: transcript is compared to the reference text (normalized CER;
  > 15 % ⇒ guard FAIL, exit code 3).
- **TTS**: output audio is checked for silence, spike-only energy and full
  clipping (the observed kokoro-on-Metal failure modes) ⇒ guard FAIL.

Guard-failed combos appear in the report with **FAIL** and their RTF must
not be quoted.

## Running the matrix

`run_matrix.py` expands `configs/matrix.json` (models × backends × threads ×
surfaces), pulls any missing model through the registry (sha256-verified) and
runs every combination in its own subprocess (honest peak-RSS, crash
isolation). CPU backends sweep thread counts (4/8/16 by default); GPU
backends pin threads at 4.

```bash
# macOS laptop — Metal + CPU, both surfaces (build the C++ CLIs first)
cmake -B build && cmake --build build -j
python benchmarks/run_matrix.py --machine m1pro --backends metal,cpu

# CUDA server — build with -DRS_USE_CUDA=ON (or RS_BACKEND=cuda pip install -e .)
python benchmarks/run_matrix.py --machine a100 --backends cuda,cpu

# Useful switches
#   --surfaces python        only the pip surface
#   --filter kokoro          substring filter on model id
#   --quick                  2 runs, first thread count — protocol check only
#   --dry-run                print the expanded matrix
```

Then copy `benchmarks/results/*.json` from all machines into one checkout and
regenerate the report:

```bash
python benchmarks/scripts/make_report.py benchmarks/results/*.json \
  > benchmarks/reports/latest.md
```

VRAM peak is sampled via `nvidia-smi` polling when present (CUDA boxes);
RAM peak via `ru_maxrss`. GPU name/driver land in the result JSON's `env`.

## Rules

These are binding for any published number (from
`docs/PROJECT-REMEDIATION-CN.md` §6.3):

1. **Name the environment**: hardware, OS, backend, GPU/driver, model file
   and size are captured into every result JSON automatically.
2. **Cold vs warm**: model load (`cold_start_s`) and first inference
   (`first_infer_s`, includes graph alloc + kernel compile) are reported
   separately from warm RTF. The CLI surface is always cold by design.
3. **≥ 5 runs**, report **median and p95** — never only the best run.
   (`--quick` results are protocol checks and must not be published.)
4. **Fixed inputs and seeds**: use the files in `datasets/` unchanged;
   TTS uses seed 42.
5. **Record failures**: crashed, empty-output or guard-failed runs go into
   the JSON `failures` array; they are not silently retried.
6. **Competitor comparisons** must use an equivalent model, precision,
   input and device — otherwise don't publish the comparison.
7. **Tables are generated** by `make_report.py` from the raw JSON, never
   hand-edited. If a competitor is faster on some line, the line stays.

## Directory layout

```
benchmarks/
  configs/     matrix.json — the model × backend × threads × surface sweep
  datasets/    fixed inputs + reference transcripts (never modified in place)
  scripts/     bench_asr / bench_tts / bench_cli_asr / bench_cli_tts /
               make_report / common
  results/     raw JSON, one file per combination per machine per timestamp
  reports/     generated markdown tables
  run_matrix.py
```

## Current coverage

| Platform | ASR | TTS | VAD |
| --- | --- | --- | --- |
| Apple Silicon (Metal) | ✅ measured | ✅ measured | ⬜ planned |
| Apple Silicon (CPU) | ✅ measured | ✅ measured | ⬜ planned |
| Linux NVIDIA (CUDA) | ⬜ awaiting community reproduction | ⬜ | ⬜ |
| Linux/Windows CPU | ⬜ awaiting community reproduction | ⬜ | ⬜ |
| Browser WASM/WebGPU | ⬜ planned | ⬜ | ⬜ |

No hardware, no number — platforms we can't measure are marked "awaiting
community reproduction" rather than estimated. If you run the scripts on one
of the missing platforms, please open a PR adding your `results/*.json`.

Latest report: [reports/2026-07-17-m1pro.md](reports/2026-07-17-m1pro.md)

## Not yet measured

- ASR first-partial latency for streaming models (X-ASR) — needs a
  streaming-aware harness.
- WER/CER against reference transcripts.
- VAD false-positive/false-negative rates.
- TTS first-chunk latency (streaming synthesis).
