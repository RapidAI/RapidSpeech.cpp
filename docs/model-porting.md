# Model Porting Guide

How to add a new model architecture to RapidSpeech.cpp so it can be reviewed
and maintained without the original author. Every new-model PR must ship the
**standard porting package** below — PRs missing pieces will be asked to add
them before review.

## Before you start: admission criteria

A new model enters the main tree when at least one of these holds
(see `docs/PROJECT-REMEDIATION-CN.md` §6.6):

- a concrete user request or downstream project needs it;
- it fills a gap in latency, memory, quality or language coverage that no
  current model covers;
- an external contributor owns the initial port;
- it directly strengthens the flagship workflow (VAD → streaming ASR → TTS).

"The model was just released" is not, by itself, a reason. Open a
[model request issue](.github/ISSUE_TEMPLATE/model-request.yml) first if
you're unsure.

## The standard porting package

A complete port consists of 8 pieces:

| # | Piece | Where |
| --- | --- | --- |
| 1 | Model metadata + license | registry entry + docs header |
| 2 | Conversion script | `scripts/convert_<model>_to_gguf.py` |
| 3 | Minimal load test | `tests/` (constructs the context, checks metadata) |
| 4 | Parity evidence vs the reference implementation | PR description + `scripts/<model>_ref/` |
| 5 | One end-to-end command | docs + PR description |
| 6 | Performance & memory numbers | `benchmarks/results/*.json` |
| 7 | Documentation | `docs/<model>.md` |
| 8 | Known limitations | end of `docs/<model>.md` |

### 1. Metadata and license

Record in `docs/<model>.md`: upstream repo, checkpoint source (exact URL and
revision), license of code **and** weights, languages, sample rate, model
sizes per quantization. If weights can be redistributed, add a registry entry
to `rapidspeech/_registry.json` with size + sha256 (get them from the
ModelScope/HF API, do not compute from your possibly-stale local copy).

### 2. Conversion script

`scripts/convert_<model>_to_gguf.py` must be runnable by someone who is not
you: document required pip deps at the top, take `--input/--output` args, and
fail loudly on unexpected tensor shapes. Watch for the classic traps recorded
in the existing converters:

- HF GPT-2 style `Conv1D` stores `[in, out]` — transpose before writing.
- ggml's `ne[0]`-fastest layout vs host row-major: get one tensor wrong and
  you get plausible-looking noise, not a crash.
- Quantization skip-lists: embeddings and norms usually must stay f16/f32
  (`rs-quantize` patterns).

### 3. Minimal load test

A test that loads the GGUF, checks `arch_name`, sample rate and vocab/tensor
counts. It must run without GPU. If the model is too big for CI, gate it on
an env var pointing at a local file (see `tests/bindings/python/conftest.py`
for the pattern).

### 4. Parity evidence

Show your C++ forward matches the reference implementation:

- per-stage SNR against reference dumps (the house convention:
  `RS_<MODEL>_DUMP_DIR` env + a `compare_snr.py`), or
- exact token/output match on fixed inputs and seeds.

State the numbers in the PR ("encoder 66 dB, tokens exact on 3 inputs").
"Sounds right to me" is not parity evidence.

### 5. One end-to-end command

A single copy-pasteable command from model file to output, e.g.:

```bash
./build/rs-tts-offline -m model.gguf --voice voice.gguf -t "你好" --lang zh -o out.wav
```

### 6. Performance and memory

Run the matching `benchmarks/scripts/bench_*.py` on at least one named
machine and commit the raw JSON to `benchmarks/results/`. Follow the rules in
`benchmarks/README.md` (≥5 runs, median+p95, failures recorded).

### 7 & 8. Documentation and known limitations

`docs/<model>.md` following the shape of the existing ones (e.g.
`docs/kokoro.md`): what it is, how to convert, how to run, architecture notes
for the next maintainer, and an honest **Known limitations** section
(unsupported languages, backend gaps, quantization floors, streaming caveats).

## Code conventions

- C++17, `snake_case` functions, `CamelCase` classes, 4-space indent,
  `#pragma once`.
- New arch lives in `rapidspeech/src/arch/<model>.cpp/.h`, implements the
  `core/` model interface; reuse sub-modules via `tensor_prefix` where
  possible (see CAMPPlus reuse in IndexTTS-2).
- Runtime data files go through `rs::find_data_dir` — never hard-code paths.

## Review flow

1. Open a draft PR early with the conversion script and load test.
2. Maintainer feedback focuses on layout traps and interface fit.
3. Final review needs the full 8-piece package.
4. Target: first external port completes this loop within 7 days of the
   draft PR. If the template blocked you somewhere, say so in the PR — that
   feedback improves this guide.
