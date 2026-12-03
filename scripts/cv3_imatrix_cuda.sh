#!/bin/bash
# CV3 imatrix collection + activation-aware quantization on CUDA.
#
# Builds a CUDA flavor of rs-imatrix + rs-quantize, runs the 40-sentence
# zh+en corpus across N seeds through CV3's LM + Flow DiT, then re-quantizes
# the f16 model at several bit widths with the resulting importance matrix.
#
# Usage:
#   bash scripts/cv3_imatrix_cuda.sh [model.gguf] [output_dir]
#
# Defaults:
#   model       = ./models/cv3-ours.gguf
#   output_dir  = ./models/cv3-imat
#
# Env overrides:
#   N_SEEDS=8         number of seeds per sentence (~40 * N_SEEDS passes)
#   THREADS=8         CPU threads passed to rs-imatrix
#   BUILD_DIR=build-cuda
#   QUANT_TYPES="q4_k_m q3_k q2_k_m"   space-separated rs-quantize types
#   VOICE=...         optional baked voice GGUF (overrides default_voice)
#   TEXT_LIST=...     optional text-list file (lang\ttext per line)
#   SKIP_BUILD=1      reuse existing build-cuda
#   SKIP_IMATRIX=1    reuse existing imatrix .dat

set -euo pipefail

MODEL="${1:-./models/cv3-ours.gguf}"
OUT_DIR="${2:-./models/cv3-imat}"

N_SEEDS="${N_SEEDS:-8}"
THREADS="${THREADS:-8}"
BUILD_DIR="${BUILD_DIR:-build-cuda}"
QUANT_TYPES="${QUANT_TYPES:-q4_k_m q3_k q2_k_m}"

IMATRIX_FILE="$OUT_DIR/cv3.imatrix.dat"

if [ ! -f "$MODEL" ]; then
    echo "[cv3-imatrix] Model not found: $MODEL" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

# ---- 1. Build ----
if [ -z "${SKIP_BUILD:-}" ]; then
    echo "[cv3-imatrix] Configuring CUDA build at $BUILD_DIR..."
    cmake -B "$BUILD_DIR" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
    echo "[cv3-imatrix] Building rs-imatrix + rs-quantize..."
    cmake --build "$BUILD_DIR" --target rs-imatrix rs-quantize -j"$(nproc)"
fi

IMATRIX_BIN="$BUILD_DIR/bin/rs-imatrix"
QUANTIZE_BIN="$BUILD_DIR/bin/rs-quantize"

if [ ! -x "$IMATRIX_BIN" ]; then IMATRIX_BIN="$BUILD_DIR/rs-imatrix"; fi
if [ ! -x "$QUANTIZE_BIN" ]; then QUANTIZE_BIN="$BUILD_DIR/rs-quantize"; fi

# ---- 2. Collect imatrix ----
if [ -z "${SKIP_IMATRIX:-}" ] || [ ! -f "$IMATRIX_FILE" ]; then
    EXTRA_ARGS=()
    [ -n "${VOICE:-}" ]     && EXTRA_ARGS+=(--voice "$VOICE")
    [ -n "${TEXT_LIST:-}" ] && EXTRA_ARGS+=(--text-list "$TEXT_LIST")

    echo "[cv3-imatrix] Collecting imatrix → $IMATRIX_FILE"
    echo "[cv3-imatrix]   model=$MODEL n_seeds=$N_SEEDS threads=$THREADS"
    "$IMATRIX_BIN" \
        -m "$MODEL" \
        -o "$IMATRIX_FILE" \
        --gpu \
        --threads "$THREADS" \
        --n-seeds "$N_SEEDS" \
        "${EXTRA_ARGS[@]}"
else
    echo "[cv3-imatrix] Reusing existing $IMATRIX_FILE"
fi

# ---- 3. Re-quantize ----
BASE="$(basename "$MODEL" .gguf)"
for qt in $QUANT_TYPES; do
    OUT="$OUT_DIR/${BASE}-${qt}-imat.gguf"
    echo "[cv3-imatrix] Quantizing → $OUT  (type=$qt)"
    "$QUANTIZE_BIN" \
        "$MODEL" \
        "$OUT" \
        "$qt" \
        --imatrix "$IMATRIX_FILE"
done

echo "[cv3-imatrix] Done. Outputs in $OUT_DIR:"
ls -lh "$OUT_DIR"
