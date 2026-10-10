#!/bin/bash
# TTS benchmark v2: compare new sqrt schedule + CFG anneal vs old cosine.
# Usage: bash scripts/benchmark_v2.sh
set -e

BIN="./build/rs-tts-offline"
MODEL_DIR="./models"
OUT_DIR="./assets/omnivoice"
THREADS=8

mkdir -p "$OUT_DIR"

EN_TEXT="The quick brown fox jumps over the lazy dog."
ZH_TEXT="人工智能正在改变我们与计算机交互的方式。"

MODELS=(
    "f16"
    "q5_k_m"
    "q4_k_m"
    "q3_k"
    "q2_k"
)

STEPS_LIST="8 12 16 24 32 50"

echo "model|type|lang|steps|samples|duration_s|time_ms|rtf|wav" > "$OUT_DIR/benchmark_v2.csv"

for model in "${MODELS[@]}"; do
    MODEL="$MODEL_DIR/omnivoice-$model.gguf"
    if [ ! -f "$MODEL" ]; then
        echo "SKIP: $MODEL not found"
        continue
    fi

    for text_label in "en" "zh"; do
        if [ "$text_label" = "en" ]; then
            TEXT="$EN_TEXT"
        else
            TEXT="$ZH_TEXT"
        fi

        for steps in $STEPS_LIST; do
            WAV="$OUT_DIR/omnivoice-${model}_${text_label}_s${steps}_v2.wav"
            echo "=== $model | $text_label | steps=$steps ==="

            OUTPUT=$("$BIN" -m "$MODEL" -t "$TEXT" -o "$WAV" \
                --n-steps "$steps" --threads "$THREADS" --gpu true 2>&1)

            SAMPLES=$(echo "$OUTPUT" | grep -oE '[0-9]+ samples' | grep -oE '[0-9]+' | head -1)
            DUR=$(echo "$OUTPUT" | grep -oE '\([0-9]+\.[0-9]+ s\)' | grep -oE '[0-9]+\.[0-9]+' | head -1)
            TIME_MS=$(echo "$OUTPUT" | grep -oE '[0-9]+ ms' | grep -oE '[0-9]+' | head -1)
            RTF=$(echo "$OUTPUT" | grep -oE 'RTF: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1)

            echo "$model|$model|$text_label|$steps|${SAMPLES:-0}|${DUR:-0}|${TIME_MS:-0}|${RTF:-0}|$WAV" >> "$OUT_DIR/benchmark_v2.csv"
            echo "  -> samples=$SAMPLES dur=${DUR}s time=${TIME_MS}ms RTF=$RTF"
        done
    done
done

echo "Done. Results in $OUT_DIR/benchmark_v2.csv"
