#!/bin/bash
# TTS benchmark: measure RTF across models and diffusion steps.
# Usage: bash scripts/benchmark_tts.sh

set -e

BIN="./build/rs-tts-offline"
MODEL_DIR="./models"
OUT_DIR="./assets/omnivoice"
THREADS=8

mkdir -p "$OUT_DIR"

# Test sentences
EN_TEXT="The quick brown fox jumps over the lazy dog."
ZH_TEXT="人工智能正在改变我们与计算机交互的方式。"

# Models to test (name:suffix:steps)
MODELS=(
    "f16::16 32 50"
    "q5_k_m::16 32 50"
    "q4_k_m::16 32 50"
    "iq3_xxs::16 32 50"
    "q3_k::16 32 50"
    "q2_k::16 32 50"
)

# Output results header
echo "model|type|lang|steps|samples|duration_s|time_ms|rtf|wav" > "$OUT_DIR/benchmark.csv"

for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    rest="${entry#*:}"
    steps_list="${rest#*:}"
    suffix="${rest%%:*}"

    MODEL="$MODEL_DIR/omnivoice-$name.gguf"
    [ -z "$suffix" ] && MODEL="$MODEL_DIR/omnivoice-$name.gguf" || MODEL="$MODEL_DIR/omnivoice-$name.gguf"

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

        for steps in $steps_list; do
            WAV="$OUT_DIR/omnivoice-${name}_${text_label}_s${steps}.wav"
            echo "=== $name | $text_label | steps=$steps ==="

            OUTPUT=$("$BIN" -m "$MODEL" -t "$TEXT" -o "$WAV" \
                --n-steps "$steps" --threads "$THREADS" --gpu true 2>&1)

            # Parse output
            SAMPLES=$(echo "$OUTPUT" | grep -oE '[0-9]+ samples' | grep -oE '[0-9]+' | head -1)
            DUR=$(echo "$OUTPUT" | grep -oE '\([0-9]+\.[0-9]+ s\)' | grep -oE '[0-9]+\.[0-9]+' | head -1)
            TIME_MS=$(echo "$OUTPUT" | grep -oE '[0-9]+ ms' | grep -oE '[0-9]+' | head -1)
            RTF=$(echo "$OUTPUT" | grep -oE 'RTF: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1)

            echo "$name|$name|$text_label|$steps|${SAMPLES:-0}|${DUR:-0}|${TIME_MS:-0}|${RTF:-0}|$WAV" >> "$OUT_DIR/benchmark.csv"
            echo "  -> samples=$SAMPLES dur=${DUR}s time=${TIME_MS}ms RTF=$RTF"
        done
    done
done

echo "Done. Results in $OUT_DIR/benchmark.csv"
