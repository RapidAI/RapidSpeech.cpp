"""Convert a local dots.scribe-mini checkpoint using the shared Qwen3-ASR tower."""

import argparse
from pathlib import Path

from convert_r2t2_to_gguf import convert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", type=Path,
                        help="Fallback for LFS pointers to vocab.json and merges.txt (SHA-256 checked)")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    convert(args.hf_dir, args.output, args.f16, dots=True, tokenizer_dir=args.tokenizer_dir)
