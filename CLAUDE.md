# CLAUDE.md

## Build Commands
- Build all: `cmake -B build && cmake --build build -j$(nproc)`
- Build specific: `cmake --build build --target <target> -j$(nproc)`
- Quantize: `./build/bin/rs-quantize <input.gguf> <output.gguf> <type>`
- Debug build: `cmake -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build -j$(nproc)`

## Code Style
- C++17, use `snake_case` for functions/variables, `CamelCase` for classes
- Headers: `#pragma once`, include what you use
- Braces: Allman style for namespaces/functions, Egyptian style for control flow
- No trailing whitespace, 4-space indentation (no tabs)
- Use `struct` for POD/weight bundles, `class` for active objects (implied in .cpp)

## Architecture
```
rapidspeech/src/
  arch/       — Model implementations (sensevoice, silero_vad, omnivoice, etc.)
  core/       — Context, model interface, processor
  frontend/   — Audio processing (STFT, mel), text processing
  utils/      — Logging, WAV I/O, miniaudio
  c_api/      — C API for Swift/Kotlin bindings
```

### Key Files
- `rapidspeech/src/arch/omnivoice.cpp/.h` — OmniVoice TTS: LLM forward, MaskGIT diffusion, DAC vocoder, HuBERT voice cloning
- `rapidspeech/src/arch/dac_metal.mm` — Metal fused kernels for DAC vocoder (macOS only, ~30 dispatches vs ggml's ~300)
- `rapidspeech/src/arch/llm_model.h/.cpp` — LLM graph builder (Qwen3 etc.)
- `rapidspeech/src/arch/llm_graph.h/.cpp` — Graph result/builder
- `rapidspeech/src/arch/xasr.h/.cpp + xasr_zipformer.cpp` — X-ASR: Zipformer2 transducer ASR (zh-en, punctuation/casing), offline + true chunked streaming from one GGUF
- `examples/asr/rs-asr-online.cpp` — true streaming ASR CLI (X-ASR only: per-layer caches, partial results; `--chunk-len 16..192` fbank frames)
- `examples/tts/rs-tts-offline.cpp` — TTS offline CLI
- `scripts/convert_omnivoice_to_gguf.py` — Convert PyTorch OmniVoice to GGUF
- `scripts/convert_xasr_to_gguf.py` — Convert X-ASR deployed weights to GGUF (weights must come from the ONNX release via `scripts/xasr_ref/extract_onnx_weights.py`, NOT pretrained.pt — different checkpoint)

### X-ASR notes
- Frontend: kaldi fbank POVEY, snip_edges=false, mel 20–7600 Hz, no LFR/CMVN, PCM in [-1,1] (sherpa-onnx conventions); model owns its AudioProcessor (`use_external_frontend`)
- Offline = full-context forward; streaming = chunked with 19×6+2 cached tensors, left_context=96@50Hz; greedy transducer decode (host predictor: embedding + grouped conv k=2 + ReLU)
- Parity harness: `scripts/xasr_ref/` (PT reference, per-stage dumps via `RS_XASR_DUMP_DIR`, fbank override via `RS_XASR_LOAD_FBANK`, `compare_snr.py`)

### OmniVoice TTS Pipeline
1. **Encode** (PushText → tokenize → BuildPrompt → RunDiffusionDecode):
   - BPE tokenizer → text tokens + style tokens → cond/uncond batch
   - 28-layer Qwen3-0.6B bidirectional Transformer
   - 32-step MaskGIT diffusion with CFG (scale=2.0)
   - Generates acoustic tokens [T×8] (8 RVQ codebooks)
2. **Decode** (RunVocoder):
   - RVQ decode → fc2 (1024→256) → init_conv1d (256→1024)
   - 5 upsampling DAC blocks (strides 8,5,4,2,3; channels 1024→32)
   - Each block: conv_transpose → 3× ResUnit (snake→conv→snake→conv) → snake→conv1d
   - final snake → final conv1d (1 channel) → tanh → 24kHz waveform

## DAC Vocoder Performance
- macOS: Metal fused kernel (~30 dispatches, fastest on Apple Silicon)
- Linux/Win: GPU scheduler by default (CUDA/Vulkan); set `RS_DAC_BACKEND=cpu` to force CPU
- Metal DAC is always used on macOS unless unavailable (falls back to ggml graph on CPU)

凡事删除操作必须获得我的许可