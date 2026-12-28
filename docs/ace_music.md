# ACE Music V1 Flash

Generate a 48 kHz stereo song from a description and optional UTF-8 lyrics. The offline CLI and the C API run the entire pipeline in C++ with ggml. Python is used only for conversion.

## Convert the release

Use the [original checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) with its root configuration, BF16 `lm/` including `loop/`, `dit/` including the tokenizer and layer 18–23 refiners, and `decoder/`. The converter reads these directories directly. No drafter or quantized LM variants are needed.

```sh
python3 -m pip install numpy gguf
mkdir -p models
python3 scripts/convert_ace_music_to_gguf.py /path/to/ACE-Music-V1-Flash models/ace-music-v1-flash-f16.gguf
```

The converter produces one 9.7 GiB GGUF and uses about as much temporary space while writing it. Choose a fresh output path. This file uses RapidSpeech's shared LM and DiT tensor layout. Keep it accessible for the entire generation, as each stage reads its own weights from disk.

## Quantize

Build the quantizer from this checkout so it recognizes Flash's layer names. The two commands below create independent models from the same F16 input.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DRS_BUILD_CLI=ON
cmake --build build --target rs-quantize -j 6
./build/rs-quantize models/ace-music-v1-flash-f16.gguf models/ace-music-v1-flash-q4_k_m.gguf q4_k_m --threads 6
./build/rs-quantize models/ace-music-v1-flash-f16.gguf models/ace-music-v1-flash-q8_0.gguf q8_0 --threads 6
```

The mixed Q4_K_M file is about 3.6 GiB. It uses Q6_K for the shared LM head and token tables, and higher precision for selected value and down projections. Q8_0 is about 5.5 GiB. Both quantize the language model, DiT and text encoders. Both retain the decoder, refiners, loop injection and recurrent convolution weights at source precision.

## Generate

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DRS_BUILD_CLI=ON
cmake --build build --target rs-ttm-offline -j 6

./build/rs-ttm-offline -m models/ace-music-v1-flash-f16.gguf \
    -s "Warm jazz piano, brushed drums, upright bass, instrumental" \
    --seed 42 --max-tokens 250 --ode-steps 16 -o jazz.wav

./build/rs-ttm-offline -m models/ace-music-v1-flash-f16.gguf \
    -s "中文流行民谣，清澈的女声，指弹木吉他" \
    --lyrics-file lyrics.txt --seed 42 --max-tokens 1500 --ode-steps 16 -o song.wav
```

- Omit lyrics for an instrumental. Use `-l` for a short lyric or supply a text file with line breaks and section tags like `[Verse]` and `[Chorus]`.
- Use `--peak-norm 0.95` to leave headroom when writing PCM audio.
- `--max-tokens` caps the song at 25 tokens per second. The range is 2–15000. The default of 9000 allows six minutes. The model can stop early.
- `--ode-steps 16` matches the upstream midpoint recipe with 32 network evaluations per window. The shared CLI default is 32 intervals. Use `--gpu false` to run on CPU.
- The LM prompt including headings must fit 4096 characters and the model context. The DiT sees up to 512 caption and 2048 lyric tokens. When the plan omits the language, the local fallback recognizes Chinese, Japanese kana and Korean Hangul, and otherwise uses English.

For the C API, initialize with `RS_TASK_T2M`, start with `rs_default_music_params()`, then call `rs_set_music_params`, `rs_push_music_input`, `rs_generate_music` and `rs_get_audio_output`. The returned length counts interleaved float samples, so divide by two for the frame count. Copy the PCM before starting another generation or freeing the context.

## Language bindings

Python with the native extension from this checkout (`-DRS_ENABLE_PYTHON=ON`) returns a NumPy array with shape `[frames, 2]`.

```python
import rapidspeech as rs

music = rs.MusicGenerator("models/ace-music-v1-flash-q4_k_m.gguf", use_gpu=True)
music.set_params(seed=42, max_tokens=250, ode_steps=16)
pcm = music.generate("Warm jazz piano and upright bass")
print(music.get_sample_rate(), pcm.shape)
```

Rust exposes `Context::set_music_params` and `Context::generate_music`. The Swift example imports the public C module and writes a floating-point WAV via AVFoundation. Point the dynamic loader at the installed libraries if using a separate native build.

```sh
cargo run --manifest-path rapidspeech/rust/Cargo.toml --example music -- \
    models/ace-music-v1-flash-q8_0.gguf "Jazz piano" jazz-rust.wav "" 250 16

swiftc -I include -L build examples/ttm/swift/main.swift -o build/music-swift
DYLD_LIBRARY_PATH="$PWD/build:$PWD/build/ggml/src:$PWD/build/ggml/src/ggml-metal:$PWD/build/ggml/src/ggml-blas" \
    ./build/music-swift models/ace-music-v1-flash-q4_k_m.gguf "Jazz piano" jazz-swift.wav "" 250 16
```

Node.js with Emscripten mounts the model directory using NODEFS. Use Q4_K_M because WASM32 file offsets are limited to 4 GiB. CPU generation in WASM is slow. Use a short test first.

```sh
# With emsdk activated and Node.js 22
emcmake cmake -S rapidspeech/wasm -B build/ace-wasm -DCMAKE_BUILD_TYPE=Release \
    -DRS_WASM_PTHREADS=ON -DRS_WASM_WEBGPU=OFF -DRS_WASM_T2M=ON
cmake --build build/ace-wasm -j 6
RS_WASM_MODULE=build/ace-wasm/rapidspeech-wasm.js node node-api-example/index.js ttm \
    -m models/ace-music-v1-flash-q4_k_m.gguf -s "Jazz piano" --threads 4 \
    --max-tokens 10 --ode-steps 2 -o jazz-node.wav
```

For a browser worker with WORKERFS, mount the local file and call `await rs.initMounted(path, RS_TASK.T2M, threads)`. Keep the mount live until `rs.free()`. Browser execution has not been tested.

## Test with local weights

```sh
cmake -B build -DRS_BUILD_TESTS=ON
cmake --build build --target test_ace_music_e2e -j 6
RS_ACE_MUSIC_MODEL="$PWD/models/ace-music-v1-flash-f16.gguf" \
    ctest --test-dir build -R '^test_ace_music_e2e$' --output-on-failure
```

Set `RS_ACE_MUSIC_TEST_CPU=1` for the CPU test. Without the model variable, CTest skips this test.

## Scope and attribution

This implementation uses the default two visits to the eight recurrent layers with separate attention and GDN caches. It generates a song plan and music tokens without ABC, then renders overlapping 768-frame windows and decodes the combined latents in chunks. It does not expose streaming, score editing, covers, speculative decoding, or pre-quantized release checkpoints.

The conversion, model graphs, sampling and prompt formats follow [ACE Music V1 Flash at 929bfb7](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/929bfb7546387d5b4a5ef3135612af0c768a3977). Adapted source carries the [Apache 2.0 license](../rapidspeech/src/arch/ace_music/LICENSE.apache) and [acestep.cpp notice](../rapidspeech/src/arch/ace_music/LICENSE.acestep). The original and converted weights are subject to the [ACE Music community license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
