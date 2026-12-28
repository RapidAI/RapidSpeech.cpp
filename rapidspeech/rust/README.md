# RapidSpeech.cpp Rust bindings

The `rapidspeech` crate provides `Context` for ASR, offline TTS and text-to-music, `Vad` for voice activity detection, and `Speaker` for CAMPPlus embeddings. The `sys` module exposes the native C API, including streaming TTS, Jev and music generation. The C header declares `rs_asr_stream_set_max_audio_s` without an exported implementation, so that declaration is excluded from the generated Rust API.

## Build and run

Use Rust 1.82 or newer, CMake, a C++17 build toolchain, and libclang. On macOS, Xcode Command Line Tools provide libclang. On Debian and Ubuntu, install `libclang-dev`. On Windows, use the MSVC Rust target, Visual Studio C++ Build Tools, and LLVM. Set `LIBCLANG_PATH` to the directory containing libclang if bindgen cannot find it.

Run the following from the repository root. Cargo builds and stages the shared native library and ggml in its target directory. The native build uses the repository's ggml and cppjieba submodules.

```sh
git submodule update --init --recursive
cargo test --locked --all-targets --manifest-path rapidspeech/rust/Cargo.toml

cargo run --manifest-path rapidspeech/rust/Cargo.toml --example music -- \
    ace-music-v1-flash-q4_k_m.gguf "Instrumental jazz piano" jazz.wav "" 250 16

cargo run --manifest-path rapidspeech/rust/Cargo.toml --example asr -- \
  /path/to/sensevoice.gguf benchmarks/datasets/zh-news-15s.wav

cargo run --manifest-path rapidspeech/rust/Cargo.toml --example tts -- \
  /path/to/omnivoice.gguf 'Hello from RapidSpeech.' output.wav English
```

The ASR example expects a mono WAV at the model's sample rate. The TTS example writes 16-bit WAV at the model's sample rate. Models such as Kokoro use extra data and voice files. Run from the repository root to use its dictionaries and set `RS_KOKORO_VOICE_PATH` for Kokoro voice weights. Pass `Chinese` as the final argument for a Chinese Kokoro model.

The [Jev example](examples/jev.rs) uses the `sys` API for offline language classification and streaming voice activity detection. Both modes take a 16 kHz mono WAV and print JSON. See the [Jev guide](../../docs/audio-jev.md#build-and-convert) for model conversion.

```sh
cargo run --manifest-path rapidspeech/rust/Cargo.toml --example jev -- \
  offline jev-tiny-f16.gguf benchmarks/datasets/zh-news-15s.wav

cargo run --manifest-path rapidspeech/rust/Cargo.toml --example jev -- \
  stream jev-tiny-f16.gguf benchmarks/datasets/zh-news-15s.wav
```

## Add to a Rust project

```toml
[dependencies]
rapidspeech = { path = "../RapidSpeech.cpp/rapidspeech/rust" }
```

```rust
use rapidspeech::{Context, Options, Task};

fn transcribe(pcm: &[f32]) -> rapidspeech::Result<String> {
    let mut context = Context::load("sensevoice.gguf", Task::AsrOffline, Options::default())?;
    context.push_audio(pcm)?;
    if context.process()? {
        context.text_output()
    } else {
        Ok(String::new())
    }
}
```

Load and use each handle on one thread. Audio inputs use mono `f32` PCM in `[-1, 1]`. For TTS, call `audio_output()` after `process()` even when `process()` returns `false`. The final step can still carry PCM. `metadata()` reports the sample rate and channel count. For true streaming ASR, check `supports_asr_stream()` before using the streaming methods.

## Link an existing native build

Set `RAPIDSPEECH_LIB_DIR` to the directory containing the shared library or, on Windows, `rapidspeech-core.lib`. Use a native build from the same checkout. A CMake install tree keeps the library and ggml dependencies together in `lib` on Linux and macOS. On Windows, point `RAPIDSPEECH_LIB_DIR` to `lib` and add the install tree's `bin` directory to `PATH`.

```sh
cmake -B build/rust-native -DBUILD_SHARED_LIBS=ON -DRS_BUILD_CLI=OFF -DRS_BUILD_TESTS=OFF
cmake --build build/rust-native --config Release --parallel
cmake --install build/rust-native --config Release --prefix "$PWD/build/rust-native/install"
RAPIDSPEECH_LIB_DIR="$PWD/build/rust-native/install/lib" \
  cargo test --locked --manifest-path rapidspeech/rust/Cargo.toml
```

For a standalone application, make the shared libraries discoverable through the system loader, for example with `LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS, or DLLs alongside the executable on Windows. For Cargo-built libraries, the build script reports the runtime directory in `DEP_RAPIDSPEECH_CORE_RUNTIME_DIR` to the consuming project's build script.
