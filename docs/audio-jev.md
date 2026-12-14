# Qwen-Audio-3.1-Jev-Tiny

RapidSpeech.cpp runs Jev-Tiny locally through ggml. The same F16 or quantized GGUF
supports complete-clip classification and streaming decisions. Both commands
accept the upstream JSON request fields for `choice`, `noul`, and `score`.

## Build and convert

```sh
cmake -B build
cmake --build build --target audio-jev-offline audio-jev-online
python -m pip install gguf numpy safetensors
python scripts/convert_audio_jev_to_gguf.py /path/to/Qwen-Audio-3.1-Jev-Tiny jev-tiny-f16.gguf
```

Use the full Hugging Face checkpoint. If the local `tokenizer.json` is a
Git LFS pointer, download the matching file and pass its path with
`--tokenizer /path/to/tokenizer.json`. The converter checks its SHA-256 when
the checkpoint contains an export manifest. The native commands load the
converted GGUF directly. [Official Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)

## Quantized GGUF

```sh
cmake --build build --target rs-quantize audio-jev-offline audio-jev-online rs-server
./build/rs-quantize jev-tiny-f16.gguf jev-tiny-q4_k_m.gguf q4_k_m
./build/audio-jev-offline --model jev-tiny-q4_k_m.gguf --input examples/audio-jev/choice.json
```

The same quantized model also works with `audio-jev-online --model` and
`rs-server --jev-model`. The quantizer compresses the token embedding and
the large encoder and decoder projections. The convolution kernels, audio
adaptor, decision heads, and small recurrent gate projections keep their
original precision.

| Format | GGUF size |
| --- | ---: |
| Q8_0 | 968 MiB |
| Q6_K | 759 MiB |
| Q5_K_M | 686 MiB |
| Q4_K_M | 607 MiB |
| Q3_K_M | 464 MiB |
| Q2_K_M | 399 MiB |

On the bundled 15.1 s Mandarin news clip, all six formats returned
Mandarin Chinese offline and emitted all 95 streaming decisions. At a VAD
threshold of 0.5, Q8_0 matched the F16 decision on all 95 chunks. Q6_K,
Q5_K_M, Q4_K_M, Q3_K_M, and Q2_K_M differed on 2, 2, 4, 44, and 44 chunks,
respectively. These results are from one clip on Apple Metal.

## Offline classification

```sh
./build/audio-jev-offline --model jev-tiny-f16.gguf --input examples/audio-jev/choice.json
```

The request accepts one or two WAV files, resolves relative paths against the
request file, and writes one JSON response. Choice preserves the order of the
options in the request. Noul returns a probability. Score returns an expected
level and supports the optional `score_values` mapping. Add `--audio clip.wav` to
supply a single WAV from the command line. WAV input uses the project's WAV
reader and is resampled to mono at 16 kHz.

## Streaming decisions

```sh
./build/audio-jev-online --model jev-tiny-f16.gguf --input examples/audio-jev/vad.json
```

Use `--audio -` to receive live 16 kHz mono signed little-endian PCM16 on stdin.
For example, FFmpeg can feed a recording as it decodes it.

```sh
ffmpeg -v error -re -i clip.wav -f s16le -ac 1 -ar 16000 - |
  ./build/audio-jev-online --model jev-tiny-f16.gguf --input examples/audio-jev/vad.json --audio -
```

The command emits one JSON line per 160 ms with the step number, sample
position, timestamp, and response. It reuses the decoder's attention and
recurrent state as chunks arrive. Set `pad_final_chunk` in the request or pass
`--pad-final-chunk` to process an incomplete final chunk. Its timestamp uses the
actual audio length. The maximum context is 2048 tokens, including the prompt,
with two tokens consumed per streaming step. The upstream streaming examples
cover voice activity and rolling SNR. [Upstream streaming protocol](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/streaming.md)

Both commands select a ggml GPU when available. Use `--backend cpu` to force
CPU inference and `--threads N` to set the CPU thread count.

## Server and browser

```sh
cmake --build build --target rs-server
./build/rs-server --jev-model jev-tiny-f16.gguf --port 8765 --ws-port 8766
```

Open [the Jev workbench](http://127.0.0.1:8765/jev/). Upload audio or choose a
sample to fill in the question, answer criteria, and audio. The offline samples
follow the Choice, Noul, and Score tabs. Streaming offers voice activity and
rolling SNR samples and accepts microphone input on localhost. The Mandarin
news sample is served locally and the other recordings are fetched from the
[official Jev demo](https://qwenaudio.github.io/qwen-audio-jev/).
File streaming sends 160 ms packets at the audio's pace and draws a probability
timeline. The slider selects a previous decision.

The server reports inference time in milliseconds. RTF is inference seconds
divided by the actual audio duration. Streaming reports cumulative inference
time, cumulative RTF, the first chunk's compute time, and the latest chunk's
compute time. These timings include feature extraction and model computation.
File decoding, model loading, network transfer, packet arrival, and time
waiting for a different request are outside this measurement.

Responses also report `frontend_ms` (PCM to log-mel), `encoder_ms`,
`decoder_ms`, `frontend_wait_ms`, and `model_wait_ms`. Streaming reports
these fields for the current chunk. Jev reserves a separate frontend slot for
streaming. The primary scheduler prioritizes streaming and gives a waiting offline
request a turn after up to eight consecutive streaming jobs.

For offline CUDA traffic on an RTX 4090 Laptop GPU, start with four CPU frontend
workers and four CUDA workers. The example allows up to 288 HTTP connection
workers for burst testing.

```sh
./build/rs-server --jev-model jev-tiny-q8_0.gguf \
  --jev-frontend-workers 4 --jev-cuda-workers 4 --http-threads 288
```

`--jev-frontend-workers` defaults to the smaller of `--threads` and four.
`--jev-cuda-workers` counts the primary scheduler and defaults to one.
Additional workers share model weights and keep separate CUDA streams, schedulers
and temporary buffers. Offline requests can run on any worker. Streaming
continues to use the primary scheduler. Use `--http-threads` to allow more
simultaneous HTTP connections while keeping model concurrency bounded.

Experimental offline CUDA microbatching is opt-in via `--jev-batch-size N`
(1–8, default 1) and `--jev-batch-wait-ms N` (default 2). Requests with the
same decision head, token count, and ordered clip frame counts can share one
encoder and decoder batch. The wait controls when to dispatch a partial batch
once an execution slot is available. Response `metrics.batch_size` reports
the actual batch size, and `model_wait_ms` includes batching and scheduler
waits. Encoder and decoder times are measured for the entire batch.

On the RTX 4090 Laptop GPU with Jev Q8_0 and 15.1-second clips, the single-request
path gave higher throughput. Batched CUDA kernels can also change probabilities
and labels near decision boundaries. Keep batch size 1 for this configuration
and validate results on representative inputs before enabling batching.

- `GET /v1/audio/jev` returns the model, audio parameters, and WebSocket address.
- `POST /v1/audio/jev` accepts multipart `request` (JSON) and one or two
  `audio` parts (raw signed 16-bit little-endian PCM, 16 kHz mono).
- `/audio/jev/stream` on the WebSocket port accepts
  `{"type":"start","request":{...}}`, then PCM16 binary messages of up to
  65,536 bytes, then `{"type":"finish"}`. The server replies with `ready`,
  `decisions`, and `done`. The last two carry a `steps` array. The request
  can set `pad_final_chunk: true` to process a partial last chunk.

API and binding requests supply audio separately from the JSON. Supported JSON
fields include `task`, `question`, `criteria`, `question_id`, `audio_roles`,
and `score_values`.

## Bindings

### Python (native)

Build or install the project with `RS_ENABLE_PYTHON=ON`. Pass one-dimensional
mono 16 kHz NumPy arrays.

```python
from rapidspeech import JevModel

model = JevModel("jev-tiny-f16.gguf")
choice = {
    "task": "choice",
    "question": "What language is spoken?",
    "criteria": ["Mandarin Chinese", "English", "Japanese"],
}
print(model.classify(choice, pcm))  # Optional second_pcm supplies a comparison clip.

session = model.stream({
    "task": "noul",
    "question": "Is human speech active now?",
    "pad_final_chunk": True,
})
for packet in pcm_packets:
    for step in session.push_audio(packet):
        print(step)
for step in session.finish():
    print(step)
```

### C and Swift (native)

The public `rapidspeech.h` header declares the `rs_jev_*` functions. Each
stream retains its model and returns JSON arrays. Free each response with
`rs_jev_json_free`. Swift imports the same API as `CRapidSpeech` through
`include/module.modulemap`. The
[Swift example](../examples/audio-jev/swift/main.swift) shows offline and
streaming calls.

### Rust (native)

The [Rust example](../rapidspeech/rust/examples/jev.rs) uses `rapidspeech::sys`
for offline language classification and streaming voice activity detection.
Run it with `cargo run --manifest-path rapidspeech/rust/Cargo.toml --example jev`.
See the [Rust usage examples](../rapidspeech/rust/README.md#build-and-run) for
the arguments to each mode.

### JavaScript and Node.js (server client)

The browser and Node.js use the same `JevClient` transport. Node.js 22+ has a
built-in WebSocket. On Node.js 18 or 20, pass the WebSocket implementation
from the `ws` package as the second constructor argument.

```js
import { JevClient } from "./node-api-example/jev.mjs";

const jev = new JevClient("http://127.0.0.1:8765");
const choice = {
    task: "choice",
    question: "What language is spoken?",
    criteria: ["Mandarin Chinese", "English", "Japanese"],
};
console.log(await jev.classify(choice, [pcm16Bytes]));

const stream = await jev.stream({ ...choice, pad_final_chunk: true }, console.log);
for (const packet of pcm16Packets) stream.push(packet);
await stream.finish();
```

Send binary packets of at most 65,536 bytes for streaming.
