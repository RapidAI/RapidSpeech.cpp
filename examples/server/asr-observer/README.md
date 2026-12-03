# RapidSpeech ASR Observer

Browser dashboard for long-running ASR stability tests.

It pulls a live or file audio source with `ffmpeg`, streams 16 kHz mono PCM to
`rs-server` over WebSocket, and shows:

- source audio waveform and optional monitor playback
- low-FPS live video preview for source verification
- `/asr/stream` or `/asr/vad` transcript events
- `rs-server`, `ffmpeg`, and observer RSS/CPU
- source idle, ASR idle, and RSS growth slope alerts

The tool is intentionally separate from `rs-server` so it can be used as a
soak-test harness without changing the production/example server.

## Build rs-server

```bash
cmake -B build && cmake --build build --target rs-server -j
```

Run `rs-server` with the model path you want to test:

```bash
./build/rs-server \
  --asr-model /path/to/xasr.gguf \
  --vad-model /path/to/silero-or-firered-vad.gguf \
  --host 127.0.0.1 \
  --port 8080
```

`rs-server` uses HTTP on `8080` and WebSocket on `8081` by default.

## Start the observer

```bash
python3 examples/asr-observer/observer.py \
  --host 127.0.0.1 \
  --port 8090 \
  --rs-ws ws://127.0.0.1:8081
```

Open:

```text
http://127.0.0.1:8090/
```

## Inputs

The source field is passed to `ffmpeg -i`, so it can be a local file, HLS
playlist, RTMP/RTSP stream, or any other input supported by the installed
`ffmpeg`.

Examples:

```text
/Users/me/audio.wav
https://example.com/live/playlist.m3u8
rtmp://example.com/live/stream
```

For platforms that hide the real media URL, resolve it before starting the
observer, for example with `yt-dlp -g`, then paste the resulting media URL.

The video preview runs a second lightweight `ffmpeg` process that extracts JPEG
frames from the same source. It defaults to 2 FPS at 640 px width, which is
enough to verify that the transcript matches the live channel without adding too
much load. Disable `video preview` in the UI if you want a pure audio soak test.

## Endpoints

- `/asr/stream` tests true streaming X-ASR.
- `/asr/vad` tests VAD-segmented streaming through the server path.

When `/asr/vad` is selected, the VAD fields in the left panel are sent as
WebSocket query overrides to `rs-server`: threshold, partial interval, minimum
segment duration, maximum segment duration, end-silence/hangover duration,
`two pass`, and `CTC precheck`.
Increase `VAD silence ms` when live speech is being cut into tiny fragments.
The two-pass options are useful with FunASR-Nano: partials use the fast CTC
decoder, while final segment text can be re-decoded with the LLM.

This observer does not directly drive `rs-asr-online` or `rs-asr-vad-online`
CLI binaries because those CLIs currently accept WAV files or microphone
devices, not stdin PCM. The server endpoints exercise the same model paths in a
form that is easier to observe from a browser.

## Interpreting Alerts

- `no decoded audio`: `ffmpeg` is alive but the observer has not received PCM.
  This often means the live stream stalled.
- `no ASR websocket messages`: audio is flowing, but the server has not sent
  ready/partial/final/error messages for the configured window.
- `RSS slope`: linear trend over recent samples. Treat it as a triage signal,
  then confirm with a longer run and a profiler.

For overnight tests, keep a terminal log as well as the browser page. The
browser is for live observability; the terminal output is the durable audit
trail.
