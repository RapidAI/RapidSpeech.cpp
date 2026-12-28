"""Exercise a local rs-server with ACE Music and Chinese TTS, using a test library."""
import io
import json
import sys
import time
import urllib.error
import urllib.request
import wave


def request(path, body=None, status=200, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json", **(headers or {})})
    try:
        response = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        payload = response.read()
        assert response.status == status, (path, response.status, payload[:256])
        return json.loads(payload) if response.headers.get_content_type() == "application/json" else payload


def wait_for(job, expected):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        info = request("/api/studio/jobs/" + job["id"])
        if info["status"] == expected:
            return info
        assert info["status"] not in ("failed", "cancelled", "done"), info
        time.sleep(0.2)
    raise TimeoutError(job["id"])


def check_audio(job, channels):
    info = wait_for(job, "done")
    path = "/api/studio/audio/" + job["id"]
    wav = request(path)
    assert request(path, status=206, headers={"Range": "bytes=23-1023"}) == wav[23:1024]
    with wave.open(io.BytesIO(wav)) as audio:
        assert audio.getnchannels() == channels == info["channels"]
        assert audio.getframerate() == info["rate"]
        assert audio.getnframes() > 0 and any(audio.readframes(audio.getnframes()))
    assert max(info["peaks"]) == 255


def check_transcription(voice, model):
    # Build a multi-segment input from the real synthesis result.
    with wave.open(io.BytesIO(request("/api/studio/audio/" + voice["id"]))) as audio:
        assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
        rate = model["rate"]
        pcm = audio.readframes(audio.getnframes())
        raw = b"".join(pcm[2*i:2*i+2] for i in
                       (n * audio.getframerate() // rate for n in range(audio.getnframes() * rate // audio.getframerate())))
    block = raw + bytes(rate)
    payload = block * (13 * rate * 2 // len(block) + 1)
    boundary = "rs-test-form"
    data = (b'--rs-test-form\r\nContent-Disposition: form-data; name="params"\r\n\r\n' +
            json.dumps({"rate": rate}).encode() +
            b'\r\n--rs-test-form\r\nContent-Disposition: form-data; name="audio"; filename="test.pcm"\r\n\r\n' +
            payload + b'\r\n--rs-test-form--\r\n')
    request("/api/asr/transcribe", {"rate": rate}, 400)
    job = request("/api/asr/transcribe", data, 202, {"Content-Type": "multipart/form-data; boundary=" + boundary})
    result = wait_for(job, "done")
    assert result["text"].strip() and "<|" not in result["text"]
    assert len(result["segments"]) > 1
    previous = 0
    for part in result["segments"]:
        assert previous <= part["start"] < part["end"] <= result["duration"]
        previous = part["end"]
    check_audio(job, 1)


if __name__ == "__main__":
    base = sys.argv[1].rstrip("/")
    models = request("/api/studio/models")
    assert models["ttm"][0]["arch"] == "ace-music-v1-flash" and models["tts"]
    assert b"RapidSpeech Studio" in request("/studio")
    request("/api/studio/library", status=403, headers={"Origin": "https://example.org"})
    music = "/api/ttm/generate"
    speech = "/api/tts/generate"
    request(music, {"style": "piano", "max_tokens": 0}, 400)
    request(music, {"model": "/unconfigured.gguf", "style": "piano"}, 400)
    request(speech, {"input": "   "}, 400)
    first = request(music, {"style": "jazz piano"}, 202)
    wait_for(first, "running")
    queued = request(speech, {"input": "取消排队"}, 202)
    for job in [queued, first]:
        request("/api/studio/jobs/" + job["id"] + "/cancel", {}, 200)
        wait_for(job, "cancelled")
        request("/api/studio/audio/" + job["id"], status=404)
    song = request(music, {"style": "Warm jazz piano with upright bass, soft brushed drums, instrumental",
                           "seed": 42, "max_tokens": 25, "ode_steps": 2}, 202)
    voice = request(speech, {"input": "欢迎使用语音工作台。"}, 202)
    check_audio(song, 2)
    check_audio(voice, 1)
    if models.get("asr"):
        check_transcription(voice, models["asr"])
    assert request("/v1/audio/speech", {"input": "你好。", "language": "Chinese"})[:4] == b"RIFF"
    assert {song["id"], voice["id"]} <= {j["id"] for j in request("/api/studio/library")}
    print("Studio integration passed")
