"""CLI / registry / downloader unit tests.

Pure-Python: no network, no models, no native module required.
The package __init__ tolerates a missing compiled extension exactly so
these (and `rapidspeech doctor`) can run everywhere.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import rapidspeech.python.download as dl
import rapidspeech.python.registry as reg
from rapidspeech.python.cli import build_parser


# ──────────────────────────────────────────────────────────────────────
# registry
# ──────────────────────────────────────────────────────────────────────
def test_registry_loads_and_has_defaults():
    r = reg.load_registry()
    for task in ("asr", "tts", "vad"):
        name = r.default_model(task)
        assert name in r.models


def test_registry_resolve_default_variant():
    r = reg.load_registry()
    f = r.resolve("funasr-nano")
    assert f.filename == "funasr-nano-q4_k_m.gguf"
    assert f.size_bytes > 0
    assert len(f.sha256) == 64
    assert f.urls and all(u.startswith("http") for _, u in f.urls)


def test_registry_resolve_explicit_variant():
    r = reg.load_registry()
    f = r.resolve("kokoro-zh:q8_0")
    assert f.filename == "kokoro-v1_1-zh-q8_0.gguf"


def test_registry_resolve_voice():
    r = reg.load_registry()
    v = r.resolve_voice("kokoro-zh", "zf_001")
    assert v.filename == "kokoro-voice-zf_001.gguf"
    assert r.default_voice("kokoro-zh") == "zf_001"


def test_registry_unknown_model_has_hint():
    r = reg.load_registry()
    with pytest.raises(reg.RegistryError) as ei:
        r.resolve("no-such-model")
    assert ei.value.hint  # actionable


def test_registry_unknown_variant_has_hint():
    r = reg.load_registry()
    with pytest.raises(reg.RegistryError) as ei:
        r.resolve("funasr-nano:q99_x")
    assert "q4_k_m" in (ei.value.hint or "")


def test_registry_source_order_env(monkeypatch):
    r = reg.load_registry()
    monkeypatch.setenv("RAPIDSPEECH_SOURCE", "huggingface,modelscope")
    f = r.resolve("silero-vad")
    assert f.urls[0][0] == "huggingface"
    monkeypatch.delenv("RAPIDSPEECH_SOURCE")
    f = r.resolve("silero-vad")
    assert f.urls[0][0] == "modelscope"


def test_registry_hf_endpoint_mirror(monkeypatch):
    r = reg.load_registry()
    monkeypatch.setenv("RAPIDSPEECH_HF_ENDPOINT", "https://hf-mirror.com")
    f = r.resolve("silero-vad")
    hf = dict(f.urls)["huggingface"]
    assert hf.startswith("https://hf-mirror.com/")


def test_registry_entries_are_complete():
    """Every variant/voice must carry size, sha256 and >=1 source (WP1
    registry acceptance: machine-readable and verifiable)."""
    r = reg.load_registry()
    def check(entry):
        assert isinstance(entry["size_bytes"], int) and entry["size_bytes"] > 0
        assert len(entry["sha256"]) == 64
        assert entry["files"]
    for name, m in r.models.items():
        assert m["task"] in ("asr", "tts", "vad", "speaker")
        assert m["default_variant"] in m["variants"]
        for v in m["variants"].values():
            check(v)
        for v in m.get("voices", {}).values():
            check(v)


# ──────────────────────────────────────────────────────────────────────
# downloader
# ──────────────────────────────────────────────────────────────────────
PAYLOAD = b"rapidspeech-test-payload-" * 100  # 2500 bytes


class _RangeHandler(BaseHTTPRequestHandler):
    """Tiny file server with Range support (mimics ModelScope/HF)."""

    def do_GET(self):
        data = PAYLOAD
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def http_server():
    srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield "http://127.0.0.1:%d/f.gguf" % srv.server_port
    srv.shutdown()


def _resolved(url, sha=None):
    return reg.ResolvedFile(
        name="test:latest",
        filename="test-file.gguf",
        size_bytes=len(PAYLOAD),
        sha256=sha or hashlib.sha256(PAYLOAD).hexdigest(),
        urls=[("local", url)],
    )


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPIDSPEECH_HOME", str(tmp_path))
    return tmp_path


def test_download_and_verify(http_server, cache):
    p = dl.ensure_file(_resolved(http_server), quiet=True)
    assert p.read_bytes() == PAYLOAD
    # Second call: served from cache, no network needed.
    assert dl.ensure_file(_resolved("http://0.0.0.0:1/dead"), quiet=True) == p


def test_download_resumes_partial(http_server, cache):
    part = dl.models_dir() / "test-file.gguf.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:1000])
    p = dl.ensure_file(_resolved(http_server), quiet=True)
    assert p.read_bytes() == PAYLOAD


def test_download_hash_mismatch_rejected(http_server, cache):
    bad = _resolved(http_server, sha="0" * 64)
    with pytest.raises(dl.DownloadError) as ei:
        dl.ensure_file(bad, quiet=True)
    assert "sha256 mismatch" in str(ei.value)
    assert not (dl.models_dir() / "test-file.gguf").exists()


def test_download_offline_mode(cache, monkeypatch):
    monkeypatch.setenv("RAPIDSPEECH_OFFLINE", "1")
    with pytest.raises(dl.DownloadError) as ei:
        dl.ensure_file(_resolved("http://0.0.0.0:1/dead"), quiet=True)
    assert ei.value.hint  # actionable


def test_download_size_mismatch_detected(cache):
    d = dl.models_dir()
    d.mkdir(parents=True)
    (d / "test-file.gguf").write_bytes(b"truncated")
    with pytest.raises(dl.DownloadError) as ei:
        dl.ensure_file(_resolved("http://0.0.0.0:1/dead"), quiet=True)
    assert "size" in str(ei.value)


# ──────────────────────────────────────────────────────────────────────
# CLI surface
# ──────────────────────────────────────────────────────────────────────
def test_cli_parser_has_all_subcommands():
    parser = build_parser()
    for cmd in ("doctor", "models", "pull", "transcribe", "speak", "serve"):
        args = parser.parse_args(
            [cmd] + {"pull": ["x"], "transcribe": ["a.wav"],
                     "speak": ["hi"]}.get(cmd, []))
        assert args.cmd == cmd
        assert callable(args.func)


def test_cli_models_runs_without_native(capsys):
    from rapidspeech.python.cli import main
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "funasr-nano:q4_k_m" in out
    assert "kokoro-zh:q4_k_m" in out
