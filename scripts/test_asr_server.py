#!/usr/bin/env python3
"""Smoke and concurrency tests for rs-server ASR HTTP/WS endpoints.

No third-party dependencies are required.

Examples:
  python3 scripts/test_asr_server.py \
      --http http://203.83.233.198:58080 \
      --ws ws://203.83.233.198:58081 \
      --audio 65个字_16k.wav

  python3 scripts/test_asr_server.py --audio 65个字_16k.wav --http-concurrency 8 --http-requests 32
"""

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import random
import socket
import ssl
import statistics
import struct
import sys
import time
import urllib.parse
import wave
from pathlib import Path


GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def now():
    return time.perf_counter()


def json_loads(data):
    if isinstance(data, bytes):
        data = data.decode("utf-8", errors="replace")
    try:
        return json.loads(data)
    except Exception:
        return data


def quantiles(values):
    if not values:
        return {}
    xs = sorted(values)

    def pct(p):
        if len(xs) == 1:
            return xs[0]
        idx = (len(xs) - 1) * p / 100.0
        lo = int(idx)
        hi = min(lo + 1, len(xs) - 1)
        frac = idx - lo
        return xs[lo] * (1.0 - frac) + xs[hi] * frac

    return {
        "count": len(xs),
        "min_s": round(xs[0], 4),
        "median_s": round(statistics.median(xs), 4),
        "p90_s": round(pct(90), 4),
        "p95_s": round(pct(95), 4),
        "max_s": round(xs[-1], 4),
    }


def parse_http_base(base):
    u = urllib.parse.urlparse(base)
    if u.scheme not in ("http", "https"):
        raise ValueError("--http must start with http:// or https://")
    host = u.hostname
    port = u.port or (443 if u.scheme == "https" else 80)
    prefix = u.path.rstrip("/")
    return u.scheme, host, port, prefix


def http_request(base, method, path, body=None, headers=None, timeout=30):
    scheme, host, port, prefix = parse_http_base(base)
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    try:
        conn.request(method, prefix + path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def http_json(base, path, timeout=30):
    status, headers, data = http_request(base, "GET", path, timeout=timeout)
    return status, headers, json_loads(data)


def multipart_file_body(field, file_path):
    boundary = "----RapidSpeechBoundary%016x" % random.getrandbits(64)
    path = Path(file_path)
    data = path.read_bytes()
    parts = [
        ("--" + boundary + "\r\n").encode(),
        ('Content-Disposition: form-data; name="%s"; filename="%s"\r\n' %
         (field, path.name)).encode("utf-8"),
        b"Content-Type: audio/wav\r\n\r\n",
        data,
        b"\r\n",
        ("--" + boundary + "--\r\n").encode(),
    ]
    body = b"".join(parts)
    headers = {
        "Content-Type": "multipart/form-data; boundary=%s" % boundary,
        "Content-Length": str(len(body)),
    }
    return body, headers


def transcribe_once(base, audio, timeout=120):
    body, headers = multipart_file_body("file", audio)
    t0 = now()
    status, resp_headers, data = http_request(
        base, "POST", "/v1/audio/transcriptions", body=body,
        headers=headers, timeout=timeout)
    dt = now() - t0
    return {
        "status": status,
        "latency_s": round(dt, 4),
        "content_type": resp_headers.get("Content-Type") or resp_headers.get("content-type"),
        "body": json_loads(data),
    }


def read_wav_pcm16(path):
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        rate = w.getframerate()
        sampwidth = w.getsampwidth()
        frames = w.getnframes()
        pcm = w.readframes(frames)
    if channels != 1 or rate != 16000 or sampwidth != 2:
        raise ValueError(
            "%s must be 16 kHz mono PCM16 WAV for WS tests; got channels=%d rate=%d sampwidth=%d" %
            (path, channels, rate, sampwidth))
    return pcm, rate, frames


class WebSocketClient:
    def __init__(self, url, timeout=30):
        self.url = urllib.parse.urlparse(url)
        if self.url.scheme not in ("ws", "wss"):
            raise ValueError("WS URL must start with ws:// or wss://")
        self.timeout = timeout
        self.sock = None
        self.rxbuf = b""

    def connect(self):
        host = self.url.hostname
        port = self.url.port or (443 if self.url.scheme == "wss" else 80)
        raw = socket.create_connection((host, port), timeout=self.timeout)
        if self.url.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
        raw.settimeout(self.timeout)
        self.sock = raw
        key = base64.b64encode(os.urandom(16)).decode()
        path = self.url.path or "/"
        if self.url.query:
            path += "?" + self.url.query
        host_header = host if self.url.port is None else "%s:%d" % (host, port)
        req = (
            "GET %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ) % (path, host_header, key)
        raw.sendall(req.encode("ascii"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = raw.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed during websocket handshake")
            head += chunk
            if len(head) > 65536:
                raise ConnectionError("websocket handshake response too large")
        header_end = head.find(b"\r\n\r\n") + 4
        self.rxbuf = head[header_end:]
        header_text = head[:header_end].decode("iso-8859-1", errors="replace")
        status_line = header_text.split("\r\n", 1)[0]
        if " 101 " not in status_line:
            raise ConnectionError("websocket handshake failed: %s" % status_line)
        expected = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        if expected.lower() not in header_text.lower():
            raise ConnectionError("websocket accept key mismatch")

    def close(self):
        if self.sock:
            try:
                self.send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def send_frame(self, opcode, payload):
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x80 | opcode])
        if n < 126:
            header.append(0x80 | n)
        elif n <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + mask + masked)

    def send_text(self, text):
        self.send_frame(0x1, text)

    def send_binary(self, data):
        self.send_frame(0x2, data)

    def recv_exact(self, n):
        chunks = []
        got = 0
        if self.rxbuf:
            take = min(n, len(self.rxbuf))
            chunks.append(self.rxbuf[:take])
            self.rxbuf = self.rxbuf[take:]
            got += take
        while got < n:
            chunk = self.sock.recv(n - got)
            if not chunk:
                raise ConnectionError("connection closed")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def recv_frame(self):
        h = self.recv_exact(2)
        opcode = h[0] & 0x0F
        masked = bool(h[1] & 0x80)
        n = h[1] & 0x7F
        if n == 126:
            n = struct.unpack("!H", self.recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self.recv_exact(8))[0]
        mask = self.recv_exact(4) if masked else b""
        payload = self.recv_exact(n) if n else b""
        if masked:
            payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        if opcode == 0x9:
            self.send_frame(0xA, payload)
            return self.recv_frame()
        if opcode == 0x8:
            raise ConnectionError("server sent websocket close")
        return opcode, payload


def ws_endpoint(base, endpoint, audio, chunk_ms, realtime, timeout, query):
    pcm, rate, frames = read_wav_pcm16(audio)
    chunk_bytes = max(1, int(rate * chunk_ms / 1000)) * 2
    url = base.rstrip("/") + endpoint
    if query:
        url += ("&" if "?" in url else "?") + query.lstrip("?")

    messages = []
    binaries = 0
    first_text_s = None
    final_s = None
    t0 = now()
    ws = WebSocketClient(url, timeout=timeout)
    try:
        ws.connect()
        op, payload = ws.recv_frame()
        if op == 0x1:
            messages.append(json_loads(payload))
            first_text_s = now() - t0
        for off in range(0, len(pcm), chunk_bytes):
            ws.send_binary(pcm[off:off + chunk_bytes])
            if realtime:
                time.sleep(chunk_ms / 1000.0)
            while True:
                ws.sock.settimeout(0.001)
                try:
                    op, payload = ws.recv_frame()
                except socket.timeout:
                    break
                finally:
                    ws.sock.settimeout(timeout)
                if op == 0x1:
                    if first_text_s is None:
                        first_text_s = now() - t0
                    msg = json_loads(payload)
                    messages.append(msg)
                    if isinstance(msg, dict) and msg.get("type") in ("final", "done", "error"):
                        final_s = now() - t0
                elif op == 0x2:
                    binaries += 1
        ws.send_text('{"type":"eos"}')
        end_deadline = now() + timeout
        while now() < end_deadline:
            op, payload = ws.recv_frame()
            if op == 0x1:
                if first_text_s is None:
                    first_text_s = now() - t0
                msg = json_loads(payload)
                messages.append(msg)
                if isinstance(msg, dict) and msg.get("type") in ("final", "done", "error"):
                    final_s = now() - t0
                    if msg.get("type") in ("done", "error") or endpoint == "/asr/stream":
                        break
            elif op == 0x2:
                binaries += 1
        return {
            "ok": True,
            "url": url,
            "audio_seconds": round(frames / rate, 3),
            "first_text_s": None if first_text_s is None else round(first_text_s, 4),
            "final_s": None if final_s is None else round(final_s, 4),
            "text_messages": messages,
            "binary_messages": binaries,
        }
    except Exception as e:
        expected_error = (
            endpoint == "/asr/stream" and
            messages and
            isinstance(messages[-1], dict) and
            messages[-1].get("type") == "error" and
            "does not support streaming" in str(messages[-1].get("error", ""))
        )
        return {
            "ok": expected_error,
            "url": url,
            "error": str(e),
            "expected_error": expected_error,
            "elapsed_s": round(now() - t0, 4),
            "text_messages": messages,
            "binary_messages": binaries,
        }
    finally:
        ws.close()


def run_http_suite(args):
    print("\n== HTTP ==")
    for path in ("/health", "/v1/models"):
        t0 = now()
        try:
            status, headers, body = http_json(args.http, path, timeout=args.timeout)
            print("%s status=%d latency=%.3fs" % (path, status, now() - t0))
            print(json.dumps(body, ensure_ascii=False))
        except Exception as e:
            print("%s ERROR %s" % (path, e))

    print("\n-- single transcription --")
    try:
        result = transcribe_once(args.http, args.audio, timeout=args.timeout)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        print("transcription ERROR %s" % e)

    if args.http_requests <= 0:
        return
    print("\n-- HTTP concurrency: requests=%d concurrency=%d --" %
          (args.http_requests, args.http_concurrency))
    started = now()
    rows = []

    def one(i):
        try:
            r = transcribe_once(args.http, args.audio, timeout=args.timeout)
            r["index"] = i
            return r
        except Exception as e:
            return {"index": i, "status": 0, "latency_s": None, "error": str(e)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.http_concurrency) as pool:
        futs = [pool.submit(one, i) for i in range(args.http_requests)]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            body = r.get("body")
            text = body.get("text") if isinstance(body, dict) else ""
            print("req=%02d status=%s latency=%s text=%s error=%s" %
                  (r["index"], r.get("status"), r.get("latency_s"),
                   text, r.get("error", "")))
    total = now() - started
    lats = [r["latency_s"] for r in rows if r.get("latency_s") is not None and r.get("status") == 200]
    print("summary " + json.dumps({
        "ok": len(lats),
        "total": len(rows),
        "wall_s": round(total, 4),
        "rps": round(len(lats) / total, 4) if total > 0 else None,
        "latency": quantiles(lats),
    }, ensure_ascii=False))
    try:
        status, headers, body = http_json(args.http, "/health", timeout=args.timeout)
        print("post_concurrency_health status=%d" % status)
        print(json.dumps(body, ensure_ascii=False))
    except Exception as e:
        print("post_concurrency_health ERROR %s" % e)


def run_ws_suite(args):
    print("\n== WebSocket ==")
    for endpoint in args.ws_endpoint:
        print("\n-- %s --" % endpoint)
        result = ws_endpoint(args.ws, endpoint, args.audio, args.ws_chunk_ms,
                             args.ws_realtime, args.timeout, args.ws_query)
        print(json.dumps(result, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Test rs-server ASR HTTP and WebSocket endpoints")
    ap.add_argument("--http", default="http://203.83.233.198:58080",
                    help="HTTP base URL")
    ap.add_argument("--ws", default="ws://203.83.233.198:58081",
                    help="WebSocket base URL")
    ap.add_argument("--audio", default="65个字_16k.wav",
                    help="16 kHz mono PCM16 WAV for ASR tests")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--skip-http", action="store_true")
    ap.add_argument("--skip-ws", action="store_true")
    ap.add_argument("--http-concurrency", type=int, default=4)
    ap.add_argument("--http-requests", type=int, default=8)
    ap.add_argument("--ws-endpoint", action="append",
                    choices=["/asr/stream", "/asr/vad"],
                    help="WS endpoint to test; can be repeated. Default: both")
    ap.add_argument("--ws-query", default="",
                    help="query string appended to WS endpoint, e.g. two_pass=0&partial_ms=0")
    ap.add_argument("--ws-chunk-ms", type=int, default=100,
                    help="binary PCM frame size for WS send")
    ap.add_argument("--ws-realtime", action="store_true",
                    help="sleep between WS chunks to simulate microphone realtime")
    args = ap.parse_args()

    if not Path(args.audio).exists():
        print("audio file not found: %s" % args.audio, file=sys.stderr)
        return 2
    if not args.ws_endpoint:
        args.ws_endpoint = ["/asr/stream", "/asr/vad"]

    print("audio=%s" % Path(args.audio).resolve())
    if not args.skip_http:
        run_http_suite(args)
    if not args.skip_ws:
        run_ws_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
