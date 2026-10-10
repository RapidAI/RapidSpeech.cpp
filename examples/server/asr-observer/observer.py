#!/usr/bin/env python3
"""RapidSpeech ASR soak-test observer.

This tool decodes a live/file audio source with ffmpeg, streams 16 kHz mono
PCM to rs-server's WebSocket ASR endpoint, and serves a browser dashboard with
audio, transcripts, process metrics, and hang/leak hints.

Runtime dependencies:
  - Python standard library
  - ffmpeg in PATH
  - rs-server running separately
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import http.server
import json
import math
import os
import queue
import secrets
import select
import shlex
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional


SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def now_s() -> float:
    return time.time()


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


class MiniWebSocket:
    """Small RFC 6455 client for the rs-server local WebSocket API."""

    def __init__(self, url: str, timeout: float = 10.0):
        self.url = url
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.lock = threading.Lock()

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError("WebSocket URL must start with ws:// or wss://")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        resource = parsed.path or "/"
        if parsed.query:
            resource += "?" + parsed.query

        raw = socket.create_connection((host, port), timeout=self.timeout)
        if parsed.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)

        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        host_header = host if parsed.port is None else f"{host}:{port}"
        request = (
            f"GET {resource} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")
        raw.sendall(request)
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = raw.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed")
            response += chunk
            if len(response) > 65536:
                raise ConnectionError("WebSocket handshake too large")

        header = response.decode("iso-8859-1", errors="replace")
        if " 101 " not in header.split("\r\n", 1)[0]:
            raise ConnectionError(f"WebSocket handshake failed: {header.splitlines()[0]}")
        expected = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest())
        if expected.decode("ascii").lower() not in header.lower():
            raise ConnectionError("WebSocket accept key mismatch")

        raw.settimeout(1.0)
        self.sock = raw

    def _recv_exact(self, n: int) -> bytes:
        if self.sock is None:
            raise ConnectionError("WebSocket is closed")
        out = bytearray()
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise ConnectionError("WebSocket closed")
            out.extend(chunk)
        return bytes(out)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.sock is None:
            raise ConnectionError("WebSocket is closed")
        mask = secrets.token_bytes(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self.lock:
            self.sock.sendall(bytes(header) + mask + masked)

    def recv(self) -> Optional[Any]:
        while True:
            try:
                first = self._recv_exact(2)
            except socket.timeout:
                return None
            b0, b1 = first[0], first[1]
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x1:
                return payload.decode("utf-8", errors="replace")
            if opcode == 0x2:
                return payload
            if opcode == 0x8:
                raise ConnectionError("WebSocket close frame")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue

    def close(self) -> None:
        sock = self.sock
        self.sock = None
        if sock is None:
            return
        try:
            with self.lock:
                sock.sendall(b"\x88\x80" + secrets.token_bytes(4))
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass


class ObserverState:
    def __init__(self, default_rs_ws: str):
        self.default_rs_ws = default_rs_ws.rstrip("/")
        self.lock = threading.Lock()
        self.clients: List[queue.Queue] = []
        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.ffmpeg: Optional[subprocess.Popen] = None
        self.video_ffmpeg: Optional[subprocess.Popen] = None
        self.ws: Optional[MiniWebSocket] = None
        self.status = "idle"
        self.config: Dict[str, Any] = {}
        self.last_metrics: Dict[str, Any] = {}
        self.transcripts: Deque[Dict[str, Any]] = collections.deque(maxlen=200)
        self.alerts: Deque[Dict[str, Any]] = collections.deque(maxlen=100)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "status": self.status,
                "config": dict(self.config),
                "metrics": dict(self.last_metrics),
                "transcripts": list(self.transcripts),
                "alerts": list(self.alerts),
            }

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status
        self.broadcast("status", {"status": status})

    def set_metrics(self, metrics: Dict[str, Any]) -> None:
        with self.lock:
            self.last_metrics = dict(metrics)
        self.broadcast("metrics", metrics)

    def add_client(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=300)
        with self.lock:
            self.clients.append(q)
        return q

    def remove_client(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def broadcast(self, name: str, data: Any) -> None:
        event = (name, data)
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except queue.Empty:
                    pass

    def log(self, message: str) -> None:
        self.broadcast("log", {"time": now_s(), "message": message})

    def alert(self, level: str, message: str) -> None:
        item = {"time": now_s(), "level": level, "message": message}
        with self.lock:
            self.alerts.append(item)
        self.broadcast("alert", item)
        self.log(f"{level.upper()}: {message}")

    def add_transcript(self, item: Dict[str, Any]) -> None:
        with self.lock:
            self.transcripts.append(item)
        self.broadcast("transcript", item)

    def start_session(self, cfg: Dict[str, Any]) -> None:
        self.stop_session(join_timeout=2.0)
        self.stop_event.clear()
        with self.lock:
            self.config = dict(cfg)
            self.last_metrics = {}
            self.transcripts.clear()
            self.alerts.clear()
        self.worker = threading.Thread(target=run_session, args=(self, cfg), daemon=True)
        self.worker.start()

    def stop_session(self, join_timeout: float = 4.0) -> None:
        self.stop_event.set()
        if self.ws is not None:
            try:
                self.ws.send_text(json.dumps({"type": "eos"}))
            except Exception:
                pass
            self.ws.close()
            self.ws = None
        if self.ffmpeg is not None and self.ffmpeg.poll() is None:
            try:
                self.ffmpeg.terminate()
            except OSError:
                pass
        if self.video_ffmpeg is not None and self.video_ffmpeg.poll() is None:
            try:
                self.video_ffmpeg.terminate()
            except OSError:
                pass
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=join_timeout)
        if self.ffmpeg is not None and self.ffmpeg.poll() is None:
            try:
                self.ffmpeg.kill()
            except OSError:
                pass
        if self.video_ffmpeg is not None and self.video_ffmpeg.poll() is None:
            try:
                self.video_ffmpeg.kill()
            except OSError:
                pass
        self.worker = None
        self.ffmpeg = None
        self.video_ffmpeg = None
        self.set_status("idle")


def endpoint_url(base: str, mode: str, chunk_len: int, cfg: Optional[Dict[str, Any]] = None) -> str:
    base = base.rstrip("/")
    if mode == "vad":
        query = urllib.parse.urlencode({
            "vad_threshold": cfg.get("vad_threshold", 0.5) if cfg else 0.5,
            "vad_end_silence_ms": cfg.get("vad_end_silence_ms", 600) if cfg else 600,
            "vad_partial_ms": cfg.get("vad_partial_ms", 600) if cfg else 600,
            "vad_min_segment_ms": cfg.get("vad_min_segment_ms", 500) if cfg else 500,
            "vad_max_segment_ms": cfg.get("vad_max_segment_ms", 0) if cfg else 0,
            "two_pass": 1 if (cfg and cfg.get("two_pass")) else 0,
            "ctc_precheck": 1 if (cfg and cfg.get("ctc_precheck")) else 0,
        })
        return base + "/asr/vad?" + query
    return base + f"/asr/stream?chunk_len={chunk_len}"


def make_ffmpeg_cmd(cfg: Dict[str, Any]) -> List[str]:
    source = str(cfg.get("source", "")).strip()
    if not source:
        raise ValueError("source is required")
    loglevel = str(cfg.get("ffmpeg_loglevel") or "warning")
    realtime = parse_bool(cfg.get("realtime"), True)
    extra = str(cfg.get("ffmpeg_extra") or "").strip()

    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", loglevel]
    if realtime:
        cmd.append("-re")
    if source.startswith(("http://", "https://", "rtmp://", "rtsp://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    if extra:
        cmd += shlex.split(extra)
    cmd += [
        "-i",
        source,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-",
    ]
    return cmd


def make_video_ffmpeg_cmd(cfg: Dict[str, Any]) -> List[str]:
    source = str(cfg.get("source", "")).strip()
    if not source:
        raise ValueError("source is required")
    loglevel = str(cfg.get("ffmpeg_loglevel") or "warning")
    realtime = parse_bool(cfg.get("realtime"), True)
    extra = str(cfg.get("ffmpeg_extra") or "").strip()
    fps = clamp_int(cfg.get("video_fps"), 1, 10, 2)
    width = clamp_int(cfg.get("video_width"), 240, 1920, 640)

    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", loglevel]
    if realtime:
        cmd.append("-re")
    if source.startswith(("http://", "https://", "rtmp://", "rtsp://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    if extra:
        cmd += shlex.split(extra)
    cmd += [
        "-i",
        source,
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={fps},scale={width}:-2",
        "-q:v",
        "5",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    return cmd


def sample_pcm_stats(pcm: bytes) -> Dict[str, float]:
    if len(pcm) < 2:
        return {"rms_db": -120.0, "peak_db": -120.0}
    count = len(pcm) // 2
    vals = struct.unpack("<" + "h" * count, pcm[: count * 2])
    if not vals:
        return {"rms_db": -120.0, "peak_db": -120.0}
    sum_sq = 0.0
    peak = 0
    for v in vals:
        av = abs(v)
        peak = max(peak, av)
        f = v / 32768.0
        sum_sq += f * f
    rms = math.sqrt(sum_sq / len(vals))
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    peak_db = 20.0 * math.log10(max(peak / 32768.0, 1e-6))
    return {"rms_db": round(rms_db, 1), "peak_db": round(peak_db, 1)}


def process_stats(pid: Optional[int]) -> Dict[str, Any]:
    if not pid:
        return {}
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "rss=", "-o", "pcpu=", "-o", "stat=", "-o", "etime="],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return {"pid": pid, "alive": False}
    line = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not line:
        return {"pid": pid, "alive": False}
    parts = line[-1].split(None, 3)
    if len(parts) < 2:
        return {"pid": pid, "alive": True}
    rss_kb = float(parts[0])
    cpu = float(parts[1])
    return {
        "pid": pid,
        "alive": True,
        "rss_mb": round(rss_kb / 1024.0, 1),
        "cpu_pct": round(cpu, 1),
        "stat": parts[2] if len(parts) > 2 else "",
        "etime": parts[3] if len(parts) > 3 else "",
    }


def combined_process_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    alive = [p for p in items if p.get("alive")]
    if not alive:
        return {"alive": False}
    rss = sum(float(p.get("rss_mb") or 0.0) for p in alive)
    cpu = sum(float(p.get("cpu_pct") or 0.0) for p in alive)
    pids = ",".join(str(p.get("pid")) for p in alive if p.get("pid"))
    return {
        "pid": pids,
        "alive": True,
        "rss_mb": round(rss, 1),
        "cpu_pct": round(cpu, 1),
        "stat": "+".join(p.get("stat", "") for p in alive if p.get("stat")),
        "etime": alive[0].get("etime", ""),
    }


def find_listening_pid(ws_base: str) -> Optional[int]:
    parsed = urllib.parse.urlparse(ws_base)
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    try:
        proc = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def rss_slope_mb_per_hour(points: Deque[Dict[str, Any]], key: str) -> Optional[float]:
    usable = [(p["time"], p.get(key, {}).get("rss_mb")) for p in points if p.get(key, {}).get("rss_mb") is not None]
    if len(usable) < 6:
        return None
    xs = [t - usable[0][0] for t, _ in usable]
    ys = [float(v) for _, v in usable]
    span = xs[-1] - xs[0]
    if span < 30.0:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0:
        return None
    slope_per_s = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    return round(slope_per_s * 3600.0, 1)


def receiver_loop(state: ObserverState, ws: MiniWebSocket, last_asr_msg: Dict[str, float]) -> None:
    while not state.stop_event.is_set():
        try:
            msg = ws.recv()
        except Exception as exc:
            if not state.stop_event.is_set():
                state.alert("warn", f"ASR websocket receiver stopped: {exc}")
            return
        if msg is None:
            continue
        last_asr_msg["time"] = now_s()
        if isinstance(msg, bytes):
            continue
        try:
            data = json.loads(msg)
        except json.JSONDecodeError:
            data = {"type": "text", "text": msg}
        data["time"] = now_s()
        state.add_transcript(data)


def video_preview_loop(state: ObserverState, cfg: Dict[str, Any]) -> None:
    proc: Optional[subprocess.Popen] = None
    try:
        cmd = make_video_ffmpeg_cmd(cfg)
        state.log("starting video preview ffmpeg")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            bufsize=0,
        )
        state.video_ffmpeg = proc
        threading.Thread(target=drain_stderr, args=(state, proc, "video ffmpeg"), daemon=True).start()
        fd = proc.stdout.fileno() if proc.stdout else -1
        buf = bytearray()
        frame_count = 0
        while not state.stop_event.is_set():
            if proc.poll() is not None:
                if proc.returncode != 0 and not state.stop_event.is_set():
                    state.alert("warn", f"video preview ffmpeg exited with code {proc.returncode}")
                return
            readable, _, _ = select.select([fd], [], [], 0.25)
            if not readable:
                continue
            data = os.read(fd, 65536)
            if not data:
                return
            buf.extend(data)
            while True:
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2 if start >= 0 else 0)
                if start < 0:
                    if len(buf) > 1024 * 1024:
                        del buf[:-2]
                    break
                if end < 0:
                    if start > 0:
                        del buf[:start]
                    break
                jpg = bytes(buf[start:end + 2])
                del buf[:end + 2]
                frame_count += 1
                state.broadcast(
                    "video",
                    {
                        "time": now_s(),
                        "frame": frame_count,
                        "jpg_b64": base64.b64encode(jpg).decode("ascii"),
                    },
                )
    except Exception as exc:
        if not state.stop_event.is_set():
            state.alert("warn", f"video preview unavailable: {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        if state.video_ffmpeg is proc:
            state.video_ffmpeg = None


def run_session(state: ObserverState, cfg: Dict[str, Any]) -> None:
    source = str(cfg.get("source", "")).strip()
    mode = str(cfg.get("mode") or "stream")
    rs_ws_base = str(cfg.get("rs_ws") or state.default_rs_ws).rstrip("/")
    chunk_len = clamp_int(cfg.get("chunk_len"), 16, 96, 32)
    chunk_ms = clamp_int(cfg.get("chunk_ms"), 40, 1000, 200)
    asr_idle_warn_s = clamp_int(cfg.get("asr_idle_warn_s"), 15, 3600, 180)
    source_idle_warn_s = clamp_int(cfg.get("source_idle_warn_s"), 5, 3600, 30)
    leak_warn_mb_per_hour = float(cfg.get("leak_warn_mb_per_hour") or 200.0)
    video_preview = parse_bool(cfg.get("video_preview"), True)
    rs_pid_cfg = str(cfg.get("rs_pid") or "auto").strip()

    ffmpeg: Optional[subprocess.Popen] = None
    ws: Optional[MiniWebSocket] = None
    receiver: Optional[threading.Thread] = None
    video_thread: Optional[threading.Thread] = None
    metric_history: Deque[Dict[str, Any]] = collections.deque(maxlen=720)
    last_asr_msg = {"time": now_s()}
    last_audio_time = now_s()
    last_metric_time = 0.0
    audio_bytes = 0
    read_buffer = bytearray()
    chunk_bytes = max(320, (SAMPLE_RATE * BYTES_PER_SAMPLE * chunk_ms) // 1000)
    chunk_bytes -= chunk_bytes % 2
    rs_pid: Optional[int] = None

    try:
        if not source:
            raise ValueError("source is required")
        state.set_status("connecting")

        if rs_pid_cfg and rs_pid_cfg != "auto":
            rs_pid = int(rs_pid_cfg)
        else:
            rs_pid = find_listening_pid(rs_ws_base)

        url = endpoint_url(rs_ws_base, mode, chunk_len, cfg)
        state.log(f"connecting to {url}")
        ws = MiniWebSocket(url)
        ws.connect()
        state.ws = ws

        ready_deadline = now_s() + 10.0
        while now_s() < ready_deadline:
            msg = ws.recv()
            if msg is None:
                continue
            if isinstance(msg, str):
                last_asr_msg["time"] = now_s()
                try:
                    data = json.loads(msg)
                except json.JSONDecodeError:
                    data = {"type": "text", "text": msg}
                data["time"] = now_s()
                state.add_transcript(data)
                if data.get("type") == "error":
                    raise RuntimeError(str(data.get("error") or "ASR websocket error"))
                if data.get("type") == "ready":
                    break
        else:
            state.alert("warn", "ASR websocket did not send ready within 10s")

        receiver = threading.Thread(target=receiver_loop, args=(state, ws, last_asr_msg), daemon=True)
        receiver.start()

        cmd = make_ffmpeg_cmd(cfg)
        state.log("starting ffmpeg")
        ffmpeg = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            bufsize=0,
        )
        state.ffmpeg = ffmpeg
        state.set_status("running")
        if rs_pid:
            state.log(f"monitoring rs-server pid {rs_pid}")
        state.log(f"ffmpeg pid {ffmpeg.pid}")

        stderr_thread = threading.Thread(target=drain_stderr, args=(state, ffmpeg, "ffmpeg"), daemon=True)
        stderr_thread.start()
        if video_preview:
            video_thread = threading.Thread(target=video_preview_loop, args=(state, cfg), daemon=True)
            video_thread.start()

        fd = ffmpeg.stdout.fileno() if ffmpeg.stdout else -1
        while not state.stop_event.is_set():
            if ffmpeg.poll() is not None:
                if ffmpeg.returncode != 0:
                    state.alert("error", f"ffmpeg exited with code {ffmpeg.returncode}")
                break

            readable, _, _ = select.select([fd], [], [], 0.25)
            if readable:
                data = os.read(fd, chunk_bytes - len(read_buffer))
                if not data:
                    break
                read_buffer.extend(data)
                last_audio_time = now_s()

            if len(read_buffer) >= chunk_bytes:
                pcm = bytes(read_buffer[:chunk_bytes])
                del read_buffer[:chunk_bytes]
                ws.send_binary(pcm)
                audio_bytes += len(pcm)
                stats = sample_pcm_stats(pcm)
                audio_sec = audio_bytes / float(SAMPLE_RATE * BYTES_PER_SAMPLE)
                state.broadcast(
                    "audio",
                    {
                        "time": now_s(),
                        "sample_rate": SAMPLE_RATE,
                        "audio_sec": round(audio_sec, 3),
                        "rms_db": stats["rms_db"],
                        "peak_db": stats["peak_db"],
                        "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                    },
                )

            t = now_s()
            if t - last_metric_time >= 1.0:
                last_metric_time = t
                metrics = {
                    "time": t,
                    "status": "running",
                    "audio_sec": round(audio_bytes / float(SAMPLE_RATE * BYTES_PER_SAMPLE), 2),
                    "audio_mb": round(audio_bytes / 1024.0 / 1024.0, 2),
                    "last_audio_age_s": round(t - last_audio_time, 1),
                    "last_asr_age_s": round(t - last_asr_msg["time"], 1),
                    "ffmpeg": combined_process_stats([
                        process_stats(ffmpeg.pid),
                        process_stats(state.video_ffmpeg.pid if state.video_ffmpeg else None),
                    ]),
                    "audio_ffmpeg": process_stats(ffmpeg.pid),
                    "video_ffmpeg": process_stats(state.video_ffmpeg.pid if state.video_ffmpeg else None),
                    "rs_server": process_stats(rs_pid),
                    "observer": process_stats(os.getpid()),
                }
                metric_history.append(metrics)
                metrics["rs_rss_slope_mb_h"] = rss_slope_mb_per_hour(metric_history, "rs_server")
                metrics["ffmpeg_rss_slope_mb_h"] = rss_slope_mb_per_hour(metric_history, "ffmpeg")
                state.set_metrics(metrics)

                if metrics["last_audio_age_s"] >= source_idle_warn_s:
                    state.alert("warn", f"no decoded audio for {metrics['last_audio_age_s']}s")
                    last_audio_time = t
                if metrics["last_asr_age_s"] >= asr_idle_warn_s:
                    state.alert("warn", f"no ASR websocket messages for {metrics['last_asr_age_s']}s")
                    last_asr_msg["time"] = t
                slope = metrics.get("rs_rss_slope_mb_h")
                if slope is not None and slope >= leak_warn_mb_per_hour:
                    state.alert("warn", f"rs-server RSS slope is {slope} MB/hour")

        if read_buffer and ws is not None:
            ws.send_binary(bytes(read_buffer))
        if ws is not None:
            try:
                ws.send_text(json.dumps({"type": "eos"}))
            except Exception:
                pass
        state.set_status("stopping")
        time.sleep(0.5)

    except Exception as exc:
        state.alert("error", str(exc))
    finally:
        state.set_status("stopping")
        if ws is not None:
            ws.close()
        if ffmpeg is not None and ffmpeg.poll() is None:
            try:
                ffmpeg.terminate()
                ffmpeg.wait(timeout=3)
            except Exception:
                try:
                    ffmpeg.kill()
                except OSError:
                    pass
        if state.video_ffmpeg is not None and state.video_ffmpeg.poll() is None:
            try:
                state.video_ffmpeg.terminate()
                state.video_ffmpeg.wait(timeout=3)
            except Exception:
                try:
                    state.video_ffmpeg.kill()
                except OSError:
                    pass
        if video_thread is not None and video_thread.is_alive():
            video_thread.join(timeout=1.0)
        state.ws = None
        state.ffmpeg = None
        state.video_ffmpeg = None
        state.set_status("idle")
        state.log("session stopped")


def drain_stderr(state: ObserverState, proc: subprocess.Popen, label: str) -> None:
    if proc.stderr is None:
        return
    while True:
        line = proc.stderr.readline()
        if not line:
            return
        text = line.decode("utf-8", errors="replace").strip()
        if text:
            state.log(label + ": " + text)


class ObserverHandler(http.server.BaseHTTPRequestHandler):
    server_version = "RapidSpeechObserver/1.0"

    def do_HEAD(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            content_len = Path(__file__).with_name("index.html").stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(content_len))
            self.end_headers()
        elif self.path.startswith("/favicon.ico"):
            self.send_response(204)
            self.end_headers()
        elif self.path.startswith("/api/health"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
        else:
            self.send_error(404)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "content-type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            self.serve_index()
        elif self.path.startswith("/favicon.ico"):
            self.send_response(204)
            self.end_headers()
        elif self.path.startswith("/api/events"):
            self.serve_events()
        elif self.path.startswith("/api/state"):
            self.send_json(self.state.snapshot())
        elif self.path.startswith("/api/health"):
            self.send_json({"ok": True, "time": now_s()})
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        try:
            body = self.rfile.read(int(self.headers.get("content-length", "0") or "0"))
            data = json.loads(body.decode("utf-8") or "{}")
        except Exception:
            self.send_json({"ok": False, "error": "invalid json"}, status=400)
            return

        if self.path.startswith("/api/start"):
            try:
                cfg = normalize_config(self.state, data)
                self.state.start_session(cfg)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
                return
            self.send_json({"ok": True, "config": cfg})
        elif self.path.startswith("/api/stop"):
            self.state.stop_session()
            self.send_json({"ok": True})
        else:
            self.send_error(404)

    def serve_index(self) -> None:
        path = Path(__file__).with_name("index.html")
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def serve_events(self) -> None:
        q = self.state.add_client()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.write_event("state", self.state.snapshot())
        try:
            while True:
                try:
                    name, data = q.get(timeout=10)
                    self.write_event(name, data)
                except queue.Empty:
                    self.write_event("ping", {"time": now_s()})
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.state.remove_client(q)

    def write_event(self, name: str, data: Any) -> None:
        payload = b"event: " + name.encode("ascii") + b"\n"
        payload += b"data: " + json_bytes(data) + b"\n\n"
        self.wfile.write(payload)
        self.wfile.flush()

    def send_json(self, data: Any, status: int = 200) -> None:
        content = json_bytes(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[observer] " + fmt % args + "\n")

    @property
    def state(self) -> ObserverState:
        return self.server.state  # type: ignore[attr-defined]


def normalize_config(state: ObserverState, data: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(data.get("mode") or "stream").strip()
    if mode not in ("stream", "vad"):
        mode = "stream"
    cfg = {
        "source": str(data.get("source") or "").strip(),
        "mode": mode,
        "rs_ws": str(data.get("rs_ws") or state.default_rs_ws).strip().rstrip("/"),
        "rs_pid": str(data.get("rs_pid") or "auto").strip(),
        "chunk_len": clamp_int(data.get("chunk_len"), 16, 96, 32),
        "chunk_ms": clamp_int(data.get("chunk_ms"), 40, 1000, 200),
        "realtime": parse_bool(data.get("realtime"), True),
        "source_idle_warn_s": clamp_int(data.get("source_idle_warn_s"), 5, 3600, 30),
        "asr_idle_warn_s": clamp_int(data.get("asr_idle_warn_s"), 15, 3600, 180),
        "leak_warn_mb_per_hour": float(data.get("leak_warn_mb_per_hour") or 200.0),
        "vad_threshold": max(0.0, min(1.0, float(data.get("vad_threshold") or 0.5))),
        "vad_end_silence_ms": clamp_int(data.get("vad_end_silence_ms"), 0, 60000, 600),
        "vad_partial_ms": clamp_int(data.get("vad_partial_ms"), 0, 60000, 600),
        "vad_min_segment_ms": clamp_int(data.get("vad_min_segment_ms"), 0, 60000, 500),
        "vad_max_segment_ms": clamp_int(data.get("vad_max_segment_ms"), 0, 3600000, 0),
        "two_pass": parse_bool(data.get("two_pass"), False),
        "ctc_precheck": parse_bool(data.get("ctc_precheck"), False),
        "video_preview": parse_bool(data.get("video_preview"), True),
        "video_fps": clamp_int(data.get("video_fps"), 1, 10, 2),
        "video_width": clamp_int(data.get("video_width"), 240, 1920, 640),
        "ffmpeg_extra": str(data.get("ffmpeg_extra") or "").strip(),
        "ffmpeg_loglevel": str(data.get("ffmpeg_loglevel") or "warning").strip(),
    }
    if not cfg["source"]:
        raise ValueError("source is required")
    return cfg


class ThreadedHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Any, handler: Any, state: ObserverState):
        super().__init__(server_address, handler)
        self.state = state

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc_type, exc, _ = sys.exc_info()
        if exc_type in (BrokenPipeError, ConnectionResetError) or isinstance(exc, OSError):
            return
        super().handle_error(request, client_address)


def main() -> int:
    parser = argparse.ArgumentParser(description="RapidSpeech ASR observer dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--rs-ws", default="ws://127.0.0.1:8081")
    args = parser.parse_args()

    state = ObserverState(args.rs_ws)
    server = ThreadedHTTPServer((args.host, args.port), ObserverHandler, state)
    url = f"http://{args.host}:{args.port}/"
    print(f"[observer] serving {url}")
    print(f"[observer] default rs-server ws {args.rs_ws}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[observer] stopping")
    finally:
        state.stop_session()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
