#!/usr/bin/env python3
"""Evaluate rs-server streaming ASR WebSocket CER on AliMeeting-style data.

The script has no third-party Python dependencies. It can read either:
  1. a manifest file with audio/ref pairs, or
  2. AliMeeting-style audio and TextGrid roots, paired by recording stem.

Examples:
  python3 scripts/test_asr_ws_alimeeting_cer.py \
      --ws ws://127.0.0.1:8081 \
      --manifest alimeeting_eval.jsonl \
      --endpoint /asr/stream \
      --realtime

  python3 scripts/test_asr_ws_alimeeting_cer.py \
      --ws ws://127.0.0.1:8081 \
      --audio-root /data/AliMeeting/Test_Ali_far/audio_dir \
      --textgrid-root /data/AliMeeting/Test_Ali_far/textgrid_dir \
      --endpoint /asr/vad \
      --query vad_partial_ms=0\&vad_max_segment_ms=10000
"""

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import wave
from pathlib import Path


GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
TEXTGRID_EMPTY = {"", "<sil>", "<noise>", "<%>", "<->", "sil", "silence"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}


def now():
    return time.perf_counter()


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def json_loads(data):
    if isinstance(data, bytes):
        data = data.decode("utf-8", errors="replace")
    try:
        return json.loads(data)
    except Exception:
        return data


def json_dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class WebSocketClient:
    def __init__(self, url, timeout=30.0):
        self.url = urllib.parse.urlparse(url)
        if self.url.scheme not in ("ws", "wss"):
            raise ValueError("WebSocket URL must start with ws:// or wss://")
        self.timeout = timeout
        self.sock = None
        self.rxbuf = b""

    def connect(self):
        host = self.url.hostname or "127.0.0.1"
        port = self.url.port or (443 if self.url.scheme == "wss" else 80)
        raw = socket.create_connection((host, port), timeout=self.timeout)
        if self.url.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
        raw.settimeout(self.timeout)
        self.sock = raw

        key = base64.b64encode(os.urandom(16)).decode("ascii")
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
                raise ConnectionError("connection closed during WebSocket handshake")
            head += chunk
            if len(head) > 65536:
                raise ConnectionError("WebSocket handshake response too large")
        header_end = head.find(b"\r\n\r\n") + 4
        self.rxbuf = head[header_end:]
        header = head[:header_end].decode("iso-8859-1", errors="replace")
        status_line = header.split("\r\n", 1)[0]
        if " 101 " not in status_line:
            raise ConnectionError("WebSocket handshake failed: %s" % status_line)
        expected = base64.b64encode(
            hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
        if expected.lower() not in header.lower():
            raise ConnectionError("WebSocket accept key mismatch")

    def close(self):
        sock = self.sock
        self.sock = None
        if sock is None:
            return
        try:
            self.send_frame(0x8, b"")
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass

    def send_frame(self, opcode, payload):
        if self.sock is None:
            raise ConnectionError("WebSocket is closed")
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
            raise ConnectionError("server sent WebSocket close")
        return opcode, payload

    def recv_available_text(self, poll_timeout=0.001):
        out = []
        old_timeout = self.sock.gettimeout()
        self.sock.settimeout(poll_timeout)
        try:
            while True:
                try:
                    op, payload = self.recv_frame()
                except socket.timeout:
                    break
                if op == 0x1:
                    out.append(json_loads(payload))
        finally:
            self.sock.settimeout(old_timeout)
        return out


def decode_audio_to_pcm16(path, ffmpeg="ffmpeg", duration=None):
    """Return (pcm_s16le_mono_16k, audio_seconds)."""
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as w:
            channels = w.getnchannels()
            rate = w.getframerate()
            sampwidth = w.getsampwidth()
            frames = w.getnframes()
            pcm = w.readframes(frames)
        if channels == 1 and rate == SAMPLE_RATE and sampwidth == 2:
            if duration is not None:
                pcm = pcm[: int(duration * SAMPLE_RATE) * BYTES_PER_SAMPLE]
                frames = len(pcm) // BYTES_PER_SAMPLE
            return pcm, frames / float(SAMPLE_RATE)
    except wave.Error:
        pass

    if not ffmpeg:
        raise ValueError("%s is not 16 kHz mono PCM16 WAV; pass --ffmpeg" % path)
    if shutil.which(ffmpeg) is None:
        raise ValueError("%s not found, cannot decode %s" % (ffmpeg, path))

    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(p)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-sn", "-dn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "s16le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError("ffmpeg failed for %s: %s" % (path, err))
    pcm = proc.stdout
    return pcm, len(pcm) / float(SAMPLE_RATE * BYTES_PER_SAMPLE)


def ws_url(base, endpoint, query):
    url = base.rstrip("/") + endpoint
    if query:
        url += ("&" if "?" in url else "?") + query.lstrip("?")
    return url


def endpoint_query(args):
    query = args.query.lstrip("?")
    if args.endpoint == "/asr/stream":
        parsed = urllib.parse.parse_qs(query, keep_blank_values=True)
        if "chunk_len" not in parsed:
            extra = "chunk_len=%d" % args.chunk_len
            query = query + ("&" if query else "") + extra
    return query


def collect_prediction(messages, endpoint):
    finals = []
    partial = ""
    errors = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        typ = msg.get("type")
        if typ == "error":
            errors.append(str(msg.get("error", "")))
        elif typ == "final":
            finals.append(str(msg.get("text", "")))
        elif typ == "partial":
            partial = str(msg.get("text", ""))
    if finals:
        sep = "" if endpoint == "/asr/stream" else "\n"
        return sep.join(x for x in finals if x)
    return partial


def transcribe_ws(audio_path, args):
    pcm, audio_s = decode_audio_to_pcm16(audio_path, args.ffmpeg,
                                         duration=args.max_audio_s)
    chunk_samples = max(1, int(SAMPLE_RATE * args.chunk_ms / 1000.0))
    chunk_bytes = chunk_samples * BYTES_PER_SAMPLE
    url = ws_url(args.ws, args.endpoint, endpoint_query(args))
    messages = []
    t0 = now()
    first_message_s = None
    send_s = None
    final_s = None

    ws = WebSocketClient(url, timeout=args.timeout)
    try:
        ws.connect()
        op, payload = ws.recv_frame()
        if op == 0x1:
            first_message_s = now() - t0
            messages.append(json_loads(payload))

        for off in range(0, len(pcm), chunk_bytes):
            ws.send_binary(pcm[off:off + chunk_bytes])
            messages.extend(ws.recv_available_text(args.poll_timeout_s))
            if args.realtime:
                time.sleep(args.chunk_ms / 1000.0)
        send_s = now() - t0

        ws.send_text(json.dumps({"type": "eos"}))
        deadline = now() + args.timeout
        while now() < deadline:
            op, payload = ws.recv_frame()
            if op != 0x1:
                continue
            if first_message_s is None:
                first_message_s = now() - t0
            msg = json_loads(payload)
            messages.append(msg)
            if isinstance(msg, dict) and msg.get("type") in ("done", "error"):
                final_s = now() - t0
                break
            if (args.endpoint == "/asr/stream" and isinstance(msg, dict) and
                    msg.get("type") == "final"):
                final_s = now() - t0
                break
        if final_s is None:
            final_s = now() - t0
        pred = collect_prediction(messages, args.endpoint)
        return {
            "ok": True,
            "pred": pred,
            "audio_s": audio_s,
            "send_s": send_s,
            "first_message_s": first_message_s,
            "final_s": final_s,
            "messages": messages,
        }
    except Exception as exc:
        return {
            "ok": False,
            "pred": collect_prediction(messages, args.endpoint),
            "audio_s": audio_s if "audio_s" in locals() else None,
            "error": str(exc),
            "final_s": now() - t0,
            "messages": messages,
        }
    finally:
        ws.close()


def unescape_textgrid_text(s):
    return s.replace('""', '"').strip()


def read_textgrid(path):
    """Parse Praat long/short TextGrid intervals and return time-sorted text."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    intervals = []

    long_pat = re.compile(
        r"xmin\s*=\s*([-+0-9.eE]+)\s*"
        r"xmax\s*=\s*([-+0-9.eE]+)\s*"
        r"text\s*=\s*\"((?:[^\"]|\"\")*)\"",
        re.DOTALL,
    )
    for m in long_pat.finditer(text):
        start = float(m.group(1))
        end = float(m.group(2))
        utt = unescape_textgrid_text(m.group(3))
        if utt.strip().lower() not in TEXTGRID_EMPTY:
            intervals.append((start, end, utt))

    if not intervals:
        short_pat = re.compile(
            r"^\s*([-+0-9.eE]+)\s*$\n"
            r"^\s*([-+0-9.eE]+)\s*$\n"
            r"^\s*\"((?:[^\"]|\"\")*)\"\s*$",
            re.MULTILINE,
        )
        for m in short_pat.finditer(text):
            start = float(m.group(1))
            end = float(m.group(2))
            utt = unescape_textgrid_text(m.group(3))
            if utt.strip().lower() not in TEXTGRID_EMPTY:
                intervals.append((start, end, utt))

    intervals.sort(key=lambda x: (x[0], x[1], x[2]))
    return " ".join(x[2] for x in intervals)


def read_ref_text(path):
    p = Path(path)
    if p.suffix.lower() == ".textgrid":
        return read_textgrid(p)
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            for key in ("text", "transcript", "ref", "reference"):
                if key in obj:
                    return str(obj[key])
        raise ValueError("cannot find text field in %s" % p)
    return p.read_text(encoding="utf-8", errors="replace")


def split_manifest_line(line):
    line = line.strip()
    if not line:
        return None
    if line.startswith("{"):
        obj = json.loads(line)
        audio = (obj.get("audio") or obj.get("audio_path") or
                 obj.get("wav") or obj.get("wav_path") or obj.get("path"))
        ref = (obj.get("text") or obj.get("transcript") or obj.get("ref") or
               obj.get("reference"))
        ref_path = (obj.get("text_path") or obj.get("ref_path") or
                    obj.get("textgrid") or obj.get("textgrid_path"))
        utt_id = obj.get("id") or obj.get("utt") or obj.get("meeting") or obj.get("uid")
        return utt_id, audio, ref, ref_path
    row = next(csv.reader([line], delimiter="\t"))
    if len(row) < 2:
        row = next(csv.reader([line]))
    if len(row) < 2:
        raise ValueError("manifest line must contain at least audio and text: %s" % line)
    utt_id = None
    if len(row) >= 3 and Path(row[1]).exists():
        utt_id, audio, ref = row[0], row[1], row[2]
    else:
        audio, ref = row[0], row[1]
    return utt_id, audio, ref, None


def load_manifest(path, root=None):
    root = Path(root) if root else None
    items = []
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            parsed = split_manifest_line(line)
            if not parsed:
                continue
            utt_id, audio, ref, ref_path = parsed
            if not audio:
                raise ValueError("missing audio in manifest line %d" % n)
            audio_path = Path(audio)
            if root and not audio_path.is_absolute():
                audio_path = root / audio_path
            if ref_path:
                rp = Path(ref_path)
                if root and not rp.is_absolute():
                    rp = root / rp
                ref = read_ref_text(rp)
            elif ref:
                maybe_ref = Path(str(ref))
                if root and not maybe_ref.is_absolute():
                    maybe_ref = root / maybe_ref
                if maybe_ref.exists():
                    ref = read_ref_text(maybe_ref)
            utt_id = utt_id or audio_path.stem
            items.append({"id": str(utt_id), "audio": str(audio_path), "ref": str(ref or "")})
    return items


def find_audio_files(root):
    files = []
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return files


def load_alimeeting_roots(audio_root, textgrid_root):
    textgrids = sorted(p for p in Path(textgrid_root).rglob("*")
                       if p.is_file() and p.suffix.lower() == ".textgrid")
    audios = sorted(find_audio_files(audio_root))
    audio_by_stem = {p.stem: p for p in audios}
    items = []
    for tg in textgrids:
        audio = audio_by_stem.get(tg.stem)
        if audio is None:
            matches = [p for p in audios if p.stem.startswith(tg.stem)]
            audio = matches[0] if matches else None
        if audio is None:
            continue
        items.append({"id": tg.stem, "audio": str(audio), "ref": read_textgrid(tg)})
    items.sort(key=lambda x: x["id"])
    return items


def is_punc_or_symbol(ch):
    cat = unicodedata.category(ch)
    return cat[0] in ("P", "S") or cat in ("Zs", "Zl", "Zp")


def normalize_text(text, keep_punc=False, case_sensitive=False,
                   ignore_tokens=None):
    text = unicodedata.normalize("NFKC", str(text))
    if ignore_tokens:
        for tok in ignore_tokens:
            if tok:
                text = text.replace(tok, "")
    if not case_sensitive:
        text = text.lower()
    out = []
    for ch in text:
        if ch.isspace():
            continue
        if not keep_punc and is_punc_or_symbol(ch):
            continue
        out.append(ch)
    return "".join(out)


def edit_distance(ref, hyp):
    n = len(ref)
    m = len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def cer(ref, hyp):
    if not ref:
        return (0 if not hyp else len(hyp), 0, 0.0 if not hyp else 1.0)
    dist = edit_distance(ref, hyp)
    return dist, len(ref), dist / float(len(ref))


def load_items(args):
    if args.manifest:
        items = load_manifest(args.manifest, root=args.manifest_root)
    else:
        if not args.audio_root or not args.textgrid_root:
            raise ValueError("provide --manifest or both --audio-root and --textgrid-root")
        items = load_alimeeting_roots(args.audio_root, args.textgrid_root)
    if args.limit > 0:
        items = items[:args.limit]
    if not items:
        raise ValueError("no evaluation items found")
    for item in items:
        if not Path(item["audio"]).exists():
            raise FileNotFoundError(item["audio"])
    return items


def write_jsonl(path, rows):
    if not path:
        return
    p = Path(path)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json_dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description="Test rs-server streaming ASR WebSocket CER on AliMeeting")
    ap.add_argument("--ws", default="ws://127.0.0.1:8081",
                    help="rs-server WebSocket base URL")
    ap.add_argument("--endpoint", choices=["/asr/stream", "/asr/vad"],
                    default="/asr/stream")
    ap.add_argument("--query", default="",
                    help="query string appended to endpoint")
    ap.add_argument("--manifest",
                    help="jsonl/tsv/csv with audio+text or audio+text_path")
    ap.add_argument("--manifest-root",
                    help="base directory for relative manifest paths")
    ap.add_argument("--audio-root",
                    help="AliMeeting audio root, used with --textgrid-root")
    ap.add_argument("--textgrid-root",
                    help="AliMeeting TextGrid root, paired by recording stem")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk-ms", type=int, default=200)
    ap.add_argument("--chunk-len", type=int, default=32,
                    help="/asr/stream model chunk_len query value")
    ap.add_argument("--realtime", action="store_true",
                    help="sleep between chunks to simulate a live stream")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--poll-timeout-s", type=float, default=0.001)
    ap.add_argument("--ffmpeg", default="ffmpeg",
                    help="ffmpeg binary for resampling non-16k-mono WAV")
    ap.add_argument("--max-audio-s", type=float,
                    help="truncate each audio item for quick smoke tests")
    ap.add_argument("--keep-punc", action="store_true",
                    help="keep punctuation/symbols in CER normalization")
    ap.add_argument("--case-sensitive", action="store_true")
    ap.add_argument("--ignore-token", action="append", default=[],
                    help="token removed before CER normalization; repeatable")
    ap.add_argument("--output-jsonl",
                    help="write per-item result rows")
    ap.add_argument("--show-text", action="store_true",
                    help="print normalized ref/hyp text per item")
    args = ap.parse_args()

    if args.chunk_ms <= 0:
        raise SystemExit("--chunk-ms must be positive")

    ignore_tokens = list(TEXTGRID_EMPTY) + args.ignore_token
    items = load_items(args)
    rows = []
    total_edits = 0
    total_chars = 0
    started = now()

    eprint("items=%d endpoint=%s url=%s realtime=%s chunk_ms=%d" %
           (len(items), args.endpoint,
            ws_url(args.ws, args.endpoint, endpoint_query(args)),
            args.realtime, args.chunk_ms))

    for i, item in enumerate(items, 1):
        t0 = now()
        result = transcribe_ws(item["audio"], args)
        ref_norm = normalize_text(item["ref"], args.keep_punc,
                                  args.case_sensitive, ignore_tokens)
        hyp_norm = normalize_text(result.get("pred", ""), args.keep_punc,
                                  args.case_sensitive, ignore_tokens)
        edits, chars, score = cer(ref_norm, hyp_norm)
        total_edits += edits
        total_chars += chars
        row = {
            "id": item["id"],
            "audio": item["audio"],
            "ok": result["ok"],
            "cer": round(score, 6),
            "edits": edits,
            "ref_chars": chars,
            "audio_s": None if result.get("audio_s") is None else round(result["audio_s"], 3),
            "wall_s": round(now() - t0, 3),
            "first_message_s": (None if result.get("first_message_s") is None
                                else round(result["first_message_s"], 3)),
            "send_s": None if result.get("send_s") is None else round(result["send_s"], 3),
            "final_s": None if result.get("final_s") is None else round(result["final_s"], 3),
            "error": result.get("error", ""),
            "ref": item["ref"],
            "hyp": result.get("pred", ""),
            "message_types": [m.get("type") for m in result.get("messages", [])
                              if isinstance(m, dict)],
        }
        rows.append(row)
        running_cer = total_edits / float(total_chars or 1)
        print("%04d/%04d id=%s ok=%s cer=%.2f%% chars=%d wall=%.2fs running=%.2f%%" %
              (i, len(items), item["id"], result["ok"], score * 100.0, chars,
               row["wall_s"], running_cer * 100.0), flush=True)
        if args.show_text:
            print("  REF:", ref_norm)
            print("  HYP:", hyp_norm)

    summary = {
        "items": len(rows),
        "ok": sum(1 for r in rows if r["ok"]),
        "failed": sum(1 for r in rows if not r["ok"]),
        "cer": round(total_edits / float(total_chars or 1), 6),
        "edits": total_edits,
        "ref_chars": total_chars,
        "wall_s": round(now() - started, 3),
        "endpoint": args.endpoint,
        "query": endpoint_query(args),
        "realtime": args.realtime,
        "chunk_ms": args.chunk_ms,
    }
    write_jsonl(args.output_jsonl, rows)
    print("SUMMARY " + json_dumps(summary))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
