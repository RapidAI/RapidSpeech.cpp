#!/usr/bin/env python3
"""HuggingFace-Space-friendly static server with COOP+COEP headers.

WASM pthreads + SharedArrayBuffer require cross-origin isolation; the default
HF static SDK does not reliably set these headers, so this Space uses the
Docker SDK and serves the demo through this tiny shim.

Usage: python3 serve.py [port] [root]
       (defaults: port 7860, root ./public)
"""
import os
import sys
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler


class COOPHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        # `credentialless` is the Chromium 96+ relaxed COEP: it grants
        # crossOriginIsolated (so SharedArrayBuffer / pthreads work) without
        # demanding every subresource send CORP. This is the variant that
        # works reliably inside HuggingFace's iframe wrapper, where
        # `require-corp` is silently downgraded and breaks pthreads.
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        # Allow large model downloads from anywhere
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    root = sys.argv[2] if len(sys.argv) > 2 else "."
    os.chdir(root)
    handler = partial(COOPHandler)
    print(f"Serving {root} on http://0.0.0.0:{port}  (crossOriginIsolated)")
    HTTPServer(("0.0.0.0", port), handler).serve_forever()
