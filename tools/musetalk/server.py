"""Loopback-only, single-model worker. Run server.py after fetch_weights.py."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import logging
from pathlib import Path
import socket
from time import perf_counter

IMAGE_BYTES = 256 * 256 * 3
PCM_BYTES = 16000 * 2
HELLO = b"MuseTalk/1.5 PCM16LE-16000-840-160 BGR8-256"


class Handler(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, fmt, *args):
        pass  # No per-frame access logs.

    def reply(self, status, payload=b""):
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path not in ("/v1/ready", "/v1/frame"):
            return self.reply(404)
        probe = self.path == "/v1/ready"
        expected = 0 if probe else IMAGE_BYTES + PCM_BYTES
        if (self.headers.get("Content-Length") != str(expected)
                or self.headers.get("Transfer-Encoding")
                or self.headers.get_content_type() != "application/octet-stream"):
            return self.reply(400)
        if probe:
            return self.reply(200, HELLO)
        payload = self.rfile.read(expected)
        if len(payload) != expected:
            return self.reply(400)
        try:
            frame = self.server.infer(payload[:IMAGE_BYTES], payload[IMAGE_BYTES:])
            if len(frame) != IMAGE_BYTES:
                raise ValueError("Invalid BGR output size")
        except Exception:
            logging.exception("MuseTalk frame failed")
            return self.reply(500)
        try:
            self.reply(200, frame)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass  # C++ timed out or is stopping.


def create_server(port, infer):
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.infer = infer
    return server


def main():
    from fetch_weights import ROOT, prepare
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cuda-mode", choices=("eager", "channels-last", "graph"),
                        help="CUDA only. Default channels-last. Graph capture requires extra VRAM.")
    parser.add_argument("--models", type=Path, default=ROOT)
    args = parser.parse_args()
    prepare(args.models, offline=True)
    from engine import MuseTalk
    infer = MuseTalk(args.models, args.device, args.cuda_mode)
    start = perf_counter()
    # Do not advertise readiness until the complete model has run.
    if len(infer(bytes(IMAGE_BYTES), bytes(PCM_BYTES))) != IMAGE_BYTES:
        raise RuntimeError("Warmup failed")
    with create_server(args.port, infer) as server:
        print(f"MuseTalk ready on {server.server_address}, device={args.device}, "
              f"mode={infer.mode}, warmup={perf_counter()-start:.2f}s", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
