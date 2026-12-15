"""A stalled first token must not hold up interruption for a second."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
import threading


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        started.set()
        release.wait(timeout=2)


if __name__ == "__main__":
    started = threading.Event()
    release = threading.Event()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(.01,))
        worker.start()
        try:
            subprocess.run([sys.argv[1], f"http://127.0.0.1:{srv.server_port}/stall"],
                           check=True, timeout=5)
            if not started.is_set():
                raise RuntimeError("The client never contacted the server")
        finally:
            release.set()
            srv.shutdown()
            worker.join()
