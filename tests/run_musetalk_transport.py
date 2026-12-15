"""Exercise C++ -> actual loopback handler -> C++ with a deterministic model."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

path = Path(__file__).resolve().parents[1] / "tools/musetalk/server.py"
spec = importlib.util.spec_from_file_location("server", path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
seen = []


def infer(image, pcm):
    assert image == bytes([15, 25, 35]) * (256 * 256)
    sample = struct.unpack_from("<h", pcm, 13440 * 2)[0]
    index = sample + 1234
    seen.append(index)
    if index == 1:
        return b"truncated"
    if index == 2:
        raise ValueError("test error")
    if index == 3:
        time.sleep(.4)
    return bytes([31, 72, 220]) * (256 * 256)


class WrongProtocol(server.Handler):
    def do_POST(self):
        self.reply(200, b"x" * len(server.HELLO))


with server.create_server(0, infer) as good, server.HTTPServer(("127.0.0.1", 0), WrongProtocol) as bad:
    for http in (good, bad):
        threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        subprocess.run([sys.argv[1], str(good.server_port), str(bad.server_port)],
                       check=True, timeout=12)
        assert seen == list(range(5)), seen
    finally:
        good.shutdown()
        bad.shutdown()
