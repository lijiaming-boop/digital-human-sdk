"""Optional Linux test with PortAudio, ALSA, real Mandarin ASR and SDK publishing.

Use a private FIFO as the microphone. Stub chat, TTS and MuseTalk to control the
reply duration and inspect the exact messages after a speech interruption.
"""
import argparse
from contextlib import ExitStack
import io
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mock_dialog_service as mock
from musetalk.server import create_server


class Dialog(mock.Handler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/tts" and len(self.server.requests) == 1:
            # Four seconds of audio. The second recording should cut it short.
            pcm = b"\x20\x02" * 64000
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)
            return
        if self.path == "/v1/chat/completions":
            self.server.requests.append(json.loads(body))
        self.rfile = io.BytesIO(body)
        super().do_POST()


def replay(folder, args, chat, inference):
    fifo = folder / "input.raw"
    os.mkfifo(fifo)
    config = folder / "alsa.conf"
    config.write_text(f'''pcm.null {{ type null }}
pcm.!default {{
    type file
    slave.pcm "null"
    file "/dev/null"
    infile "{fifo}"
    format "raw"
    hint {{ show on description "Virtual microphone" }}
}}
''')
    clips = []
    for number in [0, 1]:
        path = ROOT / f"models/asr/zipformer-zh/test_wavs/{number}.wav"
        clips.append(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                    "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]))
    # Split at the long pauses in these two pinned recordings. Keep exactly
    # one utterance per section, independent of the CTC decoder chunk phase.
    audio = (clips[0][:1700 * 64] + bytes(2000 * 64) + clips[1][1900 * 64:]
             + bytes(3000 * 64) + clips[0][3200 * 64:])
    output = folder / "result.flv"
    url = f"http://127.0.0.1:{chat.server_port}"
    cmd = [sys.executable, str(ROOT / "tools/voice/run.py"), "--sdk", args.sdk,
           "--face-dir", args.face_dir, "--chat-url", url + "/v1/chat/completions",
           "--tts-url", url + "/tts", "--musetalk-port", str(inference.server_port),
           "--output", str(output)]
    log = folder / "test.log"
    # The ALSA device is probed and reopened. Keep the FIFO alive across probes.
    with log.open("wb") as out, fifo.open("r+b", buffering=0) as pipe:
        os.set_blocking(pipe.fileno(), False)
        env = dict(os.environ, ALSA_CONFIG_PATH=str(config), NO_PROXY="127.0.0.1")
        with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, start_new_session=True,
                              stdout=out, stderr=subprocess.STDOUT) as proc:
            try:
                deadline = time.monotonic() + 60
                offset = 0
                ready = False
                quit_sent = False
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Timed out waiting for microphone or shutdown")
                    if not ready:
                        # Feeding during device probing can overflow PortAudio.
                        ready = b"Microphone active." in log.read_bytes()
                        if not ready:
                            time.sleep(.02)
                            continue
                    chunk = audio[offset:offset + 1280] or bytes(1280)
                    if pipe.write(chunk):
                        offset += len(chunk)
                    if not quit_sent and offset > len(audio) + 16000 * 4 * 3:
                        proc.stdin.write(b"/quit\n")
                        proc.stdin.flush()
                        quit_sent = True
                    time.sleep(.02)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
    text = log.read_text(errors="replace")
    if proc.returncode or "interrupted=1 failed=0 barge_ins=1" not in text or "Mic dropped blocks=0" not in text:
        raise RuntimeError(text)
    requests = chat.requests
    lengths = [len(r["messages"]) for r in requests]
    if lengths != [2, 2, 4] or not all(r["stream"] for r in requests):
        raise RuntimeError(f"Unexpected history: {lengths}\n{text}")
    if requests[2]["messages"][1] != requests[1]["messages"][-1]:
        raise RuntimeError("The completed turn is missing from history")
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_name:packet=pts,stream_index",
        "-of", "json", str(output)]))
    if {s["codec_name"] for s in streams["streams"]} != {"h264", "aac"}:
        raise RuntimeError("Expected H.264 and AAC")
    for index in [0, 1]:
        pts = [p["pts"] for p in streams["packets"] if p["stream_index"] == index]
        if not pts or pts != sorted(set(pts)):
            raise RuntimeError("Missing or nonmonotonic timestamps")
    for line in text.splitlines():
        if line.startswith(("Voice ", "Mic ", "[PASS]", "[ASR final]")):
            print(line)
    print("Message counts:", lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", default=str(ROOT / "build/bin/realtime_avatar_conversation"))
    parser.add_argument("--face-dir", default=str(ROOT / "models/face"))
    with ExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        chat = stack.enter_context(mock.ThreadingHTTPServer(("127.0.0.1", 0), Dialog))
        chat.requests = []
        inference = stack.enter_context(create_server(0, lambda face, pcm: face))
        for server in (chat, inference):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        replay(Path(folder), parser.parse_args(), chat, inference)
