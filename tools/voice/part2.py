"""Prepare English examiner clips and run a loopback-only Part 2 practice room."""
import argparse
from contextlib import ExitStack
from copy import copy
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from urllib.parse import urlsplit
import wave
import webbrowser
import zipfile

from prepare import ROOT, prepare_asr
from run import HOST, PROJECT, local_tts
import latentsync_a100 as hd

PAGE = Path(__file__).with_name("part2")
RATE, PREP, TALK = 16000, 60, 120
MAX_BYTES = TALK * RATE * 2
START = "Now, please begin speaking."
INSTRUCTIONS = "You have one minute to prepare. Then speak for up to two minutes."


def prompts(cards):
    yield "start", START
    for card in cards:
        yield card["id"] + "-intro", f'Here is your topic. {card["prompt"]} {INSTRUCTIONS}'
        yield card["id"] + "-end", "Thank you. " + card["followup"]


def synthesize(url, text, path):
    """Only the fixed questions, never the candidate's speech, reach TTS."""
    endpoint = urlsplit(url)
    conn = http.client.HTTPConnection(HOST, endpoint.port, timeout=35)
    try:
        conn.request("POST", endpoint.path, json.dumps({"text": text}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        pcm = response.read(RATE * 2 * 60 + 1)
        if (response.status != 200 or not pcm or len(pcm) % 2 or
                response.getheader("Content-Type", "").split(";")[0] != "application/octet-stream"):
            raise RuntimeError(f"TTS returned invalid PCM (HTTP {response.status})")
    finally:
        conn.close()
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes(pcm)


def render(opt, wav, dest):
    mjpeg = dest.with_suffix(".mjpg")
    subprocess.run([opt.sdk, "render", opt.face_dir, opt.lip_dir, opt.avatar, wav, mjpeg],
                   check=True, timeout=600, stdout=subprocess.DEVNULL)
    with wave.open(str(wav), "rb") as audio:
        seconds = audio.getnframes() / audio.getframerate()
    # The last mel window can end before the last PCM sample. Hold the final
    # image through that tail instead of truncating the examiner's audio.
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "mjpeg", "-framerate", "25",
                    "-i", mjpeg, "-i", wav, "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2,tpad=stop_mode=clone:stop_duration=0.4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "16",
                    "-c:a", "aac", "-t", str(seconds), "-movflags", "+faststart", dest],
                   check=True, timeout=120)


def prepare_clips(opt, cards, prebuilt=None):
    """Compile once per question, voice and renderer. Never render on the answer clock."""
    assets = [opt.avatar, opt.face_dir / "2d106det.onnx",
              *(opt.face_dir / ("scrfd_2.5g_kps-opt2." + ext) for ext in ("bin", "param")),
              *(opt.lip_dir / ("Wav2Lip-SD-GAN-opt." + ext) for ext in ("bin", "param"))]
    video = not opt.audio_only
    if video:
        missing = [str(p) for p in assets if not p.is_file()]
        if missing or not shutil.which("ffmpeg"):
            raise RuntimeError("Provide FFmpeg and the avatar models or use --audio-only. "
                               "Missing files: " + ", ".join(missing))
    # With a shared SDK a renderer change need not relink the bridge.
    libraries = sorted(opt.sdk.parent.glob("*digital_human_core.*"))
    signature = [(str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size)
                 for p in [opt.sdk, *libraries, *assets]] if video else []
    entries = dict(prebuilt or {})
    image_type = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
    if video and opt.avatar.suffix.lower() in image_type:
        entries["/portrait"] = (opt.avatar, image_type[opt.avatar.suffix.lower()])
    opt.cache.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tts = None
        for key, text in prompts(cards):
            if "/clips/" + key in entries:
                continue
            version = json.dumps([4 if video else 3, sys.platform, opt.voice, text, signature]).encode()
            name = hashlib.sha256(version).hexdigest() + (".mp4" if video else ".wav")
            path = opt.cache / name
            if not path.exists():
                if not tts:
                    tts = local_tts(stack, "en", opt.voice)
                print(f"Preparing examiner: {key}", flush=True)
                with TemporaryDirectory(dir=opt.cache) as folder:
                    wav = Path(folder) / "speech.wav"
                    synthesize(tts, text, wav)
                    clip = Path(folder) / name if video else wav
                    if video:
                        render(opt, wav, clip)
                    clip.replace(path)
            entries["/clips/" + key] = (path, "video/mp4" if video else "audio/wav")
    return entries


def examiner_job(opt, cards):
    audio = copy(opt)
    audio.audio_only = True
    files = prepare_clips(audio, cards)
    job = dict(portrait=hd.sha(opt.avatar), clips={})
    for key, line in prompts(cards):
        path = files["/clips/" + key][0]
        with wave.open(str(path)) as stream:
            job["clips"][key] = dict(samples=stream.getnframes(), audio=hd.sha(path), text=line)
    return job, files


def export_examiner(opt, cards):
    job, files = examiner_job(opt, cards)
    with zipfile.ZipFile(opt.export_hd, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("job.json", json.dumps(job))
        bundle.write(opt.avatar, "portrait.jpg")
        for key in job["clips"]:
            bundle.write(files["/clips/" + key][0], key + ".wav")
    print("Examiner pack:", opt.export_hd)


def load_hd(opt, cards):
    job, _ = examiner_job(opt, cards)
    entries = {}
    opt.cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(opt.hd_pack) as bundle:
        info = json.loads(hd.read_member(bundle, "result.json", 131072))
        if (info["model"] != hd.MODEL or info["code"] != hd.CODE or "A100" not in info["gpu"]
                or job["portrait"] != info["portrait"] or not info["clips"]):
            raise ValueError("Wrong LatentSync version, GPU or portrait")
        for key, spec in info["clips"].items():
            expected = job["clips"].get(key)
            if not expected or any(spec[field] != value for field, value in expected.items()):
                raise ValueError("HD clip does not match the current voice and topic")
            with TemporaryDirectory(dir=opt.cache) as tmp:
                clip = Path(tmp) / "preview.mp4"
                clip.write_bytes(hd.read_member(bundle, key + ".mp4", 64 << 20))
                digest = hd.sha(clip)
                if digest != spec["video"] or hd.probe(clip, expected["samples"]) != spec["size"]:
                    raise ValueError("Invalid HD clip")
                dest = opt.cache / ("hd-" + digest + ".mp4")
                clip.replace(dest)
                entries["/clips/" + key] = (dest, "video/mp4")
    print("LatentSync 1.6 clips:", len(entries), "/", len(job["clips"]))
    if len(entries) == len(job["clips"]):
        entries["/portrait"] = (opt.avatar, "image/png" if opt.avatar.suffix.lower() == ".png" else "image/jpeg")
        return entries
    return prepare_clips(opt, cards, entries)


def transcribe(sdk, model_dir, pcm):
    if not pcm or len(pcm) > MAX_BYTES or len(pcm) % 2:
        raise ValueError("Expected 16 kHz mono PCM16LE, up to 120 seconds")
    result = subprocess.run([sdk, "transcribe", model_dir], input=pcm, stdout=subprocess.PIPE,
                            check=True, timeout=180)
    segments = []
    end = 0
    for line in result.stdout.decode("utf-8").splitlines():
        first, last, text = line.split("\t", 2)
        if not end <= int(first) <= int(last) <= len(pcm) // 32:
            raise ValueError("Invalid ASR timestamps")
        end = int(last)
        if text.strip():
            segments.append(dict(start_ms=int(first), end_ms=end, text=text.strip()))
    return dict(text=" ".join(s["text"] for s in segments), segments=segments)


def assessor(sdk, model, folder):
    import scoring
    from listening import SecondListener
    listener = None
    if (folder / "model_quantized.onnx").is_file():
        try:
            listener = SecondListener(folder)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            print(f"Listening check unavailable: {exc}", file=sys.stderr)
    if listener is None:
        print("Partial review only. Install onnxruntime and run tools/voice/prepare_scoring.py.")

    def recognize(pcm):
        data = transcribe(sdk, model, pcm)
        try:
            data["review"] = scoring.analyse(pcm, data, listener)
        except Exception as exc:
            print(f"Review failed: {type(exc).__name__}", file=sys.stderr)
            data["review_error"] = True
        return data

    return recognize


def practice_server(port, cards, clips, recognize):
    files = {"/": (PAGE / "index.html", "text/html; charset=utf-8"),
             "/room.css": (PAGE / "room.css", "text/css"),
             "/room.js": (PAGE / "room.js", "text/javascript"),
             "/capture.js": (PAGE / "capture.js", "text/javascript"), **clips}
    hd_keys = [key.split("/")[-1] for key, (p, _) in clips.items() if p.name.startswith("hd-")]
    config = json.dumps(dict(cards=cards, prep=PREP, talk=TALK, rate=RATE, hd=hd_keys, portrait="/portrait" in clips,
                             video=clips["/clips/start"][1] == "video/mp4")).encode()
    busy = threading.BoundedSemaphore(1)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data=b"", kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; media-src blob:; "
                             "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            host = f"{HOST}:{self.server.server_port}"
            return (self.headers.get("Host") == host and
                    self.headers.get("Origin", "http://" + host) == "http://" + host)

        def do_GET(self):
            if not self.local():
                return self.reply(403)
            if self.path == "/session":
                return self.reply(200, config)
            if self.path == "/favicon.ico":
                return self.reply(204)
            if self.path not in files:
                return self.reply(404)
            path, kind = files[self.path]
            self.reply(200, path.read_bytes(), kind)

        def do_POST(self):
            if not self.local():
                return self.reply(403)
            if self.path != "/answer":
                return self.reply(404)
            if self.headers.get_content_type() != "application/octet-stream":
                return self.reply(415)
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.reply(400)
            if not 0 < size <= MAX_BYTES or size % 2:
                return self.reply(400)
            if not busy.acquire(blocking=False):
                return self.reply(429)
            try:
                self.connection.settimeout(20)
                pcm = self.rfile.read(size)
                if len(pcm) != size:
                    return self.reply(400)
                data = json.dumps(recognize(pcm)).encode()
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                print(f"Recognition failed: {type(exc).__name__}", file=sys.stderr)
                return self.reply(500)
            finally:
                busy.release()
            self.reply(200, data)

    return ThreadingHTTPServer((HOST, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=PROJECT / "build/bin" /
                        ("ielts_part2.exe" if os.name == "nt" else "ielts_part2"))
    parser.add_argument("--models", type=Path, default=ROOT)
    parser.add_argument("--face-dir", type=Path)
    parser.add_argument("--lip-dir", type=Path)
    parser.add_argument("--avatar", type=Path, default=PROJECT / "assets/face.jpg")
    parser.add_argument("--voice", help="English System.Speech or eSpeak NG voice")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audio-only", action="store_true", help="Skip the video models")
    mode.add_argument("--export-hd", type=Path, help="Create an examiner-only ZIP for Colab")
    mode.add_argument("--hd-pack", type=Path, help="Use verified LatentSync examiner clips")
    parser.add_argument("--cache", type=Path, default=PROJECT / "artifacts/part2/examiner")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--port", type=int, default=0, help="Loopback port, 0 picks a free port")
    parser.add_argument("--open", action="store_true", help="Open the local practice page")
    opt = parser.parse_args()
    opt.sdk = opt.sdk.resolve()
    visual = opt.models / "part2"
    if not visual.is_dir():
        visual = opt.models
    opt.face_dir = opt.face_dir or visual / "face"
    opt.lip_dir = opt.lip_dir or visual
    if not 0 <= opt.port <= 65535:
        parser.error("Port must be between 0 and 65535")
    cards = json.loads((PAGE / "cards.json").read_text(encoding="utf-8"))
    if opt.export_hd:
        return export_examiner(opt, cards)
    if not opt.sdk.is_file():
        parser.error("Build the ielts_part2 target with DIGITAL_HUMAN_SHERPA_ROOT and set --sdk")
    model = prepare_asr(opt.models, offline=True, language="en")
    subprocess.run([opt.sdk, "check", model], timeout=60, check=True)
    clips = load_hd(opt, cards) if opt.hd_pack else prepare_clips(opt, cards)
    if opt.prepare_only:
        return
    with practice_server(opt.port, cards, clips, assessor(opt.sdk, model, opt.models / "scoring")) as server:
        url = f"http://{HOST}:{server.server_port}/"
        print(f"Part 2 ready: {url}  (Ctrl+C to stop)", flush=True)
        if opt.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, ImportError, zipfile.BadZipFile, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Part 2 setup failed: {exc}")
