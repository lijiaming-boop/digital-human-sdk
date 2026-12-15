"""Start a private llama.cpp, speech synthesizer, MuseTalk and C++ voice session."""
import argparse
from contextlib import ExitStack
import http.client
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from prepare import QWEN, ROOT, prepare_asr, prepare_qwen

PROJECT = ROOT.parent
TOOLS = PROJECT / "tools"
HOST = "127.0.0.1"


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def service(stack, cmd, number, kind):
    print(f"Starting {kind} on {HOST}:{number}", flush=True)
    process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    stack.callback(stop, process)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{kind} exited with status {process.returncode}")
        if kind == "ffplay":
            # Do not probe with connect(): the player accepts only one publisher.
            with socket.socket() as sock:
                try:
                    sock.bind((HOST, number))
                except OSError:
                    return process
        else:
            conn = http.client.HTTPConnection(HOST, number, timeout=1)
            try:
                if kind == "MuseTalk":
                    conn.request("POST", "/v1/ready", b"", {"Content-Type": "application/octet-stream"})
                else:
                    conn.request("GET", "/health")
                response = conn.getresponse()
                response.read()
                if response.status == 200:
                    return process
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
        time.sleep(.15)
    raise TimeoutError(f"{kind} not ready within 240 seconds")


def local_tts(stack, language, voice=None):
    number = port()
    if os.name == "nt":
        default = "Microsoft Zira Desktop" if language == "en" else "Microsoft Huihui Desktop"
        cmd = ["powershell.exe", "-NoProfile", "-File", str(TOOLS / "windows_tts_service.ps1"),
               "-Port", str(number), "-Voice", voice or default]
    else:
        default = "en-gb" if language == "en" else "cmn"
        cmd = [sys.executable, str(TOOLS / "espeak_tts_service.py"),
               "--port", str(number), "--voice", voice or default]
    service(stack, cmd, number, "TTS")
    return f"http://{HOST}:{number}/tts"


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path,
                        default=PROJECT / "build/bin" / ("realtime_avatar_conversation" +
                                 (".exe" if os.name == "nt" else "")))
    parser.add_argument("--avatar", type=Path, default=PROJECT / "assets/face.jpg")
    parser.add_argument("--face-dir", type=Path, default=ROOT / "face")
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--gpu-layers", type=int, default=0,
                        help="Qwen3 layers on GPU. Default reserves GPU for MuseTalk.")
    parser.add_argument("--chat-url", help="Reuse an existing llama.cpp chat completions endpoint")
    parser.add_argument("--tts-url", help="Reuse an existing 16 kHz PCM16 /tts endpoint")
    parser.add_argument("--voice", help="eSpeak NG or Windows System.Speech voice name")
    parser.add_argument("--language", choices=("zh", "en"), default="zh",
                        help="Choose the recognizer, default TTS voice and conversation prompt")
    parser.add_argument("--musetalk-port", type=int, help="Reuse an existing local worker")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cuda-mode", choices=["eager", "channels-last", "graph"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--wav", type=Path, action="append", help="Repeat to replay successive turns")
    source.add_argument("--list-mics", action="store_true", help="List PortAudio inputs and exit")
    source.add_argument("--mic-device", type=int, help="PortAudio input device number")
    parser.add_argument("--endpoint-ms", type=int, default=1000,
                        help="ASR trailing silence in milliseconds (100..2000)")
    parser.add_argument("--vad-rms-permille", type=int, default=20,
                        help="Barge-in RMS threshold in thousandths of full scale (1..999)")
    parser.add_argument("--output", help="New .flv file or RTSP/RTMP URL. Default opens FFplay.")
    return parser.parse_args()


def run(opt, stack):
    if opt.list_mics:
        return subprocess.run([str(opt.sdk.resolve()), "--list-mics"]).returncode
    if not (100 <= opt.endpoint_ms <= 2000 and 1 <= opt.vad_rms_permille <= 999):
        raise ValueError("Invalid endpoint duration or VAD threshold")
    if opt.gpu_layers < 0 or (opt.mic_device is not None and opt.mic_device < 0):
        raise ValueError("GPU layers and device number must be nonnegative")
    if opt.device == "cpu" and opt.cuda_mode:
        raise ValueError("--cuda-mode needs --device cuda")
    if opt.musetalk_port is not None and not 1 <= opt.musetalk_port <= 65535:
        raise ValueError("Invalid MuseTalk port")
    if opt.musetalk_port and opt.cuda_mode:
        raise ValueError("Set the CUDA mode on the external MuseTalk worker")
    for path in [opt.sdk, opt.avatar, *(opt.wav or []),
                 *(opt.face_dir / name for name in ("scrfd_2.5g_kps-opt2.bin",
                    "scrfd_2.5g_kps-opt2.param", "2d106det.onnx"))]:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = opt.output
    protocol = "rtmp"
    if output:
        if output.startswith(("rtsp://", "rtsps://")):
            protocol = "rtsp"
        elif not output.startswith(("rtmp://", "rtmps://")):
            protocol = "file"
            path = Path(output)
            if path.exists() or path.suffix.lower() != ".flv":
                raise ValueError("--output requires a new .flv path or RTSP/RTMP URL")
            path.parent.mkdir(parents=True, exist_ok=True)
    elif not shutil.which("ffplay"):
        raise RuntimeError("Install FFplay or specify --output")
    asr_dir = prepare_asr(ROOT, offline=True, language=opt.language)
    chat = opt.chat_url
    if not chat:
        prepare_qwen(ROOT, offline=True)
        number = port()
        service(stack, [opt.llama_server, "-m", str(ROOT / "llm" / QWEN),
                        "--host", HOST, "--port", str(number), "--jinja",
                        "--reasoning-budget", "0", "-c", "8192", "--parallel", "1", "--kv-unified",
                        "-ngl", str(opt.gpu_layers)], number, "llama.cpp")
        chat = f"http://{HOST}:{number}/v1/chat/completions"
    tts = opt.tts_url or local_tts(stack, opt.language, opt.voice)
    muse = opt.musetalk_port
    if not muse:
        muse = port()
        cmd = [sys.executable, str(TOOLS / "musetalk/server.py"),
               "--port", str(muse), "--device", opt.device]
        if opt.cuda_mode:
            cmd += ["--cuda-mode", opt.cuda_mode]
        service(stack, cmd, muse, "MuseTalk")
    player = None
    if not output:
        number = port()
        output = f"rtmp://{HOST}:{number}/live/avatar"
        player = service(stack, ["ffplay", "-autoexit", "-loglevel", "warning", "-framedrop",
                                 "-analyzeduration", "150000", "-probesize", "32768", "-listen", "1",
                                 "-i", output], number, "ffplay")

    env = dict(os.environ, DH_FACE_MODEL_DIR=str(opt.face_dir.resolve()),
               DH_ASR_ENDPOINT_MS=str(opt.endpoint_ms), DH_VAD_RMS_PERMILLE=str(opt.vad_rms_permille),
               DH_MUSETALK_PORT=str(muse), DH_ASR_DIR=str(asr_dir), DH_VOICE_LANGUAGE=opt.language,
               DH_VOICE_INPUT="wav" if opt.wav else "mic", DH_LIVE_INPUT="0" if opt.wav else "1")
    # Keep loopback speech and chat off any configured HTTP proxy.
    bypass = env.get("no_proxy", env.get("NO_PROXY", ""))
    env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, (bypass, HOST, "localhost")))
    for var in ("DH_LIPSYNC_DIR", "DH_FACE_SIZE", "DH_LIP_SR_MODEL", "DH_MIC_DEVICE"):
        env.pop(var, None)
    if not opt.chat_url:
        env.pop("DH_CHAT_API_KEY", None)
        env.pop("DH_CHAT_PROTOCOL", None)
    if opt.mic_device is not None:
        env["DH_MIC_DEVICE"] = str(opt.mic_device)
    if opt.device == "cpu":
        env.setdefault("DH_MUSETALK_TIMEOUT_MS", "30000")
    script = None
    if opt.wav:
        paths = [str(path.resolve()) for path in opt.wav]
        if any("\n" in item or "\r" in item for item in paths):
            raise ValueError("Invalid audio path")
        script = "".join(f"/wav {item}\n" for item in paths) + "/quit\n"
    command = [str(opt.sdk.resolve()), chat, tts, str(opt.avatar.resolve()), output, QWEN, protocol]
    status = subprocess.run(command, env=env, input=script, encoding="utf-8").returncode
    if player and status == 0:
        # Let FFplay consume queued packets after the RTMP publisher closes.
        try:
            return player.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    return status


if __name__ == "__main__":
    try:
        with ExitStack() as stack:
            sys.exit(run(args(), stack))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Voice setup failed: {exc}")
