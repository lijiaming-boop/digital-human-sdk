"""Offline Colab worker. Input contains only a portrait and the examiner's WAVs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave
import zipfile

CODE = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
MODEL = "c42c7e6c8e9c213626389fa7d9a3c444b8536353"
WEIGHTS = {
    "latentsync_unet.pt": "0a478e89eb660f82da4c35dbdde8a5adfb27f99d1b4e50edd03729e1e98316d3",
    "whisper/tiny.pt": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
}
FACES = {
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "2d106det.onnx": "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
}
VAE = {
    "config.json": "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e",
    "diffusion_pytorch_model.safetensors": "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
}
# Isolate the upstream inference stack from the Colab kernel and training tools.
DEPS = """
torch==2.5.1 torchvision==0.20.1 numpy==1.26.4 diffusers==0.32.2
transformers==4.48.0 decord==0.6.0 accelerate==0.26.1 einops==0.7.0
omegaconf==2.3.0 opencv-python-headless==4.9.0.80 ffmpeg-python==0.2.0
imageio==2.31.1 imageio-ffmpeg==0.5.1 huggingface-hub==0.30.2 kornia==0.8.0
insightface==0.7.3 onnxruntime-gpu==1.21.0 DeepCache==0.1.1
matplotlib==3.9.4 soundfile==0.13.1 albumentations==1.4.3 onnx==1.17.0
more-itertools==10.5.0 protobuf==5.29.5 scipy==1.13.1 pillow==10.4.0
scikit-image==0.24.0 scikit-learn==1.5.2 pandas==2.2.3
""".split()


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_member(archive, name, limit):
    info = archive.getinfo(name)
    if info.file_size > limit:
        raise ValueError(f"Unexpected size for {name}")
    return archive.read(info)


def unpack(source, root, sample):
    with zipfile.ZipFile(source) as archive:
        job = json.loads(read_member(archive, "job.json", 65536))
        portrait = root / "portrait.jpg"
        portrait.write_bytes(read_member(archive, portrait.name, 12 << 20))
        if sha(portrait) != job["portrait"]:
            raise ValueError("Wrong portrait")
        clips = job["clips"]
        if sample:
            clips = {"start": clips["start"]}
        if not 1 <= len(clips) <= 100:
            raise ValueError("Unexpected number of clips")
        for key, spec in clips.items():
            if not re.fullmatch("[a-z0-9-]{1,64}", key):
                raise ValueError("Invalid examiner key")
            path = root / (key + ".wav")
            path.write_bytes(read_member(archive, path.name, 60 * 32000 + 4096))
            with wave.open(str(path)) as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16")
                if not 1 <= w.getnframes() <= 960000 or spec["samples"] != w.getnframes():
                    raise ValueError("Invalid length")
            if sha(path) != spec["audio"]:
                raise ValueError("Wrong speech")
    return job["portrait"], clips


def run(args, **kwargs):
    # Notebook kernels do not reliably forward a subprocess's native stderr.
    # Include the failing stage and its diagnostic, without dumping the env.
    env = kwargs.pop("env", os.environ.copy())
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(args, timeout=kwargs.pop("timeout", 900), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", **kwargs)
    if proc.returncode:
        for line in proc.stdout[-3800:].splitlines():
            print("Stage error:", line[:350], flush=True)
        proc.check_returncode()


def setup(root):
    repo = root / "LatentSync"
    if not repo.exists():
        run(["git", "init", "-q", repo])
    if not (repo / "scripts/inference.py").exists():
        run(["git", "fetch", "--depth=1", "https://github.com/bytedance/LatentSync.git", CODE], cwd=repo)
        run(["git", "checkout", "-q", "--detach", CODE], cwd=repo)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != CODE:
        raise RuntimeError("Unexpected LatentSync revision")
    py = root / "env/bin/python"
    if not shutil.which("uv"):
        run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if not py.exists():
        run(["uv", "venv", "--python", "3.11", root / "env"])
    install = ["uv", "pip", "install", "--python", py]
    print("Preparing isolated Python environment", flush=True)
    run(install + ["setuptools==75.8.0", "wheel", "pip", "Cython==3.0.12", "numpy==1.26.4"])
    run(install + ["--no-build-isolation-package", "insightface", *DEPS])
    print("Preparing CUDA and inference modules", flush=True)
    run([py, "-c", "import torch, onnxruntime as ort; "
         "assert 'A100' in torch.cuda.get_device_name() and 'CUDAExecutionProvider' in ort.get_available_providers(), "
         "(torch.__version__, ort.get_available_providers())"], cwd=repo)
    run([py, "-c", "import scripts.inference"], cwd=repo)
    checkpoints = repo / "checkpoints"
    for path, prefix, files in (
        (checkpoints, f"ByteDance/LatentSync-1.6/resolve/{MODEL}", WEIGHTS),
        (checkpoints / "auxiliary/models/buffalo_l",
         "KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/insightface/models/buffalo_l", FACES),
        (repo / "stabilityai/sd-vae-ft-mse",
         "stabilityai/sd-vae-ft-mse/resolve/31f26fdeee1355a5c34592e401dd41e45d25a493", VAE),
    ):
        for name, digest in files.items():
            target = path / name
            if not target.exists():
                print("Preparing", name, flush=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".partial")
                run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", tmp,
                     f"https://huggingface.co/{prefix}/{name}"])
                if sha(tmp) != digest:
                    raise ValueError(f"Bad download for {name}")
                tmp.replace(target)
            elif sha(target) != digest:
                raise ValueError(f"Bad cached model {name}")
    return py, repo


def infer(py, repo, image, audio, dest, samples):
    # Upstream loops the reference frames internally. A short still preserves
    # native detail without allocating an entire 1920-wide input sequence.
    with tempfile.TemporaryDirectory(dir=repo, prefix="job-") as folder:
        tmp = Path(folder)
        ref, voice = tmp / "face.mp4", tmp / "line.wav"
        shutil.copyfile(audio, voice)
        run(["ffmpeg", "-v", "error", "-loop", "1", "-framerate", "25", "-i", image,
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-frames:v", "4", "-c:v", "libx264",
             "-crf", "12", "-pix_fmt", "yuv420p", ref])
        # The upstream script constructs a shell command. Pass only controlled
        # relative names in a private checkout, never paths from the archive.
        job = tmp.relative_to(repo)
        run([py, "-m", "scripts.inference", "--unet_config_path", "configs/unet/stage2_512.yaml",
             "--inference_ckpt_path", "checkpoints/latentsync_unet.pt", "--inference_steps", "25",
             "--guidance_scale", "1.5", "--seed", "1247", "--video_path", job / ref.name,
             "--audio_path", job / voice.name, "--video_out_path", job / "render.mp4",
             "--temp_dir", job / "frames"], cwd=repo, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        # Mux the original WAV with the upstream CRF 13 intermediate. Avoid its
        # second video compression pass and any truncation of the last word.
        run(["ffmpeg", "-v", "error", "-i", tmp / "frames/video.mp4", "-i", voice,
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-t", str(samples / 16000), "-movflags", "+faststart", dest])


def probe(path, samples):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                   "-of", "json", path], timeout=25)
    streams = json.loads(raw)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), {})
    audio = next((s for s in streams if s["codec_type"] == "audio"), {})
    if (len(streams) != 2 or video.get("codec_name") != "h264" or audio.get("codec_name") != "aac"
            or video.get("r_frame_rate") != "25/1" or video.get("width", 0) < 960
            or abs(float(video["duration"]) - samples / 16000) > .085
            or abs(float(audio["duration"]) - samples / 16000) > .045):
        raise ValueError(f"Invalid HD dimensions, codec or timing for {path.name}")
    return [video["width"], video["height"]]


def render(source, output, root, sample=False):
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  text=True).strip().splitlines()[0]
    if "A100" not in gpu:
        raise RuntimeError(f"Select A100 before rendering. Detected {gpu}")
    print("Colab device:", gpu, flush=True)
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        portrait, clips = unpack(source, folder, sample)
        py, repo = setup(root)
        result = dict(model=MODEL, code=CODE, gpu=gpu, portrait=portrait, clips={})
        with zipfile.ZipFile(folder / "output.zip", "w") as archive:
            for key, info in clips.items():
                print("Rendering", key, flush=True)
                mp4 = folder / (key + ".mp4")
                infer(py, repo, folder / "portrait.jpg", folder / (key + ".wav"), mp4, info["samples"])
                size = probe(mp4, info["samples"])
                result["clips"][key] = dict(info, size=size, video=sha(mp4))
                archive.write(mp4, mp4.name)
            archive.writestr("result.json", json.dumps(result))
        shutil.copyfile(folder / "output.zip", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", action="store_true", help="Render the start cue only")
    parser.add_argument("--root", type=Path, default=Path("/content/ielts-latentsync"))
    options = parser.parse_args()
    render(options.input, options.output, options.root.resolve(), options.sample)
