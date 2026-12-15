"""Prepare the optional Part 2 avatar model pack. Review upstream terms first."""
import argparse
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request

from prepare import ROOT, verify

SCRFD = ("https://raw.githubusercontent.com/nihui/ncnn-android-scrfd/"
         "35c1c2686715a91f18ca080182df3353e5f2831d/app/src/main/assets/")
SOURCES = {
    "scrfd_2.5g_kps-opt2.param": (
        SCRFD + "scrfd_2.5g_kps-opt2.param",
        "119a1a4ec81631646b67e0023c709006f44077726f86f4ddf20658465d5a578f"),
    "scrfd_2.5g_kps-opt2.bin": (
        SCRFD + "scrfd_2.5g_kps-opt2.bin",
        "b76dfa38cafe3d9c9581fbfa284c6de58b08090aceee4cc21b3dd38fcf3f3f74"),
    "2d106det.onnx": (
        "https://huggingface.co/KlingTeam/LivePortrait/resolve/"
        "82a4fa6735ca58432b6ce39301b4b9ee066dea47/insightface/models/buffalo_l/2d106det.onnx",
        "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf"),
    "wav2lip_gan.onnx": (
        "https://huggingface.co/bluefoxcreation/Wav2lip-Onnx/resolve/"
        "921db35c2c6acdeb4c21c773e4342c00e8985bae/wav2lip_gan.onnx",
        "4e67552e9bb8f981eab6d8a03ab3436fa57c3c450704512969bf51f88ccb2d28"),
}


def find_converter():
    spec = importlib.util.find_spec("pnnx")
    if spec and spec.origin:
        for binary in ("pnnx.exe", "pnnx"):
            path = Path(spec.origin).with_name(binary)
            if path.is_file():
                return path
    return shutil.which("pnnx")


def prepare(target, converter, source=None):
    # The SDK accepts a fixed pair of filenames. Stage the conversion in a fresh
    # directory so an interrupted conversion can't replace an existing model.
    target = target.resolve()
    if target.exists():
        raise FileExistsError(f"Use a new model directory. Already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        pack = work / "pack"
        face = pack / "face"
        face.mkdir(parents=True)
        for name, (url, digest) in SOURCES.items():
            dest = (work if name == "wav2lip_gan.onnx" else face) / name
            if source:
                shutil.copyfile(source / name, dest)
            else:
                print("Downloading", name, flush=True)
                with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as f:
                    shutil.copyfileobj(response, f)
            verify(dest, digest)
        subprocess.run([Path(converter).resolve(), "wav2lip_gan.onnx",
                        "inputshape=[1,1,80,16],[1,6,96,96]", "fp16=1"],
                       cwd=work, check=True, timeout=300)
        param = (work / "wav2lip_gan.ncnn.param").read_text(encoding="utf-8")
        names = {"in0": "audio_sequences", "in1": "face_sequences", "out0": "output"}
        if not all(re.search(r"\b" + key + r"\b", param) for key in names):
            raise ValueError("Incompatible pnnx input or output names")
        param = re.sub(r"\b(in0|in1|out0)\b", lambda m: names[m.group()], param)
        (pack / "Wav2Lip-SD-GAN-opt.param").write_text(param, encoding="utf-8")
        (work / "wav2lip_gan.ncnn.bin").rename(pack / "Wav2Lip-SD-GAN-opt.bin")
        pack.rename(target)
    print("Examiner models ready in", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "part2")
    parser.add_argument("--source", type=Path, help="Offline directory containing the four source files")
    parser.add_argument("--pnnx", type=Path, default=find_converter())
    args = parser.parse_args()
    if not args.pnnx:
        parser.error("Install pnnx or specify its executable with --pnnx")
    prepare(args.output, args.pnnx, args.source)
