"""Download only the MuseTalk 1.5 inference components and verify SHA-256."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "models" / "musetalk"
FILES = {
    "musetalkV15": ("TMElyralab/MuseTalk", "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975", {
        "musetalk.json": "5b6923aee04d71692e0e9846c471e0a4ea07a4f686d39545e472bd4ba17e1b47",
        "unet.pth": "7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007",
    }),
    "sd-vae": ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493", {
        "config.json": "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e",
        "diffusion_pytorch_model.safetensors": "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    }),
    "whisper": ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", {
        "config.json": "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
        "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
        "model.safetensors": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    }),
}


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run tools/musetalk/fetch_weights.py first.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file before removing it.")


def prepare(root, offline=False):
    for directory, (repo, revision, files) in FILES.items():
        for name, checksum in files.items():
            dest = root / directory / name
            if offline or dest.exists():
                verify(dest, checksum)
            else:
                from huggingface_hub import hf_hub_download
                remote = f"{directory}/{name}" if directory == "musetalkV15" else name
                # Local download metadata allows interrupted transfers to resume.
                downloaded = Path(hf_hub_download(
                    repo, remote, revision=revision,
                    local_dir=root if directory == "musetalkV15" else dest.parent,
                ))
                verify(downloaded, checksum)
            print(f"Verified {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.models, args.offline)
