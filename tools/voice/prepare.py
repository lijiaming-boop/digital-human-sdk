"""Download the pinned Qwen3 GGUF and Chinese online CTC model, or verify offline."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2] / "models"
QWEN = "Qwen3-4B-Q4_K_M.gguf"
QWEN_REV = "bc640142c66e1fdd12af0bd68f40445458f3869b"
QWEN_SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
ASR = "sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01"
ARCHIVE_SHA = "b3b309f7ce4a737195fcc6963ea19b0653a7d3401580af5ae0d3e284cbb71f0b"
ASSETS = {
    "model.int8.onnx": "68c9c943840f7d9cf3e8a4970ba50f404feb5277f611fa82b7e72267786fa84a",
    "tokens.txt": "6fed8c6c248516f38e7faa19404b57413e8ce259f1cbc1fa4aebc86eac32fdfd",
    "test_wavs/0.wav": "668bf8df51a10027b84d5d8816a1ce11ae93545538dc05cfe2aa6811d399c250",
    "test_wavs/1.wav": "30edbabea84ca4c076f5b43bb44495f436f6711319c32a200d3fc5c67c1fee1d",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"Verified {path}", flush=True)


def prepare_asr(root, offline):
    target = root / "asr" / "zipformer-zh"
    if not offline and any(not (target / name).exists() for name in ASSETS):
        target.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR}.tar.bz2"
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            archive = Path(tmp) / "model.tar.bz2"
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify(archive, ARCHIVE_SHA)
            with tarfile.open(archive, "r:bz2") as tar:
                for entry in tar:
                    # Do not extract arbitrary paths or links from the archive.
                    for name, sha in ASSETS.items():
                        dest = target / name
                        if (not entry.isfile() or entry.name.removeprefix("./") != f"{ASR}/{name}"
                                or dest.exists()):
                            continue
                        stage = Path(tmp) / dest.name
                        with tar.extractfile(entry) as source, stage.open("wb") as out:
                            shutil.copyfileobj(source, out)
                        verify(stage, sha)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        stage.replace(dest)
    for name, sha in ASSETS.items():
        verify(target / name, sha)


def prepare_qwen(root, offline):
    dest = root / "llm" / QWEN
    if not offline and not dest.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("Qwen/Qwen3-4B-GGUF", QWEN, revision=QWEN_REV, local_dir=dest.parent)
    verify(dest, QWEN_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT)
    parser.add_argument("--only", choices=("asr", "qwen"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.only != "qwen":
        prepare_asr(args.models, args.offline)
    if args.only != "asr":
        prepare_qwen(args.models, args.offline)
