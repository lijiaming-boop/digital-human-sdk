"""Download pinned Qwen3 and online CTC models, or verify them offline."""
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
ASR_MODELS = {
    "zh": ("zipformer-zh", ASR, ARCHIVE_SHA, ASSETS),
    "en": (
        "nemo-en",
        "sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-480ms-int8",
        "1510194bbf4f10f5551d128e9052cdf2ada586a3763f7debf82388acc8a0645b",
        {
            "model.int8.onnx": "927a40a30e683e1dce4137f0e8ccae96e728ae8475f4f9798ce2aca8714272ad",
            "tokens.txt": "618dc110fc2213886b52e063ff42329bbdf37a266ca7705184090fa5f39f3131",
            "test_wavs/0.wav": "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f",
        },
    ),
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"Verified {path}", flush=True)


def prepare_asr(root, offline, language="zh"):
    directory, model, digest, assets = ASR_MODELS[language]
    target = root / "asr" / directory
    if not offline and any(not (target / name).exists() for name in assets):
        target.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{model}.tar.bz2"
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            archive = Path(tmp) / "model.tar.bz2"
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify(archive, digest)
            with tarfile.open(archive, "r:bz2") as tar:
                for entry in tar:
                    # Do not extract arbitrary paths or links from the archive.
                    for name, sha in assets.items():
                        dest = target / name
                        if (not entry.isfile() or entry.name.removeprefix("./") != f"{model}/{name}"
                                or dest.exists()):
                            continue
                        stage = Path(tmp) / dest.name
                        with tar.extractfile(entry) as source, stage.open("wb") as out:
                            shutil.copyfileobj(source, out)
                        verify(stage, sha)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        stage.replace(dest)
    for name, sha in assets.items():
        verify(target / name, sha)
    return target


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
    parser.add_argument("--language", choices=ASR_MODELS, default="zh")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.only != "qwen":
        prepare_asr(args.models, args.offline, args.language)
    if args.only != "asr":
        prepare_qwen(args.models, args.offline)
