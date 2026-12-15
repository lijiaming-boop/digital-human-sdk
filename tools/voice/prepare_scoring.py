"""Optional second English recognizer for local listening checks."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from prepare import ROOT, verify

REVISION = "a19f851b3d42865797e410752b4c570c871e4825"
FILES = {
    "vocab.json": "4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5",
    "onnx/model_quantized.onnx": "cd5040c147381580ed73258143dd8e0c28e800a09e74ee42ee2b3e8cb4d760a3",
}


def prepare(folder, offline):
    for name, digest in FILES.items():
        target = folder / Path(name).name
        if not offline and not target.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/Xenova/wav2vec2-base-960h/resolve/{REVISION}/{name}"
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / target.name
                with urlopen(url, timeout=180) as src, stage.open("wb") as out:
                    shutil.copyfileobj(src, out)
                verify(stage, digest)
                stage.replace(target)
        else:
            verify(target, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.models / "scoring", args.offline)
