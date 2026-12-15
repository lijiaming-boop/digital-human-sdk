#!/usr/bin/env python3
"""Fetch the optional FSRCNN x2 graph, verifying its exact bytes before use."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb"
SHA256 = "366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c"
TARGET = Path(__file__).resolve().parents[1] / "models" / "FSRCNN_x2.pb"


def main():
    if TARGET.exists():
        if hashlib.sha256(TARGET.read_bytes()).hexdigest() != SHA256:
            raise SystemExit(f"Refusing to overwrite unrecognized file: {TARGET}")
    else:
        with urlopen(URL, timeout=30) as response:
            graph = response.read(1024 * 1024)
        if hashlib.sha256(graph).hexdigest() != SHA256:
            raise SystemExit("FSRCNN x2 checksum mismatch. No model was installed.")
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        with TARGET.open("xb") as output:
            output.write(graph)
    print(TARGET)


if __name__ == "__main__":
    main()
