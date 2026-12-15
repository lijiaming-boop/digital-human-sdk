"""Measure the serialized engine, including Whisper, copies and VAE decoding."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from engine import MuseTalk
from fetch_weights import ROOT, prepare


def benchmark(root, device, mode, face, inputs, reference):
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    net = MuseTalk(root, device, mode)
    start = perf_counter()
    net(face, inputs[0])
    warmup = perf_counter() - start
    durations, outputs = [], []
    for pcm in inputs:
        start = perf_counter()
        frame = net(face, pcm)  # synchronizes when copying pixels to CPU
        durations.append((perf_counter() - start) * 1000)
        outputs.append(np.frombuffer(frame, np.uint8))
    result = dict(device=device, mode=net.mode, frames=len(inputs),
                  warmup_s=round(warmup, 3), p50_ms=round(float(np.median(durations)), 2),
                  p95_ms=round(float(np.percentile(durations, 95)), 2),
                  fps=round(1000 / float(np.mean(durations)), 3))
    if device == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if reference is not None:
        errors = [np.abs(a.astype(np.int16) - b) for a, b in zip(outputs, reference)]
        result["mean_pixel_error"] = round(float(np.mean(errors)), 4)
        result["max_pixel_error"] = int(np.max(errors))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=ROOT)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--face", type=Path, help="Optional cropped face for the static-avatar cache")
    p.add_argument("--modes", nargs="+", choices=["eager", "channels-last", "graph"])
    args = p.parse_args()
    if not 1 <= args.frames <= 500:
        p.error("--frames must be 1..500")
    modes = args.modes or (["eager"] if args.device == "cpu" else ["eager", "channels-last", "graph"])
    if args.device == "cpu" and modes != ["eager"]:
        p.error("CUDA modes need a CUDA device")
    prepare(args.models, offline=True)
    face = bytes(256 * 256 * 3)
    if args.face:
        with Image.open(args.face) as img:
            face = np.asarray(img.convert("RGB").resize((256, 256)))[:, :, ::-1].tobytes()
    t = np.arange(16000) / 16000
    inputs = [(np.sin(t * 2 * np.pi * (160 + i)) * 7000).astype("<i2").tobytes()
              for i in range(args.frames)]
    baseline = None
    for mode in modes:
        outputs = benchmark(args.models, args.device, mode, face, inputs, baseline)
        if baseline is None:
            baseline = outputs


if __name__ == "__main__":
    main()
