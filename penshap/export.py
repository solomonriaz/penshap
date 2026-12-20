"""Quantize trainable matrices, then calibrate the deployed model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import LABELS, POINTS
from .features import WIDTH, load
from .runtime import Runtime, softmax, unpack


def pack(state):
    """Pack int8 rows and little-endian float32 scales. Keep biases in float32."""
    output = bytearray()
    specs = []
    for name, tensor in state.items():
        a = tensor.detach().cpu().numpy().astype("<f4")
        item = {"name": name, "offset": len(output), "shape": list(a.shape)}
        if a.ndim == 2:
            scale = np.maximum(abs(a).max(axis=1) / 127, 1e-12).astype("<f4")
            values = np.clip(np.rint(a / scale[:, None]), -127, 127).astype(np.int8)
            output.extend(values.tobytes())
            output.extend(scale.tobytes())
            item["encoding"] = "i8"
        else:
            output.extend(a.tobytes())
            item["encoding"] = "f32"
        specs.append(item)
    metadata = {
        "version": 1,
        "labels": list(LABELS),
        "points": POINTS,
        "features": WIDTH,
        "tensors": specs,
        "sha256": hashlib.sha256(output).hexdigest(),
    }
    return metadata, bytes(output)


def calibrate(logits, labels):
    """Minimize calibration NLL by bisection on inverse temperature."""
    low, high = 0.2, 5.0
    truth = logits[np.arange(len(labels)), labels]
    for _ in range(42):
        beta = (low + high) * 0.5
        d = (softmax(beta * logits) * logits).sum(axis=1) - truth
        if d.mean() > 0:
            high = beta
        else:
            low = beta
    return 2 / (low + high)


def export(source, destination):
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if saved["head"] != "analytic":
        raise ValueError("only the analytic head is supported")
    info, raw = pack(saved["state"])
    data = load("cal")
    logits = Runtime(unpack(info, raw)).logits(data.x, data.counts)
    info["temperature"] = calibrate(logits, data.labels)
    info["selected_epoch"] = saved["epoch"]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    (destination / "weights.bin").write_bytes(raw)
    print(len(raw), "bytes, temperature", info["temperature"], "epoch", saved["epoch"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("build/models/analytic.pt"))
    cli.add_argument("--destination", type=Path, default=Path("docs"))
    args = cli.parse_args()
    export(args.source, args.destination)
