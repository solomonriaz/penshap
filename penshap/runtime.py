"""A minimal NumPy inference implementation for the shipped row-wise int8 model."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import LABELS
from .attribution import Contrast
from .features import encode

PACKAGED = Path(__file__).parent / "_data"
DEFAULT = (
    PACKAGED if PACKAGED.is_dir() else Path(__file__).resolve().parents[1] / "docs"
)


def softmax(logits):
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def unpack(metadata, buffer):
    if metadata["version"] != 1 or tuple(metadata["labels"]) != LABELS:
        raise ValueError("invalid format or label order")
    if hashlib.sha256(buffer).hexdigest() != metadata["sha256"]:
        raise ValueError("weights do not match manifest")
    params = {}
    for spec in metadata["tensors"]:
        dims = spec["shape"]
        count = int(np.prod(dims))
        offset = spec["offset"]
        if spec["encoding"] == "i8":
            codes = np.frombuffer(buffer, np.int8, count, offset).reshape(dims)
            scale = np.frombuffer(buffer, "<f4", dims[0], offset + count)
            tensor = codes.astype(np.float64) * scale[:, None]
        elif spec["encoding"] == "f32":
            tensor = (
                np.frombuffer(buffer, "<f4", count, offset).reshape(dims).astype(float)
            )
        else:
            raise ValueError("unsupported weight type")
        params[spec["name"]] = tensor
    return params


@dataclass
class Runtime:
    params: dict
    temperature: float = 1.0

    @classmethod
    def load(cls, root=DEFAULT):
        root = Path(root)
        metadata = json.loads((root / "model.json").read_text())
        return cls(
            unpack(metadata, (root / "weights.bin").read_bytes()),
            metadata["temperature"],
        )

    def project(self, x):
        """Independent stroke encoding. No cross-stroke operations here."""
        x = np.asarray(x, dtype=np.float64)
        for layer in (0, 3, 6, 9):
            prefix = f"encoder.{layer}"
            x = x @ self.params[prefix + ".weight"].T + self.params[prefix + ".bias"]
            if layer != 9:
                norm = f"encoder.{layer + 1}"
                x = x - x.mean(-1, keepdims=True)
                x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
                x = x * self.params[norm + ".weight"] + self.params[norm + ".bias"]
                x = x / (1 + np.exp(-x))
        a, b = np.split(x, 2, axis=-1)
        return np.maximum(a, 0.0), np.tanh(b)

    def logits(self, features, counts, batch=4096):
        """Pool a flat batch of drawings without padding or a path count limit."""
        starts = np.cumsum(counts) - counts
        ends = starts + counts
        chunks = []
        for i in range(0, len(counts), batch):
            j = min(i + batch, len(counts))
            rows = features[starts[i] : ends[j - 1]]
            peaks, raw = self.project(rows)
            offsets = starts[i:j] - starts[i]
            maximum = np.maximum.reduceat(peaks, offsets, axis=0)
            sums = np.add.reduceat(raw, offsets, axis=0) / np.sqrt(
                counts[i:j, None].astype(float)
            )
            head = np.hstack([maximum, sums, sums**2])
            chunks.append(
                head @ self.params["readout.weight"].T + self.params["readout.bias"]
            )
        return np.vstack(chunks) / self.temperature

    def inspect(self, paths, favor=None, against=None):
        """Explain a fixed contrast. Default to the most likely class and runner-up."""
        features = encode(paths)
        peaks, raw = self.project(features)
        signed = raw / np.sqrt(len(paths))
        sums = signed.sum(0)
        head = np.r_[peaks.max(0), sums, sums * sums]
        w, b = self.params["readout.weight"], self.params["readout.bias"]
        logits = (w @ head + b) / self.temperature
        probs = softmax(logits)
        order = np.argsort(-logits)
        i = LABELS.index(favor) if favor else order[0]
        j = LABELS.index(against) if against else next(k for k in order if k != i)
        if i == j:
            raise ValueError("choose two different classes")
        game = Contrast(
            peaks,
            signed,
            (w[i] - w[j]).reshape(3, -1) / self.temperature,
            float((b[i] - b[j]) / self.temperature),
        )
        return {
            "predictions": {LABELS[k]: float(probs[k]) for k in order},
            "favor": LABELS[i],
            "against": LABELS[j],
            "base": game.base,
            "margin": float(logits[i] - logits[j]),
            "shapley": game.explain().tolist(),
            "margin_without_stroke": game.without_each().tolist(),
        }
