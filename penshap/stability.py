"""Measure sensitivity to pen lifts and drawing direction without changing the ink."""

import json
from pathlib import Path

import numpy as np

from . import LABELS
from .benchmark import paired_interval
from .data import records, resample
from .features import describe
from .runtime import Runtime


def lengths(path):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def cut_path(path, fraction):
    """Split a polyline at a fraction of its length, keeping the cut point on both."""
    if not 0 < fraction < 1:
        raise ValueError("cut fraction must be between zero and one")
    arc = lengths(path)
    if arc[-1] == 0:
        return [path]
    half = arc[-1] * fraction
    at = np.searchsorted(arc, half)
    if arc[at] == half:
        return [path[: at + 1], path[at:]]
    t = (half - arc[at - 1]) / (arc[at] - arc[at - 1])
    join = path[at - 1] + t * (path[at] - path[at - 1])
    return [np.vstack((path[:at], join)), np.vstack((join, path[at:]))]


def bisect_path(path):
    return cut_path(path, 0.5)


def transform(paths, mode):
    if mode == "original":
        return paths
    if mode == "reverse":
        return [path[::-1] for path in paths]
    if mode == "all":
        return [part for path in paths for part in bisect_path(path)]
    if mode == "longest":
        idx = np.argmax([lengths(path)[-1] for path in paths])
        return paths[:idx] + bisect_path(paths[idx]) + paths[idx + 1 :]
    raise ValueError("unknown pen intervention")


def score(net, drawings):
    rows = resample([p for paths in drawings for p in paths])
    counts = np.array([len(paths) for paths in drawings])
    x = describe(rows, counts)
    return net.logits(x, counts)


def collect(raw, ids):
    sketches = {}
    for key, _, paths, _ in records(raw):
        if key in ids:
            sketches[key] = [p.astype(np.float64) for p in paths]
        if len(sketches) == len(ids):
            break
    return sketches


def run():
    net = Runtime.load()
    variants = {mode: [] for mode in ("original", "longest", "all", "reverse")}
    labels = []
    for i, name in enumerate(LABELS):
        with np.load(f"build/data/{i:02}.npz") as data:
            ids = data["ids"][data["splits"] == "test"]
        raw = Path(f"build/raw/{name}.bin").read_bytes()
        examples = collect(raw, set(ids))
        for mode, outputs in variants.items():
            outputs.append(score(net, [transform(examples[key], mode) for key in ids]))
        labels.extend([i] * len(ids))
        print(name, flush=True)
    labels = np.array(labels)
    reference = np.vstack(variants["original"])
    results = {"drawings": len(labels), "models": {}}
    for mode, outputs in variants.items():
        z = np.vstack(outputs)
        results["models"][mode] = {
            "accuracy": float(np.mean(z.argmax(1) == labels)),
            "changed_class": float(np.mean(reference.argmax(1) != z.argmax(1))),
            "paired_change": paired_interval(z, reference, labels),
        }
    return results


if __name__ == "__main__":
    result = run()
    result["weights"] = json.loads(Path("docs/model.json").read_text())["sha256"]
    report = json.dumps(result, indent=2)
    print(report)
    Path("results/stability.json").write_text(report + "\n")
