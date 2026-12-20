"""Report all checkpoints on the same test IDs, with paired uncertainty."""

import json
from pathlib import Path

import numpy as np

from . import LABELS
from .features import load
from .runtime import Runtime, softmax


def metrics(logits, data):
    labels = data.labels
    order = np.argsort(-logits, axis=1)
    top = order[:, 0]
    correct = labels == top
    probs = softmax(logits)
    confidence = probs.max(axis=1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum(
        abs((confidence[mask] - correct[mask]).sum())
        for mask in [bins == j for j in range(15)]
    ) / len(labels)
    logz = np.logaddexp.reduce(logits, axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(confusion, (labels, top), 1)
    f1 = 2 * confusion.diagonal() / (confusion.sum(0) + confusion.sum(1))
    return {
        "accuracy": float(correct.mean()),
        "top3": float((order[:, :3] == labels[:, None]).any(1).mean()),
        "macro_f1": float(f1.mean()),
        "ece_15": float(ece),
        "nll": float(np.mean(logz - logits[np.arange(len(labels)), labels])),
        "recognized": float(correct[data.recognized].mean()),
        "unrecognized": float(correct[~data.recognized].mean()),
    }


def paired_interval(a, b, labels):
    """Resample within each class, retaining the pairing and class balance."""
    d = (a.argmax(1) == labels).astype(float) - (b.argmax(1) == labels)
    rng = np.random.default_rng(419)
    replicates = np.zeros(2000)
    for k in range(len(LABELS)):
        group = d[labels == k]
        replicates += group[
            rng.integers(0, len(group), size=(len(replicates), len(group)))
        ].sum(1)
    return {
        "mean": float(d.mean()),
        "ci95": np.quantile(replicates / len(labels), [0.025, 0.975]).tolist(),
    }


def predict_checkpoint(checkpoint, data):
    import torch

    from .model import StrokeNet
    from .train import batches

    torch.set_num_threads(3)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = StrokeNet(saved["hidden"], saved["head"])
    model.load_state_dict(saved["state"])
    model.eval()
    out = np.empty((len(data), len(LABELS)))
    begin = data.offsets
    with torch.no_grad():
        for ids, width in batches(data.counts, 512):
            pos = np.arange(width)[None]
            valid = pos < data.counts[ids, None]
            index = begin[ids, None] + np.where(valid, pos, 0)
            out[ids] = model(
                torch.from_numpy(data.x[index]), torch.from_numpy(valid)
            ).numpy()
    return out, int(saved["epoch"]), sum(p.numel() for p in model.parameters())


def evaluate():
    data = load("test")
    net = Runtime.load()
    deployed = net.logits(data.x, data.counts)
    manifest = json.loads(Path("docs/model.json").read_text())
    results = {
        "test": len(data),
        "unrecognized": int((~data.recognized).sum()),
        "model_sha256": manifest["sha256"],
        "weights_bytes": Path("docs/weights.bin").stat().st_size,
        "temperature": net.temperature,
        "deployed": metrics(deployed, data),
        "before_temperature": metrics(deployed * net.temperature, data),
        "models": {},
    }
    print("deployed", results["deployed"])
    logits = {}
    for name in ("analytic", "linear", "nonlinear"):
        values, epoch, size = predict_checkpoint(
            Path("build/models") / (name + ".pt"), data
        )
        logits[name] = values
        results["models"][name] = {
            "selected_epoch": epoch,
            "parameters": size,
            **metrics(values, data),
        }
        print(name, results["models"][name])
    results["analytic_minus_baseline"] = {
        name: paired_interval(logits["analytic"], logits[name], data.labels)
        for name in ("linear", "nonlinear")
    }
    results["quantized_prediction_agreement"] = float(
        np.mean(logits["analytic"].argmax(1) == deployed.argmax(1))
    )
    order = np.argsort(-deployed, axis=1)
    breakdown = []
    for i, name in enumerate(LABELS):
        subset = order[data.labels == i]
        mistakes = np.bincount(subset[subset[:, 0] != i, 0], minlength=len(LABELS))
        breakdown.append(
            {
                "class": name,
                "accuracy": float((subset[:, 0] == i).mean()),
                "most_frequent_error": LABELS[mistakes.argmax()],
                "error_count": int(mistakes.max()),
            }
        )
    results["by_class"] = breakdown
    return results


if __name__ == "__main__":
    Path("results/benchmark.json").write_text(json.dumps(evaluate(), indent=2) + "\n")
