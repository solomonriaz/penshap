"""Test the exact explanations and compare attribution to single-path deletion."""

import json
from pathlib import Path

import numpy as np

from .attribution import Contrast
from .features import load
from .runtime import Runtime


def sampled(game, rng, budget):
    """Permutation approximation for comparison. It reuses the stroke encodings."""
    n, d = game.peaks.shape
    a, b, c = game.weights
    order = rng.random((budget, n)).argsort(1)
    peaks = np.maximum.accumulate(game.peaks[order], axis=1)
    s = np.cumsum(game.signed[order], axis=1)
    values = peaks @ a + s @ b + (s * s) @ c
    delta = np.diff(values, axis=1, prepend=0.0)
    shares = np.empty_like(delta)
    np.put_along_axis(shares, order, delta, axis=1)
    return shares.mean(0)


def audit(net, data, per_count=32):
    rng = np.random.default_rng(92)
    reference = set()
    for count in range(2, 13):
        group = np.flatnonzero(data.counts == count)
        reference.update(rng.choice(group, min(len(group), per_count), replace=False))
    all_err = []
    exact_err = []
    sampling_errors = {8: [], 64: []}
    deletion = []
    summed_subsets = 0
    logits = net.logits(data.x, data.counts)
    order = np.argsort(-logits, axis=1)[:, :2]
    w = net.params["readout.weight"] / net.temperature
    b = net.params["readout.bias"] / net.temperature
    offsets = data.offsets
    # Cache encoded paths in chunks. The drawing frame is held fixed.
    for start in range(0, len(data), 512):
        end = min(start + 512, len(data))
        p, u = net.project(
            data.x[offsets[start] : offsets[end - 1] + data.counts[end - 1]]
        )
        for idx in range(start, end):
            count = int(data.counts[idx])
            row = offsets[idx] - offsets[start]
            left, right = order[idx]
            game = Contrast(
                p[row : row + count],
                u[row : row + count] / np.sqrt(count),
                (w[left] - w[right]).reshape(3, -1),
                b[left] - b[right],
            )
            shares = game.explain()
            margin = logits[idx, left] - logits[idx, right]
            all_err.append(abs(margin - game.base - shares.sum()))
            if idx in reference:
                exact_err.append(np.max(np.abs(game.exhaustive() - shares)))
                summed_subsets += 2**count
                for budget, errors in sampling_errors.items():
                    errors.extend(np.abs(sampled(game, rng, budget) - shares))
            if count < 2:
                continue
            after = game.without_each()
            winner = np.argmax(shares)
            biggest = np.argmin(after)
            deletion.append(
                [
                    float(after[winner] < 0),
                    float(np.mean(after < 0)),
                    float(after[biggest] < 0),
                    float(
                        np.isclose(after[winner], after[biggest], atol=1e-10, rtol=0)
                    ),
                    margin - after[winner],
                    margin - after.mean(),
                    margin - after[biggest],
                ]
            )
    keys = [
        "top_shapley_flip",
        "random_flip",
        "best_possible_flip",
        "largest_drop_agreement",
        "top_shapley_margin_drop",
        "random_margin_drop",
        "best_possible_margin_drop",
    ]
    results = {
        "full_test": {
            "sketches": len(all_err),
            "max_abs_efficiency_error": float(max(all_err)),
        },
        "exhaustive": {
            "drawings": len(reference),
            "subsets": summed_subsets,
            "max_abs_error": float(max(exact_err)),
            "sampling_mae_by_budget": {
                str(k): float(np.mean(v)) for k, v in sampling_errors.items()
            },
        },
        "deletion": {
            "drawings": len(deletion),
            **dict(zip(keys, np.mean(deletion, axis=0).tolist(), strict=True)),
        },
    }
    if max(all_err) > 1e-8 or max(exact_err) > 1e-8:
        raise AssertionError("attribution check failed")
    return results


if __name__ == "__main__":
    net = Runtime.load()
    results = audit(net, load("test"))
    results["weights"] = json.loads((Path("docs") / "model.json").read_text())["sha256"]
    report = json.dumps(results, indent=2)
    print(report)
    Path("results/attribution.json").write_text(report + "\n")
