"""Classify a vector sketch and audit the evidence behind a label pair."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import LABELS, explain
from .runtime import DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "file",
        type=Path,
        nargs="?",
        help="JSON array of paths, each an array of [x,y] points",
    )
    source.add_argument("--example", choices=LABELS, default="cat")
    parser.add_argument(
        "--favor",
        choices=LABELS,
        help="first label (defaults to the model's top guess)",
    )
    parser.add_argument(
        "--against",
        choices=LABELS,
        help="second label (defaults to the strongest alternative)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="report all probabilities and attributions as JSON",
    )
    parser.add_argument(
        "--model",
        choices=["base", "adapted"],
        default="base",
        help="select the original classifier or the one trained with pen interventions",
    )
    parser.add_argument(
        "--pen",
        choices=["original", "longest", "all", "reverse"],
        default="original",
        help="keep paths, split the longest path, split all paths, or reverse each path",
    )
    args = parser.parse_args()
    try:
        if args.file:
            paths = json.loads(args.file.read_text())
            if isinstance(paths, dict):
                paths = paths["paths"]
            if not isinstance(paths, list):
                raise ValueError("expected an array of paths")
        else:
            examples = json.loads((DEFAULT / "examples.json").read_text())
            paths = next(
                item["paths"] for item in examples if item["label"] == args.example
            )
        result = explain(
            paths, args.favor, args.against, model=args.model, intervention=args.pen
        )
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    top = list(result["predictions"].items())[:3]
    print("Top predictions    " + "    ".join(f"{name} {p:.1%}" for name, p in top))
    print(
        f"\n{result['favor']} vs {result['against']}    margin {result['margin']:+.4f} log odds"
    )
    print("stroke    Shapley    margin if hidden")
    for i, (phi, after) in enumerate(
        zip(result["shapley"], result["margin_without_stroke"], strict=True)
    ):
        print(f"{i + 1:>6}   {phi:+8.4f}   {after:+12.4f}")
    print(
        f"\nBase {result['base']:+.4f}    sum of contributions {np.sum(result['shapley']):+.4f}"
    )
    print(
        "Positive values favor the first label. Hiding strokes keeps the original drawing frame."
    )


if __name__ == "__main__":
    main()
