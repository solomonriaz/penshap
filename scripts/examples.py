"""Rebuild the curated Quick, Draw! gallery from its dedicated split."""

import json
from pathlib import Path

import numpy as np

from penshap import LABELS
from penshap.data import records

# Each index selects an entry from that prompt's 100 reserved drawings.
CHOICES = (
    24,
    84,
    38,
    0,
    52,
    41,
    54,
    32,
    42,
    96,
    6,
    80,
    39,
    62,
    43,
    33,
    75,
    51,
    81,
    97,
    71,
    39,
    69,
    48,
    4,
    88,
    48,
    91,
    32,
    16,
    22,
    76,
)


def main():
    out = []
    for i, (name, index) in enumerate(zip(LABELS, CHOICES, strict=True)):
        with np.load(f"build/data/{i:02}.npz") as data:
            identifier = data["ids"][data["splits"] == "examples"][index]
        raw = Path(f"build/raw/{name}.bin").read_bytes()
        paths = next(paths for key, _, paths, _ in records(raw) if key == identifier)
        out.append(
            {"id": str(identifier), "label": name, "paths": [p.tolist() for p in paths]}
        )
    Path("docs/examples.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
