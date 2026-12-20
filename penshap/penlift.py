"""A pre-specified second experiment on a fresh set of 16,000 sketches.

Use only original training rows for adaptation. The independent comparison
corpus starts after the last selected row of each source category.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import LABELS
from .benchmark import paired_interval
from .data import records, resample
from .features import Sketches, describe
from .runtime import Runtime
from .stability import cut_path, lengths, transform

ROOT = Path("build/penlift")
ADAPT = 2000
FRESH = 500
VARIANTS = ("original", "longest", "all", "reverse")


def alter(paths, rng):
    """One of four fixed augmentations, with off-center cuts."""
    mode = rng.integers(4)
    if mode == 0:
        return transform(paths, "reverse")
    if mode == 1:
        selected = [np.argmax([lengths(path)[-1] for path in paths])]
    elif mode == 2:
        selected = np.flatnonzero(rng.random(len(paths)) < 0.5)
    else:
        selected = range(len(paths))
    out = []
    for i, path in enumerate(paths):
        if i in selected:
            out.extend(cut_path(path, rng.uniform(0.3, 0.7)))
        else:
            out.append(path)
    return out


def featurize(drawings):
    counts = np.array([len(s) for s in drawings], np.int32)
    rows = resample([path for s in drawings for path in s])
    return describe(rows, counts), counts


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    used = set()
    geometry = set()
    for i, name in enumerate(LABELS):
        raw = Path(f"build/raw/{name}.bin").read_bytes()
        with np.load(f"build/data/{i:02}.npz") as data:
            ids = set(data["ids"].tolist())
        used.update(ids)
        for key, _, _, geom in records(raw):
            if key in ids:
                geometry.add(hashlib.sha256(geom).digest())
    original_size = len(used)
    for i, name in enumerate(LABELS):
        with np.load(f"build/data/{i:02}.npz") as data:
            needed = set(data["ids"].tolist())
            take = data["ids"][data["splits"] == "train"][:ADAPT]
        subset = set(take)
        examples = {}
        extra = {}
        raw = Path(f"build/raw/{name}.bin").read_bytes()
        for key, _, paths, geom in records(raw):
            if needed:
                if key in subset:
                    examples[key] = [p.astype(float) for p in paths]
                needed.discard(key)
                continue
            tag = hashlib.sha256(geom).digest()
            if key in used or tag in geometry or not paths:
                continue
            if np.ptp(np.concatenate(paths), axis=0).max() == 0:
                continue
            geometry.add(tag)
            used.add(key)
            extra[key] = [p.astype(float) for p in paths]
            if len(extra) == FRESH:
                break
        if len(extra) != FRESH or len(examples) != ADAPT:
            raise RuntimeError(
                f"{name}: expected {FRESH} new and {ADAPT} training examples"
            )
        rng = np.random.default_rng(5740 + i)
        base = [examples[k] for k in take]
        augmented = [alter(d, rng) for d in base]
        np.savez(
            ROOT / f"train{i:02}.npz",
            ids=take,
            **pack_features({"base": base, "augmented": augmented}),
        )
        np.savez(
            ROOT / f"fresh{i:02}.npz",
            ids=np.array(list(extra), dtype=np.uint64),
            **pack_features(
                {
                    name: [transform(d, name) for d in extra.values()]
                    for name in VARIANTS
                }
            ),
        )
        print(name, flush=True)
    assert len(used) - original_size == FRESH * len(LABELS)


def pack_features(variants):
    fields = {}
    for key, drawings in variants.items():
        fields[key], fields[key + "_counts"] = featurize(drawings)
    return fields


def adapt(device, mode):
    import torch

    from .export import export
    from .train import fit

    xs, ns, ids, labels = [], [], [], []
    for i in range(len(LABELS)):
        with np.load(ROOT / f"train{i:02}.npz") as data:
            for key in ("base", "base" if mode == "control" else "augmented"):
                xs.append(data[key])
                ns.append(data[key + "_counts"])
                ids.append(data["ids"])
                labels.append(np.full(ADAPT, i))
    samples = Sketches(
        np.vstack(xs),
        np.concatenate(ns),
        np.concatenate(labels),
        np.concatenate(ids),
        None,
    )
    del xs
    state = torch.load(
        "build/models/analytic.pt", map_location="cpu", weights_only=True
    )
    args = argparse.Namespace(
        hidden=state["hidden"],
        head="analytic",
        seed=73,
        device=device,
        lr=0.0007,
        batch=1024,
        epochs=6,
        output=ROOT / mode,
    )
    fit(args, training_data=samples, initial=state["state"], save_last=True)
    export(
        args.output / "analytic.pt",
        Path("docs/adapted") if mode == "adapted" else ROOT / "control",
    )


def compare():
    runtimes = {
        "base": Runtime.load(),
        "control": Runtime.load(ROOT / "control"),
        "adapted": Runtime.load("docs/adapted"),
    }
    labels = np.repeat(np.arange(len(LABELS)), FRESH)
    digest = hashlib.sha256()
    by_mode = {}
    for mode in VARIANTS:
        results = {name: [] for name in runtimes}
        for i in range(len(LABELS)):
            with np.load(ROOT / f"fresh{i:02}.npz") as data:
                if mode == "original":
                    digest.update(data["ids"].astype("<u8").tobytes())
                x, counts = data[mode], data[mode + "_counts"]
                for name, net in runtimes.items():
                    results[name].append(net.logits(x, counts))
        by_mode[mode] = {k: np.vstack(v) for k, v in results.items()}
    report = {"unseen": len(labels), "ids_sha256": digest.hexdigest(), "conditions": {}}
    for key, predictions in by_mode.items():
        report["conditions"][key] = {
            "accuracy": {
                k: float((v.argmax(1) == labels).mean()) for k, v in predictions.items()
            },
            "changed_class": {
                k: float((v.argmax(1) != by_mode["original"][k].argmax(1)).mean())
                for k, v in predictions.items()
            },
            "adapted_minus_control": paired_interval(
                predictions["adapted"], predictions["control"], labels
            ),
        }
    text = json.dumps(report, indent=2)
    print(text)
    Path("results/penlift.json").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "control", "adapted", "compare"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "compare":
        compare()
    else:
        adapt(args.device, args.stage)
