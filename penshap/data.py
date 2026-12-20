"""Stream a reproducible subset of the public Quick, Draw! binary files."""

import argparse
import hashlib
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

from . import LABELS, POINTS

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/binary/"
SIZES = {"train": 10_000, "val": 500, "cal": 500, "test": 1_000, "examples": 100}
RECORD = struct.Struct("<Q2sBIH")
LENGTH = struct.Struct("<H")
CHUNK = 2**20


def records(raw):
    """Yield whole records only. A byte range can end inside a record."""
    cursor = 0
    while cursor + RECORD.size <= len(raw):
        key, _, recognized, _, n = RECORD.unpack_from(raw, cursor)
        cursor += RECORD.size
        start = cursor
        strokes = []
        for _ in range(n):
            if cursor + 2 > len(raw):
                return
            (size,) = LENGTH.unpack_from(raw, cursor)
            cursor += 2
            if cursor + 2 * size > len(raw):
                return
            if size:
                strokes.append(
                    np.frombuffer(raw, dtype=np.uint8, count=2 * size, offset=cursor)
                    .reshape(2, size)
                    .T
                )
            cursor += 2 * size
        yield key, recognized, strokes, raw[start:cursor]


def fetch(pair):
    label, folder = pair
    path = folder / (label + ".bin")
    url = BASE + quote(label) + ".bin"
    data = path.read_bytes() if path.is_file() else b""
    # Start with 2 MiB, extend only where the category has longer paths.
    while True:
        start = len(data)
        stop = start + (2 if not data else 1) * CHUNK - 1
        for attempt in range(4):
            try:
                req = Request(url, headers={"Range": f"bytes={start}-{stop}"})
                with urlopen(req, timeout=45) as response:
                    if response.status != 206 or not response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-"):
                        raise ValueError(f"{label}: expected a range response")
                    part = response.read()
                if len(part) != stop - start + 1:
                    raise ValueError(f"{label}: unexpected file size")
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        data += part
        path.write_bytes(data)
        if sum(1 for _ in records(data)) >= sum(SIZES.values()) + 500:
            return


def resample(paths):
    """Equal arc-length samples without interpolating across pen lifts."""
    counts = np.fromiter(map(len, paths), dtype=np.int64)
    coords = np.concatenate(paths).astype(np.float64)
    starts = np.cumsum(counts) - counts
    delta = np.diff(coords, axis=0, prepend=coords[:1])
    delta[starts] = 0
    dist = np.hypot(delta[:, 0], delta[:, 1])
    # One unit of unused distance separates neighboring strokes.
    dist[starts] = 1
    arc = np.cumsum(dist)
    a, b = arc[starts], arc[starts + counts - 1]
    targets = np.linspace(a, b, POINTS, axis=1)
    points = np.stack([np.interp(targets.ravel(), arc, coord) for coord in coords.T], 1)
    lo, hi = np.minimum.reduceat(coords, starts), np.maximum.reduceat(coords, starts)
    paths = points.reshape(len(starts), -1)
    return np.column_stack((paths, lo, hi, b - a)).astype(np.float32)


def prepare(folder, destination):
    folder.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    total = sum(SIZES.values())
    keys, seen = set(), set()
    splits = np.repeat(list(SIZES), list(SIZES.values()))
    metadata = []
    for index, label in enumerate(LABELS):
        path = folder / (label + ".bin")
        if not path.exists():
            fetch((label, folder))
        while True:
            raw = path.read_bytes()
            kept, ids, geometries = [], set(), set()
            for key, flag, drawing, geom in records(raw):
                if key in keys or key in ids or not drawing:
                    continue
                fingerprint = hashlib.sha256(geom).digest()
                if fingerprint in seen or fingerprint in geometries:
                    continue
                if np.ptp(np.concatenate(drawing), axis=0).max() == 0:
                    continue
                ids.add(key)
                geometries.add(fingerprint)
                kept.append((key, flag, drawing))
                if len(kept) == total:
                    break
            if len(kept) == total:
                break
            fetch((label, folder))
        keys.update(ids)
        seen.update(geometries)
        rng = np.random.default_rng(3100 + index)
        permuted = [kept[i] for i in rng.permutation(total)]
        features = resample([s for _, _, paths in permuted for s in paths])
        counts = np.array([len(d) for _, _, d in permuted], np.int32)
        np.savez(
            destination / f"{index:02}.npz",
            features=features,
            counts=counts,
            ids=np.array([k for k, _, _ in permuted], dtype=np.uint64),
            recognized=np.array([r for _, r, _ in permuted], bool),
            splits=splits,
        )
        metadata.append(
            {
                "label": label,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "ids_sha256": hashlib.sha256(
                    np.array([k for k, _, _ in permuted], dtype="<u8").tobytes()
                ).hexdigest(),
            }
        )
        print(
            f"{label:12s} {len(kept)} sketches, {sum(counts)} strokes, max {max(counts)}",
            flush=True,
        )
    (destination / "sources.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("build/raw"))
    cli.add_argument("--output", type=Path, default=Path("build/data"))
    cli.add_argument(
        "--verify",
        type=Path,
        metavar="SOURCES",
        help="check byte and split ID hashes against a reference manifest",
    )
    args = cli.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    pending = [
        (n, args.cache) for n in LABELS if not (args.cache / (n + ".bin")).exists()
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, pending))
    prepare(args.cache, args.output)
    if args.verify:
        actual = json.loads((args.output / "sources.json").read_text())
        if actual != json.loads(args.verify.read_text()):
            raise ValueError(
                "downloaded bytes or selected drawing IDs differ from the reference run"
            )
        print("All source and split hashes match.")
