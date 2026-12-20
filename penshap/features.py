"""Geometry in a fixed canvas frame. A row describes one pen-down path."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import LABELS, POINTS
from .data import resample

WIDTH = 112
# Indices of signed horizontal coordinates. Reflection flips these together.
HORIZONTAL = np.r_[np.arange(0, 94, 2), 94, 102, 104, 108]
EPS = 1e-6


def describe(rows, counts):
    """One feature vector per path. Frame and scale use visible ink only."""
    if len(rows) != np.sum(counts) or np.any(np.asarray(counts) <= 0):
        raise ValueError("each sketch needs at least one stroke")
    starts = np.cumsum(counts) - counts
    points = rows[:, : 2 * POINTS].reshape(-1, POINTS, 2)
    low, high = rows[:, -5:-3], rows[:, -3:-1]
    lo = np.repeat(np.minimum.reduceat(low, starts), counts, axis=0)
    hi = np.repeat(np.maximum.reduceat(high, starts), counts, axis=0)
    center = (lo + hi) * 0.5
    span = np.maximum((hi - lo).max(1, keepdims=True), EPS)
    midpoint = (low + high) * 0.5
    size = high - low
    local_span = np.maximum(size.max(1, keepdims=True), span * 0.02)
    length = np.maximum(rows[:, -1:], span * 0.001)
    local = (points - midpoint[:, None, :]) * (2 / local_span[:, None, :])
    directions = np.diff(points, axis=1) * ((POINTS - 1) / length[:, None, :])
    absolute = (points - center[:, None, :]) * (2 / span[:, None, :])
    chord = np.linalg.norm(points[:, 0] - points[:, -1], axis=1, keepdims=True)
    n = len(rows)
    return np.column_stack(
        (
            local.reshape(n, -1),
            directions.reshape(n, -1),
            2 * (midpoint - center) / span,
            size / span,
            size / local_span,
            size / length,
            absolute[:, 0],
            absolute[:, -1],
            np.minimum(length / span, 6),
            chord / length,
            absolute.mean(1),
            absolute.std(1),
        )
    ).astype(np.float32)


def canonical_paths(paths):
    """Validate the input and normalize its range in double precision."""
    if len(paths) == 0:
        raise ValueError("a sketch needs at least one path")
    clean = []
    for path in paths:
        a = np.asarray(path, dtype=float)
        if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0 or not np.isfinite(a).all():
            raise ValueError("expected a non-empty sequence of finite (x,y) points")
        clean.append(a)
    # Translate and scale before float32 sampling to avoid loss of precision
    # for a small sketch drawn far from the origin on a large canvas.
    all_points = np.vstack(clean)
    origin = all_points.min(axis=0)
    width = np.ptp(all_points, axis=0).max()
    if not np.isfinite(width):
        raise ValueError("coordinate range is too large")
    if width > 0:
        clean = [(path - origin) / width * 255.0 for path in clean]
    else:
        clean = [path - origin for path in clean]
    return clean


def encode(paths):
    clean = canonical_paths(paths)
    return describe(resample(clean), np.array([len(clean)]))


@dataclass
class Sketches:
    x: np.ndarray
    counts: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    recognized: np.ndarray

    @property
    def offsets(self):
        return np.cumsum(self.counts) - self.counts

    def __len__(self):
        return len(self.counts)


def load(split, root=Path("build/data")):
    parts = []
    for i in range(len(LABELS)):
        with np.load(root / f"{i:02}.npz") as block:
            take = block["splits"] == split
            counts = block["counts"]
            rows = block["features"][np.repeat(take, counts)]
            parts.append(
                (
                    describe(rows, counts[take]),
                    counts[take],
                    np.full(take.sum(), i),
                    block["ids"][take],
                    block["recognized"][take],
                )
            )
    return Sketches(*(np.concatenate(items) for items in zip(*parts, strict=True)))
