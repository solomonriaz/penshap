"""Exact Shapley decomposition of a fixed-frame pairwise logit margin.

The inputs are cached per-stroke channels. Removing a stroke hides its channels,
without moving other paths or changing the size of the original canvas.
"""

from dataclasses import dataclass
from math import comb

import numpy as np


def max_shares(peaks):
    """Allocate increments of each nonnegative maximum among eligible paths."""
    n = len(peaks)
    if not n:
        return np.zeros_like(peaks)
    order = np.argsort(peaks, axis=0)
    heights = np.take_along_axis(peaks, order, axis=0)
    increments = np.diff(heights, axis=0, prepend=0.0)
    shares = np.cumsum(increments / np.arange(n, 0, -1)[:, None], axis=0)
    out = np.empty_like(shares)
    np.put_along_axis(out, order, shares, axis=0)
    return out


@dataclass(frozen=True)
class Contrast:
    """Score a selected class against a rival using the same frozen frame."""

    peaks: np.ndarray
    signed: np.ndarray
    weights: np.ndarray
    base: float

    def __post_init__(self):
        if self.peaks.ndim != 2 or self.peaks.shape != self.signed.shape:
            raise ValueError("expected two equal stroke-by-channel matrices")
        if self.weights.shape != (3, self.peaks.shape[1]):
            raise ValueError("expected weights for maximum, sum and squared sum")
        if (self.peaks < 0).any():
            raise ValueError("peak channels must be nonnegative")

    def score(self, keep=None):
        """Logit difference on any subset of the original paths."""
        if keep is None:
            keep = slice(None)
        high = self.peaks[keep].max(axis=0, initial=0)
        s = self.signed[keep].sum(axis=0)
        a, b, c = self.weights
        return self.base + high @ a + s @ b + s**2 @ c

    def explain(self):
        """Each entry is the exact Shapley value for one stroke in log-odds units."""
        w_max, w_sum, w_square = self.weights
        total = self.signed.sum(axis=0)
        return max_shares(self.peaks) @ w_max + self.signed @ (w_sum + total * w_square)

    def without_each(self):
        """All one-stroke deletion scores in O(n*d) using the top two activations."""
        if not len(self.peaks):
            return np.empty(0)
        first = self.peaks.max(axis=0)
        second = (
            np.partition(self.peaks, -2, axis=0)[-2]
            if len(self.peaks) > 1
            else np.zeros_like(first)
        )
        high = np.where(self.peaks == first, second, first)
        s = self.signed.sum(axis=0) - self.signed
        a, b, c = self.weights
        return self.base + high @ a + s @ b + (s * s) @ c

    def exhaustive(self):
        """Independent reference using every coalition, for small examples only."""
        n = len(self.peaks)
        if n > 15:
            raise ValueError("exhaustive check is limited to 15 strokes")
        masks = np.arange(1 << n)
        membership = (masks[:, None] & (1 << np.arange(n))) != 0
        sizes = membership.sum(axis=1)
        scores = np.array([self.score(row) for row in membership])
        factors = np.array([1 / (n * comb(n - 1, k)) for k in range(n)])
        phi = np.empty(n)
        for i in range(n):
            without = masks[~membership[:, i]]
            delta = scores[without + (1 << i)] - scores[without]
            phi[i] = factors[sizes[without]] @ delta
        return phi
