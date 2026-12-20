import struct

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from penshap import POINTS
from penshap.data import records, resample
from penshap.features import HORIZONTAL, WIDTH, encode
from penshap.stability import bisect_path, lengths


def test_sample_record_and_truncated_byte_range():
    header = struct.pack("<Q2sBIH", 42, b"ES", 1, 12345, 2)
    payload = header + struct.pack("<H4BH2B", 2, 1, 2, 10, 20, 1, 4, 8)
    for i in range(len(payload)):
        assert len(list(records(payload + payload[:i]))) == 1
    key, flag, paths, _ = next(records(payload))
    assert key == 42 and flag == 1
    assert_array_equal(paths[0], [[1, 10], [2, 20]])
    assert_array_equal(paths[1], [[4, 8]])


def test_resample_respects_pen_lifts_repeated_points_and_dots():
    paths = [np.array([[0, 0], [0, 0], [1, 0], [6, 0]]), np.array([[36, 120]])]
    x = resample(paths)
    assert_allclose(x[0, :48:2], np.linspace(0, 6, POINTS))
    assert_array_equal(x[1, :48].reshape(-1, 2), np.tile([36, 120], (POINTS, 1)))
    assert_array_equal(x[:, -1], [6, 0])
    assert np.isfinite(encode(paths)).all()


def test_frame_invariance_and_reflection():
    paths = [np.array([[1, 3], [4, 9], [7, 3]]), np.array([[7, 8], [3, 8]])]
    x = encode(paths)
    assert x.shape == (2, WIDTH)
    assert_allclose(encode([p * 2 + [17, -8] for p in paths]), x, atol=4e-6)
    reflected = x.copy()
    reflected[:, HORIZONTAL] *= -1
    assert_allclose(encode([p * [-1, 1] for p in paths]), reflected, atol=4e-6)


@pytest.mark.parametrize(
    "path",
    [
        [[1, 1], [3, 4], [9, 8]],
        [[0, 0], [1, 0], [1, 1]],
        [[3, 3]],
        [[1, 1], [1, 1]],
    ],
)
def test_pen_lifts_preserve_geometry(path):
    p = np.array(path, dtype=float)
    parts = bisect_path(p)
    assert_allclose(sum(lengths(part)[-1] for part in parts), lengths(p)[-1])
    assert_array_equal(parts[0][0], p[0])
    assert_array_equal(parts[-1][-1], p[-1])
    if len(parts) == 2:
        assert_array_equal(parts[0][-1], parts[1][0])
        assert_allclose(lengths(parts[0])[-1], lengths(parts[1])[-1])


@pytest.mark.parametrize("bad", [[], [[]], [[[1]]], [[[float("inf"), 3]]]])
def test_invalid_paths_raise_value_error(bad):
    with pytest.raises(ValueError):
        encode(bad)
