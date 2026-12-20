"""Small training and export invariants. No dataset or GPU required."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from penshap import LABELS
from penshap.features import WIDTH
from penshap.runtime import Runtime, softmax, unpack

torch = pytest.importorskip("torch")
from penshap.export import calibrate, pack  # noqa: E402
from penshap.model import StrokeNet  # noqa: E402
from penshap.train import batches  # noqa: E402


@pytest.mark.parametrize("head", ["analytic", "linear", "nonlinear"])
def test_masked_batch_matches_individual_permuted_paths(head):
    torch.manual_seed(2)
    model = StrokeNet(hidden=16, head=head)
    x = torch.randn(2, 4, WIDTH)
    mask = torch.tensor([[True, True, False, False], [False, True, True, True]])
    output = model(x, mask)
    assert output.shape == (2, len(LABELS))
    for i in range(2):
        clean = x[i, mask[i]].flip(0)
        truth = model(clean[None], torch.ones((1, len(clean)), dtype=torch.bool))
        torch.testing.assert_close(output[i], truth[0], rtol=1e-4, atol=1e-6)
    output.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_batching_covers_boundaries_without_dropping_anything():
    counts = np.array([1, 2, 3, 4, 6, 32, 64, 65, 128, 256, 257, 512, 1024, 2, 3, 6])
    seen = []
    for ids, width in batches(counts, 3, np.random.default_rng(41)):
        assert len(ids) <= 3
        assert (counts[ids] <= width).all()
        seen.extend(ids)
    assert_array_equal(np.sort(seen), np.arange(len(counts)))


def test_export_round_trip_to_torch_and_numpy():
    torch.manual_seed(22)
    model = StrokeNet(hidden=16)
    with torch.no_grad():
        model.encoder[0].weight[0].zero_()
    info, weights = pack(model.state_dict())
    params = unpack(info, weights)
    for name, tensor in model.state_dict().items():
        source = tensor.numpy()
        if tensor.ndim == 2:
            bound = np.max(np.abs(source), axis=1, keepdims=True) / 254
            assert np.all(np.abs(params[name] - source) < bound + 1e-7)
        else:
            assert_array_equal(params[name], source)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
    inputs = torch.randn(3, 5, WIDTH)
    counts = np.array([1, 3, 5])
    mask = torch.arange(5)[None] < torch.tensor(counts)[:, None]
    expected = model(inputs, mask).detach().numpy()
    actual = Runtime(params).logits(inputs[mask].numpy(), counts, batch=2)
    assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_temperature_reduces_nll_and_keeps_the_predicted_class():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    z = np.array([[4.0, 0]] * 4 + [[0, 4.0]] * 4)
    t = calibrate(z, y)
    assert_allclose(t, 4.0 / np.log(3))
    assert_array_equal((z / t).argmax(1), z.argmax(1))

    def loss(temp):
        return -np.log(softmax(z / temp)[np.arange(len(y)), y]).mean()

    assert loss(t) < loss(1.0)
