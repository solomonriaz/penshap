from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from penshap.attribution import Contrast, max_shares


def make_game(n, width=11):
    rng = np.random.default_rng(n)
    # Exact ties are common in ReLU maxima.
    return Contrast(
        rng.integers(0, 4, size=(n, width)).astype(float),
        rng.normal(size=(n, width)),
        rng.normal(size=(3, width)),
        0.75,
    )


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 10, 12])
def test_explanations_match_every_subset(n):
    game = make_game(n)
    assert_allclose(game.explain(), game.exhaustive(), atol=1e-11, rtol=1e-12)
    assert_allclose(game.score(), game.base + game.explain().sum(), atol=1e-11)
    expected = [game.score(np.arange(n) != i) for i in range(n)]
    assert_allclose(game.without_each(), expected, atol=1e-11)


def test_permutation_definition_independent_of_subset_formula():
    game = make_game(5)
    totals = []
    for order in permutations(range(5)):
        selected = np.zeros(5, dtype=bool)
        phi = np.empty(5)
        previous = game.base
        for i in order:
            selected[i] = True
            new = game.score(selected)
            phi[i] = new - previous
            previous = new
        totals.append(phi)
    assert_allclose(game.explain(), np.mean(totals, axis=0), atol=1e-12)


def test_null_player_and_ties():
    x = np.array([[0.0, 0.0], [1.0, 3.0], [1.0, 3.0], [1.0, 0.0]])
    assert_allclose(max_shares(x), [[0, 0], [1 / 3, 1.5], [1 / 3, 1.5], [1 / 3, 0]])
    game = Contrast(x, x, np.ones((3, 2)), 5.0)
    assert game.explain()[0] == 0
    assert game.explain()[1] == game.explain()[2]


def test_signed_interactions_can_cancel():
    game = Contrast(
        np.zeros((3, 1)), np.array([[2.0], [-3.0], [1.0]]), np.ones((3, 1)), 1.0
    )
    assert_allclose(game.explain(), [2, -3, 1])
    assert game.score() == game.base
    assert not np.allclose(game.score() - game.without_each(), game.explain())


def test_exhaustive_guard_has_no_effect_on_analytic_path():
    game = make_game(1000)
    with pytest.raises(ValueError, match="limited"):
        game.exhaustive()
    assert_allclose(game.base + game.explain().sum(), game.score())
