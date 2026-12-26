from itertools import permutations, product

import numpy as np
import pytest

import annealkit as ak


def farthest(knobs, runs):
    """Try all the designs, and return the best distance."""
    rows = [np.array(p) for p in permutations(range(runs))]
    return max(
        ak.Experiments.nearest(np.array([rows[0], *others]).T)
        for others in product(rows, repeat=knobs - 1)
    )


@pytest.mark.parametrize(("knobs", "runs"), [(2, 4), (2, 5), (2, 6), (3, 4), (3, 5)])
def test_the_best_design(knobs, runs):
    best = farthest(knobs, runs)
    enough = ak.anneal(ak.Experiments(knobs, runs, apart=best), steps=20_000, seed=0)
    more = ak.anneal(ak.Experiments(knobs, runs, apart=best + 1), steps=20_000, seed=0)
    assert enough.cost == 0
    assert more.cost > 0
    assert ak.Experiments.nearest(enough.state) == best


@pytest.mark.parametrize("apart", [None, 30])
def test_a_move_changes_the_cost_as_it_says(apart):
    problem = ak.Experiments(3, 7, apart=apart)
    rng = np.random.default_rng(0)
    state = problem.begin(rng)
    cost = problem.cost(state, *problem.data)
    for _ in range(500):
        move = problem.moves.propose(rng, state, *problem.data)
        cost += problem.change(state, move, *problem.data)
        problem.moves.apply(state, move, *problem.data)
        assert problem.cost(state, *problem.data) == pytest.approx(cost, rel=1e-9, abs=1e-9)
    table = state[: problem.size].reshape(3, 7).T
    assert (np.sort(table, axis=0) == np.arange(7)[:, None]).all()
    squares = ((table[:, None] - table[None]) ** 2).sum(axis=-1)
    assert (state[problem.size :].reshape(7, 7) == squares).all()


def test_the_values_of_the_knobs():
    knobs = [(200, 270), (8, 1), (-1, 1)]
    table = ak.anneal(ak.Experiments(knobs, runs=8), seed=0).state
    assert table.shape == (8, 3)
    for column, (low, high) in zip(table.T, knobs, strict=True):
        assert np.sort(column) == pytest.approx(np.sort(np.linspace(low, high, 8)))
    assert (np.diff(table[:, 0]) > 0).all()


def test_it_is_better_than_random():
    problem = ak.Experiments(5, runs=20)
    rng = np.random.default_rng(0)
    luck = max(problem.nearest(problem.answer(problem.begin(rng))) for _ in range(1000))
    found = ak.anneal(problem, steps=200_000, seed=0)
    assert problem.nearest(found.state) > 1.5 * luck


@pytest.mark.parametrize(
    ("knobs", "runs", "message"),
    [
        (0, 5, "at least one knob"),
        (2, 2, "at least one knob and three"),
        ([1, 2, 3], 5, "its lowest and its highest"),
        ([(0, 1), (0, np.inf)], 5, "must be finite"),
    ],
)
def test_wrong_experiments(knobs, runs, message):
    with pytest.raises(ValueError, match=message):
        ak.Experiments(knobs, runs)
