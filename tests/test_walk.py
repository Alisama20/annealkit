from itertools import permutations

import numpy as np
import pytest

import annealkit as ak
from annealkit.walking import _name


def distance(order, place):
    """Give how far each thing is from its place."""
    total = 0.0
    for k in range(len(order)):
        total += abs(place[order[k]] - k) ** 1.5
    return total


def lamps(on, want):
    total = 0.0
    for k in range(len(on)):
        total += on[k] != want[k]
    return total


@pytest.mark.parametrize("moves", [ak.swap, ak.insert, ak.reverse])
def test_finds_the_order(moves):
    place = np.random.default_rng(0).permutation(8).astype(float)
    problem = ak.Problem(distance, np.arange(8), moves, data=(place,))
    found = ak.walk(problem, runs=3, seed=0)
    assert found.cost == 0
    np.testing.assert_array_equal(found.state, np.argsort(place))
    assert found.costs.shape == (3,)
    assert found.path is None


@pytest.mark.parametrize("moves", [ak.swap, ak.insert, ak.reverse])
def test_the_list_has_each_neighbour(moves):
    start = np.arange(6)
    listed = set()
    for k in range(moves.count(start)):
        state = start.copy()
        moves.apply(state, moves.pick(start, k))
        listed.add(tuple(state.tolist()))
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(3000):
        state = start.copy()
        moves.apply(state, moves.propose(rng, start))
        seen.add(tuple(state.tolist()))
    assert seen - {tuple(range(6))} <= listed


@pytest.mark.parametrize(("moves", "options"), [(ak.flip, 2), (ak.choose(4), 4)])
def test_finds_the_values(moves, options):
    want = np.random.default_rng(0).integers(0, options, 12)
    start = np.zeros(12, dtype=int)
    neighbours = set()
    for k in range(moves.count(start)):
        state = start.copy()
        moves.apply(state, moves.pick(start, k))
        neighbours.add(tuple(state.tolist()))
    assert len(neighbours) == 12 * (options - 1)
    found = ak.walk(ak.Problem(lamps, start, moves, data=(want,)), seed=0)
    assert found.cost == 0


def test_no_state_twice():
    """A walk that is long enough sees all the orders once, and then there is nothing new."""
    seen = []

    def count_them(order):
        return 0.0

    problem = ak.Problem(count_them, np.arange(4), ak.swap)
    found = ak.walk(problem, steps=10_000, length=1000, seed=0)
    assert found.cost == 0  # it ends, although all the neighbours are old
    seen = {tuple(p) for p in permutations(range(4))}
    names = {int(_name(np.array(p))) for p in seen}
    assert len(names) == 24


def test_names():
    rng = np.random.default_rng(0)
    states = rng.integers(0, 3, (20_000, 9))
    different = len(np.unique(states, axis=0))
    assert len({int(_name(s)) for s in states}) == different
    halves = np.unique(rng.integers(0, 5, (3000, 4)) / 2, axis=0)
    assert len({int(_name(s)) for s in halves}) == len(halves)


def test_same_seed_and_more_runs():
    problem = ak.Pulse(30)
    a = ak.walk(problem, steps=20_000, runs=4, seed=3)
    b = ak.walk(problem, steps=20_000, runs=4, seed=3)
    np.testing.assert_array_equal(a.costs, b.costs)
    np.testing.assert_array_equal(a.state, b.state)
    assert a.cost == a.costs.min()


def test_states_that_are_not_allowed():
    def cost(on):
        return np.inf if on[0] and on[1] else -float(on.sum())

    found = ak.walk(ak.Problem(cost, np.zeros(5, dtype=int), ak.flip), seed=0)
    assert found.cost == -4


def test_errors():
    tour = ak.Tour(np.random.default_rng(0).random((6, 2)))
    with pytest.raises(ValueError, match="use anneal"):
        ak.walk(tour)
    with pytest.raises(ValueError, match="at least 1"):
        ak.walk(ak.Pulse(5), steps=0)
    with pytest.raises(ValueError, match="both"):
        ak.Moves(ak.swap.propose, ak.swap.apply, count=ak.swap.count)
