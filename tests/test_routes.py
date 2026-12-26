from itertools import pairwise, permutations

import numpy as np
import pytest

import annealkit as ak


def best_routes(d, load, capacity, vehicles, longest=np.inf):
    """Return the length of the best routes, from the best one for each group of places."""
    n = len(load)
    one = np.full(1 << n, np.inf)
    for group in range(1, 1 << n):
        places = [k for k in range(n) if group >> k & 1]
        if load[places].sum() > capacity:
            continue
        for order in permutations(places):
            way = [0, *(k + 1 for k in order), 0]
            length = sum(d[a, b] for a, b in pairwise(way))
            if length <= longest:
                one[group] = min(one[group], length)
    best = np.full((vehicles + 1, 1 << n), np.inf)
    best[:, 0] = 0
    for cars in range(1, vehicles + 1):
        for group in range(1, 1 << n):
            part = group
            while part:
                best[cars, group] = min(best[cars, group], one[part] + best[cars - 1, group ^ part])
                part = (part - 1) & group
    return best[vehicles, -1]


@pytest.mark.parametrize("seed", range(6))
def test_the_best_routes(seed):
    rng = np.random.default_rng(seed)
    n, vehicles = 6, 2 + seed % 2
    load = rng.integers(1, 9, n).astype(float)
    capacity = np.ceil(max(1.15 * load.sum() / vehicles, load.max()))
    if seed < 4:
        points = rng.random((n + 1, 2))
        d = np.hypot(*(points[:, None] - points[None]).transpose(2, 0, 1))
        options = {"points": points}
    else:  # not the same in both directions
        d = rng.random((n + 1, n + 1))
        options = {"distances": d}
    longest = np.inf
    if seed == 2:
        longest = 1.25 * (d[0] + d[:, 0]).max()
    best = best_routes(d, load, capacity, vehicles, longest)
    assert np.isfinite(best)
    problem = ak.Routes(load=load, capacity=capacity, vehicles=vehicles, longest=longest, **options)
    found = ak.anneal(problem, steps=200_000, runs=2, seed=0)
    assert found.cost == pytest.approx(best, rel=1e-12)
    assert problem.length(found.state) == pytest.approx(best, rel=1e-12)
    assert sorted(np.concatenate(found.state)) == list(range(1, n + 1))
    assert len(found.state) <= vehicles
    for route in found.state:
        assert problem.load(route) == load[route - 1].sum() <= capacity
        assert problem.length([route]) <= longest


def test_the_limits_are_important():
    rng = np.random.default_rng(3)
    points, load = rng.random((13, 2)), np.ones(12)
    free = ak.anneal(ak.Routes(points, load), seed=0)
    assert len(free.state) == 1  # without limits it is a tour
    tour = ak.anneal(ak.Tour(points), seed=0)
    assert free.cost == pytest.approx(tour.cost)
    full = ak.anneal(ak.Routes(points, load, capacity=4, vehicles=3), seed=0)
    assert [len(route) for route in full.state] == [4, 4, 4]
    assert full.cost > free.cost


@pytest.mark.parametrize("near", [3, 8])
def test_the_moves_keep_all_the_places(near):
    rng = np.random.default_rng(0)
    problem = ak.Routes(rng.random((10, 2)), np.ones(9), 4, vehicles=4, neighbours=near)
    state = problem.begin(rng)
    seen = set()
    for _ in range(5000):
        move = problem.moves.propose(rng, state, *problem.data)
        before = state.copy()
        problem.moves.apply(state, move, *problem.data)
        assert sorted(state) == list(range(12))
        length, i, j, turned = move
        if not np.array_equal(state, before):
            seen.add((length, turned if length > 0 else 0, i < j))
        if length > 0 and not np.array_equal(state, before):
            piece = before[i : i + length]
            rest = [k for k in before if k not in piece]
            after = rest.index(before[j]) + 1
            rest[after:after] = piece[::-1] if turned else piece
            np.testing.assert_array_equal(state, rest)
    assert len(seen) == 3 * 2 * 2 + 2 * 2


def test_a_warning_if_it_is_not_possible():
    # Three loads of 6 do not fit in two vehicles of 10, but the sum of all of them does.
    problem = ak.Routes(np.eye(4), [6, 6, 6], capacity=10, vehicles=2)
    with pytest.warns(UserWarning, match="too much load"):
        ak.anneal(problem, steps=2000, seed=0)


def test_the_number_of_vehicles():
    problem = ak.Routes(np.eye(4), [6, 6, 6], capacity=10)
    assert problem.size == 3 + 3 - 1
    assert len(ak.anneal(problem, steps=2000, seed=0).state) == 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "the points or the distances"),
        ({"points": np.eye(3), "distances": np.eye(3)}, "the points or the distances"),
        ({"points": [1.0, 2.0]}, "a row for each place"),
        ({"distances": np.ones((2, 3))}, "square table"),
        ({"points": np.eye(2), "load": [1]}, "at least two places"),
        ({"points": np.eye(3), "load": [1, 2, 3]}, "without the depot"),
        ({"points": np.eye(3), "load": [1, -2]}, "no load is negative"),
        ({"points": [[0, 0], [1, 0], [np.nan, 1]], "load": [1, 2]}, "must be finite"),
        ({"points": np.eye(3), "load": [1, 5], "capacity": 4}, "does not fit in a vehicle"),
        (
            {"points": np.eye(3), "load": [3, 3], "capacity": 4, "vehicles": 1},
            "does not fit in the vehicles",
        ),
        ({"points": np.eye(3), "load": [1, 1], "longest": 2}, "too far"),
    ],
)
def test_bad_routes(options, message):
    with pytest.raises(ValueError, match=message):
        ak.Routes(**options)
