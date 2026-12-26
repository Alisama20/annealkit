from itertools import permutations

import numba
import numpy as np
import pytest

import annealkit as ak


def shortest(d):
    """Return the length of the shortest tour with the exact method of Held and Karp."""
    n = len(d)
    best = {(1 << k, k): d[0, k] for k in range(1, n)}
    for size in range(2, n):
        new = {}
        for (seen, last), length in best.items():
            for k in range(1, n):
                if not seen >> k & 1:
                    key = (seen | 1 << k, k)
                    value = length + d[last, k]
                    if value < new.get(key, np.inf):
                        new[key] = value
        best = new
        assert size
    return min(length + d[last, 0] for (_, last), length in best.items())


@pytest.mark.parametrize("seed", range(4))
def test_shortest_tour(seed):
    tour = ak.Tour(np.random.default_rng(seed).random((11, 2)), box=1.0 if seed % 2 else None)
    found = ak.anneal(tour, runs=4, seed=0)
    assert found.cost == pytest.approx(shortest(tour.distances), rel=1e-12)
    assert found.cost == pytest.approx(tour.length(found.state), rel=1e-12)


def test_places_on_a_circle():
    angle = np.random.default_rng(0).permutation(60) * 2 * np.pi / 60
    tour = ak.Tour(np.c_[np.cos(angle), np.sin(angle)])
    found = ak.anneal(tour, runs=4, seed=0)
    assert found.cost == pytest.approx(120 * np.sin(np.pi / 60), rel=1e-12)
    step = np.diff(angle[found.state]) % (2 * np.pi) * 60 / (2 * np.pi)
    assert set(step.round(6)) in ({1.0}, {59.0})


def test_better_than_the_simplest_one():
    places = np.random.default_rng(1).random((400, 2))
    options = {"steps": 2_000_000, "runs": 8, "seed": 0}
    simple = ak.anneal(ak.Tour(places, neighbours=0), team=1, **options).costs / 20
    found = ak.anneal(ak.Tour(places), **options).costs / 20
    assert found.mean() < 0.96 * simple.mean()
    assert found.mean() < 0.762  # the shortest one that I know is 0.7414


def late(order, hours, due):
    now = total = 0.0
    for job in order:
        now += hours[job]
        total += max(0.0, now - due[job]) ** 1.5
    return total


@pytest.mark.parametrize("moves", [ak.swap, ak.insert])
def test_jobs(moves):
    rng = np.random.default_rng(2)
    hours, due = rng.integers(1, 9, 7).astype(float), rng.integers(5, 25, 7).astype(float)
    best = min(late(order, hours, due) for order in permutations(range(7)))
    assert best > 0
    found = ak.anneal(ak.Problem(late, np.arange(7), moves, data=(hours, due)), seed=0)
    assert found.cost == pytest.approx(best, rel=1e-12)
    assert found.cost == late(found.state, hours, due)


def test_numbers_that_are_not_whole():
    # The function of Rastrigin has 11 minima in each direction, and the best one is 0.
    @numba.njit
    def cost(x):
        return 10.0 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

    def propose(rng, x):
        i = int(rng.random() * len(x))
        return i, x[i] + rng.normal() * 10 ** (-3 * rng.random())

    def apply(x, move):
        x[int(move[0])] = move[1]

    found = ak.anneal(
        ak.Problem(cost, np.full(4, 4.3), ak.Moves(propose, apply)), steps=300_000, runs=4, seed=0
    )
    assert found.cost < 1e-3
    np.testing.assert_allclose(found.state, 0, atol=2e-3)


def test_all_the_states_are_the_same():
    problem = ak.Problem(lambda state: 3.0, np.arange(4), ak.swap)
    found = ak.anneal(problem, seed=0)
    assert found.cost == 3
    np.testing.assert_array_equal(found.costs, [3.0])


def test_states_that_are_not_allowed():
    # The job 0 cannot be the first one, and the job 1 has to be before the job 2.
    def cost(order, value):
        if order[0] == 0 or np.argmax(order == 1) > np.argmax(order == 2):
            return np.inf
        total = 0.0
        for i in range(len(order)):
            total += value[order[i]] * i
        return total

    value = [9.0, 1.0, 8.0, 5.0, 7.0]  # a list is also good
    costs = [cost(np.array(order), value) for order in permutations(range(5))]
    found = ak.anneal(ak.Problem(cost, [1, 0, 2, 3, 4], ak.swap, data=(value,)), seed=0)
    assert found.cost == min(costs)
    assert np.isfinite(found.path.cost).all()
    with pytest.raises(ValueError, match="must be finite"):
        ak.anneal(ak.Problem(cost, np.arange(5), ak.swap, data=(value,)))


def test_only_one_state_is_better():
    # All the others are equal, so there is nothing to follow. It has to look everywhere.
    def cost(state):
        return -1.0 if state.sum() == len(state) else 0.0

    found = ak.anneal(ak.Problem(cost, np.zeros(12, int), ak.flip), steps=200_000, seed=0)
    assert found.cost == -1
    assert found.state.all()


def test_only_one_array_in_data():
    def cost(order, value):
        return float(value[order[0]])

    found = ak.anneal(
        ak.Problem(cost, np.arange(4), ak.swap, data=np.array([3.0, 2, 5, 1])), seed=0
    )
    assert found.cost == 1


def test_same_seed_same_result():
    tour = ak.Tour(np.random.default_rng(0).random((50, 2)))
    one, two = (ak.anneal(tour, steps=20_000, runs=5, seed=7) for _ in range(2))
    np.testing.assert_array_equal(one.costs, two.costs)
    np.testing.assert_array_equal(one.state, two.state)
    assert len(set(one.costs)) > 1  # and each run is different
    assert one.cost == one.costs.min()
    assert not np.array_equal(one.costs, ak.anneal(tour, steps=20_000, runs=5, seed=8).costs)


def test_temperatures_that_the_user_chooses():
    tour = ak.Tour(np.random.default_rng(0).random((50, 2)))
    cooling = ak.geometric(1, 0.001, 0.9)
    found = ak.anneal(tour, temperatures=cooling, steps=100_000, seed=0)
    np.testing.assert_array_equal(found.path.temperature, cooling)
    assert found.path.cost[0] > 2 * found.path.cost[-1]
    assert found.path.accepted[0] > found.path.accepted[-1]
    assert found.cost <= found.path.cost[-1] + 1e-9


def test_the_state_of_the_user_does_not_change():
    start = np.arange(6)
    ak.anneal(ak.Problem(late, start, ak.swap, data=(np.ones(6), np.ones(6))), steps=100, seed=0)
    np.testing.assert_array_equal(start, np.arange(6))


def test_quick_cooling_can_win():
    # With so few steps, the runs are bad and the first cooling is sometimes the best one.
    tour = ak.Tour(np.random.default_rng(0).random((30, 2)))
    found = [ak.anneal(tour, steps=100, seed=k) for k in range(20)]
    assert any(f.cost < f.costs.min() for f in found)
    assert all(f.cost == pytest.approx(tour.length(f.state)) for f in found)


def test_geometric():
    t = ak.geometric(24, 0.02, 0.99)
    assert t[0] == 24
    assert t[-1] >= 0.02 > t[-1] * 0.99
    np.testing.assert_allclose(t[1:] / t[:-1], 0.99)


@pytest.mark.parametrize("numbers", [(1, 2, 0.9), (2, 0, 0.9), (2, 1, 1.1), (2, 1, 0)])
def test_bad_geometric(numbers):
    with pytest.raises(ValueError, match="hot > cold"):
        ak.geometric(*numbers)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"steps": 0}, "at least 1"),
        ({"runs": 0}, "at least 1"),
        ({"temperatures": [1, -1]}, "positive"),
        ({"temperatures": [[1, 2]]}, "list"),
    ],
)
def test_bad_options(options, message):
    with pytest.raises(ValueError, match=message):
        ak.anneal(ak.Tour(np.eye(5)), **options)


def test_bad_problems():
    with pytest.raises(ValueError, match="at least two items"):
        ak.Problem(late, [1], ak.swap)
    with pytest.raises(ValueError, match="two options"):
        ak.choose(1)
    with pytest.raises(TypeError, match="does not return"):
        ak.anneal(ak.Problem(lambda state: None, np.arange(4), ak.swap))
    with pytest.raises(ValueError, match="finite"):
        ak.anneal(ak.Problem(lambda state: np.inf, np.arange(4), ak.swap))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "points or the distances"),
        ({"points": np.eye(4), "distances": np.eye(4)}, "points or the distances"),
        ({"points": np.eye(3)}, "four places"),
        ({"points": np.arange(5)}, "a row for each place"),
        ({"points": np.full((5, 2), np.nan)}, "finite"),
        ({"points": np.eye(5), "box": 0.0}, "box must be positive"),
        ({"points": np.eye(5), "neighbours": -1}, "negative"),
        ({"distances": np.ones((4, 5))}, "square table"),
        ({"distances": np.arange(16).reshape(4, 4)}, "both directions"),
        ({"distances": np.ones((4, 4)), "box": 1.0}, "only for points"),
    ],
)
def test_bad_tours(options, message):
    with pytest.raises(ValueError, match=message):
        ak.Tour(**options)


def test_distances():
    places = np.random.default_rng(0).random((30, 2)) * 3
    tour = ak.Tour(places, box=3.0)
    apart = np.abs(places[:, None] - places[None])
    apart = np.minimum(apart, 3 - apart)
    np.testing.assert_allclose(tour.distances, np.hypot(*apart.transpose(2, 0, 1)))
    order = np.random.default_rng(1).permutation(30)
    length = tour.distances[order, np.roll(order, -1)].sum()
    assert tour.length(order) == pytest.approx(length)
    with pytest.raises(ValueError, match="visits all"):
        tour.length([0, 1, 2])


def test_many_places_use_the_points(monkeypatch):
    # From 1500 places the distances are calculated when they are needed. The tour is the same.
    places = np.random.default_rng(0).random((60, 2))
    table = ak.Tour(places, box=1.0)
    monkeypatch.setattr("annealkit.tour.SMALL", 10)
    points = ak.Tour(places, box=1.0)
    assert points.data[0].shape == (60, 2)
    np.testing.assert_allclose(points.distances, table.distances)
    one, two = (ak.anneal(t, steps=30_000, seed=0) for t in (table, points))
    assert one.cost == pytest.approx(two.cost, rel=0.05)
    assert points.length(two.state) == pytest.approx(table.length(two.state), rel=1e-12)


def test_places_in_the_same_point():
    places = np.zeros((12, 2))
    places[6:] = 1
    found = ak.anneal(ak.Tour(places), seed=0)
    assert found.cost == pytest.approx(2 * np.sqrt(2))
