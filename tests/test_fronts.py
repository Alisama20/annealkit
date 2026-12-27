"""The best compromises between several costs."""

import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

import annealkit as ak
from annealkit._front import Archive, Jury, alone, gain
from annealkit._space import Space
from annealkit._weaver import alive


def bowls(x):
    """The best points are in the line between -0.5 and 0.5, and the front has a formula."""
    x = np.asarray(x)
    return [float(((x + 0.5) ** 2).sum()), float(((x - 0.5) ** 2).sum())]


def beaten(costs):
    """Say which points have another one that is not worse in any cost."""
    return [
        any((b <= a).all() and (b < a).any() for j, b in enumerate(costs) if j != i)
        for i, a in enumerate(costs)
    ]


@pytest.mark.parametrize("n", [1, 3])
def test_two_bowls(n):
    front = ak.pareto(bowls, [(-1, 1)] * n, calls=600, seed=0)
    exact = (math.sqrt(n) - np.sqrt(front.costs[:, 0])) ** 2
    assert (front.costs[:, 1] >= exact - 1e-9).all()
    assert np.median(front.costs[:, 1] - exact) < 2e-3
    assert front.calls == 600
    assert front.possible
    assert not front.sure
    assert len(front) > 150
    assert front.costs[0, 0] == pytest.approx(0, abs=1e-4)
    assert front.costs[-1, 1] == pytest.approx(0, abs=1e-4)
    np.testing.assert_allclose(front.values[front.middle], 0, atol=0.02)
    np.testing.assert_array_equal(front.costs[7], bowls(front.values[7]))


@pytest.mark.parametrize("model", [True, False])
def test_no_point_is_worse_than_another(model):
    def cost(x):
        return [float(np.sin(3 * x[0]) + x[1] ** 2), float((x[0] - x[1]) ** 2), float(-x[1])]

    front = ak.pareto(cost, [(-2, 2)] * 2, calls=400, seed=1, model=model)
    assert not any(beaten(front.costs))
    assert (np.diff(front.costs[:, 0]) >= 0).all()
    np.testing.assert_array_equal(front.costs, [cost(x) for x in front.values])


def test_a_front_with_a_hole():
    """In the function ZDT3 the front has five pieces."""

    def cost(x):
        g = 1 + 9 * float(np.mean(x[1:]))
        r = x[0] / g
        return [x[0], g * (1 - math.sqrt(r) - r * math.sin(10 * math.pi * x[0]))]

    front = ak.pareto(cost, [(0, 1)] * 5, calls=6000, seed=0)
    a, b = front.costs.T
    exact = 1 - np.sqrt(a) - a * np.sin(10 * np.pi * a)
    assert np.median(b - exact) < 1e-3
    assert (np.diff(a) > 0.05).sum() == 4


def test_limits():
    """With this limit the front is the part of a circle."""

    def cost(x, y):
        return [x, y], [1 - math.hypot(x, y)]

    front = ak.pareto(cost, {"x": (0, 2), "y": (0, 2)}, calls=800, seed=0)
    assert front.possible
    radius = np.hypot(*front.costs.T)
    assert (radius >= 1).all()
    assert np.median(radius) < 1.002
    assert front.limits.shape == (len(front), 1)
    assert front.values[0].keys() == {"x", "y"}


def test_impossible_limits():
    front = ak.pareto(lambda x: ([x[0], -x[0]], [1 + x[0] ** 2]), [(-1, 1)], calls=200, seed=0)
    assert len(front) == 1
    assert not front.possible
    assert front.values[0][0] == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("model", [True, False])
def test_limits_that_are_hard_to_find(model):
    """The first points are out of the limits, and only a small ball is possible."""

    def cost(x):
        return bowls(x), [float(((x - 0.8) ** 2).sum()) - 0.01]

    front = ak.pareto(cost, [(-1, 1)] * 4, calls=2000, seed=0, model=model)
    assert front.possible
    # The nearest point of the ball to each of the two middles.
    assert front.costs[0, 0] == pytest.approx((2 * 1.3 - 0.1) ** 2, rel=2e-3)
    assert front.costs[-1, 1] == pytest.approx((2 * 0.3 - 0.1) ** 2, rel=2e-2)


def test_all_the_possible_values():
    front = ak.pareto(lambda n, k: [n, -n * k], {"n": range(5), "k": [1, 2, 5]}, calls=100)
    assert front.sure
    assert front.calls == 15
    np.testing.assert_array_equal(front.costs, [[n, -5 * n] for n in range(5)])
    assert front.values[4] == {"n": 4, "k": 5}


def test_whole_numbers_and_options():
    """The front is the same as with all the combinations."""
    price = {"steel": 1.0, "zinc": 1.6, "copper": 3.0}
    strength = {"steel": 2.0, "zinc": 1.0, "copper": 5.0}

    def cost(metal, plates, holes):
        return [price[metal] * plates + 0.01 * (holes - 40) ** 2,
                -strength[metal] * plates + 0.02 * (holes - 60) ** 2]  # fmt: skip

    everything = {"metal": list(price), "plates": range(1, 60), "holes": range(100)}
    all_ = np.array([cost(*x) for x in itertools.product(*everything.values())])
    best = {tuple(x) for x in all_[alive(all_)]}
    front = ak.pareto(cost, everything, calls=5000, seed=0)
    found = {tuple(x) for x in front.costs}
    assert not front.sure
    assert len(found & best) > 0.8 * len(best)
    assert front.values[front.middle]["metal"] in price


def test_mixed_variables_and_more_costs():
    def cost(x, n, kind):
        far = {"a": 0.0, "b": 1.0}[kind]
        return [(x - n) ** 2 + far, (n - 6) ** 2, abs(x - 3) + 1 - far]

    front = ak.pareto(
        cost, {"x": (0.0, 9.0), "n": range(10), "kind": ["a", "b"]}, calls=1500, seed=0
    )
    assert front.costs.min(axis=0) == pytest.approx([0, 0, 0], abs=1e-3)
    assert {x["kind"] for x in front.values} == {"a", "b"}


def test_costs_that_are_not_numbers():
    def cost(x):
        return [x[0], 1 - x[0] + x[1]] if x[0] > 0.6 else math.nan

    front = ak.pareto(cost, [(0, 1)] * 2, calls=300, seed=0)
    assert front.costs[0, 0] == pytest.approx(0.6, abs=1e-2)
    with pytest.raises(ValueError, match="infinite"):
        ak.pareto(lambda x: [np.inf, np.inf], [(0, 1)], calls=50, seed=0)
    with pytest.raises(ValueError, match="infinite"):
        ak.pareto(lambda n: np.inf, {"n": range(2000)}, calls=1999, seed=0)
    with pytest.raises(ValueError, match="same number of costs"):
        ak.pareto(lambda x: x[0], [(0, 1)], calls=50, seed=0)
    with pytest.raises(ValueError, match="same number of costs"):
        ak.pareto(lambda x: [x[0]] * (2 + (x[0] > 0.7)), [(0, 1)], calls=50, seed=0)


def test_start_seed_and_workers():
    kinds = [(-1, 1)] * 3
    one, two = (ak.pareto(bowls, kinds, calls=300, seed=3) for _ in range(2))
    np.testing.assert_array_equal(one.costs, two.costs)
    many = ak.pareto(bowls, kinds, calls=300, seed=3, workers=4)
    assert many.calls == 300
    assert len(many) > 60
    with ProcessPoolExecutor(2) as pool:
        assert ak.pareto(bowls, kinds, calls=40, seed=3, workers=pool.map).calls == 40
    seen = []
    ak.pareto(lambda x: seen.append(x) or bowls(x), kinds, start=[0.1, 0.2, 0.3], calls=5, seed=0)
    np.testing.assert_allclose(seen[0], [0.1, 0.2, 0.3])
    for wrong in ({"calls": 0}, {"workers": 0}):
        with pytest.raises(ValueError, match="at least 1"):
            ak.pareto(bowls, kinds, **wrong)


def test_some_points():
    front = ak.pareto(bowls, [(-1, 1)] * 2, calls=400, seed=0)
    few = front.some(5)
    assert len(few) == 5
    np.testing.assert_array_equal(few.costs[[0, -1]], front.costs[[0, -1]])
    assert few.calls == front.calls
    np.testing.assert_array_equal(few.costs[2], bowls(few.values[2]))
    steps = np.hypot(*np.diff(few.scaled(), axis=0).T)
    assert steps.max() < 3 * steps.min()
    assert len(front.some(10**6)) == len(front)
    assert len(front.some(1)) == 1
    with pytest.raises(ValueError, match="at least 1"):
        front.some(0)


@pytest.mark.parametrize("goals", [2, 3])
def test_the_archive_keeps_only_the_best_points(goals):
    rng = np.random.default_rng(0)
    archive = Archive(Space([(0, 1)] * 2), goals, 0, room=4)
    costs = rng.integers(0, 12, (400, goals)).astype(float)
    for k, row in enumerate(costs):
        archive.add(np.full(2, k / 400), np.zeros(0, int), row, np.ones(0))
    kept = archive.costs
    assert {tuple(x) for x in kept} == {tuple(x) for x in costs[alive(costs)]}
    assert not any(beaten(kept))
    # Each point is still with its own data.
    where = np.rint(archive.z[: archive.number, 0] * 400).astype(int)
    np.testing.assert_array_equal(costs[where], kept)


def test_the_archive_without_possible_points():
    archive = Archive(Space([(0, 1)]), 2, 1)
    for over in (5.0, 9.0, 3.0, *range(10, 30), 1.0, 2.0, 40.0):
        archive.add(np.zeros(1), np.zeros(0, int), np.array([0, 0, over]), np.ones(1))
    assert sorted(archive.rows[: archive.number, 2]) == [1, 2, 3, 5, 9, 10, 11, 12, 13, 14]
    assert archive.add(np.zeros(1), np.zeros(0, int), np.array([7, 7, -1.0]), np.ones(1)) >= 0
    assert archive.number == 1
    assert archive.add(np.zeros(1), np.zeros(0, int), np.array([0, 0, 1.0]), np.ones(1)) == -1


def test_the_empty_places_have_more_children():
    costs = np.array([[0, 1], [0.05, 0.9], [0.1, 0.85], [0.5, 0.4], [1, 0]])
    count = np.bincount(alone(costs, np.random.default_rng(0), 4000), minlength=5)
    assert count[3] > 5 * count[1]
    assert count.min() > 0
    three = np.random.default_rng(0).random((30, 3)) * 0.1
    three[0] = [0, 0, 1]
    count = np.bincount(alone(three, np.random.default_rng(0), 4000), minlength=30)
    assert count[0] == count.max()


def test_gain():
    costs = np.array([[0.0, 10.0], [1.0, 0.0]])
    assert gain(costs, np.array([0.5, 5.0])) == pytest.approx(0.5)
    assert gain(costs, np.array([1.0, 0.0])) == 0
    assert gain(costs, np.array([-1.0, 10.0])) == pytest.approx(1)


def test_what_the_cost_returns():
    jury = Jury(lambda x: x, Space([(0, 1)]), 10, -np.inf, map)
    assert jury.read((1.0, 2.0))[1] is None
    costs, limits = jury.read(([1.0, 2.0], 3.0))
    np.testing.assert_array_equal(costs, [1, 2])
    np.testing.assert_array_equal(limits, [3])
