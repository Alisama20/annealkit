"""The model of the cost, for few calls."""

import numpy as np
import pytest

import annealkit as ak
from annealkit._judge import Judge
from annealkit._model import Guess, Model, Points
from annealkit._space import Space

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(("square", "full"), [(0.0, False), (1.0, False), (1.0, True)])
def test_the_surface(square, full):
    """It goes through the points, its slope is right, and it knows what it says without one."""
    x = RNG.random((40, 3))
    y = np.c_[np.sin(3 * x).sum(axis=1), (x**2).sum(axis=1)]
    model = Model(x, y, square, full)
    np.testing.assert_allclose(model(x), y, atol=1e-6)
    place, step = RNG.random(3), 1e-5
    slope = [(model((place + d)[None]) - model((place - d)[None]))[0] / (2 * step)
             for d in step * np.eye(3)]  # fmt: skip
    np.testing.assert_allclose(model.slope(place), slope, atol=1e-6)
    other = Model(np.delete(x, 7, axis=0), np.delete(y, 7, axis=0), square, full)
    np.testing.assert_allclose(model.without[7], other(x[7:8])[0], atol=2e-3)
    if full:
        new = RNG.random((9, 3))
        np.testing.assert_allclose(model(new)[:, 1], (new**2).sum(axis=1), atol=1e-6)


def test_it_chooses_the_scale():
    """The logarithm is better for a cost of many decades, and it is not for a plane."""
    x = RNG.random((30, 2))
    rows = np.c_[np.exp(12 * x[:, 0]), x.sum(axis=1), 1e4 * np.sinh(9 * (x[:, 1] - 0.5))]
    guess = Guess(x, rows, 2, 1.0, True)
    assert guess.logs.tolist() == [True, False, True]
    np.testing.assert_allclose(guess.rows(guess.of(rows)), rows, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(guess.model(x), guess.of(rows), atol=1e-4)


def test_ways_of_making_points():
    space = Space([(0, 1), range(5), ["a", "b", "c"], (0, 1)])
    points = Points(Judge(lambda x: 0.0, space, 10, 0.0, map), np.random.default_rng(0))
    z, options = points.spread(300)
    assert z.shape == (300, 3)
    np.testing.assert_allclose(np.unique(z[:, 1]), [0.1, 0.3, 0.5, 0.7, 0.9])
    assert set(options[:, 0]) == {0, 1, 2}
    assert np.histogram(z[:, 0], 10, (0, 1))[0].tolist() == [30] * 10
    near, taken = points.around(z[0], options[0], 500, 0.01)
    assert np.abs(near[:, [0, 2]] - z[0, [0, 2]]).max() <= 0.01
    assert np.abs(near[:, 1] - z[0, 1]).max() == pytest.approx(0.2)
    assert set(taken[:, 0]) == {0, 1, 2}
    assert points.places(z, options).shape == (300, 6)


def rosenbrock(x):
    return float((100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum())


def welded(x):
    """A cost with limits that touch the best point."""
    return float(x @ [3.0, 2.0, 1.0]), [1 - x[0] * x[1], 1 - x[1] * x[2], x[2] - 2]


def test_few_calls_are_enough():
    """Sixty calls are more useful with the model."""

    def waves(x):
        return float(((x - 0.6) ** 2 + 0.05 * np.cos(9 * x)).sum()), [x[0] * x[1] - 0.2]

    ours, other = (
        np.median([
            ak.minimise(waves, [(-1, 1), range(-20, 20), (-1, 1)], calls=60, seed=seed,
                        model=model).cost
            for seed in range(9)
        ])
        for model in (None, False)
    )  # fmt: skip
    assert ours < other
    best = ak.minimise(welded, [(0.1, 5)] * 3, calls=60, seed=0)
    assert best.possible
    assert best.cost == pytest.approx(ak.minimise(welded, [(0.1, 5)] * 3, seed=0).cost, rel=1e-3)


def test_catalogues_with_few_calls():
    sizes = [1, 2, 3, 5, 8, 13, 21]

    def cost(a, b, kind, n):
        price = {"x": 1.0, "y": 0.2, "z": 2.0}[kind]
        return (a - 5) ** 2 + (b - 8) ** 2 + price + abs(n - 11), [12 - a - b]

    kinds = {"a": sizes, "b": sizes, "kind": ["x", "y", "z"], "n": range(40)}
    best = ak.minimise(cost, kinds, calls=100, seed=0)
    assert best.values == {"a": 5, "b": 8, "kind": "y", "n": 11}


@pytest.mark.parametrize("workers", [3, 8])
def test_several_calls_at_the_same_time(workers):
    best = ak.minimise(rosenbrock, [(-2, 2)] * 2, calls=80, seed=0, workers=workers)
    assert best.calls == 80
    assert best.cost < 1e-2


def test_points_without_a_cost():
    def cost(x):
        return np.inf if x[0] < 0.55 else float(((x - 0.7) ** 2).sum())

    best = ak.minimise(cost, [(0, 1)] * 3, calls=60, seed=0)
    assert best.cost < 1e-4
    with pytest.raises(ValueError, match="infinite"):
        ak.minimise(lambda x: np.inf, [(0, 1)] * 2, calls=60, seed=0)


def test_it_ends_with_all_the_points():
    """There are few points, and it does not repeat them for ever."""
    best = ak.minimise(lambda n, k: (n - 3) ** 2 + k, {"n": range(8), "k": range(9)}, calls=71,
                       seed=0, model=True)  # fmt: skip
    assert best.cost == 0
    front = ak.pareto(lambda n, k: [n + k, (n - 3) ** 2], {"n": range(8), "k": range(9)}, calls=71,
                      seed=0)  # fmt: skip
    np.testing.assert_array_equal(front.costs, [[0, 9], [1, 4], [2, 1], [3, 0]])


def test_a_flat_cost():
    assert ak.minimise(lambda x: 1.0, [(0, 1)] * 2, calls=40, seed=0).cost == 1
    assert ak.pareto(lambda x: [1.0, 2.0], [(0, 1)] * 2, calls=40, seed=0).costs.tolist() == [
        [1, 2]
    ]
