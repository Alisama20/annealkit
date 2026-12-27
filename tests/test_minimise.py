"""Numbers and options of any kind, with limits."""

import itertools
import math
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

import annealkit as ak
from annealkit._cloud import Cloud
from annealkit._judge import Judge
from annealkit._space import Space


def bowl(x):
    return float(((np.asarray(x) - 0.3) ** 2).sum())


def rosenbrock(x):
    return float((100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum())


def rastrigin(x):
    return float((x**2 - 10 * np.cos(2 * np.pi * x) + 10).sum())


def steep(x):
    """A valley that is a thousand times longer than wide, and that turns with the axes."""
    a, b = x[0] + x[1], x[0] - x[1]
    return float(1e6 * (a - 0.5) ** 2 + (b - 0.1) ** 2)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_smooth_costs(n):
    best = ak.minimise(bowl, [(-5, 5)] * n, calls=300, seed=0)
    np.testing.assert_allclose(best.values, 0.3, atol=1e-6)
    assert best.calls <= 300
    assert best.possible
    assert not best.sure


@pytest.mark.parametrize(("cost", "n", "where"), [(rosenbrock, 5, 1.0), (rastrigin, 4, 0.0)])
def test_long_valleys_and_many_holes(cost, n, where):
    best = ak.minimise(cost, [(-5.12, 5.0)] * n, seed=1)
    np.testing.assert_allclose(best.values, where, atol=1e-5)
    assert best.costs.min() == best.cost
    assert len(best.costs) > 3


def test_steep_valley():
    best = ak.minimise(steep, [(-1, 1)] * 2, seed=0)
    np.testing.assert_allclose(best.values, [0.3, 0.2], atol=1e-5)


def test_no_derivatives_are_needed():
    best = ak.minimise(lambda x: float(np.abs(x - 0.7).max()), [(-3, 9)] * 3, calls=6000, seed=0)
    np.testing.assert_allclose(best.values, 0.7, atol=1e-6)


def test_the_best_on_the_side():
    best = ak.minimise(lambda x: float(x.sum()), [(2, 3), (-4, 1)], calls=400, seed=0)
    np.testing.assert_allclose(best.values, [2, -4], atol=1e-9)


def test_names_and_kinds():
    seen = []

    def cost(metal, screw, holes, width):
        seen.append((metal, screw, holes, width))
        return {"steel": 3, "copper": 1, "zinc": 2}[metal] + (screw - 5) ** 2 + (holes - 7) ** 2 + (
            width - 0.25
        ) ** 2  # fmt: skip

    best = ak.minimise(
        cost,
        {
            "metal": ["steel", "copper", "zinc"],
            "screw": [3, 4, 5, 6, 8],
            "holes": range(1, 20),
            "width": (0.0, 1.0),
        },
        calls=4000,
        seed=0,
    )
    assert best.values["metal"] == "copper"
    assert best.values["screw"] == 5
    assert best.values["holes"] == 7
    assert best.values["width"] == pytest.approx(0.25, abs=1e-6)
    assert best.cost == pytest.approx(1)
    assert {x[0] for x in seen} == {"steel", "copper", "zinc"}
    assert {x[1] for x in seen} <= {3, 4, 5, 6, 8}
    assert all(isinstance(x[2], int) and 1 <= x[2] < 20 for x in seen)
    assert all(0 <= x[3] <= 1 for x in seen)


def test_decades():
    best = ak.minimise(
        lambda x: (math.log10(x) + 9) ** 2, {"x": ak.Log(1e-15, 1.0)}, calls=200, seed=0
    )
    assert best.values["x"] == pytest.approx(1e-9, rel=1e-3)


@pytest.mark.parametrize("n", [2, 6])
def test_limits(n):
    """The nearest point of a plane is known."""

    def cost(x):
        return float((x**2).sum()), [n - x.sum()]

    best = ak.minimise(cost, [(-3, 3)] * n, seed=0, calls=3000)
    np.testing.assert_allclose(best.values, 1, atol=1e-5)
    assert best.possible
    assert best.limits.max() <= 0


def test_limits_that_bend():
    def cost(x):
        return x[0] + x[1], [x[0] ** 2 + x[1] ** 2 - 2, 0.5 - x[0] ** 2]

    best = ak.minimise(cost, [(-3, 3)] * 2, seed=0, calls=4000)
    assert best.cost == pytest.approx(-2, abs=1e-6)


def test_a_known_design():
    """A tank for gas, with plates that are sold each 1/16 of an inch."""

    def tank(shell, head, radius, length):
        cost = (
            0.6224 * shell * radius * length
            + 1.7781 * head * radius**2
            + 3.1661 * shell**2 * length
            + 19.84 * shell**2 * radius
        )
        volume = math.pi * radius**2 * length + 4 / 3 * math.pi * radius**3
        return cost, [0.0193 * radius - shell, 0.00954 * radius - head, 1_296_000 - volume]

    plates = [k / 16 for k in range(1, 100)]
    best = ak.minimise(
        tank, {"shell": plates, "head": plates, "radius": (10, 200), "length": (10, 200)}, seed=0
    )
    assert best.cost == pytest.approx(6059.714, abs=0.01)
    assert best.values["shell"] == 0.8125
    assert best.values["head"] == 0.4375


def test_all_the_values():
    table = np.random.default_rng(0).random((5, 7, 3))
    calls = []

    def cost(a, b, c):
        calls.append((a, b, c))
        return table[a, b, "xyz".index(c)]

    best = ak.minimise(cost, {"a": range(5), "b": range(7), "c": ["x", "y", "z"]})
    assert best.sure
    assert best.calls == 105
    assert sorted(calls) == sorted(itertools.product(range(5), range(7), "xyz"))
    assert best.cost == table.min()


def test_it_does_not_repeat_calls():
    seen = []

    def cost(x):
        seen.append(tuple(x))
        return float(((x - 3) ** 2).sum())

    best = ak.minimise(cost, [range(12)] * 3, calls=600, seed=0)
    assert best.cost == 0
    assert len(set(seen)) == len(seen) == best.calls


def test_it_ends_if_there_is_nothing_new():
    """With one call less than all the values it has to search, and it sees almost all of them."""
    best = ak.minimise(lambda x: float(x.sum()), [range(4)] * 3, calls=63, seed=0)
    assert best.cost == 0
    assert best.calls <= 63


def test_goal_and_start():
    start = [0.3, 0.3, 0.31]
    best = ak.minimise(bowl, [(-5, 5)] * 3, start=start, goal=1e-3, seed=0)
    assert best.calls == 1
    np.testing.assert_allclose(best.values, start)
    kinds = {"a": [1, 2, 4], "b": ["x", "y"], "c": ak.Log(0.1, 10), "d": range(5)}
    values = {"a": 4, "b": "y", "c": 2.0, "d": 3}
    best = ak.minimise(lambda **x: 0.0, kinds, start=values, goal=0.0)
    assert best.calls == 1
    assert best.values == pytest.approx(values)


def test_the_same_seed():
    a, b = (ak.minimise(rastrigin, [(-5, 4)] * 3, calls=2000, seed=5) for _ in range(2))
    assert a.cost == b.cost
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.costs, b.costs)


def test_places_without_a_cost():
    """Half of the box has no cost, and there it also gives no limits."""

    def cost(x):
        if x[0] < 0.2:
            return np.inf
        return float((x**2).sum()), [x[1] - 3]

    best = ak.minimise(cost, [(-1, 1)] * 2, seed=0, calls=4000)
    assert best.cost == pytest.approx(0.04, abs=1e-6)
    assert ak.minimise(
        lambda x: math.nan if x[0] < 0 else x[0], [(-1, 1)], seed=0, calls=300
    ).cost == pytest.approx(0, abs=1e-9)


def test_impossible_limits():
    best = ak.minimise(lambda x: (x[0], [1 + x[0] ** 2]), [(-1, 1)], calls=300, seed=0)
    assert not best.possible
    assert best.values[0] == pytest.approx(0, abs=1e-3)
    assert np.isinf(best.costs).all()


def test_threads():
    names = set()

    def slow(x):
        names.add(threading.get_ident())
        time.sleep(0.002)
        return bowl(x)

    one = ak.minimise(slow, [(-1, 1)] * 4, calls=150, seed=0, model=False)
    assert len(names) == 1
    many = ak.minimise(slow, [(-1, 1)] * 4, calls=150, seed=0, model=False, workers=4)
    assert len(names) > 2
    np.testing.assert_array_equal(one.values, many.values)


def test_processes():
    with ProcessPoolExecutor(2) as pool:
        best = ak.minimise(bowl, [(-1, 1)] * 3, calls=60, seed=0, workers=pool.map)
    np.testing.assert_allclose(best.values, 0.3, atol=1e-6)


@pytest.mark.parametrize(
    ("variables", "words"),
    [
        ([], "one variable or more"),
        ([(1, 1)], "low one first"),
        ([(0, np.inf)], "low one first"),
        ([ak.Log(0, 1)], "two positive"),
        ([[]], "cannot be empty"),
        ([3], "a variable is"),
    ],
)
def test_wrong_variables(variables, words):
    with pytest.raises(ValueError, match=words):
        ak.minimise(bowl, variables)


def test_wrong_options():
    box = {"x": (0, 1)}
    with pytest.raises(ValueError, match="calls"):
        ak.minimise(bowl, box, calls=0)
    with pytest.raises(ValueError, match="workers"):
        ak.minimise(bowl, box, workers=0)
    with pytest.raises(ValueError, match="same names"):
        ak.minimise(bowl, box, start={"y": 0.5})
    with pytest.raises(ValueError, match="one value for each"):
        ak.minimise(bowl, [(0, 1)], start=[0.5, 0.5])
    with pytest.raises(ValueError, match="out of the variables"):
        ak.minimise(bowl, box, start={"x": 1.5})
    with pytest.raises(ValueError, match="infinite in all"):
        ak.minimise(lambda x: np.inf, box, calls=50)
    counts = iter([[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="same number of limits"):
        ak.minimise(lambda x: (x, next(counts)), box, calls=50)
    with pytest.raises(ValueError, match="use pareto"):
        ak.minimise(lambda x: [x, 1 - x], box, calls=50)
    with pytest.raises(TypeError):
        ak.minimise(lambda x: None, box, calls=50)


def test_the_kinds_of_a_list():
    space = Space([[1, 2, 5], [1, 2], ["a", "b", "c"], [3, 2, 1], [True, False, True], range(3)])
    assert [kind for kind, _ in space.kinds] == ["step", *["option"] * 4, "step"]


def test_place_is_the_contrary_of_values():
    space = Space([(-2, 5), ak.Log(1e-3, 1e3), range(4, 40, 3), ["a", "b"], [0.5, 1.5, 4.0]])
    rng = np.random.default_rng(0)
    for _ in range(50):
        z, options = rng.random(4), rng.integers(2, size=1)
        values = space.values(z, options)
        back = space.values(*space.place(values))
        assert back[2:].tolist() == values[2:].tolist()
        np.testing.assert_allclose([float(x) for x in back[:2]], [float(x) for x in values[:2]])


def test_the_cloud_learns_the_shape():
    """In a valley the cloud has the shape of the inverse of the second derivatives."""
    rng = np.random.default_rng(0)
    shape = np.array([[1.0, 0.9], [0.9, 1.0]]) @ np.diag([1.0, 100.0])
    shape = shape @ shape.T
    cloud = Cloud(np.full(2, 0.5), 0.2, 12, np.zeros(2), [], rng)
    for _ in range(80):
        z, _ = cloud.ask()
        cloud.tell(np.argsort(np.einsum("ij,jk,ik->i", z, shape, z)))
    np.testing.assert_allclose(cloud.mean, 0, atol=1e-6)
    before = np.linalg.eigvalsh(shape)
    half = np.linalg.cholesky(shape)
    after = np.linalg.eigvalsh(half.T @ cloud.matrix @ half)
    assert before[1] / before[0] > 1e4
    assert after[1] / after[0] < 5


def test_the_steps_never_freeze():
    """With a very small cloud there is still some probability of another step."""
    rng = np.random.default_rng(0)
    cloud = Cloud(np.array([0.55, 0.5]), 1e-9, 10, np.array([10.0, 0.0]), [], rng)
    changes = 0
    for _ in range(200):
        z, _ = cloud.ask()
        cloud.tell(np.argsort(z[:, 1]))
        changes += len(np.unique(np.floor(z[:, 0] * 10))) > 1
    assert changes > 20


def test_the_judge_keeps_the_best():
    judge = Judge(lambda x: (x[0], [x[1]]), Space([(-1, 1)] * 2), 10, -np.inf, map)
    none = np.zeros((3, 0), dtype=np.intp)
    judge(np.array([[0.1, 0.9], [0.6, 0.4], [0.7, 0.4]]), none)
    assert judge.best == (0.0, pytest.approx(0.2))
    assert judge.calls == 3
    order, bad, _ = judge.rank(np.array([[5.0, 0.2], [1.0, 0.3], [9.0, -1.0]]))
    assert order.tolist() == [2, 0, 1]
    assert bad.tolist() == [0.2, 0.3, 0.0]
    assert judge.rank(np.array([[5.0, 0.2], [1.0, 0.3]]), 0.5)[0].tolist() == [1, 0]


def test_many_pieces_of_a_catalogue():
    """Eight bars of a frame, against the 390 625 ways to choose them."""
    sizes = np.array([1.0, 1.5, 2.5, 4.0, 7.0])
    length = np.array([2.0, 3.1, 1.7, 4.3, 2.9, 3.7, 1.3, 2.3])
    load = np.array([5.0, 1.0, 8.0, 2.0, 4.0, 3.0, 9.0, 6.0])

    def frame(size):
        return size @ length, (load / size).sum(axis=-1) - 14.0

    every = sizes[np.array(np.unravel_index(np.arange(5**8), (5,) * 8)).T]
    weight, over = frame(every)
    best = ak.minimise(frame, [list(sizes)] * 8, calls=8_000, seed=0)
    assert best.possible
    assert not best.sure
    assert best.cost == pytest.approx(weight[over <= 0].min(), abs=1e-12)
