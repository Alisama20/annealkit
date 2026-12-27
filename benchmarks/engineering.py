"""Fifteen designs of engineering, with the best costs that are known.

They have limits, and in some of them the pieces come from a catalogue. First each search has 20 000
calls, and then only 50 or 100, as if each call was a slow simulation. With few calls the other
program is Optuna, that is made for that: its results are in ``few.json``.

``uv run --group others python benchmarks/engineering.py others`` runs the other packages with many
calls, and ``few`` runs Optuna again. It needs PyTorch and more than one hour.
"""

import contextlib
import json
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from math import pi, sqrt
from pathlib import Path
from typing import Any

import numpy as np

import annealkit as ak

CALLS, RUNS = 20_000, 20
FEW, FEW_RUNS = (50, 100), 9
PUBLISHED = Path(__file__).parent / "few.json"


def tank(shell: float, head: float, radius: float, length: float) -> Any:
    """Give the price of a tank for gas. The plates are sold each 1/16 of an inch."""
    cost = 0.6224 * shell * radius * length + 1.7781 * head * radius**2
    cost += 3.1661 * shell**2 * length + 19.84 * shell**2 * radius
    volume = pi * radius**2 * length + 4 / 3 * pi * radius**3
    return cost, [0.0193 * radius - shell, 0.00954 * radius - head, 1_296_000 - volume]


def welded_beam(weld: float, length: float, height: float, width: float) -> Any:
    load, arm, young, shear = 6000, 14, 30e6, 12e6
    far = sqrt(length**2 / 4 + ((weld + height) / 2) ** 2)
    polar = 2 * sqrt(2) * weld * length * (length**2 / 12 + ((weld + height) / 2) ** 2)
    first = load / (sqrt(2) * weld * length)
    second = load * (arm + length / 2) * far / polar
    stress = sqrt(first**2 + first * second * length / far + second**2)
    buckling = 4.013 * young * sqrt(height**2 * width**6 / 36) / arm**2
    buckling *= 1 - height / (2 * arm) * sqrt(young / (4 * shear))
    bar = 0.04811 * height * width * (14 + length)
    return 1.10471 * weld**2 * length + bar, [
        stress - 13_600,
        6 * load * arm / (width * height**2) - 30_000,
        weld - width,
        0.10471 * weld**2 + bar - 5,
        0.125 - weld,
        4 * load * arm**3 / (young * height**3 * width) - 0.25,
        load - buckling,
    ]


def spring(wire: float, coil: float, turns: float) -> Any:
    return (turns + 2) * coil * wire**2, [
        1 - coil**3 * turns / (71_785 * wire**4),
        (4 * coil**2 - wire * coil) / (12_566 * (coil * wire**3 - wire**4))
        + 1 / (5108 * wire**2) - 1,
        1 - 140.45 * wire / (coil**2 * turns),
        (wire + coil) / 1.5 - 1,
    ]  # fmt: skip


def gearbox(x: np.ndarray) -> Any:
    face, module, teeth, one, two, thin, thick = x
    cost = 0.7854 * face * module**2 * (3.3333 * teeth**2 + 14.9334 * teeth - 43.0934)
    cost += -1.508 * face * (thin**2 + thick**2) + 7.4777 * (thin**3 + thick**3)
    cost += 0.7854 * (one * thin**2 + two * thick**2)
    size = module * teeth
    return cost, [
        27 / (face * module * size) - 1,
        397.5 / (face * size**2) - 1,
        1.93 * one**3 / (size * thin**4) - 1,
        1.93 * two**3 / (size * thick**4) - 1,
        sqrt((745 * one / size) ** 2 + 16.9e6) / (110 * thin**3) - 1,
        sqrt((745 * two / size) ** 2 + 157.5e6) / (85 * thick**3) - 1,
        size / 40 - 1,
        5 * module / face - 1,
        face / (12 * module) - 1,
        (1.5 * thin + 1.9) / one - 1,
        (1.1 * thick + 1.9) / two - 1,
    ]


def three_bars(side: float, middle: float) -> Any:
    whole = sqrt(2) * side**2 + 2 * side * middle
    return (2 * sqrt(2) * side + middle) * 100, [
        (sqrt(2) * side + middle) / whole * 2 - 2,
        middle / whole * 2 - 2,
        2 / (sqrt(2) * middle + side) - 2,
    ]


def gears(a: int, b: int, c: int, d: int) -> float:
    """Say how far four wheels are from a ratio of 1 / 6.931."""
    return (1 / 6.931 - a * b / (c * d)) ** 2


def steps(x: np.ndarray) -> Any:
    """Give the weight of a beam with five pieces of different height."""
    bend = sum(k / v**3 for k, v in zip((61, 37, 19, 7, 1), x, strict=True))
    return 0.0624 * float(sum(x)), [bend - 1]


WIRES = [0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162, 0.0173, 0.018, 0.02,
         0.023, 0.025, 0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063, 0.072, 0.08, 0.092, 0.105,
         0.12, 0.135, 0.148, 0.162, 0.177, 0.192, 0.207, 0.225, 0.244, 0.263, 0.283, 0.307, 0.331,
         0.362, 0.394, 0.4375, 0.5]  # fmt: skip


def spring_of_the_shop(turns: int, coil: float, wire: float) -> Any:
    """Give the volume of a spring with a wire of a catalogue."""
    ratio = coil / wire
    if ratio <= 1.01:
        return np.inf
    curve = (4 * ratio - 1) / (4 * ratio - 4) + 0.615 / ratio
    stiff = 11.5e6 * wire**4 / (8 * turns * coil**3)
    return pi**2 * coil * wire**2 * (turns + 2) / 4, [
        8 * curve * 1000 * coil / (pi * wire**3) - 189_000,
        1000 / stiff + 1.05 * (turns + 2) * wire - 14,
        0.2 - wire,
        coil + wire - 3,
        3 - ratio,
        300 / stiff - 6,
        1.25 - 700 / stiff,
    ]


def concrete(steel: float, width: int, height: float) -> Any:
    return 29.4 * steel + 0.6 * width * height, [
        width / height - 4,
        180 + 7.375 * steel**2 / height - steel * width,
    ]


def column(diameter: float, wall: float) -> Any:
    area = pi * diameter * wall
    return 9.8 * diameter * wall + 2 * diameter, [
        2500 / (500 * area) - 1,
        8 * 2500 * 250**2 / (pi**2 * 0.85e6 * area * (diameter**2 + wall**2)) - 1,
    ]


def bulkhead(x: np.ndarray) -> Any:
    """Give the weight of a wall of a ship, that has waves."""
    width, depth, length, plate = x
    wave = width + sqrt(abs(length**2 - depth**2))
    if wave == 0:
        return np.inf
    return 5.885 * plate * (width + length) / wave, [
        8.94 * wave - plate * depth * (0.4 * width + length / 6),
        2.2 * (8.94 * wave) ** (4 / 3) - plate * depth**2 * (0.2 * width + length / 12),
        0.0156 * width + 0.15 - plate,
        0.0156 * length + 0.15 - plate,
        1.05 - plate,
        depth - length,
    ]


def gas_line(x: np.ndarray) -> Any:
    a, b, c, d = x
    cost = 8.61e5 * sqrt(a) * b * c ** (-2 / 3) / sqrt(d) + 3.69e4 * c
    return cost + 7.72e8 / a * b**0.219 - 765.43e6 / a, [(d + 1) / b**2 - 1]


def clutch(inner: int, outer: int, plate: float, force: int, discs: int) -> Any:
    ring = outer**2 - inner**2
    arm = (outer**3 - inner**3) / ring
    brake = 2 / 3 * 0.5 * force * discs * arm / 1000
    pressure, speed = force / (pi * ring), 2 * pi * 250 * arm / 90 / 1000
    return pi * ring * plate * (discs + 1) * 7.8e-6, [
        20 - outer + inner,
        (discs + 1) * (plate + 0.5) - 30,
        pressure - 1,
        pressure * speed - 10,
        speed - 10,
        55 * pi * 250 / (30 * (brake + 3)) - 15,
        60 - brake,
    ]


NODES = np.array([[720, 360], [720, 0], [360, 360], [360, 0], [0, 360], [0, 0]], float)
ENDS = np.array([[4, 2], [2, 0], [5, 3], [3, 1], [2, 3], [0, 1], [4, 3], [5, 2], [2, 1], [3, 0]])
ALONG = NODES[ENDS[:, 1]] - NODES[ENDS[:, 0]]
LENGTH = np.hypot(*ALONG.T)
PULL = np.zeros((10, 12))  # how much each bar grows if each node moves
for _k, (_i, _j) in enumerate(ENDS):
    PULL[_k, 2 * _i : 2 * _i + 2] = -ALONG[_k] / LENGTH[_k]
    PULL[_k, 2 * _j : 2 * _j + 2] = ALONG[_k] / LENGTH[_k]
PULL = PULL[:, :8]  # the last two nodes are in the wall
SECTIONS = [1.62, 1.8, 1.99, 2.13, 2.38, 2.62, 2.63, 2.88, 2.93, 3.09, 3.13, 3.38, 3.47, 3.55, 3.63,
            3.84, 3.87, 3.88, 4.18, 4.22, 4.49, 4.59, 4.8, 4.97, 5.12, 5.74, 7.22, 7.97, 11.5, 13.5,
            13.9, 14.2, 15.5, 16.0, 16.9, 18.8, 19.9, 22.0, 22.9, 26.5, 30.0, 33.5]  # fmt: skip


def ten_bars(area: np.ndarray) -> Any:
    """Give the weight of a bracket of ten bars, and its limits with finite elements."""
    loads = np.array([0, 0, 0, -1e5, 0, 0, 0, -1e5])
    moves = np.linalg.solve((PULL.T * (1e7 * area / LENGTH)) @ PULL, loads)
    stress = 1e7 * (PULL @ moves) / LENGTH
    limits = [np.abs(stress) / 25_000 - 1, np.abs(moves) / 2 - 1]
    return 0.1 * float(LENGTH @ area), np.concatenate(limits)


PLATES = [k / 16 for k in range(1, 100)]
STEEL = [6, 6.16, 6.32, 6.6, 7, 7.11, 7.2, 7.8, 7.9, 8, 8.4]
CLUTCH = {
    "inner": range(60, 81), "outer": range(90, 111), "plate": [1, 1.5, 2, 2.5, 3],
    "force": range(600, 1001, 10), "discs": range(2, 10),
}  # fmt: skip

# The cost, the variables, the best known cost and how many limits there are.
DESIGNS: dict[str, tuple[Callable[..., Any], Any, float, int]] = {
    "tank": (
        tank, {"shell": PLATES, "head": PLATES, "radius": (10, 200), "length": (10, 200)},
        6059.714335, 3,
    ),
    "welded beam": (
        welded_beam,
        {"weld": (0.1, 2), "length": (0.1, 10), "height": (0.1, 10), "width": (0.1, 2)},
        1.724852, 7,
    ),
    "spring": (
        spring, {"wire": (0.05, 2), "coil": (0.25, 1.3), "turns": (2, 15)}, 0.012665233, 4,
    ),
    "spring of the shop": (
        spring_of_the_shop, {"turns": range(1, 71), "coil": (0.6, 3), "wire": WIRES}, 2.6585592, 7,
    ),
    "gearbox": (
        gearbox,
        [(2.6, 3.6), (0.7, 0.8), range(17, 29), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5, 5.5)],
        2994.471066, 11,
    ),
    "gears": (gears, dict.fromkeys("abcd", range(12, 61)), 2.700857e-12, 0),
    "three bars": (three_bars, {"side": (1e-3, 1), "middle": (1e-3, 1)}, 263.895843, 3),
    "beam with steps": (steps, [(0.01, 100)] * 5, 1.339956, 1),
    "concrete beam": (
        concrete, {"steel": STEEL, "width": range(28, 41), "height": (5, 10)}, 359.208, 2,
    ),
    "column": (column, {"diameter": (2, 14), "wall": (0.2, 0.8)}, 26.499497, 2),
    "bulkhead": (bulkhead, [(0, 100)] * 3 + [(0, 5)], 6.842958, 6),
    "gas line": (gas_line, [(20, 50), (1, 10), (20, 50), (0.1, 60)], 2964895.417, 1),
    "clutch": (clutch, CLUTCH, 0.313656611, 7),
    "ten bars": (ten_bars, [(0.1, 35)] * 10, 5060.854, 18),
    "ten bars of the shop": (ten_bars, [SECTIONS] * 10, 5490.738, 18),
}  # fmt: skip


class Stop(Exception):
    """There are no more calls."""


class Counter:
    """The cost for the other packages, where each list is a whole number."""

    def __init__(self, name: str, calls: int) -> None:
        self.cost, variables, _, self.many = DESIGNS[name]
        self.names = list(variables) if isinstance(variables, dict) else None
        self.kinds = list(variables.values()) if self.names else list(variables)
        self.best, self.calls, self.left, self.again = np.inf, calls, calls, 0
        self.box = [k if isinstance(k, tuple) else (0, len(k) - 1) for k in self.kinds]
        self.whole = [not isinstance(k, tuple) for k in self.kinds]
        self.last: tuple[bytes, Any] = b"", None
        self.path: list[float] = []  # the best cost after each call

    def __call__(self, x: Any) -> tuple[float, np.ndarray]:
        x = np.asarray(x, float)
        if x.tobytes() == self.last[0]:  # some packages ask for the cost and then for the limits
            self.again += 1
            if self.again > 10 * self.calls:  # all its points are already the same one
                raise Stop
            return self.last[1]
        if self.left == 0:
            raise Stop
        self.left -= 1
        low, high = np.transpose(self.box)
        inside = np.clip(x, low, high)
        values = [
            k[round(v)] if whole else v
            for k, v, whole in zip(self.kinds, inside.tolist(), self.whole, strict=True)
        ]
        answer = (
            self.cost(**dict(zip(self.names, values, strict=True)))
            if self.names
            else self.cost(np.array(values))
        )
        cost, limits = answer if isinstance(answer, tuple) else (answer, np.zeros(self.many))
        limits = np.asarray(limits, float)
        if np.isfinite(cost) and (limits <= 0).all():
            self.best = min(self.best, float(cost))
        self.path.append(self.best)
        if not np.isfinite(cost):
            cost, limits = 1e30, np.full(self.many, 1e9)
        self.last = x.tobytes(), (float(cost), limits)
        return self.last[1]


def with_scipy(f: Counter, seed: int) -> None:
    from scipy.optimize import NonlinearConstraint, differential_evolution

    limits = NonlinearConstraint(lambda x: f(x)[1], -np.inf, 0) if f.many else ()
    differential_evolution(
        lambda x: f(x)[0], f.box, constraints=limits, integrality=f.whole, maxiter=10**6,
        tol=0, atol=0, polish=False, rng=seed,
    )  # fmt: skip


def with_optuna(kind: str) -> Callable[[Counter, int], None]:
    """Return a search with one of the models of Optuna."""

    def search(f: Counter, seed: int) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)

        def cost(trial: Any) -> float:
            x = [
                trial.suggest_int(str(i), *box) if whole else trial.suggest_float(str(i), *box)
                for i, (box, whole) in enumerate(zip(f.box, f.whole, strict=True))
            ]
            value, limits = f(x)
            trial.set_user_attr("limits", limits.tolist())
            return value

        def limits(trial: Any) -> Any:
            return trial.user_attrs["limits"]

        if kind == "TPE":
            sampler: Any = optuna.samplers.TPESampler(
                seed=seed, multivariate=True, constraints_func=limits
            )
        else:
            sampler = optuna.samplers.GPSampler(seed=seed, constraints_func=limits)
        optuna.create_study(sampler=sampler).optimize(cost, n_trials=f.calls)

    return search


def with_pymoo(f: Counter, seed: int) -> None:
    from pymoo.core.mixed import MixedVariableGA
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.variable import Integer, Real
    from pymoo.optimize import minimize

    class Design(ElementwiseProblem):
        def __init__(self) -> None:
            kinds = {
                str(i): (Integer if whole else Real)(bounds=box)
                for i, (box, whole) in enumerate(zip(f.box, f.whole, strict=True))
            }
            super().__init__(vars=kinds, n_obj=1, n_ieq_constr=f.many)

        def _evaluate(self, x: Any, out: Any, *_: Any, **__: Any) -> None:
            out["F"], out["G"] = f([x[str(i)] for i in range(len(f.box))])

    minimize(Design(), MixedVariableGA(pop_size=50), ("n_eval", f.calls), seed=seed)


def with_pycma(f: Counter, seed: int) -> None:
    import cma

    low, high = np.transpose(f.box).astype(float)
    whole = np.array(f.whole)
    low, high = low - 0.5 * whole, high + 0.5 * whole
    rng = np.random.default_rng(seed)

    def place(z: Any) -> np.ndarray:
        x = low + np.clip(z, 0, 1) * (high - low)
        return np.where(whole, np.clip(np.round(x), low + 0.5, high - 0.5), x)

    size = 4 + int(3 * np.log(len(low)))
    while True:  # each time with the double of points
        options = {
            "bounds": [0, 1], "verbose": -9, "seed": int(rng.integers(1, 10**6)), "popsize": size,
            "integer_variables": [], "minstd": np.where(whole, 0.3 / (high - low), 0).tolist(),
        }  # fmt: skip
        strategy = cma.CMAEvolutionStrategy(rng.uniform(0.1, 0.9, len(low)), 0.2, options)
        cost: Any = lambda z: f(place(z))[0]  # noqa: E731
        if f.many:
            cost = cma.ConstrainedFitnessAL(
                cost, lambda z: f(place(z))[1], logging=0, archives=False
            )
        while not strategy.stop():
            points = strategy.ask()
            strategy.tell(points, [cost(z) for z in points])
            if f.many:
                cost.update(strategy)
        size *= 2


OTHERS = {"SciPy": with_scipy, "pymoo": with_pymoo, "pycma": with_pycma}
OPTUNA = {"Optuna, TPE": with_optuna("TPE"), "Optuna, Gaussian process": with_optuna("GP")}


def run(job: tuple[str, str, int, int]) -> tuple[float, float]:
    """Return the cost and the seconds of one search."""
    package, name, calls, seed = job
    start = time.perf_counter()
    if package == "annealkit":
        cost, variables, _, _ = DESIGNS[name]
        best = ak.minimise(cost, variables, calls=calls, seed=seed)
        return best.cost if best.possible else np.inf, time.perf_counter() - start
    counter = Counter(name, calls)
    with contextlib.suppress(Stop), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        OTHERS[package](counter, seed)
    return counter.best, time.perf_counter() - start


def search(package: str, calls: int) -> np.ndarray:
    """Return the cost and the seconds of each run of each design."""
    jobs = [(package, name, calls, seed) for name in DESIGNS for seed in range(RUNS)]
    with ProcessPoolExecutor() as pool:
        return np.array(list(pool.map(run, jobs))).reshape(len(DESIGNS), RUNS, 2)


def many_calls(package: str) -> None:
    """Print how many searches find the best known design."""
    found = []
    print(f"{package}: the best known design, in {RUNS} searches with {CALLS} calls")
    for name, (cost, seconds) in zip(DESIGNS, search(package, CALLS).transpose(0, 2, 1),
                                     strict=True):  # fmt: skip
        best = DESIGNS[name][2]
        assert cost.min() > best * (1 - 1e-6), "it is better than the best known one"
        found.append((cost < best * 1.0001).mean())
        print(f"  {name:21s} {100 * found[-1]:4.0f} %   median {np.median(cost):<12.7g} "
              f"known {best:<12.7g} {np.median(seconds):5.1f} s", flush=True)  # fmt: skip
    whole = [any(not isinstance(k, tuple) for k in Counter(name, 1).kinds) for name in DESIGNS]
    real = np.mean([f for f, w in zip(found, whole, strict=True) if not w])
    steps = np.mean([f for f, w in zip(found, whole, strict=True) if w])
    print(f"  only real numbers {100 * real:.0f} %, of a catalogue {100 * steps:.0f} %, "
          f"all {100 * np.mean(found):.0f} %\n", flush=True)  # fmt: skip
    if package == "annealkit":
        assert np.mean(found) > 0.9


def short(job: tuple[str, str, int]) -> list[float]:
    """Return the best cost of one search after 50 and 100 calls."""
    package, name, seed = job
    counter = Counter(name, FEW[-1])
    with contextlib.suppress(Stop), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if package in OPTUNA:
            OPTUNA[package](counter, seed)
        else:
            cost, variables, _, _ = DESIGNS[name]
            path = counter.path

            def watched(*x: Any, **names: Any) -> Any:
                answer = cost(*x, **names)
                value, limits = answer if isinstance(answer, tuple) else (answer, [0])
                good = value if (np.asarray(limits) <= 0).all() else np.inf
                path.append(min(path[-1], good) if path else good)
                return answer

            ak.minimise(watched, variables, calls=FEW[-1], seed=seed)
    path = counter.path + counter.path[-1:] * FEW[-1]
    return [path[calls - 1] for calls in FEW]


def few_calls(package: str) -> dict[str, list[float]]:
    """Return the median cost of each design with very few calls."""
    jobs = [(package, name, seed) for name in DESIGNS for seed in range(FEW_RUNS)]
    with ProcessPoolExecutor() as pool:
        costs = np.array(list(pool.map(short, jobs))).reshape(len(DESIGNS), FEW_RUNS, len(FEW))
    medians = np.median(costs, axis=1)
    return {name: [float(f"{x:.8g}") for x in line]
            for name, line in zip(DESIGNS, medians, strict=True)}  # fmt: skip


def compare() -> None:
    """Print the results with few calls next to the ones of Optuna."""
    ours, published = few_calls("annealkit"), json.loads(PUBLISHED.read_text(encoding="utf8"))
    for k, calls in enumerate(FEW):
        print(f"median cost of {FEW_RUNS} searches with {calls} calls")
        print(
            f"  {'':21s} {'best known':>12s} {'annealkit':>12s}", *[f"{x:>25s}" for x in published]
        )
        for name in DESIGNS:
            print(f"  {name:21s} {DESIGNS[name][2]:12.6g} {ours[name][k]:12.6g}",
                  *[f"{lines[name][k]:25.6g}" for lines in published.values()])  # fmt: skip
        for package, lines in published.items():
            a, b = np.array([(ours[name][k], lines[name][k]) for name in DESIGNS]).T
            win, lose = (a < b * (1 - 1e-5)).sum(), (b < a * (1 - 1e-5)).sum()
            print(f"  annealkit is better in {win} and {package} in {lose}")
            assert win > 2 * lose
        print(flush=True)


def main() -> None:
    if "few" in sys.argv:
        results = {package: few_calls(package) for package in OPTUNA}
        PUBLISHED.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
    compare()
    many_calls("annealkit")
    if "others" in sys.argv:
        for package in OTHERS:
            many_calls(package)


if __name__ == "__main__":
    main()
