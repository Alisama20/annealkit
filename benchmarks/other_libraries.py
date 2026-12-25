"""The same tours with other packages of Python, each one with the algorithm of its examples.

The options are simple ones, and not adjusted for each problem.

It needs ``uv run --group others python benchmarks/other_libraries.py``.
"""

import random
import time

import elkai
import numpy as np
from known_optima import TOURS, places, rounded
from python_tsp.heuristics import solve_tsp_simulated_annealing
from simanneal import Annealer
from sko.SA import SA_TSP

import annealkit as ak


class Trip(Annealer):
    """The example of the README of simanneal: two places change their order."""

    copy_strategy = "slice"
    updates = 0

    def __init__(self, table: list[list[float]]) -> None:
        self.table = table
        order = list(range(len(table)))
        random.shuffle(order)
        super().__init__(order)

    def move(self) -> None:
        a, b = random.randrange(len(self.state)), random.randrange(len(self.state))
        self.state[a], self.state[b] = self.state[b], self.state[a]

    def energy(self) -> float:
        return sum(self.table[self.state[k - 1]][self.state[k]] for k in range(len(self.state)))


def with_simanneal(d: np.ndarray) -> list[int]:
    trip = Trip(d.tolist())
    trip.Tmax, trip.Tmin = 5 * d.mean(), 0.005 * d.mean()
    trip.steps = 200_000
    return trip.anneal()[0]


def with_scikit_opt(d: np.ndarray) -> list[int]:
    def cost(order: np.ndarray) -> float:
        return float(d[order, np.roll(order, -1)].sum())

    start = np.random.permutation(len(d))
    return list(SA_TSP(cost, start, T_max=100, T_min=1, L=10 * len(d)).run()[0])


def with_annealkit(d: np.ndarray) -> list[int]:
    return list(ak.anneal(ak.Tour(distances=d), seed=0).state)


def main() -> None:
    random.seed(0)
    np.random.seed(0)  # scikit-opt uses it
    packages = {
        "simanneal": with_simanneal,
        "scikit-opt": with_scikit_opt,
        "python-tsp": lambda d: solve_tsp_simulated_annealing(d)[0],
        "annealkit": with_annealkit,
        "elkai (LKH)": lambda d: elkai.DistanceMatrix(d.astype(int).tolist()).solve_tsp()[:-1],
    }
    with_annealkit(rounded(places("berlin52")))  # compile it, about 4 seconds
    print("how much longer than the shortest tour, and the time")
    for name in ("berlin52", "kroA100", "a280"):
        d = rounded(places(name))
        for package, solve in packages.items():
            start = time.perf_counter()
            order = np.array(solve(d))
            seconds = time.perf_counter() - start
            assert sorted(order) == list(range(len(d)))
            length = d[order, np.roll(order, -1)].sum()
            print(f"{name:9s} {package:12s} {100 * (length / TOURS[name] - 1):6.2f} %"
                  f" {seconds:7.2f} s", flush=True)  # fmt: skip
            if package == "annealkit":
                assert length <= 1.03 * TOURS[name]


if __name__ == "__main__":
    main()
