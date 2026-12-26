"""The same tours and plates with other packages, each one with the algorithm of its examples.

The options are simple ones, and not adjusted for each problem.

It needs ``uv run --group others python benchmarks/other_libraries.py``.
"""

import random
import time

import elkai
import numpy as np
import rectpack
from known_optima import TOURS, places, rounded
from plates import BEST, problems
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


def plates_with_rectpack() -> None:
    """Count the plates of the 500 problems. The ones of annealkit are in plates.py."""
    rules = {
        "any cut": ("MaxRectsBssf", "MaxRectsBl", "MaxRectsBaf", "SkylineBlWm"),
        "a saw": ("GuillotineBssfSas", "GuillotineBafSas", "GuillotineBssfLlas"),
    }
    sets = problems("CLASS")
    print("\nplates that 500 problems need with rectpack. The best known result is", sum(BEST))
    for cut, names in rules.items():
        for name in names:
            plates = 0
            for size, pieces in sets.values():
                packer = rectpack.newPacker(rotation=False, pack_algo=getattr(rectpack, name))
                for width, height, many in pieces.tolist():
                    for _ in range(many):
                        packer.add_rect(width, height)
                packer.add_bin(*size, count=float("inf"))
                packer.pack()
                plates += len(packer)
            print(f"{cut:8s} {name:20s} {plates}")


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
    plates_with_rectpack()


if __name__ == "__main__":
    main()
