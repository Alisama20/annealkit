"""Routes of some vehicles, against the best known ones of CVRPLIB.

- 27 problems with 31 to 79 places, set A (P. Augerat and others, 1995). The best ones are proven.
- 7 problems with 50 to 199 places (N. Christofides, A. Mingozzi and P. Toth, 1979). In the last
  one there is also a limit of time for each vehicle.

The files are the ones of CVRPLIB, from two copies in GitHub, and they are kept in
``benchmarks/data``.
"""

import re
import time

import numpy as np
from known_optima import read

import annealkit as ak

GITHUB = "https://raw.githubusercontent.com/"
FIRST = GITHUB + "vidalt/CVRPLIB/217f62b5f327a09f62f9561bf2311a8903a3141a/A/Instances/"
SECOND = GITHUB + "zhu-he/cvrp-data/967d005f9178ae3534a07a010c34b0f4aa08dcb9/CMT/"
SET_A = {
    "n32-k5": 784, "n33-k5": 661, "n33-k6": 742, "n34-k5": 778, "n36-k5": 799, "n37-k5": 669,
    "n37-k6": 949, "n38-k5": 730, "n39-k5": 822, "n39-k6": 831, "n44-k6": 937, "n45-k6": 944,
    "n45-k7": 1146, "n46-k7": 914, "n48-k7": 1073, "n53-k7": 1010, "n54-k7": 1167, "n55-k9": 1073,
    "n60-k9": 1354, "n61-k9": 1034, "n62-k8": 1288, "n63-k9": 1616, "n63-k10": 1314, "n64-k9": 1401,
    "n65-k9": 1174, "n69-k9": 1159, "n80-k10": 1763,
}  # fmt: skip
CMT = {1: 524.61, 2: 835.26, 3: 826.14, 12: 819.56, 4: 1028.42, 5: 1291.29, 6: 555.43}


def problem(site: str, name: str) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return where the places are, their loads and the numbers of a file."""
    text = read(site, name + ".vrp")
    numbers = {k: float(v) for k, v in re.findall(r"^(\w+)\s*:\s*([\d.]+)\s*$", text, re.M)}
    points, rest = text.split("NODE_COORD_SECTION")[1].split("DEMAND_SECTION")
    where = np.array(points.split(), dtype=float).reshape(-1, 3)[:, 1:]
    load = np.array(rest.split("DEPOT_SECTION")[0].split(), dtype=float).reshape(-1, 2)[1:, 1]
    return where, load, numbers


def main() -> None:
    ak.anneal(ak.Routes(np.eye(4), [1, 1, 1], 2), steps=1000, seed=0)  # compile it
    start, best_ones, excess = time.perf_counter(), 0, []
    for name, best in SET_A.items():
        where, load, numbers = problem(FIRST, "A-" + name)
        table = np.rint(np.hypot(*(where[:, None] - where[None]).transpose(2, 0, 1)))
        routes = ak.Routes(
            distances=table, load=load, capacity=numbers["CAPACITY"],
            vehicles=int(name.split("k")[1]),
        )  # fmt: skip
        found = ak.anneal(routes, steps=100_000 * routes.size, runs=16, seed=0)
        best_ones += found.cost <= best
        excess.append(found.costs.mean() / best - 1)
        print(f"A-{name:8s} best {best:5d}   found {found.cost:5.0f}   "
              f"mean of the runs {100 * excess[-1]:+.2f} %", flush=True)  # fmt: skip
        assert best <= found.cost <= 1.02 * best
    print(f"{best_ones} of 27 with the best routes, one run is {100 * np.mean(excess):.2f} % "
          f"longer, {time.perf_counter() - start:.0f} s")  # fmt: skip
    assert best_ones >= 20

    for number, best in CMT.items():
        start = time.perf_counter()
        where, load, numbers = problem(SECOND, f"CMT{number}")
        table = np.hypot(*(where[:, None] - where[None]).transpose(2, 0, 1))
        # The time at each place goes with the road that leaves it.
        stop, limit = numbers.get("SERVICE_TIME", 0.0), numbers.get("DISTANCE", np.inf)
        table[1:] += stop
        np.fill_diagonal(table, 0)
        routes = ak.Routes(distances=table, load=load, capacity=numbers["CAPACITY"], longest=limit)
        found = ak.anneal(routes, steps=100_000 * routes.size, runs=16, seed=0)
        cost = found.cost - stop * len(load)
        mean = found.costs.mean() - stop * len(load)
        print(f"CMT{number:<3d} {len(load)} places, best {best:7.2f}   found {cost:7.2f}   "
              f"{100 * (cost / best - 1):+.2f} %, mean of the runs {100 * (mean / best - 1):+.2f} %, "
              f"{len(found.state)} routes, "
              f"{time.perf_counter() - start:.0f} s", flush=True)  # fmt: skip
        assert best - 0.01 <= cost <= 1.04 * best


if __name__ == "__main__":
    main()
