"""Plans of a workshop, against the best known ones.

- Each task has only one machine: the 80 problems of E. Taillard (1993), from 15 jobs and 15
  machines to 100 jobs and 20 machines, and four older ones.
- Some machines can do a task: the first ten problems of P. Brandimarte (1993).
- The jobs have a day to be ready, and a fine for each hour after it: the 22 problems of M. Pinedo
  and M. Singer (1999), with the best costs that K. Bulbul collected (2011).

The best known plans are the ones of https://github.com/ScheduleOpt/benchmarks in December of 2026.

Without options it does some of the problems. With ``--all`` it does all of them, that takes most of
an hour. The files are downloaded the first time and kept in ``benchmarks/data``.
"""

import json
import sys
import time

import numpy as np
from known_optima import read

import annealkit as ak

GITHUB = "https://raw.githubusercontent.com/"
JSPLIB = GITHUB + "tamy0612/JSPLIB/eea2b60dd7e2f5c907ff7302662c61812eb7efdf/"
FLEXIBLE = GITHUB + "SchedulingLab/fjsp-instances/ac4c3402312bfbeafcf4472d78be567d4e6b46ab/"
LATE = {
    "abz5": 1403, "abz6": 436, "la16": 1169, "la17": 899, "la18": 929, "la19": 948, "la20": 805,
    "la21": 463, "la22": 1064, "la23": 835, "la24": 835, "ft10": 1363, "orb01": 2568,
    "orb02": 1408, "orb03": 2111, "orb04": 1623, "orb05": 1593, "orb06": 1790, "orb07": 590,
    "orb08": 2429, "orb09": 1316, "orb10": 1679,
}  # fmt: skip
# The best plan of each problem of Brandimarte. All of them are proven, except the last one, that
# cannot take less than 189.
SOME = {
    "mk01": 40, "mk02": 26, "mk03": 204, "mk04": 60, "mk05": 172, "mk06": 57, "mk07": 139,
    "mk08": 523, "mk09": 307, "mk10": 192,
}  # fmt: skip
# The best plans of the problems 11 to 50 and 71 to 80 of Taillard. The other ones are proven, and
# they are in JSPLIB.
TAILLARD = {
    11: [1357, 1367, 1342, 1345, 1339, 1360, 1462, 1396, 1332, 1348],
    21: [1642, 1600, 1557, 1644, 1595, 1643, 1680, 1603, 1625, 1584],
    31: [1764, 1783, 1791, 1828, 2007, 1819, 1771, 1673, 1795, 1669],
    41: [2005, 1937, 1846, 1977, 1997, 2002, 1889, 1936, 1958, 1923],
    71: [5464, 5181, 5568, 5339, 5392, 5342, 5436, 5394, 5358, 5183],
}
# Percent over the best known plan, as the mean of the ten problems of each size.
# The networks: C. Zhang and others, 2024, with 5000 steps (their tables 1 and 2). An exact program:
# CP-SAT of Google, up to one hour for each problem, in the same tables.
GROUPS = ["15 x 15", "20 x 15", "20 x 20", "30 x 15", "30 x 20", "50 x 15", "50 x 20", "100 x 20"]
NETWORK = [6.2, 8.3, 9.0, 9.0, 12.6, 4.6, 6.5, 3.0]
CP_SAT = [0.1, 0.2, 0.7, 2.1, 2.8, 0.0, 2.8, 3.9]


def classic(name: str) -> list[np.ndarray]:
    """Return the jobs of a file of JSPLIB."""
    text = read(JSPLIB + "instances/", name)
    lines = [line for line in text.splitlines() if line.strip() and line[0] != "#"]
    return [np.array(line.split(), dtype=int).reshape(-1, 2) for line in lines[1:]]


def flexible(name: str) -> list[list[list[tuple[int, int]]]]:
    """Return the jobs of a file where each task has a list of machines."""
    jobs = []
    for line in read(FLEXIBLE + "brandimarte/", name + ".txt").splitlines()[1:]:
        numbers = iter(map(int, line.split()))
        many = next(numbers, 0)
        job = [[(next(numbers), next(numbers)) for _ in range(next(numbers))] for _ in range(many)]
        if job:
            jobs.append(job)
    return jobs


def solve(problem: ak.Workshop, steps: int, runs: int) -> tuple[ak.Found, float]:
    start = time.perf_counter()
    found = ak.anneal(problem, steps=steps * problem.size, runs=runs, seed=0)
    return found, time.perf_counter() - start


def one_machine(everything: bool) -> None:
    listed = json.loads(read(JSPLIB, "instances.json"))
    best = {x["name"]: x["optimum"] for x in listed}
    for first, plans in TAILLARD.items():
        best.update({f"ta{k}": hours for k, hours in enumerate(plans, first)})
    for name in ("ft06", "ft10", "ft20", "la21"):
        found, seconds = solve(ak.Workshop(classic(name)), 20_000, 16)
        excess = 100 * (found.costs.mean() / best[name] - 1)
        print(f"{name:5s} best known {best[name]:5d}   found {found.cost:5.0f}   "
              f"mean of the runs {excess:+.2f} %   {seconds:.0f} s")  # fmt: skip
        assert best[name] <= found.cost <= 1.01 * best[name]

    print("\nTaillard: percent over the best known plan")
    print("size       one run   best of 4   seconds   network   CP-SAT, 1 h")
    for k in range(8 if everything else 3):
        runs, times = [], []
        for number in range(10 * k + 1, 10 * k + (11 if everything else 3)):
            name = f"ta{number:02d}"
            found, seconds = solve(ak.Workshop(classic(name)), 5000, 4)
            runs.append(100 * (found.costs / best[name] - 1))
            times.append(seconds)
            assert runs[-1].min() >= 0, f"{name} is better than the best known one: {found.cost}"
        print(f"{GROUPS[k]:9s} {np.mean(runs):8.2f} {np.min(runs, axis=1).mean():11.2f} "
              f"{np.mean(times):9.1f} {NETWORK[k]:9.1f} {CP_SAT[k]:9.1f}", flush=True)  # fmt: skip
        assert np.mean(runs) < NETWORK[k]


def some_machines(everything: bool) -> None:
    print("\nBrandimarte: some machines can do each task")
    hits, excess = 0, []
    for name, best in list(SOME.items())[: None if everything else 6]:
        found, seconds = solve(ak.Workshop(flexible(name)), 10_000, 16)
        hits += found.cost == best
        excess.append(100 * (found.costs.mean() / best - 1))
        print(f"{name}  best known {best:4d}   found {found.cost:4.0f}   "
              f"mean of the runs {excess[-1]:+5.1f} %   {seconds:.0f} s", flush=True)  # fmt: skip
        assert 189 / 192 * best <= found.cost <= 1.08 * best
    print(f"{hits} of {len(excess)} with the best plan, one run is {np.mean(excess):.1f} % over it")
    assert hits >= len(excess) / 2


def with_fines(everything: bool) -> None:
    print("\nPinedo and Singer: a fine for each hour after the due day")
    hits, excess = 0, []
    for name, best in list(LATE.items())[: None if everything else 8]:
        jobs = classic(name)[:10]
        due = [int(1.3 * job[:, 1].sum()) for job in jobs]
        shop = ak.Workshop(jobs, due=due, fines=[4] * 2 + [2] * 6 + [1] * 2)
        found, seconds = solve(shop, 20_000, 16)
        hits += found.cost == best
        excess.append(100 * (found.costs.mean() / best - 1))
        print(f"{name:5s} best known {best:4d}   found {found.cost:4.0f}   "
              f"mean of the runs {excess[-1]:+5.1f} %   {seconds:.0f} s", flush=True)  # fmt: skip
        assert best <= found.cost <= 1.1 * best
    print(f"{hits} of {len(excess)} with the best cost, one run is {np.mean(excess):.1f} % over it")
    assert hits >= 2 * len(excess) / 3


if __name__ == "__main__":
    for part in (one_machine, some_machines, with_fines):
        part("--all" in sys.argv)
