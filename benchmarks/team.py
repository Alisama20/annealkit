"""How many copies should cool together, if all of them share the same steps.

It is the mean excess of the runs over the best state that it knows, with 20 000 steps for each
item. A small problem wants many copies, and a large one only one.
"""

import time

import numpy as np
from known_optima import QAPLIB, read, transport, transport_change
from schedule import spin_glass

import annealkit as ak

TEAMS = (1, 4, 16, 32)


def tours(places: int, maps: int) -> list[ak.Problem]:
    return [ak.Tour(np.random.default_rng(k).random((places, 2))) for k in range(maps)]


def main() -> None:
    a, b = np.array(read(QAPLIB, "nug30.dat").split(), dtype=float)[1:].reshape(2, 30, 30)
    factories = ak.Problem(transport, np.arange(30), ak.swap, change=transport_change, data=(a, b))
    problems = {
        "tours of 100 places": (tours(100, 4), 32),
        "tours of 200 places": (tours(200, 4), 16),
        "30 factories": ([factories], 128),
        "spin glass 6 x 6 x 6": ([spin_glass(k) for k in range(4)], 32),
        "tours of 1000 places": (tours(1000, 2), 8),
    }
    print("mean excess in %".ljust(24) + "".join(f"{f'{t} copies':>16s}" for t in TEAMS))
    for name, (group, runs) in problems.items():
        start = time.perf_counter()
        costs = np.array(
            [[ak.anneal(one, team=t, runs=runs, seed=0).costs for t in TEAMS] for one in group]
        )
        best = costs.min(axis=(1, 2), keepdims=True)
        excess = 100 * np.abs(costs / best - 1)
        mean = excess.mean(axis=(0, 2))
        error = excess.std(axis=2).mean(axis=0) / np.sqrt(runs * len(group))
        numbers = "".join(f"{m:9.2f} +- {e:.2f}" for m, e in zip(mean, error, strict=True))
        print(f"{name:24s}{numbers}   {time.perf_counter() - start:.0f} s", flush=True)
        if "1000" in name:
            assert mean[0] < mean[-1]
        else:
            assert mean[-1] < 0.8 * mean[0]


if __name__ == "__main__":
    main()
