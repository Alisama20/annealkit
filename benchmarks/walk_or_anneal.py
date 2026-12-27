"""When is `walk` better than `anneal`? Both look at the same number of moves in each problem.

The table has how many runs find the best state that is known. The problems of factories, networks
and jobs are the ones of `known_optima.py`, and the pulses are the ones of `pulses.py`.
"""

import numpy as np
from known_optima import (
    GSET,
    ORLIB,
    QAPLIB,
    read,
    tardiness,
    transport,
    transport_change,
    uncut,
    uncut_change,
)

import annealkit as ak


def compare(name: str, problems: list[ak.Problem], best: list[float], steps: int, runs: int):
    """Return the part of the runs that find the best state, with each method."""
    hits = [
        np.mean([
            np.isclose(way(one, steps=steps, runs=runs, seed=0).costs, value)
            for one, value in zip(problems, best, strict=True)
        ])
        for way in (ak.anneal, ak.walk)
    ]  # fmt: skip
    print(f"{name:42s} anneal {100 * hits[0]:3.0f} %   walk {100 * hits[1]:3.0f} %")
    return hits


def main() -> None:
    numbers = np.array(read(QAPLIB, "nug30.dat").split(), dtype=float)
    a, b = numbers[1:].reshape(2, 30, 30)
    factories = ak.Problem(transport, np.arange(30), ak.swap, change=transport_change, data=(a, b))
    smooth = [compare("30 factories", [factories], [6124], 2_000_000, 64)]

    rows = np.array(read(GSET, "G1").split(), dtype=int)
    ends = rows[2:].reshape(-1, 3)[:, :2] - 1
    ends = np.concatenate([ends, ends[:, ::-1]])
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    first = np.searchsorted(ends[:, 0], np.arange(rows[0] + 1))
    network = ak.Problem(
        uncut, np.zeros(rows[0], int), ak.flip, change=uncut_change, data=(first, ends[:, 1])
    )
    smooth.append(compare("network of 800 points", [network], [-11624], 8_000_000, 32))

    rows = np.array(read(ORLIB, "wt40.txt").split(), dtype=float).reshape(125, 3, 40)[::5]
    best = np.array(read(ORLIB, "wtopt40.txt").split(), dtype=float)[::5]
    jobs = [ak.Problem(tardiness, np.arange(40), ak.insert, data=tuple(one)) for one in rows]
    smooth.append(compare("25 machines with 40 jobs", jobs, list(best), 200_000, 16))

    holes = [
        compare("pulse of 40 signs", [ak.Pulse(40)], [108], 10_000_000, 64),
        compare("pulse of 59 signs with a mirror", [ak.Pulse(59, mirror=True)], [205], 500_000, 64),
    ]
    assert all(anneal > walk for anneal, walk in smooth)
    assert all(walk > 2 * anneal for anneal, walk in holes)


if __name__ == "__main__":
    main()
