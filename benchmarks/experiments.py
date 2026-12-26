"""The experiments that are farthest from each other, against the best published ones.

1. The table of P. Berge, K. Le Guiban, A. Rimmel and J. Tomasik (2016), with 184 designs from 3 to
   25 experiments and from 3 to 10 knobs. ``designs.json`` has the ones that `annealkit` found and
   that are better than theirs. The script checks them, and then it looks for some designs from
   zero. With ``--all`` it looks for all of them and writes the file again, that takes some hours.
2. What it is for: with the same number of experiments, how well can we predict what we did not try?
   Three functions that many articles use, and the designs of SciPy.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc

import annealkit as ak

DESIGNS = Path(__file__).parent / "designs.json"
# The square of the distance between the two nearest experiments. A row for each number of
# experiments, from 3 to 25, and a column for each number of knobs, from 3 to 10.
TABLE = np.array([
    [6, 7, 8, 12, 13, 14, 18, 19],
    [6, 12, 14, 20, 21, 26, 28, 33],
    [11, 15, 24, 27, 32, 40, 43, 50],
    [14, 22, 32, 40, 47, 54, 62, 68],
    [17, 28, 40, 52, 62, 72, 81, 91],
    [21, 42, 50, 66, 80, 91, 103, 116],
    [22, 42, 61, 82, 95, 114, 128, 144],
    [27, 50, 82, 95, 113, 134, 158, 175],
    [30, 55, 82, 111, 133, 157, 184, 211],
    [36, 63, 94, 142, 158, 184, 213, 243],
    [41, 70, 107, 143, 184, 214, 246, 279],
    [42, 78, 109, 162, 220, 247, 282, 318],
    [48, 89, 135, 179, 228, 281, 323, 363],
    [50, 94, 154, 200, 254, 328, 364, 412],
    [56, 102, 163, 221, 277, 343, 413, 462],
    [57, 114, 176, 249, 306, 376, 469, 515],
    [62, 123, 193, 268, 336, 408, 491, 576],
    [66, 138, 210, 293, 372, 448, 528, 645],
    [69, 149, 232, 315, 401, 482, 570, 674],
    [82, 154, 246, 347, 433, 525, 623, 721],
    [82, 165, 260, 364, 468, 566, 667, 773],
    [83, 173, 276, 391, 506, 609, 720, 837],
    [89, 183, 294, 419, 541, 657, 768, 897],
])  # fmt: skip


def published(runs: int, knobs: int) -> int:
    return int(TABLE[runs - 3, knobs - 3])


def look(runs: int, knobs: int, steps: int, seed: int = 0, known: int = 0) -> tuple[int, list]:
    """Ask for a distance and, when there is a design with it, ask for a larger one."""
    best, design, goal = known, None, published(runs, knobs)
    apart = max(known + 1, int(0.93 * goal))
    while True:
        problem = ak.Experiments(knobs, runs, apart=apart)
        found = ak.anneal(problem, steps=steps, runs=8, seed=seed)
        if (near := problem.nearest(found.state)) > best:
            best, design = near, found.state.tolist()
        if found.cost > 0 and apart >= goal:
            return best, design
        apart = max(best + 1, goal) if found.cost > 0 else best + 1


def check() -> None:
    """Check the designs of the file: each value once, and as far as it says."""
    designs = json.loads(DESIGNS.read_text())
    gain = []
    for name, table in designs.items():
        runs, knobs = map(int, name.split("x"))
        design = np.array(table)
        assert design.shape == (runs, knobs)
        assert (np.sort(design, axis=0) == np.arange(runs)[:, None]).all()
        near = min(((a - b) ** 2).sum() for k, a in enumerate(design) for b in design[:k])
        assert near > published(runs, knobs)
        gain.append(near / published(runs, knobs) - 1)
    print(f"{len(designs)} designs of the file are better than the ones of the table, "
          f"up to {100 * max(gain):.0f} %")  # fmt: skip


def search(everything: bool) -> None:
    sizes = [(6, 3), (8, 3), (8, 4), (10, 3), (12, 4), (12, 5), (14, 4), (16, 5), (20, 10)]
    if everything:
        sizes = sorted(np.ndindex(TABLE.shape), key=lambda s: (s[0] + 3) * (s[1] + 3))
        sizes = [(n + 3, k + 3) for n, k in sizes]
    designs = json.loads(DESIGNS.read_text()) if DESIGNS.exists() else {}
    equal = better = 0
    for runs, knobs in sizes:
        start, goal = time.perf_counter(), published(runs, knobs)
        best, design = look(runs, knobs, 20_000_000 if everything else 5_000_000)
        equal, better = equal + (best == goal), better + (best > goal)
        print(f"{runs:2d} experiments, {knobs:2d} knobs: published {goal:3d}, found {best:3d}, "
              f"{time.perf_counter() - start:.0f} s", flush=True)  # fmt: skip
        if everything and best > goal:
            designs[f"{runs}x{knobs}"] = design
            DESIGNS.write_text(json.dumps(designs))
        assert best >= 0.95 * goal
    print(f"of {len(sizes)}: {equal} equal and {better} better")


def franke(u: np.ndarray) -> np.ndarray:
    """Two knobs: the surface of R. Franke (1979)."""
    x, y = 9 * u.T
    return (
        0.75 * np.exp(-((x - 2) ** 2 + (y - 2) ** 2) / 4)
        + 0.75 * np.exp(-((x + 1) ** 2) / 49 - (y + 1) / 10)
        + 0.5 * np.exp(-((x - 7) ** 2 + (y - 3) ** 2) / 4)
        - 0.2 * np.exp(-((x - 4) ** 2) - (y - 7) ** 2)
    )


def ishigami(u: np.ndarray) -> np.ndarray:
    """Three knobs: the function of T. Ishigami and T. Homma (1990)."""
    x, y, z = np.pi * (2 * u.T - 1)
    return np.sin(x) + 7 * np.sin(y) ** 2 + 0.1 * z**4 * np.sin(x)


def borehole(u: np.ndarray) -> np.ndarray:
    """Eight knobs: the water that goes through a hole (M. Morris and others, 1993)."""
    low = np.array([0.05, 100, 63070, 990, 63.1, 700, 1120, 9855])
    high = np.array([0.15, 50000, 115600, 1110, 116, 820, 1680, 12045])
    radius, reach, upper, top, lower, bottom, length, soil = (low + (high - low) * u).T
    ratio = np.log(reach / radius)
    leak = 2 * length * upper / (ratio * radius**2 * soil)
    return 2 * np.pi * upper * (top - bottom) / (ratio * (1 + leak + upper / lower))


def prediction() -> None:
    print("\nError of the prediction, in % of how much the function changes")
    print("                          at random   each value once   SciPy, random-cd   annealkit")
    for function, knobs, runs in (
        (franke, 2, 20),
        (franke, 2, 40),
        (ishigami, 3, 60),
        (borehole, 8, 30),
        (borehole, 8, 80),
    ):
        rng = np.random.default_rng(0)
        new = rng.random((4000, knobs))
        truth = function(new)
        problem = ak.Experiments(knobs, runs)

        def far(seed: int, problem=problem, runs=runs, rng=rng) -> np.ndarray:
            table = (ak.anneal(problem, steps=300_000, seed=seed).state + 0.5) / runs
            # The first knob has nothing special, and the end of a knob neither.
            table = table[:, rng.permutation(len(table.T))]
            return np.where(rng.random(len(table.T)) < 0.5, table, 1 - table)

        kinds = [
            lambda seed, rng=rng, runs=runs, knobs=knobs: rng.random((runs, knobs)),
            lambda seed, problem=problem, rng=rng, runs=runs: (
                (problem.answer(problem.begin(rng)) + 0.5) / runs
            ),
            lambda seed, knobs=knobs, runs=runs: qmc.LatinHypercube(
                knobs, optimization="random-cd", rng=seed
            ).random(runs),
            far,
        ]
        line, means = f"{function.__name__:8s} {runs:2d} experiments ", []
        for kind in kinds:
            errors = []
            for seed in range(80):
                tried = kind(seed)
                guess = RBFInterpolator(tried, function(tried), kernel="cubic")(new)
                errors.append(100 * np.sqrt(np.mean((guess - truth) ** 2)) / truth.std())
            means.append(np.mean(errors))
            line += f"  {means[-1]:6.1f} ± {np.std(errors) / np.sqrt(len(errors)):.1f}"
        print(line, flush=True)
        assert means[3] < 0.95 * means[1]


if __name__ == "__main__":
    if DESIGNS.exists():
        check()
    search("--all" in sys.argv)
    prediction()
