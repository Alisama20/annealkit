"""Pieces of a roll and of plates, against the best published results.

- A roll, with any cut: the 21 problems of E. Hopper and B. Turton (2001), from 16 to 197 pieces.
  All of them fit without waste.
- Plates: the 500 problems of J. Berkey and P. Wang (1987) and of S. Martello and D. Vigo (1998),
  from 20 to 100 pieces. The pieces do not turn. With any cut, and with a saw that goes from one
  side to the other.

For the rolls the published programs are the one of R. Alvarez-Valdes, F. Parreño and J. M. Tamarit
(2008), where the pieces do not turn, and the one of A. Bortfeldt (2006), where they can. For the
plates it is the one of J. Gardeyn and T. Wauters (2022), table 1. The files are the ones of
2DPackLib.

Without options it does some of the problems. With ``--all`` it does all of them with more steps,
that takes about two hours. With ``--rolls``, ``--plates`` or ``--saw`` it does only that part.
"""

import sys
import time
import zipfile

import numpy as np
from known_optima import fetch

import annealkit as ak

SITE = "https://site.unibo.it/operations-research/en/research/2dpacklib/"
# Percent over the length without waste, as the mean of three problems.
FIXED = [0.0, 0.0, 1.1, 1.6, 1.1, 0.8, 1.2]
TURNED = [1.7, 0.0, 2.2, 0.0, 0.0, 0.3, 0.3]
# How many plates the 50 problems of each class need, with a saw. It is also possible with any cut.
BEST = [997, 124, 697, 121, 893, 110, 825, 833, 2130, 503]
# The first problem of each size, with four times more steps and any cut.
SHORT = [94, 12, 66, 11, 83, 10, 81, 84, 220, 54]


def problems(name: str) -> dict[str, tuple[tuple[int, int], np.ndarray]]:
    """Return the size of the plate and the pieces of each file."""
    found = {}
    with zipfile.ZipFile(fetch(f"{SITE}{name.lower()}.zip/@@download/file/", name + ".zip")) as box:
        for path in sorted(box.namelist()):
            if path.endswith(".ins2D"):
                rows = [line.split() for line in box.read(path).decode().splitlines()[1:]]
                pieces = np.array([row[1:4] for row in rows[1:] if row], dtype=int)
                size = int(rows[0][0]), int(rows[0][1])
                found[path.split("/")[-1].removesuffix(".ins2D")] = size, pieces
    return found


def rolls(everything: bool, turn: bool) -> None:
    print("\na roll, and the pieces", "can turn" if turn else "do not turn")
    print("percent over the length without waste")
    print("pieces   one run   best of 8   published   seconds")
    sets = problems("C")
    published = TURNED if turn else FIXED
    for k in range(7 if everything else 4):
        runs, times, many = [], [], 0
        for number in range(1, 4):
            (wide, long), pieces = sets[f"c{k + 1}-p{number}"]
            start = time.perf_counter()
            roll = ak.Plates(pieces, wide, turn=turn)
            found = ak.anneal(roll, steps=4000 * roll.size, runs=8, seed=0)
            times.append(time.perf_counter() - start)
            runs.append(100 * (found.costs / long - 1))
            many = max(many, roll.size)
            assert runs[-1].min() >= 0
        best = np.min(runs, axis=1).mean()
        print(f"{many:6d} {np.mean(runs):9.2f} {best:11.2f} {published[k]:11.1f} "
              f"{np.mean(times):9.1f}", flush=True)  # fmt: skip
        assert best < 2.3


def plates(everything: bool, saw: bool) -> None:
    print("\nplates,", "with a saw" if saw else "with any cut")
    print("class   problems   one run   best of 8   published   seconds")
    sets = problems("CLASS")
    whole = np.zeros(3)
    for k in range(10):
        ones, bests, many, start = 0.0, 0, 0, time.perf_counter()
        for name, (size, pieces) in sets.items():
            _, group, _, number = name.split("_")
            if int(group) != k + 1 or not (everything or number == "01"):
                continue
            wood = ak.Plates(pieces, size, turn=False, saw=saw)
            found = ak.anneal(wood, steps=(2000 if everything else 500) * wood.size, runs=8, seed=0)
            many += 1
            ones += np.ceil(found.costs - 1e-9).mean()
            bests += int(np.ceil(found.cost - 1e-9))
        known = (BEST if everything else SHORT)[k]
        whole += ones, bests, known
        print(f"{k + 1:5d} {many:10d} {ones:9.1f} {bests:11d} {known:11d} "
              f"{(time.perf_counter() - start) / many:9.1f}", flush=True)  # fmt: skip
    print("  all            {:9.1f} {:11.0f} {:11.0f}".format(*whole))
    assert whole[1] < 1.03 * whole[2]


if __name__ == "__main__":
    everything = "--all" in sys.argv
    some = {"--rolls", "--plates", "--saw"} & set(sys.argv)
    if not some or "--rolls" in some:
        rolls(everything, turn=False)
        rolls(everything, turn=True)
    if not some or "--plates" in some:
        plates(everything, saw=False)
    if not some or "--saw" in some:
        plates(everything, saw=True)
