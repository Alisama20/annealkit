"""The best pulses of radar, against the ones that are known to be the best.

The exact energies are in T. Packebusch and S. Mertens (2016), tables 1, 2 and 3. They needed 55
days with 248 processors for 66 signs, because they proved that there is nothing better.

The script also counts how many moves the search needs for the best pulse. With ``--long`` it does
longer pulses.
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "pulses.png"
BLUE, RED = "#2878d8", "#d1495b"
RUNS = 32

# The lowest sum of the squares of the echoes, from 3 to 66 signs.
BEST = dict(enumerate([
    1, 2, 2, 7, 3, 8, 12, 13, 5, 10, 6, 19, 15, 24, 32, 25, 29, 26, 26, 39, 47, 36, 36, 45, 37, 50,
    62, 59, 67, 64, 64, 65, 73, 82, 86, 87, 99, 108, 108, 101, 109, 122, 118, 131, 135, 140, 136,
    153, 153, 166, 170, 175, 171, 192, 188, 197, 205, 218, 226, 235, 207, 208, 240, 257,
], start=3))  # fmt: skip
# The same for the pulses with a mirror.
MIRROR = {61: 230, 67: 241, 71: 275, 77: 358, 81: 400, 85: 442, 91: 477, 95: 479, 101: 578}


def search(pulse: ak.Pulse, best: float, steps: float) -> float:
    """Return the moves that `walk` needs on average for the best pulse."""
    for _ in range(9):
        found = ak.walk(pulse, steps=int(steps), runs=RUNS, seed=0)
        assert found.cost >= best
        hits = int((found.costs == best).sum())
        if hits >= RUNS / 8:
            # The best pulse can come at any moment with the same probability, as the decay of an
            # atom. So the runs that did not find it say how long it takes.
            return float(-steps / np.log1p(-min(hits, RUNS - 0.5) / RUNS))
        steps *= 2
    raise AssertionError(f"{pulse.length} signs: {found.cost}, and the best is {best}")


def draw(every: dict[int, float], mirror: dict[int, float], usual: dict[int, float]) -> float:
    """Draw the moves for each length, and return how much they grow with one sign more."""
    n = np.array([k for k in every if k >= 20])
    moves = np.array([every[k] for k in n])
    slope, height = np.polyfit(n, np.log(moves), 1)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.plot([18, 48], [2.0**18, 2.0**48], color="0.45", lw=1.4, ls="--")
    ax.text(40, 2.0**45, "all the pulses", color="0.3", ha="right")
    ax.plot(n, np.exp(height + slope * n), color=BLUE, lw=1)
    ax.plot(n, moves, "o", color=BLUE, ms=5)
    ax.text(38, 5e5, "walk", color="0.15")
    ax.plot(list(usual), list(usual.values()), color=RED, lw=1)
    ax.plot(list(mirror), list(mirror.values()), "s", color=RED, ms=5)
    ax.text(67, 5e4, "walk, only the pulses with a mirror.\nThe line is the best method published",
            color="0.15")  # fmt: skip
    ax.set(yscale="log", ylim=(1e4, 1e14), xlabel="signs of the pulse",
           ylabel="moves to find the best pulse")  # fmt: skip
    fig.savefig(IMAGE, dpi=150)
    return float(np.exp(slope))


def main() -> None:
    long = "--long" in sys.argv
    ak.walk(ak.Pulse(9, mirror=True), steps=1000, runs=2)  # compile it

    start = time.perf_counter()
    lengths = range(3, 51 if long else 43)
    every = {n: search(ak.Pulse(n), BEST[n], 100 * 1.3**n + 2000) for n in lengths}
    print(f"from 3 to {max(lengths)} signs: {len(every)} of {len(every)} are the best pulse, "
          f"{time.perf_counter() - start:.0f} s")  # fmt: skip
    for n in lengths[17:]:
        print(f"  {n} signs: {every[n]:.1e} moves")

    start = time.perf_counter()
    sizes = [n for n in MIRROR if long or n < 86]
    usual = {n: 650.07 * 1.1435**n for n in MIRROR}  # the best method published
    mirror = {n: search(ak.Pulse(n, mirror=True), MIRROR[n], usual[n] / 2) for n in sizes}
    print(f"with a mirror, {time.perf_counter() - start:.0f} s")
    for n, moves in mirror.items():
        print(f"  {n} signs: {moves:.1e} moves, and the best method published {usual[n]:.1e}")

    print("runs that find the best pulse with the same moves")
    for n in (30, 35, 40):
        same = {"steps": int(every[n]), "runs": 4 * RUNS, "seed": 1}
        hits = [
            100 * float(np.mean(way(ak.Pulse(n), **same).costs == BEST[n]))
            for way in (ak.walk, ak.anneal)
        ]
        print(f"  {n} signs: walk {hits[0]:.0f} %, anneal {hits[1]:.0f} %")

    more = draw(every, mirror, usual)
    print(f"each sign more needs {more:.2f} times the moves")
    assert 1.2 < more < 1.5  # 1.34 in the literature, with a tabu search


if __name__ == "__main__":
    main()
