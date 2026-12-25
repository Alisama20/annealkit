"""The length of the shortest tour of many random places.

It grows as beta * sqrt(N * area). Beardwood, Halton and Hammersley proved it in 1959, and with the
computers of that time they estimated beta = 0.749. The value of today is 0.7124.

A map with borders makes the tour longer, so here the maps have no borders: what goes out on one
side comes in on the other one. Then 50 places are enough, because the correction is known.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

import annealkit as ak

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUE, RED = "#2878d8", "#d1495b"
OLD, TODAY = 0.749, 0.7124


def shortest(n: int, k: int, box: float | None) -> tuple[ak.Tour, float]:
    """Return a random map and the length of its shortest tour."""
    tour = ak.Tour(np.random.default_rng([n, k]).random((n, 2)), box=box)
    return tour, ak.anneal(tour, steps=5000 * n, runs=8, seed=k).cost


def without_borders(n: int, maps: int) -> tuple[float, float]:
    """Return the mean of length / sqrt(n) and its error.

    A map with its places far from each other has a longer tour. The mean distance to the two
    nearest places is known exactly, so it says how much of the length is luck.
    """
    rows = []
    for k in range(maps):
        tour, length = shortest(n, k, 1.0)
        rows.append((length, np.sort(tour.distances, axis=1)[:, 1:3].mean() * n))
    length, near = np.array(rows).T / np.sqrt(n)
    exact = 0.625 * np.exp(gammaln(n) - gammaln(n + 0.5)) * np.sqrt(n)
    slope = np.cov(length, near)[0, 1] / near.var(ddof=1)
    fair = length - slope * (near - exact)
    return float(fair.mean()), float(fair.std(ddof=2) / np.sqrt(maps))


def main() -> None:
    ak.anneal(ak.Tour(np.random.default_rng(0).random((9, 2))), steps=1000)  # compile it
    print("without borders")
    sizes, flat = (15, 25, 50), []
    for n, maps in zip(sizes, (400, 300, 300), strict=True):
        flat.append(without_borders(n, maps))
        print(f"  N = {n:3d}   {flat[-1][0]:.4f} +- {flat[-1][1]:.4f}")
    # The correction of the size: A. G. Percus and O. C. Martin (1996), equation 12.
    n = np.array(sizes)
    known = (1 + 1 / (8 * n)) * (1 - 0.0171 / n - 1.048 / n**2)
    value, error = np.array(flat).T / known
    beta = float((value / error**2).sum() / (1 / error**2).sum())
    sigma = float((1 / error**2).sum() ** -0.5)
    print(f"beta = {beta:.4f} +- {sigma:.4f}. In 1959 it was {OLD}, and today it is {TODAY}")
    assert abs(beta - TODAY) < 4 * sigma + 0.001

    print("with borders")
    sides, open_maps = (50, 100, 200, 400), []
    for n, maps in zip(sides, (40, 30, 16, 8), strict=True):
        lengths = [shortest(n, k, None)[1] / np.sqrt(n) for k in range(maps)]
        open_maps.append((np.mean(lengths), np.std(lengths, ddof=1) / np.sqrt(maps)))
        print(f"  N = {n:3d}   {open_maps[-1][0]:.4f} +- {open_maps[-1][1]:.4f}")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.axhline(OLD, color="0.45", lw=1.2, ls="--")
    ax.text(0.001, OLD + 0.002, "0.749, the estimate of 1959", color="0.3", fontsize=9)
    ax.axhline(TODAY, color="0.15", lw=1.2)
    ax.text(0.001, TODAY - 0.0065, "0.7124, the value of today", color="0.15", fontsize=9)
    ax.errorbar(1 / np.sqrt(sides), *np.array(open_maps).T, fmt="s", color=RED, ms=6,
                label="a square with borders")  # fmt: skip
    ax.errorbar(1 / np.sqrt(sizes), *np.array(flat).T, fmt="o", color=BLUE, ms=6,
                label="without borders")  # fmt: skip
    ax.set(xlim=(0, 0.27), ylim=(0.69, 0.83), ylabel=r"shortest tour / $\sqrt{N}$")
    ax.set_xticks([0, *(1 / np.sqrt([400, 200, 100, 50, 25, 15]))])
    ax.set_xticklabels([r"$\infty$", "400", "200", "100", "50", "25", "15"])
    ax.set_xlabel("number of places $N$")
    ax.legend(frameon=False, loc="upper left")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "limit.png", dpi=150)


if __name__ == "__main__":
    main()
