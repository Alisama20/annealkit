"""A tour of 400 random places as a piece of matter: its length and its heat against the theory.

The first annealing is the simplest one: it turns around a piece between any two places, multiplies
the temperature by 0.99, and does 10 000 steps each time. The second one is the default of the
package, with the same number of steps.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUE, RED, GRAY = "#2878d8", "#d1495b", "0.45"
N = 400
SHOW = (12, 0.7, 0.02)


def simple_theory(tour: ak.Tour, temperature: float) -> float:
    """Return the mean length if the roads did not know anything about each other."""
    roads = tour.distances[np.triu_indices(tour.size, 1)]
    weight = np.exp(-roads / temperature)
    return tour.size * float((roads * weight).sum() / weight.sum())


def one_tour(places: np.ndarray, temperature: float) -> np.ndarray:
    """Return a tour in equilibrium at one temperature."""
    return ak.equilibrium(ak.Tour(places), [temperature], steps=400_000, seed=0).state


def main() -> None:
    root = np.sqrt(N)
    places = np.random.default_rng(1).random((N, 2))
    plain, tour = ak.Tour(places, neighbours=0), ak.Tour(places)
    cooling = ak.geometric(24 / root, 0.02 / root, factor=0.99)
    steps = 10_000 * len(cooling)

    ak.anneal(plain, steps=1000), ak.anneal(tour, steps=1000)  # compile them
    start = time.perf_counter()
    slow = ak.anneal(plain, temperatures=cooling, steps=steps, team=1, runs=16, seed=0)
    middle = time.perf_counter()
    fast = ak.anneal(tour, steps=steps, runs=16, seed=0)
    end = time.perf_counter()
    print(f"length / sqrt(N) after {steps} steps, mean of 16 runs:")
    print(f"  the simplest annealing {slow.costs.mean() / root:.4f}, {middle - start:.1f} s")
    print(f"  annealkit              {fast.costs.mean() / root:.4f}, {end - middle:.1f} s")
    print(f"  the shortest of the 16 {fast.cost / root:.4f}")
    assert fast.costs.mean() < 0.97 * slow.costs.mean()

    x = np.geomspace(24, 0.05, 28)
    real = ak.equilibrium(tour, x / root, steps=1_500_000, seed=0)
    line = np.geomspace(30, 0.02, 90)
    theory = ak.expected_length(tour, line / root)
    simple = np.array([simple_theory(tour, t) for t in line / root])
    print("\nT sqrt(N)   simulation          theory    simple theory    (length / sqrt(N))")
    at = np.interp(-np.log(x), -np.log(line), theory)
    for k in range(0, len(x), 3):
        print(
            f"{x[k]:8.2f}   {real.cost[k] / root:.4f} +- {real.cost_error[k] / root:.4f}   "
            f"{at[k] / root:.4f}    {simple_theory(tour, x[k] / root) / root:.4f}"
        )
    hot = x > 2
    assert (abs(at / real.cost - 1)[hot] < 0.01).all()
    assert (abs(at / real.cost - 1) < 0.08).all()

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplot_mosaic(
        [["hot", "warm", "cold"], ["cost", "cost", "heat"]],
        figsize=(10.5, 7.6), height_ratios=(1, 1.15), layout="constrained",
    )  # fmt: skip
    names = ("hot: any tour", "warm: near places together", "cold: a very short tour")
    for ax, t, name in zip(("hot", "warm", "cold"), SHOW, names, strict=True):
        order = fast.state
        if t > 0.1:
            order = one_tour(places, t / root)
        way = places[np.append(order, order[0])]
        axes[ax].plot(*way.T, "-", color=BLUE, lw=0.6 if t > 5 else 1.1)
        axes[ax].plot(*places.T, ".", color="0.2", ms=3)
        axes[ax].set(xticks=[], yticks=[], aspect="equal")
        axes[ax].set_title(f"{name}, $T\\sqrt{{N}}$ = {t}", fontsize=10)
        axes[ax].spines[:].set_visible(False)
    path = slow.path
    ax = axes["cost"]
    ax.plot(path.temperature * root, path.cost / root, ".", color=RED, ms=6, alpha=0.45, mew=0,
            label="the simplest annealing")  # fmt: skip
    ax.plot(x, real.cost / root, "o", color=BLUE, ms=5, label="equilibrium, exact moves")
    ax.plot(line, theory / root, "-", color="0.15", lw=1.5, label="theory, without simulation")
    ax.plot(line, simple / root, "--", color=GRAY, lw=1.2, label="simple theory")
    ax.set(xscale="log", xlabel=r"temperature $T\sqrt{N}$", ylabel=r"length / $\sqrt{N}$")
    ax.set(xlim=(0.02, 30), ylim=(0, 10.5))
    ax.legend(frameon=False, loc="upper left")
    ax = axes["heat"]
    ax.errorbar(x, real.heat / N, real.heat_error / N, fmt="o", color=BLUE, ms=4, lw=1)
    slope = np.gradient(theory, np.log(line)) / (line / root)
    ax.plot(line, slope / N, "-", color="0.15", lw=1.5)
    ax.set(xscale="log", xlabel=r"temperature $T\sqrt{N}$", ylabel="specific heat of each place")
    ax.set(xlim=(0.02, 30), ylim=(0, None))
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "salesman.png", dpi=150)


if __name__ == "__main__":
    main()
