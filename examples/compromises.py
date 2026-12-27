"""The lightest bridge is not the stiffest one: all the best compromises, with one search.

It is the bridge of ``bridge.py``, with any shape and a tube for each bar. There the bridge could
only go down 48 mm with the load. Here that is another cost, so you can see what each millimetre
costs and then choose.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bridge import HALF, LEFT, SPAN, TUBES, draw, weight

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "compromises.png"
BLUE, RED = "#2878d8", "#d1495b"
VARIABLES = [(0.8, 5.0)] * HALF + [range(len(TUBES))] * len(LEFT)
MOST = [40, 30, 20, 15, 10]  # millimetres


def both(x: np.ndarray) -> tuple[list[float], np.ndarray]:
    """Return the kilos of steel and the millimetres that the bridge goes down with the load."""
    kilos, limits = weight(x[:HALF], x[HALF:].astype(int))
    return [kilos, 1000 * SPAN / 500 * (1 + limits[-1])], limits[:-1]


def only_weight(x: np.ndarray, most: float) -> tuple[float, np.ndarray]:
    """Return the kilos, with one more limit."""
    (kilos, down), limits = both(x)
    return kilos, np.append(limits, down / most - 1)


def main() -> None:
    front = ak.pareto(both, VARIABLES, calls=60_000, seed=0)
    assert front.possible
    kilos, down = front.costs.T
    print(f"{len(front)} bridges after {front.calls} calls, from {kilos[0]:.0f} kg and "
          f"{down[0]:.0f} mm to {kilos[-1]:.0f} kg and {down[-1]:.0f} mm")  # fmt: skip

    # The other way to do it is to choose the millimetres first, with a new search for each one.
    alone, same = [], []
    for most in MOST:
        best = ak.minimise(lambda x, most=most: only_weight(x, most), VARIABLES, calls=40_000,
                           seed=0)  # fmt: skip
        alone.append(best.cost)
        same.append(kilos[down <= most].min())
        print(f"  up to {most} mm: {same[-1]:.0f} kg, and {best.cost:.0f} kg with its own search")
    assert np.median(np.array(same) / alone) < 1.02

    fig = plt.figure(figsize=(10.5, 4.8), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.15))
    ax = fig.add_subplot(grid[:, 0])
    ax.plot(kilos, down, ".", color=BLUE, ms=4, label=f"one search: {len(front)} bridges")
    ax.plot(alone, MOST, "x", color=RED, ms=8, mew=2, label="a search for each one")
    # The lightest one, one in the middle and one that is very stiff.
    chosen = [0, front.middle, int(np.argmin(np.abs(down - 8)))]
    names = ["the lightest", "the middle of the front", "very stiff"]
    for k, (i, name) in enumerate(zip(chosen, names, strict=True)):
        title = f"{'ABC'[k]}, {name}: {kilos[i]:.0f} kg, {down[i]:.0f} mm"
        ax.plot(kilos[i], down[i], "o", mfc="none", mec="0.2", ms=11)
        ax.annotate("ABC"[k], (kilos[i], down[i]), (9, 7), textcoords="offset points", fontsize=11)
        x = front.values[i]
        side = fig.add_subplot(grid[k, 1])
        draw(side, x[:HALF], x[HALF:].astype(int), title)
        side.set(ylim=(-0.6, 5.4))
    ax.set(xlabel="steel (kg)", ylabel="how much it goes down with the load (mm)", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("The best bridges that it finds", loc="left", fontsize=10.5)
    fig.savefig(IMAGE, dpi=140)


if __name__ == "__main__":
    main()
