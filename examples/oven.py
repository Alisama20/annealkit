"""Twelve tests of an oven with two knobs, the temperature and the time: which values to try."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "experiments.png"
KNOBS = np.array([(160, 215), (10, 65)])  # degrees and minutes


def main() -> None:
    problem = ak.Experiments(KNOBS, runs=12)
    found = ak.anneal(problem, runs=8, seed=0)
    rng = np.random.default_rng(2)
    side = np.linspace(*KNOBS.T, 12)
    grid = np.stack(np.meshgrid([165, 180, 195, 210], [20, 37.5, 55]), axis=-1).reshape(-1, 2)
    luck = problem.answer(problem.begin(rng))
    names = ("a grid", "each value once, at random", "each value once, and far")

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5), layout="constrained", sharey=True)
    for ax, table, name in zip(axes, (grid, luck, found.state), names, strict=True):
        near = np.sqrt(problem.nearest(table))
        for point in table:
            ax.add_patch(Circle(point, near / 2, color="#2878d8", alpha=0.16, lw=0))
        ax.plot(*table.T, "o", color="#2878d8", ms=6)
        # What each knob has tried.
        ax.plot(table[:, 0], np.full(12, 4.0), "|", color="#d1495b", ms=9, mew=1.6)
        ax.plot(np.full(12, 154.0), table[:, 1], "_", color="#d1495b", ms=9, mew=1.6)
        ax.set(xlim=(151, 219), ylim=(1, 69), aspect="equal", xlabel="temperature (°C)")
        ax.set_title(name, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        print(f"{name}: {len(np.unique(table[:, 0]))} temperatures, {near:.0f} to the nearest one")
    axes[0].set_ylabel("time (minutes)")
    fig.savefig(IMAGE, dpi=130)
    assert (np.sort(found.state, axis=0) == side).all()


if __name__ == "__main__":
    main()
