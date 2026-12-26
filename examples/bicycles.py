"""A workshop makes eight bicycles with five machines: which machine does each task, and when."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "workshop.png"
COLORS = ("#2878d8", "#d1495b", "#2a9d6f", "#e0a030", "#7a5bb5", "#4fb3c9", "#b5651d", "#8a8f98")
SAW, WELDER, OLD_WELDER, PAINT, BENCH = range(5)
MACHINES = ("saw", "welder", "old welder", "paint", "bench")


def bicycles() -> tuple[list[list[list[tuple[int, int]]]], np.ndarray]:
    """Return the tasks of each bicycle, and the hour when somebody comes for it."""
    rng = np.random.default_rng(5)
    jobs = []
    for _ in range(8):
        cut, weld, paint, build = rng.integers((1, 3, 2, 2), (4, 7, 5, 5))
        jobs.append(
            [
                [(SAW, int(cut))],
                [(WELDER, int(weld)), (OLD_WELDER, int(1.5 * weld))],
                [(PAINT, int(paint))],
                [(BENCH, int(build))],
            ]
        )
    return jobs, rng.integers(14, 36, 8)


def by_hand(jobs: list[list[list[tuple[int, int]]]], due: np.ndarray) -> list[ak.Task]:
    """Do first what is due first, and each task in the machine that finishes it earlier."""
    free, plan = [0.0] * len(MACHINES), []
    for j in np.argsort(due, kind="stable"):
        now = 0.0
        for step, options in enumerate(jobs[j]):
            end, machine, hours = min((max(now, free[m]) + h, m, h) for m, h in options)
            plan.append(ak.Task(int(j), step, machine, end - hours, end))
            now = free[machine] = end
    return plan


def late(plan: list[ak.Task], due: np.ndarray) -> np.ndarray:
    """Return how many hours each bicycle is late."""
    ends = np.zeros(len(due))
    for task in plan:
        ends[task.job] = max(ends[task.job], task.end)
    return np.maximum(ends - due, 0)


def main() -> None:
    jobs, due = bicycles()
    found = ak.anneal(ak.Workshop(jobs, due=due), runs=8, seed=0)
    simple = by_hand(jobs, due)
    print(f"{late(simple, due).sum():.0f} hours late by hand, and {found.cost:.0f} with annealkit")
    print(f"{np.sum(found.costs == found.cost)} of 8 runs with this plan or another as good")
    assert found.cost == late(found.state, due).sum() < late(simple, due).sum()

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.6), layout="constrained", sharex=True)
    names = ("first what is due first", "annealkit")
    for ax, plan, name in zip(axes, (simple, found.state), names, strict=True):
        hours = late(plan, due)
        for task in plan:
            last = task.step == 3 and hours[task.job] > 0
            ax.barh(
                task.machine, task.end - task.start, left=task.start, height=0.72,
                color=COLORS[task.job], edgecolor="white", lw=1.5,
            )  # fmt: skip
            ax.text(
                (task.start + task.end) / 2, task.machine, f"{task.job + 1}",
                ha="center", va="center", color="white", weight="bold", fontsize=10,
            )  # fmt: skip
            if last:
                ax.text(
                    task.end - 0.1, task.machine + 0.42, f"+{hours[task.job]:.0f} h",
                    ha="right", va="top", color="#b3202c", fontsize=9,
                )  # fmt: skip
        ax.set_yticks(range(5), MACHINES)
        ax.set_ylim(4.95, -0.5)
        ax.set_title(f"{name}: {hours.sum():.0f} hours late in total", loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("hours")
    fig.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
