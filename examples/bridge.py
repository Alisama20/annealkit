"""A small bridge for bicycles with tubes of a catalogue: its shape and the tube of each bar."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "bridge.png"
BLUE, RED, GREY = "#2878d8", "#d1495b", "#8a93a0"

SPAN, PARTS = 24.0, 8  # metres, and pieces of the floor
LOAD = 30_000.0  # newtons in each node of the floor: people, the floor and its own weight
YOUNG, YIELD, DENSITY = 210e9, 235e6 / 1.5, 7850.0  # of the steel, with a factor of safety
# Square tubes, from the lightest to the heaviest: side and wall in millimetres.
TUBES = [(40, 3), (50, 3), (60, 3), (60, 4), (70, 4), (80, 4), (80, 5), (90, 5), (100, 5), (100, 6),
         (120, 6), (120, 8), (140, 8), (150, 10)]  # fmt: skip
SIDE, WALL = np.array(TUBES).T / 1000
AREA = SIDE**2 - (SIDE - 2 * WALL) ** 2
INERTIA = (SIDE**4 - (SIDE - 2 * WALL) ** 4) / 12


HALF = PARTS // 2
# The bars of the left half. The nodes 0 to 8 are the floor, and PARTS + i is the one over i.
LEFT = [
    *((i, i + 1, "floor") for i in range(HALF)),
    (0, PARTS + 1, "top"),
    *((PARTS + i, PARTS + i + 1, "top") for i in range(1, HALF)),
    *((i, PARTS + i, "post") for i in range(1, HALF + 1)),
    *((PARTS + i, i + 1, "diagonal") for i in range(1, HALF)),
]
FAMILIES = ["floor", "top", "post", "diagonal"]
MIRROR = [*range(PARTS, -1, -1), *range(2 * PARTS - 1, PARTS, -1)]
# All the bars, and which one of the left half has the same tube.
ENDS = [(i, j) for i, j, _ in LEFT]
WHICH = list(range(len(LEFT)))
for _k, (_i, _j, _) in enumerate(LEFT):
    if (MIRROR[_i], MIRROR[_j]) != (_i, _j):
        ENDS.append((MIRROR[_i], MIRROR[_j]))
        WHICH.append(_k)
ENDS, WHICH = np.array(ENDS), np.array(WHICH)


def solve(heights: np.ndarray, tubes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the places of the nodes, the force of each bar and how much each node goes down."""
    x = np.linspace(0, SPAN, PARTS + 1)
    above = np.concatenate([heights, heights[-2::-1]])
    places = np.concatenate([np.c_[x, 0 * x], np.c_[x[1:-1], above]])
    along = places[ENDS[:, 1]] - places[ENDS[:, 0]]
    length = np.hypot(*along.T)
    grow = np.zeros((len(ENDS), 2 * len(places)))
    for k, (i, j) in enumerate(ENDS):
        grow[k, 2 * i : 2 * i + 2] = -along[k] / length[k]
        grow[k, 2 * j : 2 * j + 2] = along[k] / length[k]
    stiff = YOUNG * AREA[tubes[WHICH]] / length
    free = np.setdiff1d(np.arange(2 * len(places)), [0, 1, 2 * PARTS + 1])
    loads = np.zeros(2 * len(places))
    loads[3 : 2 * PARTS : 2] = -LOAD
    moves = np.zeros(2 * len(places))
    moves[free] = np.linalg.solve((grow[:, free].T * stiff) @ grow[:, free], loads[free])
    return places, stiff * (grow @ moves), moves[1::2]


def weight(heights: np.ndarray, tubes: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the kilos of steel, and what cannot be more than zero."""
    places, force, down = solve(heights, tubes)
    tube = tubes[WHICH]
    length = np.hypot(*(places[ENDS[:, 1]] - places[ENDS[:, 0]]).T)
    stress = np.abs(force) / AREA[tube] / YIELD - 1
    buckling = -force * 1.5 / (np.pi**2 * YOUNG * INERTIA[tube] / length**2) - 1
    slender = length / np.sqrt(INERTIA[tube] / AREA[tube]) / 180 - 1
    bend = -down.min() / (SPAN / 500) - 1
    return float(DENSITY * AREA[tube] @ length), np.concatenate([stress, buckling, slender, [bend]])


def families(height: float, **tube: int) -> tuple[float, np.ndarray]:
    """Take the same height in all the bridge, and one tube for each family of bars."""
    return weight(np.full(HALF, height), np.array([tube[name] for _, _, name in LEFT]))


def flat(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Take the same height in all the bridge."""
    return weight(np.full(HALF, x[0]), x[1:].astype(int))


def free(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Take any shape."""
    return weight(x[:HALF], x[HALF:].astype(int))


def draw(ax: plt.Axes, heights: np.ndarray, tubes: np.ndarray, title: str) -> None:
    """Draw the bars with the width of their tubes."""
    places, force, _ = solve(heights, tubes)
    for (i, j), f, tube in zip(ENDS, force, tubes[WHICH], strict=True):
        color = RED if f < -1 else BLUE if f > 1 else GREY
        ax.plot(*places[[i, j]].T, color=color, lw=55 * SIDE[tube], solid_capstyle="round")
    ax.plot([0, SPAN], [-0.35, -0.35], "^", color="0.35", ms=9, clip_on=False)
    ax.set(aspect="equal", ylim=(-0.6, 4.6), xlim=(-0.5, SPAN + 0.5))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10.5)


def main() -> None:
    height, catalogue = (0.8, 5.0), range(len(TUBES))
    first = ak.minimise(families, {"height": height, **dict.fromkeys(FAMILIES, catalogue)}, seed=0)
    each = [catalogue] * len(LEFT)
    second = ak.minimise(flat, [height, *each], calls=40_000, seed=0)
    third = min(
        (ak.minimise(free, [height] * HALF + each, calls=40_000, seed=seed) for seed in range(4)),
        key=lambda best: best.cost,
    )
    bridges = {
        "One tube for each family of bars": (
            np.full(HALF, first.values["height"]),
            np.array([first.values[name] for _, _, name in LEFT]),
            first,
        ),
        "A tube for each bar": (
            np.full(HALF, second.values[0]), second.values[1:].astype(int), second,
        ),
        "A tube for each bar, and any shape": (
            third.values[:HALF], third.values[HALF:].astype(int), third,
        ),
    }  # fmt: skip
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.2), layout="constrained")
    for ax, (name, (heights, tubes, best)) in zip(axes, bridges.items(), strict=True):
        assert best.possible
        title = f"{name}: {best.cost:.0f} kg"
        print(title, heights.round(2), tubes, f"the nearest limit is at {best.limits.max():.1e}")
        draw(ax, heights, tubes, title)
    fig.savefig(IMAGE, dpi=140)
    assert third.cost < second.cost < first.cost


if __name__ == "__main__":
    main()
