"""The boards of two bookcases, a cupboard and a desk, from plates of wood and with a panel saw."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "furniture.png"
PLATE = (1220, 2440)  # mm
SAW = 4  # mm of wood that each cut turns into dust
BOARDS = [  # width, height and how many. The height goes along the grain of the wood.
    (300, 1800, 4),  # sides of the bookcases
    (300, 764, 10),  # shelves
    (560, 900, 2),  # sides of the cupboard
    (560, 564, 2),  # its top and its bottom
    (400, 360, 2),  # drawers
    (180, 760, 4),  # their fronts
    (600, 1400, 1),  # the desk
]


def strips() -> list[ak.Cut]:
    """Cut as many people do: from the tallest board, in strips from one side to the other."""
    boards = sorted(
        ((h, w, k) for k, (w, h, n) in enumerate(BOARDS) for _ in range(n)), reverse=True
    )
    open_, tops, cuts = [], [], []  # the strips, how high each plate is, and the answer
    for h, w, k in boards:
        for strip in open_:
            if strip["x"] + w <= PLATE[0]:
                break
        else:
            on = next((i for i, top in enumerate(tops) if top + h <= PLATE[1]), len(tops))
            if on == len(tops):
                tops.append(0)
            strip = {"plate": on, "x": 0, "y": tops[on]}
            tops[on] += h + SAW
            open_.append(strip)
        cuts.append(ak.Cut(k, strip["plate"], strip["x"], strip["y"], w, h))
        strip["x"] += w + SAW
    return cuts


def draw(ax: plt.Axes, cuts: list[ak.Cut], name: str) -> None:
    plates = 1 + max(one.plate for one in cuts)
    for i in range(plates):
        ax.add_patch(Rectangle((1.1 * i * PLATE[0], 0), *PLATE, color="#e4e0d8", lw=0))
    for one in cuts:
        x = one.x + 1.1 * one.plate * PLATE[0]
        ax.add_patch(
            Rectangle((x, one.y), one.width, one.height, fc="#8fbbee", ec="#123f7a", lw=0.9)
        )
        tall = one.height > one.width
        ax.text(
            x + one.width / 2, one.y + one.height / 2, f"{one.height:.0f} x {one.width:.0f}",
            rotation=90 if tall else 0, ha="center", va="center", fontsize=6, color="#1d2b3d",
        )  # fmt: skip
    ax.set(xlim=(-20, 1.1 * plates * PLATE[0] - 100), ylim=(-20, PLATE[1] + 20), aspect="equal")
    ax.set_title(f"{name}: {plates} plates", fontsize=11)
    ax.axis("off")


def main() -> None:
    wood = ak.Plates(BOARDS, PLATE, cut=SAW, turn=False, saw=True)
    found = ak.anneal(wood, runs=8, seed=0)
    usual = strips()
    print(f"in strips {1 + max(one.plate for one in usual)} plates, annealkit {found.cost:.2f}")
    print("each run:", found.costs.round(2))
    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 3.5), layout="constrained", width_ratios=[4.35, 3.25]
    )
    fig.get_layout_engine().set(wspace=0.05)
    draw(axes[0], usual, "in strips, from the tallest board")
    draw(axes[1], found.state, "annealkit")
    fig.savefig(IMAGE, dpi=130)
    assert found.cost < 3


if __name__ == "__main__":
    main()
