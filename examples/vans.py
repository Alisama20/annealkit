"""Four vans bring boxes from a depot to 24 places, and nobody can carry more than 30."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "routes.png"
COLORS = ("#2878d8", "#d1495b", "#2a9d6f", "#e0a030")


def by_hand(places: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """Each van goes to the nearest place that still fits, and back home when nothing does."""
    left, routes = set(range(1, len(places))), []
    while left:
        here, load, route = 0, 0, []
        while fit := [k for k in left if load + boxes[k - 1] <= 30]:
            here = min(fit, key=lambda k: np.hypot(*(places[k] - places[here])))
            route.append(here)
            load += boxes[here - 1]
            left.remove(here)
        routes.append(np.array(route))
    return routes


def main() -> None:
    rng = np.random.default_rng(4)
    places = rng.random((25, 2))  # the first one is the depot
    boxes = rng.integers(1, 9, 24)
    vans = ak.Routes(places, load=boxes, capacity=30, vehicles=4)
    found = ak.anneal(vans, runs=8, seed=0)
    for route in found.state:
        print(f"{vans.load(route):3.0f} boxes, {vans.length([route]):.2f} km: {route}")
    print(
        f"all together {found.cost:.3f} km, and {np.sum(found.costs < found.cost + 1e-9)} of 8 runs"
    )
    assert all(vans.load(route) <= 30 for route in found.state)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), layout="constrained")
    simple = by_hand(places, boxes)
    names = ("always to the nearest place", "the best routes")
    for ax, routes, name in zip(axes, (simple, found.state), names, strict=True):
        for route, color in zip(routes, COLORS, strict=True):
            way = places[np.r_[0, route, 0]]
            ax.plot(*way.T, "-", color=color, lw=1.8)
            ax.scatter(*places[route].T, s=18 * boxes[route - 1], color=color, zorder=3)
        ax.plot(*places[0], "s", color="0.15", ms=11, zorder=4)
        ax.set(xticks=[], yticks=[], aspect="equal")
        ax.set_title(f"{name}: {vans.length(routes):.2f} km")
        ax.spines[:].set_visible(False)
    fig.savefig(IMAGE, dpi=130)


if __name__ == "__main__":
    main()
