"""A bar of a marimba that is in tune: 100 calls to a simulation.

A bar of wood of the same thickness everywhere sounds bad, because its overtones are 2.7 and 5.2
times the first tone. The makers cut wood from under the middle until they are 4 and 10 times: two
octaves, and then more than one. Here the bar must have the three tones of the A of 220 Hz with
less than 2 cents of error, and the less wood to cut, the better.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "marimba.png"
BLUE, RED, GREY, WOOD = "#2878d8", "#d1495b", "#8a93a0", "#c98d5a"

TONES = 220.0 * np.array([1, 4, 10])  # hertz
YOUNG, SHEAR, DENSITY = 17e9, 2.0e9, 900.0  # of rosewood, along the grain
WIDTH, THICK = 0.055, 0.022  # metres
PIECES = 80
VARIABLES = {
    "length": (0.25, 0.45),
    **dict.fromkeys(("middle", "first", "second", "third"), (0.005, THICK)),
}


def shape(middle: float, first: float, second: float, third: float) -> np.ndarray:
    """Return the thickness of each piece. The two ends are not cut."""
    x = np.abs((np.arange(PIECES) + 0.5) / PIECES * 2 - 1)
    knots = [middle, first, second, third, THICK, THICK]
    return PchipInterpolator(np.linspace(0, 1, 6), knots)(x)


def tones(length: float, thick: np.ndarray) -> np.ndarray:
    """Return the first three tones of a bar that hangs from two strings, in hertz.

    It cuts the bar in small beams of Timoshenko, that can also shear and turn.
    """
    s = length / PIECES
    area, inertia = WIDTH * thick, WIDTH * thick**3 / 12
    stiff, mass = np.zeros((2, 2 * PIECES + 2, 2 * PIECES + 2))
    for k in range(PIECES):
        p = 12 * YOUNG * inertia[k] / (5 / 6 * SHEAR * area[k] * s**2)
        a, b = 6 * s, (4 + p) * s**2
        c = (2 - p) * s**2
        bend = np.array([[12, a, -12, a], [a, b, -a, c], [-12, -a, 12, -a], [a, c, -a, b]])
        a, b = 13 / 35 + 7 * p / 10 + p**2 / 3, (11 / 210 + 11 * p / 120 + p**2 / 24) * s
        c, d = 9 / 70 + 3 * p / 10 + p**2 / 6, (13 / 420 + 3 * p / 40 + p**2 / 24) * s
        e, f = (1 / 105 + p / 60 + p**2 / 120) * s**2, (1 / 140 + p / 60 + p**2 / 120) * s**2
        move = np.array([[a, b, c, -d], [b, e, d, -f], [c, d, a, -b], [-d, -f, -b, e]])
        a, b = 6 / 5, (1 / 10 - p / 2) * s
        c, d = (2 / 15 + p / 6 + p**2 / 3) * s**2, (-1 / 30 - p / 6 + p**2 / 6) * s**2
        turn = np.array([[a, b, -a, b], [b, c, -b, d], [-a, -b, a, -b], [b, d, -b, c]])
        some = slice(2 * k, 2 * k + 4)
        stiff[some, some] += YOUNG * inertia[k] / (s**3 * (1 + p)) * bend
        mass[some, some] += DENSITY / (1 + p) ** 2 * (area[k] * s * move + inertia[k] / s * turn)
    # The first two are not tones: the bar moves or turns without bending.
    squares = eigh(stiff, mass, eigvals_only=True, subset_by_index=[2, 4])
    return np.sqrt(squares) / (2 * np.pi)


def cents(length: float, thick: np.ndarray) -> np.ndarray:
    """Return the error of each tone. 100 cents are a semitone."""
    return 1200 * np.log2(tones(length, thick) / TONES)


def cut(length: float, **knots: float) -> tuple[float, np.ndarray]:
    """Return how much wood goes away, in %. No tone can be 2 cents too high or too low."""
    thick = shape(**knots)
    error = cents(length, thick)
    return 100 * (1 - thick.mean() / THICK), np.concatenate([error - 2, -error - 2])


def progress(model: bool, seed: int, calls: int) -> np.ndarray:
    """Return the worst tone of the best bar after each call."""
    worst = []

    def cost(**x: float) -> tuple[float, np.ndarray]:
        wood, limits = cut(**x)
        worst.append(limits.max() + 2)
        return wood, limits

    ak.minimise(cost, VARIABLES, calls=calls, seed=seed, model=model)
    return np.minimum.accumulate(worst)


def main() -> None:
    thin = tones(1.0, np.full(PIECES, 0.002))
    np.testing.assert_allclose(thin / thin[0], [1, 2.7565, 5.4039], rtol=3e-4)  # from the books

    best = ak.minimise(cut, VARIABLES, calls=100, seed=0)
    length = best.values["length"]
    thick = shape(**{name: x for name, x in best.values.items() if name != "length"})
    error = cents(length, thick)
    print(f"A bar of {1000 * length:.0f} mm, {best.cost:.1f} % of the wood to cut, "
          f"after {best.calls} simulations")  # fmt: skip
    print("thickness in the middle and in the end:", (1000 * thick[[PIECES // 2, 0]]).round(1))
    print("tones:", tones(length, thick).round(1), "Hz, error:", error.round(1), "cents")
    assert best.possible

    # The bar without cuts and with the same first tone.
    long = float(np.interp(-TONES[0], [-tones(x, np.full(PIECES, THICK))[0]
                                       for x in np.linspace(0.4, 0.8, 81)],
                           np.linspace(0.4, 0.8, 81)))  # fmt: skip
    plain = tones(long, np.full(PIECES, THICK))

    fig = plt.figure(figsize=(10, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1))
    ax = fig.add_subplot(grid[0, 0])
    x = (np.arange(PIECES) + 0.5) / PIECES - 0.5
    for y, (size, bar) in zip((55, 0), ((long, np.full(PIECES, THICK)), (length, thick)),
                              strict=True):  # fmt: skip
        top = 1000 * THICK + y
        ax.fill_between(1000 * size * x, top - 1000 * bar, top, color=WOOD, lw=0)
    ax.text(0, 81, "without cuts", ha="center")
    ax.text(0, 26, "the best one after 100 simulations", ha="center")
    ax.set(aspect=2, ylim=(-4, 95), xlabel="mm", yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("The two bars, from the side (two times thicker)", loc="left", fontsize=10.5)

    ax = fig.add_subplot(grid[1, 0])
    for x in (1, 4, 10):
        ax.axvline(x, color="0.8", lw=6)
    for y, color, notes in ((1, GREY, plain), (0, BLUE, tones(length, thick))):
        ax.plot(notes / TONES[0], np.full(3, y), "o", color=color, ms=10)
    ax.set(xlim=(0.5, 10.5), ylim=(-0.6, 1.6), yticks=[0, 1], xticks=[1, 4, 10],
           yticklabels=["cut", "without cuts"], xlabel="times the first tone")  # fmt: skip
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("The first three tones: the grey bars are in tune", loc="left", fontsize=10.5)

    ax = fig.add_subplot(grid[:, 1])
    calls, seeds = 200, range(9)
    for model, color, name in ((True, BLUE, "with the model"), (False, GREY, "without it")):
        lines = np.array([progress(model, seed, calls) for seed in seeds])
        ax.semilogy(np.arange(1, calls + 1), np.median(lines, axis=0), color=color, lw=2.4,
                    label=name)  # fmt: skip
        ax.fill_between(np.arange(1, calls + 1), *np.quantile(lines, [0.25, 0.75], axis=0),
                        color=color, alpha=0.18, lw=0)  # fmt: skip
        if model:
            assert np.median(lines, axis=0)[99] < 2.01
    ax.axhline(2, color=RED, lw=1, ls="--")
    ax.text(200, 2.2, "2 cents", color=RED, ha="right")
    ax.set(xlabel="simulations", ylabel="error of the worst tone (cents)", xlim=(0, 200))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Median of 9 searches", loc="left", fontsize=10.5)
    fig.savefig(IMAGE, dpi=140)


if __name__ == "__main__":
    main()
