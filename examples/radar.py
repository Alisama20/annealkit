"""A bicycle behind a truck, seen by a radar with three different pulses."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import annealkit as ak

IMAGE = Path(__file__).parents[1] / "docs" / "images" / "radar.png"
BLUE, RED, GREY = "#2878d8", "#d1495b", "#8a93a0"
SIGNS = 101
METRES = 1.5  # what the light goes and comes back in the time of one sign, 10 ns
TRUCK, BICYCLE, POST = 60.0, 73.5, 120.0  # where they are, in metres
STRENGTH = {TRUCK: 1.0, BICYCLE: 0.04, POST: 0.12}  # of the wave that comes back
NOISE = 0.02  # in each sign that arrives


def listen(pulse: np.ndarray, places: int = 120) -> np.ndarray:
    """Return how strong is what comes from each distance, in decibels below the truck."""
    comes = np.random.default_rng(1).normal(0, NOISE, places + len(pulse))
    for where, strength in STRENGTH.items():
        k = round(where / METRES)
        comes[k : k + len(pulse)] += strength * pulse
    seen = np.correlate(comes, pulse, "valid")[:places] / len(pulse)
    return 20 * np.log10(np.abs(seen) + 1e-4)


def main() -> None:
    near = 12  # what is up to 18 m from the truck has to be clean
    pulses = {
        "random signs": np.random.default_rng(0).choice([-1, 1], SIGNS),
        "low echoes everywhere": ak.walk(ak.Pulse(SIGNS, mirror=True), runs=8, seed=0).state,
        f"almost no echoes up to {near * METRES:.0f} m": ak.walk(
            ak.Pulse(SIGNS, near=near), runs=8, seed=0
        ).state,
    }
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.4), layout="constrained", sharex=True)
    distance = METRES * np.arange(120)
    clean = []
    for ax, (name, pulse) in zip(axes, pulses.items(), strict=True):
        echo = np.correlate(pulse, pulse, "full")[SIGNS:]
        seen = listen(pulse)
        bike = seen[round(BICYCLE / METRES)]
        k = round(TRUCK / METRES)
        others = np.delete(seen[k - near : k + near + 1], [near, near + round(13.5 / METRES)])
        clean.append(bike - others.max())
        print(f"{name}: sum of squares {(echo**2).sum()}, largest echo {np.abs(echo).max()}, "
              f"near ones {np.abs(echo[:near]).max()}, "
              f"the bicycle is {clean[-1]:+.0f} dB over what is around")  # fmt: skip
        ax.fill_between(distance, -60, seen, step="mid", color=GREY, alpha=0.45, lw=0)
        ax.step(distance, seen, where="mid", color="0.35", lw=0.8)
        for where, color, label in (
            (TRUCK, BLUE, "truck"), (BICYCLE, RED, "bicycle"), (POST, BLUE, "post")
        ):  # fmt: skip
            y = seen[round(where / METRES)]
            ax.plot(where, y, "o", color=color, ms=6)
            ax.annotate(label, (where, y), (6, 3), textcoords="offset points", color="0.15")
        ax.set(ylim=(-60, 8), ylabel="dB")
        ax.set_title(name, loc="left", fontsize=10.5)
    axes[-1].set(xlabel="distance (m)", xlim=(0, 178))
    fig.savefig(IMAGE, dpi=140)
    assert clean[2] > 3 > 0 > clean[1] > clean[0]


if __name__ == "__main__":
    main()
