"""How to share the steps among the temperatures.

An annealing should be slower where the problem has more specific heat, because there it has more
to decide. The steps at each temperature are proportional to a power of the heat, and this script
compares some powers in three problems. The excess is over the best state that it knows.
"""

import numpy as np
from known_optima import QAPLIB, read, transport, transport_change

import annealkit as ak
from annealkit import annealing

SIDE = 6


def energy(spin, near, bond):
    """Return the energy of a spin glass."""
    total = 0.0
    for i in range(len(spin)):
        for k in range(near.shape[1]):
            total -= bond[i, k] * (2 * spin[i] - 1) * (2 * spin[near[i, k]] - 1) / 2
    return total


def energy_change(spin, move, near, bond):
    i, field = move[0], 0.0
    for k in range(near.shape[1]):
        field += bond[i, k] * (2 * spin[near[i, k]] - 1)
    return 2 * field * (2 * spin[i] - 1)


def spin_glass(seed: int) -> ak.Problem:
    """Return a cube of magnets where each two neighbours want to be equal or different."""
    rng = np.random.default_rng(seed)
    n = SIDE**3
    where = np.stack(np.unravel_index(np.arange(n), (SIDE,) * 3))
    near, bond = np.empty((n, 6), int), np.empty((n, 6))
    for axis in range(3):
        next_one = where.copy()
        next_one[axis] = (next_one[axis] + 1) % SIDE
        other = np.ravel_multi_index(tuple(next_one), (SIDE,) * 3)
        strength = rng.normal(size=n)
        near[:, axis], bond[:, axis] = other, strength
        near[other, axis + 3], bond[other, axis + 3] = np.arange(n), strength
    return ak.Problem(energy, np.zeros(n, int), ak.flip, change=energy_change, data=(near, bond))


def main() -> None:
    a, b = np.array(read(QAPLIB, "nug30.dat").split(), dtype=float)[1:].reshape(2, 30, 30)
    maps = [np.random.default_rng(k).random((200, 2)) for k in range(4)]
    problems = {
        "tours of 200 places": ([ak.Tour(one) for one in maps], 5000 * 200),
        "30 factories": (
            [ak.Problem(transport, np.arange(30), ak.swap, change=transport_change, data=(a, b))],
            20_000 * 30,
        ),
        "spin glass 6 x 6 x 6": ([spin_glass(k) for k in range(4)], 5000 * 216),
    }
    powers = (0, 0.25, 0.5, 1)
    print("mean excess, in %, for each power of the heat")
    print(" " * 22 + "".join(f"{p:>15}" for p in powers))
    for name, (group, steps) in problems.items():
        runs = 1024 // len(group)
        rows = []
        for power in powers:
            annealing.POWER = power
            rows.append(
                [ak.anneal(one, steps=steps, team=1, runs=runs, seed=0).costs for one in group]
            )
        costs = np.array(rows)  # power, problem, run
        best = costs.min(axis=(0, 2))
        excess = 100 * (costs / best[:, None] - 1) * np.sign(best)[:, None]
        mean, error = excess.mean(axis=(1, 2)), excess.std(axis=2).mean(axis=1) / 32
        print(
            f"{name:22s}" + "".join(f"{m:8.3f} ±{e:.3f}" for m, e in zip(mean, error, strict=True))
        )
        # The other powers are at most a bit better, apart from the errors of the two means.
        k = int(np.argmin(mean))
        assert mean[1] < 1.1 * mean[k] + 3 * np.hypot(error[1], error[k])


if __name__ == "__main__":
    main()
