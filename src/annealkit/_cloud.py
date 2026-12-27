"""A cloud of points that learns the shape of the valley: the method CMA-ES."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

Floats = NDArray[np.float64]


class Cloud:
    """A normal distribution that moves to where the cost is low.

    It is the evolution strategy of N. Hansen with the covariance matrix, with weights that are also
    negative (arXiv:1604.00772). For the variables with steps it keeps some probability of taking
    another step (R. Hamano and others, GECCO 2022).
    """

    def __init__(
        self, mean: Floats, step: float, number: int, steps: Floats, options: list[int], rng: Any
    ) -> None:
        n = len(mean)
        self.mean, self.step, self.number, self.rng = mean.copy(), step, number, rng
        half = number // 2
        raw = math.log((number + 1) / 2) - np.log(np.arange(1, number + 1))
        good, bad = raw[:half], raw[half:]
        mass = good.sum() ** 2 / (good**2).sum()
        self.mass = mass
        self.good = good / good.sum()
        self.one = 2 / ((n + 1.3) ** 2 + mass)
        self.many = min(1 - self.one, 2 * (0.25 + mass + 1 / mass - 2) / ((n + 2) ** 2 + mass))
        other = bad.sum() ** 2 / max((bad**2).sum(), 1e-300)
        limit = min(1 + self.one / self.many, 1 + 2 * other / (other + 2),
                    (1 - self.one - self.many) / (n * self.many))  # fmt: skip
        self.weights = np.concatenate([self.good, limit * bad / max(-bad.sum(), 1e-300)])
        self.slow = (mass + 2) / (n + mass + 5)
        self.damp = 1 + self.slow + 2 * max(0, math.sqrt((mass - 1) / (n + 1)) - 1)
        self.slide = (4 + mass / n) / (n + 4 + 2 * mass / n)
        self.typical = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
        self.pull, self.push = np.zeros(n), np.zeros(n)
        self.matrix = np.eye(n)
        self.axes, self.widths = np.eye(n), np.ones(n)
        self.scale = np.ones(n)
        self.steps = steps  # how many steps each variable has, and zero for real numbers
        self.margin = 1 / (n * number)
        self.whole = np.flatnonzero(steps > 0)
        self.chances = [np.full(k, 1 / k) for k in options]
        self.learn = mass / (mass + 2 + sum(options))
        self.age = self.fresh = 0
        self.narrow = False
        self.rest = max(1, int(1 / ((self.one + self.many) * n * 10)))

    def ask(self) -> tuple[Floats, NDArray[np.intp]]:
        """Return some points, and the options that each one takes."""
        self.taken = np.zeros((self.number, len(self.chances)), dtype=np.intp)
        for i, chance in enumerate(self.chances):
            self.taken[:, i] = self.rng.choice(len(chance), size=self.number, p=chance)
        self.noise = self.rng.standard_normal((self.number, len(self.mean)))
        self.moves = (self.noise * self.widths) @ self.axes.T
        return self.mean + self.step * self.scale * self.moves, self.taken

    def tell(self, order: NDArray[np.intp]) -> None:
        """Learn from the points, from the best to the worst."""
        n = len(self.mean)
        self.age += 1
        moves, noise = self.moves[order], self.noise[order]
        half = len(self.good)
        ahead = self.good @ moves[:half]
        self.mean += self.step * self.scale * ahead
        quiet = self.axes @ (self.good @ noise[:half])
        self.pull = (1 - self.slow) * self.pull + math.sqrt(
            self.slow * (2 - self.slow) * self.mass
        ) * quiet
        size = float(np.linalg.norm(self.pull))
        steady = (
            size / math.sqrt(1 - (1 - self.slow) ** (2 * self.age))
            < (1.4 + 2 / (n + 1)) * self.typical
        )
        self.push = (1 - self.slide) * self.push + steady * math.sqrt(
            self.slide * (2 - self.slide) * self.mass
        ) * ahead
        weights = self.weights.copy()
        bad = weights < 0
        weights[bad] *= n / np.maximum((noise[bad] ** 2).sum(axis=1), 1e-300)
        lost = (1 - steady) * self.one * self.slide * (2 - self.slide)
        keep = 1 + lost - self.one - self.many * self.weights.sum()
        self.matrix *= keep
        self.matrix += self.one * np.outer(self.push, self.push)
        self.matrix += self.many * (moves.T * weights) @ moves
        self.step *= math.exp(min(1, self.slow / self.damp * (size / self.typical - 1)))
        if self.age - self.fresh >= self.rest:
            self.turn()
        if len(self.whole):
            self.jump()
        for i, chance in enumerate(self.chances):
            seen = np.bincount(self.taken[order[:half], i], self.good, len(chance))
            low = min(1 / len(chance), 1 / (self.number * (len(chance) - 1) * len(self.chances)))
            new = np.maximum(chance + self.learn * (seen - chance), low)
            self.chances[i] = new / new.sum()

    def turn(self) -> None:
        """Find the axes of the cloud."""
        self.fresh = self.age
        self.matrix = (self.matrix + self.matrix.T) / 2
        values, self.axes = np.linalg.eigh(self.matrix)
        self.widths = np.sqrt(np.maximum(values, 1e-300))
        self.narrow = values[0] <= 0 or values[-1] > 1e14 * values[0]

    def jump(self) -> None:
        """Keep some probability of another step in the variables that have steps."""
        at, steps = self.whole, self.steps[self.whole]
        mean = self.mean[at]
        width = self.spread[at]
        low = np.floor(mean * steps) / steps  # the cell where the mean is
        near = np.where(mean - low < low + 1 / steps - mean, low, low + 1 / steps)
        inside = (near > 1e-9) & (near < 1 - 1e-9)
        # The distance to the closest border cannot be more than this number of deviations.
        far = -ndtri(self.margin / 2) * width
        out = inside & (np.abs(mean - near) > far)
        side = np.where(mean < near, -1.0, 1.0)
        self.mean[at] = np.where(out, near + side * far, mean)
        least = 0.35 / steps / -ndtri(self.margin / 2)
        self.scale[at] *= np.maximum(1, least / np.maximum(width, 1e-300))

    @property
    def spread(self) -> Floats:
        """Standard deviation in each variable."""
        return np.asarray(self.step * self.scale * np.sqrt(np.diag(self.matrix)))
