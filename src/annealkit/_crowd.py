"""A crowd of points that copy the differences between them: the method L-SHADE."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.intp]


class Crowd:
    """The differential evolution of R. Tanabe and A. Fukunaga, that adapts its two numbers alone.

    It gets smaller with the time. An option comes from one of the members that make each point.
    """

    def __init__(self, x: Floats, options: Ints, rng: Any, best: float = 0.15) -> None:
        self.x, self.options, self.rng, self.best = x, options, rng, best
        self.old, self.other = x[:0], options[:0]
        self.length, self.cross = np.full(6, 0.5), np.full(6, 0.5)
        self.place = 0

    def ask(self, order: Ints) -> tuple[Floats, Ints]:
        """Return a new point for each member. The order goes from the best to the worst."""
        rng, x = self.rng, self.x
        m, n = x.shape
        kind = rng.integers(len(self.length), size=m)
        length, bad = np.empty(m), np.ones(m, dtype=bool)
        while bad.any():
            angle = np.pi * (rng.random(bad.sum()) - 0.5)
            length[bad] = self.length[kind[bad]] + 0.1 * np.tan(angle)
            bad = length <= 0
        self.f = np.minimum(length, 1)
        self.c = np.clip(rng.normal(self.cross[kind], 0.1), 0, 1)
        top = order[rng.integers(max(2, round(self.best * m)), size=m)]
        one = (np.arange(m) + rng.integers(1, m, size=m)) % m
        pool = np.concatenate([x, self.old])
        two = rng.integers(len(pool), size=m)
        new = x + self.f[:, None] * (x[top] - x + x[one] - pool[two])
        new = np.where(new < 0, x / 2, np.where(new > 1, (1 + x) / 2, new))
        k = self.options.shape[1]
        take = rng.random((m, n + k)) < self.c[:, None]
        take[np.arange(m), rng.integers(n + k, size=m)] = True
        many = np.concatenate([self.options, self.other])
        parents = np.stack([self.options[top], self.options[one], many[two]])
        which = rng.integers(3, size=(m, k))
        options = np.take_along_axis(parents, which[None], axis=0)[0]
        return (
            np.where(take[:, :n], new, x),
            np.where(take[:, n:], options, self.options),
        )

    def tell(self, x: Floats, options: Ints, win: NDArray[np.bool_], gain: Floats) -> None:
        """Change the members that lose. The gain says how much better each new point is."""
        better = gain > 0
        if better.any():
            weight = gain[better] / gain[better].max()
            weight /= weight.sum()
            f, c = self.f[better], self.c[better]
            self.length[self.place] = weight @ f**2 / (weight @ f)
            self.cross[self.place] = weight @ c**2 / max(weight @ c, 1e-300)
            self.place = (self.place + 1) % len(self.length)
            self.old = np.concatenate([self.old, self.x[better]])
            self.other = np.concatenate([self.other, self.options[better]])
        self.x = np.where(win[:, None], x, self.x)
        self.options = np.where(win[:, None], options, self.options)

    def keep(self, best: Ints) -> None:
        """Take out all the members but these ones."""
        self.x, self.options = self.x[best], self.options[best]
        if len(self.old) > 2 * len(best):
            some = self.rng.permutation(len(self.old))[: 2 * len(best)]
            self.old, self.other = self.old[some], self.other[some]
