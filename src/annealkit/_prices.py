"""What it costs to go over a limit."""

from __future__ import annotations

import numpy as np

from annealkit._space import Floats


class Prices:
    """A price for each limit, that goes up while the answer is over it.

    It is the augmented Lagrangian of A. Atamna, A. Auger and N. Hansen (FOGA 2017).
    """

    def __init__(self, n: int, good: Floats) -> None:
        low, high = np.percentile(good, [25, 75], axis=0)
        middle = np.median(np.abs(good), axis=0)
        wide = np.maximum(high - low, 1e-6 * np.where(middle > 0, middle, 1.0))
        self.n, self.up = n, 2 ** (1 / n)
        self.price = np.zeros(good.shape[1] - 1)
        self.force = 2 * wide[0] / (5 * n * wide[1:] ** 2)
        self.last: tuple[float, Floats] | None = None

    def __call__(self, rows: Floats) -> Floats:
        """Return the cost with what the limits cost."""
        cost, limits = rows[:, 0], rows[:, 1:]
        push = self.price + self.force * limits
        with np.errstate(invalid="ignore"):
            extra = np.where(
                push > 0,
                limits * (self.price + self.force * limits / 2),
                -(self.price**2) / (2 * self.force),
            ).sum(axis=1)
            return np.asarray(np.where(np.isfinite(rows).all(axis=1), cost + extra, np.inf))

    def learn(self, row: Floats) -> None:
        """Change the prices with the mean of the best points."""
        if not np.isfinite(row).all():
            return
        limits = row[1:]
        now = float(self(row[None])[0])
        if self.last is not None:
            before, old = self.last
            more = (self.force * limits**2 < 3 * abs(now - before) / self.n) | (
                5 * np.abs(limits - old) < np.abs(old)
            )
            change = np.where(more, self.up**0.25, 1 / self.up)
            self.force = np.clip(self.force * change, 1e-100, 1e100)
        self.price = np.maximum(self.price + self.force * limits / 5, 0)
        self.last = now, limits
