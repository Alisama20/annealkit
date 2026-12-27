"""It calls the cost of the user and keeps the best point."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import numpy as np

from annealkit._space import Floats, Ints, Space

Map = Callable[..., Iterable[Any]]


class Enough(Exception):
    """There are no more calls, or the cost is already the goal."""


def call(cost: Callable[..., Any], values: Any) -> Any:
    """Call the cost. It is a function of the module so that other processes can also use it."""
    return cost(**values) if isinstance(values, dict) else cost(values)


def flat(numbers: Any) -> Floats:
    """Return some numbers as an array. If one is not a number, it is the worst one."""
    x = np.atleast_1d(np.asarray(numbers, dtype=float)).ravel()
    return np.where(np.isnan(x), np.inf, x)


class Judge:
    """Calls the cost, counts the calls and keeps the best point.

    A row has what the cost returns: the cost, and then the limits.
    """

    goals = 1

    def __init__(
        self, cost: Callable[..., Any], space: Space, calls: int, goal: float, run: Map
    ) -> None:
        self.cost, self.space, self.left, self.goal, self.run = cost, space, calls, goal, run
        self.calls = 0
        self.count = 0  # how many limits there are
        self.known = False  # if some call said already how many
        self.size = np.ones(0)  # what is a normal value of each limit
        self.fresh = 0  # how many points of the last call were new
        self.best: tuple[float, float] = (np.inf, np.inf)
        self.where: tuple[Floats, Ints] | None = None
        self.limits = np.zeros(0)
        self.seen: dict[bytes, Floats] = {}  # only if there are no real variables

    def read(self, answer: Any) -> tuple[Floats, Floats | None]:
        """Return the cost and the limits. None means that it did not say them."""
        cost, limits = answer if isinstance(answer, tuple) else (answer, None)
        try:
            number = float(cost)
        except TypeError:
            if np.size(cost) < 2:
                raise
            raise ValueError("the cost must be one number. For several costs use pareto") from None
        return flat(number), None if limits is None else flat(limits)

    def rows(self, answers: list[Any]) -> list[Floats]:
        """Put what the cost returns as arrays: the cost and then the limits."""
        pairs = [self.read(answer) for answer in answers]
        for cost, limits in pairs:
            if not self.known and (limits is not None or np.isfinite(cost).all()):
                self.known, self.count = True, 0 if limits is None else len(limits)
                self.size = np.ones(self.count)
        rows = []
        for cost, limits in pairs:
            if (0 if limits is None else len(limits)) != self.count:
                if np.isfinite(cost).all():
                    raise ValueError("the cost must always return the same number of limits")
                limits = np.full(self.count, np.inf)
            rows.append(cost if limits is None else np.concatenate([cost, limits]))
        return [self.full(row) for row in rows]

    def full(self, row: Floats) -> Floats:
        """Return a row with all its numbers, also if it is from before knowing how many."""
        size = max(self.goals, 1) + self.count
        return row if len(row) == size else np.full(size, np.inf)

    def bad(self, rows: Floats) -> Floats:
        """How much each point goes over the limits."""
        return np.asarray(np.maximum(rows[:, self.goals :] / self.size, 0).sum(axis=1))

    def keep(self, z: Floats, options: Ints, row: Floats) -> None:
        """Keep the point if it is the best one."""
        low = float(self.bad(row[None])[0]), float(row[0])
        if low < self.best and low[1] < np.inf:
            self.best = low
            self.where = z.copy(), options.copy()
            self.limits = row[1:]

    def __call__(self, z: Floats, options: Ints) -> Floats:
        """Return the cost and the limits of some points, one in each row."""
        names = [
            self.name(*point) if self.space.finite else b""
            for point in zip(z, options, strict=True)
        ]
        new = list(range(len(z)))
        if self.space.finite:
            new = [i for i, name in enumerate(names) if name not in self.seen]
            new = list({names[i]: i for i in reversed(new)}.values())[::-1]
        most = new[: self.left]
        self.left -= len(most)
        self.calls += len(most)
        self.fresh = len(most)
        values = [self.space.values(z[i], options[i]) for i in most]
        rows = self.rows(list(self.run(partial(call, self.cost), values)))
        for i, row in zip(most, rows, strict=True):
            if self.space.finite:
                self.seen[names[i]] = row
            self.keep(z[i], options[i], row)
        if len(most) < len(new) or (self.best[0] == 0 and self.best[1] <= self.goal):
            raise Enough
        if self.space.finite:
            rows = [self.full(self.seen[name]) for name in names]
        return np.array(rows)

    def name(self, z: Floats, options: Ints) -> bytes:
        """Return the same name for the points with the same values."""
        steps = self.space.steps
        places: Floats = np.minimum(np.floor(z * steps), steps - 1)
        return places.tobytes() + options.tobytes()

    def rescale(self, size: Floats) -> None:
        """Say what is a normal value of each limit."""
        self.size = size
        if self.where is not None and self.best[0] > 0:
            # What goes over the limits is now in other units.
            self.best = float((np.maximum(self.limits, 0) / size).sum()), self.best[1]

    def rank(self, rows: Floats, limit: float = 0.0) -> tuple[Ints, Floats, Floats]:
        """Order the points: first by how much they go over the limits, and then by the cost."""
        bad = self.bad(rows)
        bad = np.where(bad <= limit, 0, bad)
        return np.lexsort((rows[:, 0], bad)), bad, rows[:, 0]

    def lowest(self, rows: Floats) -> tuple[float, float]:
        """Return how much the best point goes over the limits, and its cost."""
        order, bad, cost = self.rank(rows)
        return float(bad[order[0]]), float(cost[order[0]])
