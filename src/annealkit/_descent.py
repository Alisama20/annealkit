"""Go down from a point with derivatives, for the real variables."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from annealkit._judge import Judge
from annealkit._space import Floats, Ints


class Stalled(Exception):
    """There is no reason to go on."""


NARROW = (1e-8,)
FUNNEL = (0.1, 0.01, 1e-8)
PATIENCE = 8


class Slope:
    """The cost and the limits along the real variables, with derivatives of some width."""

    def __init__(
        self, judge: Judge, z: Floats, options: Ints, most: float, row: Floats | None
    ) -> None:
        self.judge, self.z, self.options = judge, z.copy(), options
        self.real = judge.space.real
        self.end = judge.calls + most
        self.edge = 1e-11 * judge.size  # to stay a little inside of the limits
        self.at, self.here = z[self.real].copy(), row  # the best point, and what it costs
        self.lowest = np.inf, np.inf

    def begin(self, width: float) -> None:
        """Begin again with derivatives of another width."""
        self.width = width
        self.wait = np.inf
        self.low = np.inf, np.inf
        self.over = np.inf  # how much it goes over the limits while it comes closer
        self.x = self.at
        self.rows = {} if self.here is None else {self.x.tobytes(): self.here}
        self.slopes: dict[bytes, Floats] = {}
        self.first = float(self.row(self.x)[0])
        self.scale = 1 / max(float(np.linalg.norm(self.slope(self.x)[0])), 1e-300)

    def many(self, x: Floats) -> Floats:
        """Call the cost in some points."""
        if self.judge.calls >= min(self.end, self.wait):
            raise Stalled
        z = np.repeat(self.z[None], len(x), axis=0)
        z[:, self.real] = np.clip(x, 0, 1)
        rows = self.judge(z, np.repeat(self.options[None], len(x), axis=0))
        if not np.isfinite(rows).all():
            raise Stalled
        order, bad, cost = self.judge.rank(rows)
        low = float(bad[order[0]]), float(cost[order[0]])
        self.lowest = min(self.lowest, low)
        if low < self.low:
            self.low = low
            self.at, self.here = np.clip(x[order[0]], 0, 1), rows[order[0]]
            self.over = np.inf
            self.wait = self.judge.calls + PATIENCE * (len(self.real) + 1) + 10
        elif len(x) == 1 and low[0] < self.over / 2:
            self.over = low[0]
            self.wait = self.judge.calls + PATIENCE * (len(self.real) + 1) + 10
        return rows

    def row(self, x: Floats) -> Floats:
        """Return the cost and the limits of one point."""
        name = x.tobytes()
        if name not in self.rows:
            row = self.many(x[None])[0]
            self.rows = {name: row}
        return self.rows[name]

    def slope(self, x: Floats) -> Floats:
        """Return the derivatives of the cost and the limits."""
        name = x.tobytes()
        if name not in self.slopes:
            base = self.row(x)
            x = np.clip(x, 0, 1)
            step = np.where(x < 0.5, self.width, -self.width)
            self.slopes = {name: ((self.many(x + np.diag(step)) - base) / step[:, None]).T}
        return self.slopes[name]

    def down(self) -> None:
        """Go to the bottom with the method SLSQP of SciPy."""
        size = self.judge.size
        limits: Any = {
            "type": "ineq",
            "fun": lambda x: -(self.row(x)[1:] + self.edge) / size,
            "jac": lambda x: -self.slope(x)[1:] / size[:, None],
        }
        minimize(
            lambda x: (self.row(x)[0] - self.first) * self.scale,
            self.x,
            jac=lambda x: self.slope(x)[0] * self.scale,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(self.x),
            constraints=limits if self.judge.count else [],
            options={"ftol": 1e-16 if self.width < 1e-6 else 1e-3 * self.width, "maxiter": 10_000},
        )


def descend(
    judge: Judge,
    z: Floats,
    options: Ints,
    most: float,
    widths: tuple[float, ...] = NARROW,
    row: Floats | None = None,
) -> tuple[float, float]:
    """Go down from a point. A wide derivative does not see the small holes."""
    slope = Slope(judge, z, options, most, row)
    for width in widths:
        try:
            slope.begin(width)
            slope.down()
        except Stalled:
            pass
    return slope.lowest
