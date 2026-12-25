"""The shortest way that visits all the places."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from annealkit.problem import Array, Function, Moves, Problem, below

FAR_TO_FIND = 0.02
"""How often a move looks at any place, and not only at the near ones, to find the best tour."""
FAR_TO_MEASURE = 0.5
"""The same for the equilibrium. At high temperatures only the far moves change something."""
SMALL = 1500
"""With fewer places, the distances are calculated once and kept in a table."""


def _build(between: Function) -> tuple[Function, Function, Moves]:
    """Return the cost, its change and the moves, for one way of measuring distances.

    The state has two rows: the places in the order of the tour, and where each one is in it.
    """

    @numba.njit(nogil=True)
    def cost(state: Array, where: Array, *rest: Any) -> float:
        order = state[0]
        total = between(where, rest[0], order[-1], order[0])
        for i in range(len(order) - 1):
            total += between(where, rest[0], order[i], order[i + 1])
        return total

    @numba.njit(nogil=True)
    def change(state: Array, move: Any, where: Array, *rest: Any) -> float:
        """Return the new roads minus the old ones."""
        order, box = state[0], rest[0]
        n = len(order)
        length, i, j, turned, _ = move
        c, e = order[j], order[j + 1 if j + 1 < n else 0]
        if length == 0:  # turn around the piece from i + 1 to j
            a, b = order[i], order[i + 1 if i + 1 < n else 0]
            return (
                between(where, box, a, c)
                + between(where, box, b, e)
                - between(where, box, a, b)
                - between(where, box, c, e)
            )
        if length < 0:
            return 0.0
        a, z = order[i], order[(i + length - 1) % n]
        p, q = order[i - 1], order[(i + length) % n]
        near, far = (z, a) if turned else (a, z)
        return (
            between(where, box, p, q)
            + between(where, box, c, near)
            + between(where, box, far, e)
            - between(where, box, p, a)
            - between(where, box, z, q)
            - between(where, box, c, e)
        )

    @numba.njit(nogil=True)
    def any_two(rng: Any, state: Array, *data: Any) -> tuple[int, int, int, int, int]:
        n = state.shape[1]
        i = below(rng, n)
        j = below(rng, n - 1)
        return 0, i, j + (j >= i), 0, 0

    return cost, change, Moves(any_two, _apply)


def _near(far: float) -> Moves:
    """Return the moves that join a place with a near one, or with any one with probability far."""

    @numba.njit(nogil=True)
    def close(
        rng: Any, state: Array, where: Array, box: Any, near: Array
    ) -> tuple[int, int, int, int, int]:
        order, place = state
        n = len(order)
        a = below(rng, n)
        if rng.random() < far:
            b = below(rng, n - 1)
            b += b >= a
        else:
            b = near[a, below(rng, near.shape[1])]
        i, j = place[a], place[b]
        kind = below(rng, 12)
        side = kind & 1
        length = kind // 2 - 2  # a third of the moves for each length, and a half for turning
        if length < 1:
            if j in ((i + 1) % n, (i or n) - 1):
                return -1, 0, 0, 0, 0
            if side:  # join a and b, and the two that come before them
                return 0, (i or n) - 1, (j or n) - 1, 0, 1
            return 0, i, j, 0, 0
        # A piece that has a at one end goes next to b. On which side of b, is also random.
        first = i if side else (i - length + 1) % n
        before = below(rng, 2)
        if (j - first) % n < length:
            return -1, 0, 0, 0, 0
        k = (j or n) - 1 if before else j
        if k == (first or n) - 1 or (k - first) % n < length:
            return -1, 0, 0, 0, 0
        return length, first, k, int(side == before), side

    @numba.njit(nogil=True)
    def odds(state: Array, move: Any, where: Array, box: Any, near: Array) -> float:
        """Compare how often a looks at its old neighbour and at the new one."""
        order = state[0]
        n = len(order)
        length, i, j, turned, side = move
        if length < 0:
            return 1.0
        after = j + 1 if j + 1 < n else 0
        if length == 0:
            nxt = i + 1 if i + 1 < n else 0
            a, old, new = (
                (order[nxt], order[i], order[after]) if side else (order[i], order[nxt], order[j])
            )
        else:
            a, old = (
                (order[i], order[i - 1])
                if side
                else (order[(i + length - 1) % n], order[(i + length) % n])
            )
            new = order[after] if turned == side else order[j]
        return _looks(near, n, a, old, far) / _looks(near, n, a, new, far)

    return Moves(close, _apply, odds)


@numba.njit(nogil=True)
def _looks(near: Array, n: int, a: int, b: int, far: float) -> float:
    """Return the probability that a move looks from a to b."""
    chance = far / (n - 1)
    for city in near[a]:
        if city == b:
            return chance + (1 - far) / near.shape[1]
    return chance


@numba.njit(nogil=True)
def _apply(state: Array, move: Any, *data: Any) -> None:
    order, place = state
    n = len(order)
    length, i, j, turned, _ = move
    if length < 0:
        return
    if length == 0:
        i = i + 1 if i + 1 < n else 0
        inside = (j - i) % n + 1
        if 2 * inside > n:  # turning around the rest gives the same tour
            i, j = (j + 1) % n, (i or n) - 1
            inside = n - inside
        for _ in range(inside // 2):
            a, b = order[i], order[j]
            order[i], order[j] = b, a
            place[b], place[a] = i, j
            i = i + 1 if i + 1 < n else 0
            j = (j or n) - 1
        return
    piece = (order[i], order[(i + 1) % n], order[(i + 2) % n])
    after = (j - i - length + 1) % n
    before = (i - 1 - j) % n
    if after <= before:
        to, step, gap, count = i, 1, length, after
        new = (j - length + 1) % n
    else:
        to, step, gap, count = (i + length - 1) % n, -1, -length, before
        new = (j + 1) % n
    for _ in range(count):
        city = order[(to + gap) % n]
        order[to] = city
        place[city] = to
        to = (to + step) % n
    for k in range(length):
        city = piece[length - 1 - k if turned else k]
        order[(new + k) % n] = city
        place[city] = (new + k) % n


@numba.njit(nogil=True)
def _straight(where: Array, box: float, a: int, b: int) -> float:
    total = 0.0
    for k in range(where.shape[1]):
        x = abs(where[a, k] - where[b, k])
        if box > 0 and 2 * x > box:
            x = box - x
        total += x * x
    return float(np.sqrt(total))


@numba.njit(nogil=True)
def _table(where: Array, box: float, a: int, b: int) -> float:
    return float(where[a, b])


_POINTS = _build(_straight)
_TABLE = _build(_table)
_EXACT = _near(FAR_TO_MEASURE)
# To find the best tour the odds are left out: they would reject good changes.
_QUICK = Moves(_near(FAR_TO_FIND).propose, _apply)


class Tour(Problem):
    """The shortest way that visits all the places once and goes back to the first one.

    Parameters
    ----------
    points
        Where the places are: a row for each one, in 2, 3 or more dimensions.
    distances
        The length, the time or the price between each two places, instead of the points. It must
        be the same in both directions.
    box
        The side of a square without borders: what goes out on one side comes in on the other one.
    neighbours
        A move joins one place with one of the nearest ones. How many of them to use. With 0 the
        moves join any two places, that is the simplest algorithm and also a slow one.

    Notes
    -----
    A move turns around a piece of the tour, or takes one, two or three places in a row to another
    part of it. Once in a while it joins places that are not near, and the probability of accepting
    it takes into account that they are not chosen equally, so the equilibrium is exact.

    Examples
    --------
    >>> import annealkit as ak
    >>> corners = [[0, 0], [1, 1], [0, 1], [1, 0]]
    >>> found = ak.anneal(ak.Tour(corners), seed=0)
    >>> found.state, found.cost
    (array([0, 2, 1, 3]), 4.0)
    """

    def __init__(
        self,
        points: ArrayLike | None = None,
        *,
        distances: ArrayLike | None = None,
        box: float | None = None,
        neighbours: int = 6,
    ) -> None:
        if (points is None) == (distances is None):
            raise ValueError("give the points or the distances")
        if points is not None:
            where = np.array(points, dtype=float, order="C")
            if where.ndim != 2 or not np.isfinite(where).all():
                raise ValueError("points needs a row for each place, with finite numbers")
            if box is not None:
                if box <= 0:
                    raise ValueError("the box must be positive")
                where %= box
        else:
            where = np.array(distances, dtype=float, order="C")
            if box is not None:
                raise ValueError("the box is only for points")
            if where.ndim != 2 or len(where) != where.shape[1] or not np.isfinite(where).all():
                raise ValueError("distances must be a square table of finite numbers")
            if not np.allclose(where, where.T):
                raise ValueError("the distances must be the same in both directions")
        n = len(where)
        if n < 4:
            raise ValueError("it needs at least four places")
        if neighbours < 0:
            raise ValueError("neighbours cannot be negative")
        self.box = box
        cost, change, anywhere = _POINTS if points is not None else _TABLE
        near = _nearest(where, box, min(neighbours, n - 1), points is not None)
        if points is not None and n <= SMALL:  # a table is faster if it fits in the cache
            cost, change, anywhere = _TABLE
            table = self._all(where)
        else:
            table = where
        super().__init__(
            cost,
            np.tile(np.arange(n), (2, 1)),
            _QUICK if neighbours else anywhere,
            exact=_EXACT if neighbours else anywhere,
            change=change,
            data=(table, box or 0.0, near),
        )
        self._where = where if points is not None else None

    def _all(self, where: Array) -> Array:
        apart = np.abs(where[:, None] - where[None])
        if self.box is not None:
            apart = np.minimum(apart, self.box - apart)
        return np.asarray(np.sqrt((apart**2).sum(axis=-1)))

    @property
    def distances(self) -> Array:
        """The distance between each two places."""
        table: Array = self.data[0]
        return table if self._where is None or len(table) <= SMALL else self._all(self._where)

    def begin(self, rng: np.random.Generator) -> Array:
        """Return a random tour."""
        order = rng.permutation(self.size)
        return np.stack([order, np.argsort(order)])

    def answer(self, state: Array) -> Array:
        """Return the places in the order of the tour, from the place 0."""
        order = np.roll(state[0], -state[1, 0])
        if order[1] > order[-1]:  # both directions are the same tour
            order[1:] = order[:0:-1].copy()
        return order

    def length(self, order: ArrayLike) -> float:
        """Return the length of a tour."""
        order = np.asarray(order)
        if sorted(order.tolist()) != list(range(self.size)):
            raise ValueError("a tour visits all the places once")
        return float(self.cost(np.stack([order, order]), *self.data))


def _nearest(where: Array, box: float | None, count: int, points: bool) -> Array:
    n = len(where)
    if not count:
        return np.zeros((n, 1), dtype=np.int64)
    if points:
        _, near = cKDTree(where, boxsize=box).query(where, k=count + 1)
    else:
        near = np.argsort(where, axis=1, kind="stable")[:, : count + 1]
    # A place is not a neighbour of itself, also if there is another one in the same point.
    out = np.empty((n, count), dtype=np.int64)
    for i, row in enumerate(near):
        out[i] = row[row != i][:count]
    return out
