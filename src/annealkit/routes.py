"""The shortest routes of some vehicles that bring something to all the places."""

from __future__ import annotations

import warnings
from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike

from annealkit.problem import Array, Moves, Problem, below

FAR = 0.2
"""How often a move looks at any place, and not only at the near ones."""


@numba.njit(nogil=True)
def _cost(
    state: Array, near: Array, where: Array, load: Array, limits: Array, fines: Array
) -> float:
    """Add the length of the routes, and a fine for the ones that break a limit.

    The state has all the routes in one line. A number that is not a place, but larger, is the
    return to the depot, and the depot is the last row of the distances.
    """
    n = len(load)
    total = way = full = 0.0
    now = n
    for k in range(len(state) + 1):
        place = min(state[k], n) if k < len(state) else n
        way += where[now, place]
        now = place
        if place < n:
            full += load[place]
            continue
        total += way
        if full > limits[0]:
            total += fines[0] + fines[1] * (full - limits[0])
        if way > limits[1]:
            total += fines[0] + fines[2] * (way - limits[1])
        way = full = 0.0
    return total


@numba.njit(nogil=True)
def _propose(rng: Any, state: Array, near: Array, *data: Any) -> tuple[int, int, int, int]:
    n = len(state)
    i = below(rng, n)
    j = below(rng, n)
    place = state[i]
    if place < len(near) and rng.random() >= FAR:
        other = near[place, below(rng, near.shape[1])]
        j = 0
        while state[j] != other:
            j += 1
    kind = below(rng, 10)  # 0 to 3 is a piece, 4 to 6 turns around, and 7 to 9 two change places
    length = 1 + below(rng, 3) if kind < 4 else (0 if kind < 7 else -1)
    return length, i, j, below(rng, 2)


@numba.njit(nogil=True)
def _apply(state: Array, move: tuple[int, int, int, int], *data: Any) -> None:
    length, i, j, turned = move
    n = len(state)
    if length < 0:
        state[i], state[j] = state[j], state[i]
    elif length == 0:
        i, j = min(i, j) + 1, max(i, j)
        while i < j:
            state[i], state[j] = state[j], state[i]
            i += 1
            j -= 1
    elif i + length <= n and not i <= j < i + length:
        piece = (state[i], state[min(i + 1, n - 1)], state[min(i + 2, n - 1)])
        if j < i:
            for k in range(i - 1, j, -1):
                state[k + length] = state[k]
            first = j + 1
        else:
            for k in range(i + length, j + 1):
                state[k - length] = state[k]
            first = j - length + 1
        for k in range(length):
            state[first + k] = piece[length - 1 - k if turned else k]


class Routes(Problem):
    """The shortest routes of some vehicles that leave from a depot and visit all the places.

    Parameters
    ----------
    points
        Where the depot is, in the first row, and where the places are, in the other ones.
    load
        What the vehicles bring to each place, without the depot.
    capacity
        How much fits in a vehicle.
    vehicles
        How many vehicles there are. Some of them can stay in the depot. By default, one more than
        what is necessary for the whole load.
    longest
        The maximum length of a route.
    distances
        The length, the time or the price between each two places, instead of the points. The depot
        is the first row. It can be different in each direction.
    neighbours
        A move joins one place with one of the nearest ones. How many of them to use.

    Notes
    -----
    An overloaded vehicle is possible while it is hot, but it has a fine, so it disappears when it
    cools. If there is still one at the end, there is a warning.

    Examples
    --------
    >>> import annealkit as ak
    >>> town = [[0, 0], [2, 0], [2, 1], [-3, 0], [-3, 1]]
    >>> found = ak.anneal(ak.Routes(town, load=[5, 4, 3, 6], capacity=10), seed=0)
    >>> [route.tolist() for route in found.state], round(found.cost, 3)
    ([[1, 2], [3, 4]], 12.398)
    """

    def __init__(
        self,
        points: ArrayLike | None = None,
        load: ArrayLike = (),
        capacity: float = np.inf,
        vehicles: int | None = None,
        *,
        longest: float = np.inf,
        distances: ArrayLike | None = None,
        neighbours: int = 10,
    ) -> None:
        if (points is None) == (distances is None):
            raise ValueError("give the points or the distances")
        if points is not None:
            where = np.asarray(points, dtype=float)
            if where.ndim != 2:
                raise ValueError("points needs a row for each place")
            table = np.sqrt(((where[:, None] - where[None]) ** 2).sum(axis=-1))
        else:
            table = np.array(distances, dtype=float)
            if table.ndim != 2 or len(table) != table.shape[1]:
                raise ValueError("distances must be a square table")
        load = np.array(load, dtype=float)
        n = len(table) - 1
        if n < 2:
            raise ValueError("it needs a depot and at least two places")
        if load.shape != (n,):
            raise ValueError("load needs a number for each place, without the depot")
        if not (np.isfinite(table).all() and np.isfinite(load).all() and (load >= 0).all()):
            raise ValueError("the distances and the loads must be finite, and no load is negative")
        if load.max() > capacity:
            raise ValueError("there is a load that does not fit in a vehicle")
        if vehicles is None:
            vehicles = 1 + max(1, int(np.ceil(load.sum() / capacity)))
        if vehicles < 1 or load.sum() > vehicles * capacity:
            raise ValueError("the load does not fit in the vehicles")
        table = np.roll(table, -1, axis=(0, 1))  # the depot is the last one
        if longest < (table[n, :n] + table[:n, n]).max():
            raise ValueError("there is a place that is too far for the longest route")
        near = np.argsort(table[:n, :n] + np.diag(np.full(n, np.inf)), axis=1, kind="stable")
        self.capacity, self.longest = float(capacity), float(longest)
        self._both = np.array_equal(table, table.T)
        fine = float(table.max())
        fines = [fine, fine / max(load.mean(), 1e-300), 1.0]
        super().__init__(
            _cost,
            np.arange(n + vehicles - 1),
            Moves(_propose, _apply),
            data=(near[:, : min(neighbours, n - 1)], table, load, [capacity, longest], fines),
        )

    def begin(self, rng: np.random.Generator) -> Array:
        """Return random routes."""
        return rng.permutation(self.start)

    def answer(self, state: Array) -> list[Array]:  # type: ignore[override]
        """Return the places of each route, in order. The depot is the place 0."""
        n = len(self.data[2])
        routes = [part[part < n] + 1 for part in np.split(state, np.flatnonzero(state >= n))]
        if self._both:  # the two directions are the same route
            routes = [r[::-1] if len(r) and r[0] > r[-1] else r for r in routes]
        routes = sorted((route for route in routes if len(route)), key=lambda route: int(route[0]))
        if any(self._broken(route) for route in routes):
            warnings.warn(
                "a vehicle has too much load or its route is too long: use more steps or vehicles",
                stacklevel=3,
            )
        return routes

    def _broken(self, route: Array) -> bool:
        return self.load(route) > self.capacity or self.length([route]) > self.longest

    def load(self, route: ArrayLike) -> float:
        """Return the load of a route."""
        return float(self.data[2][np.asarray(route) - 1].sum())

    def length(self, routes: list[ArrayLike] | list[Array]) -> float:
        """Return the length of some routes, each one from the depot and back to it."""
        ways = [np.concatenate([[-1], np.asarray(route) - 1, [-1]]) for route in routes]
        return float(sum(self.data[1][way[:-1], way[1:]].sum() for way in ways))
