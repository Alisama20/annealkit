"""The length of a tour at a temperature, without a simulation."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

from annealkit.problem import Array
from annealkit.tour import Tour

Floats = NDArray[np.float64]

MOST = 5000
"""How many times the places can speak before giving up."""


@numba.njit(nogil=True)
def _without(weight: Array, skip: int, i: int) -> float:
    """Return the logarithm of the sum of the weights divided by the sum of their pairs."""
    first = second = -np.inf
    for j in range(len(weight)):
        if j not in (skip, i):
            if weight[j] > first:
                first, second = weight[j], first
            elif weight[j] > second:
                second = weight[j]
    one = two = 0.0
    for j in range(len(weight)):
        if j not in (skip, i):
            # Only the largest one can be cut by the limit, and then its value is not important.
            x = np.exp(min(weight[j] - second, 300.0))
            two += one * x
            one += x
    return float(np.log(one / two) - second)


@numba.njit(nogil=True)
def _listen(distances: Array, temperature: float, need: Array, out: Array) -> float:
    """Update what each place says to the others, and return the largest change.

    ``need[i, j]`` is the logarithm of how much the place i needs the road to j, if it only listens
    to the others. A tour uses two roads of each place. So it is the weight of using one of the
    other roads, divided by the weight of using two.
    """
    n = len(distances)
    worst = 0.0
    weight, x = np.empty(n), np.empty(n)
    one, two = np.empty(n + 1), np.empty(n + 1)
    for i in range(n):
        a = b = -1  # the two roads with the largest weights
        for j in range(n):
            weight[j] = need[j, i] - distances[i, j] / temperature
            if j != i:
                if a < 0 or weight[j] > weight[a]:
                    a, b = j, a
                elif b < 0 or weight[j] > weight[b]:
                    b = j
        for j in range(n):
            x[j] = np.exp(min(weight[j] - weight[b], 300.0)) if j != i else 0.0
        # The sum of the weights after j and of their products in pairs, and the same before j.
        one[n] = two[n] = 0.0
        for j in range(n - 1, -1, -1):
            two[j] = two[j + 1] + x[j] * one[j + 1]
            one[j] = one[j + 1] + x[j]
        first = second = 0.0
        for j in range(n):
            if j != i:
                if j in (a, b):
                    new = _without(weight, j, i)
                else:
                    pairs = second + two[j + 1] + first * one[j + 1]
                    new = np.log((first + one[j + 1]) / pairs) - weight[b]
                worst = max(worst, abs(new - need[i, j]))
                out[i, j] = (new + need[i, j]) / 2
            second += x[j] * first
            first += x[j]
    return worst


@numba.njit(nogil=True)
def _length(distances: Array, temperature: float, need: Array) -> float:
    total = 0.0
    for i in range(len(distances)):
        for j in range(i):
            x = need[i, j] + need[j, i] - distances[i, j] / temperature
            if x > -700:
                total += distances[i, j] / (1 + np.exp(-x))
    return total


def _solve(distances: Array, temperature: float, need: Any) -> tuple[Any, float]:
    before = 0.0
    for k in range(MOST):
        out = np.zeros_like(need)
        change = _listen(distances, temperature, need, out)
        need = out
        # If a road is always used, how much it is needed never stops growing, and then the length
        # says when to finish.
        if k % 10 == 9 or change < 1e-8:
            length = _length(distances, temperature, need)
            if change < 1e-8 or abs(length - before) < 1e-10 * length:
                return need, length
            before = length
    raise RuntimeError(f"no solution at the temperature {temperature:g}, it is too low")


def expected_length(tour: Tour, temperatures: ArrayLike) -> Floats:
    """Return the mean length of the tours at each temperature, without a simulation.

    Each place decides which two roads to use from what the others need. This is the cavity method
    of the physics of glasses. It has no parameters.

    Parameters
    ----------
    tour
        The places.
    temperatures
        Positive numbers.

    Notes
    -----
    It is exact for many places if the temperature is much higher than the distance between
    neighbours. At low temperatures it is some percent too short, because it does not know that
    the roads must make only one tour. It needs a time proportional to the square of the places.

    Examples
    --------
    >>> import annealkit as ak
    >>> cities = np.random.default_rng(0).random((200, 2))
    >>> tour = ak.Tour(cities)
    >>> print(ak.expected_length(tour, [0.5, 0.1]).round(2))
    [85.04 34.4 ]
    >>> print(ak.equilibrium(tour, [0.5, 0.1], seed=0).cost.round(2))
    [85.12 34.93]
    """
    plan = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if plan.ndim != 1 or not (plan > 0).all():
        raise ValueError("the temperatures must be positive")
    distances = tour.distances
    need = np.zeros_like(distances)
    out = np.empty(len(plan))
    before = None
    for k in np.argsort(-plan):  # from hot to cold, each one begins from the one before
        if before is not None:
            need *= before / plan[k]
        need, out[k] = _solve(distances, plan[k], need)
        before = plan[k]
    return out
