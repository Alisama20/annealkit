"""Which experiments to do, when there are few of them and some knobs to turn."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

from annealkit.problem import Moves, Problem, below

Array = NDArray[Any]

POWER = 10
"""The cost adds the distance of each two experiments to minus this power."""


# A state has two parts: the values of each knob, one after the other, and then a table with the
# square of the distance between each two experiments.


@numba.njit(nogil=True)
def _measure(state: Array, runs: int) -> None:
    """Fill the table with the distances."""
    end = len(state) - runs**2
    for i in range(runs):
        for j in range(runs):
            apart = 0
            for knob in range(0, end, runs):
                apart += (state[knob + i] - state[knob + j]) ** 2
            state[end + i * runs + j] = apart


@numba.njit(nogil=True)
def _propose(rng: Any, state: Array, runs: int, price: Array) -> tuple[int, int]:
    """Choose two experiments and a knob, to change their values.

    Half of the times the two values are consecutive, that is a small move.
    """
    knob = below(rng, len(state) // runs - runs) * runs
    i = below(rng, runs)
    if rng.random() < 0.5:
        j = below(rng, runs - 1)
        return knob + i, knob + j + (j >= i)
    wanted = state[knob + i] + (1 if rng.random() < 0.5 else -1)
    for j in range(runs):
        if state[knob + j] == wanted:
            return knob + i, knob + j
    return knob + i, knob + i


@numba.njit(nogil=True)
def _apply(state: Array, move: tuple[int, int], runs: int, price: Array) -> None:
    turned = move[0] // runs * runs
    i, j = move[0] - turned, move[1] - turned
    one, two = state[move[0]], state[move[1]]
    apart = state[len(state) - runs**2 :].reshape(runs, runs)
    for x in range(runs):
        if x != i and x != j:
            here = state[turned + x]
            more = (here - two) ** 2 - (here - one) ** 2
            apart[i, x] += more
            apart[x, i] += more
            apart[j, x] -= more
            apart[x, j] -= more
    state[move[0]], state[move[1]] = two, one


@numba.njit(nogil=True)
def _cost(state: Array, runs: int, price: Array) -> float:
    total = 0.0
    apart = state[len(state) - runs**2 :].reshape(runs, runs)
    for i in range(runs):
        for j in range(i):
            total += price[apart[i, j]]
    return total


@numba.njit(nogil=True)
def _change(state: Array, move: tuple[int, int], runs: int, price: Array) -> float:
    if move[0] == move[1]:
        return 0.0
    turned = move[0] // runs * runs
    i, j = move[0] - turned, move[1] - turned
    one, two = state[move[0]], state[move[1]]
    end = len(state) - runs**2
    from_i, from_j = state[end + i * runs :][:runs], state[end + j * runs :][:runs]
    total = 0.0
    for x in range(runs):
        if x != i and x != j:  # the distance between the two does not change
            here = state[turned + x]
            more = (here - two) ** 2 - (here - one) ** 2
            total += price[from_i[x] + more] - price[from_i[x]]
            total += price[from_j[x] - more] - price[from_j[x]]
    return total


class Experiments(Problem):
    """The best values to try, when there are few experiments and some knobs to turn.

    Each knob takes as many different values as experiments there are, all of them once and at
    equal steps. And the experiments are as far as possible from each other, so no two of them say
    almost the same. It is a maximin Latin hypercube.

    The cost has all the pairs, and the near ones count much more. So it can take a design with
    only one pair at a short distance, in place of another one with many pairs a little farther.
    If you want the largest distance between the two nearest ones, ask for it with ``apart``.

    Parameters
    ----------
    knobs
        The lowest and the highest value of each knob, or only how many knobs there are. In that
        case the values are the whole numbers 0, 1, 2...
    runs
        How many experiments to do.
    apart
        If it is given, the cost is 0 when the square of the distance between each two experiments
        is at least this number, with whole numbers as values. It is the way to look for a record.

    Examples
    --------
    Eight experiments with a temperature, a pressure and a time:

    >>> import annealkit as ak
    >>> knobs = [(200, 270), (1, 8), (10, 80)]
    >>> found = ak.anneal(ak.Experiments(knobs, runs=8), seed=0)
    >>> found.state.shape
    (8, 3)

    Is there a design where the square of all the distances is 21 or more?

    >>> design = ak.Experiments(3, runs=8, apart=21)
    >>> found = ak.anneal(design, seed=0)
    >>> found.cost, design.nearest(found.state)
    (0.0, 21)
    """

    alone = 20

    def __init__(self, knobs: int | ArrayLike, runs: int, *, apart: int | None = None) -> None:
        if np.ndim(knobs) == 0:
            many = int(np.asarray(knobs))
            self.ranges = None
        else:
            self.ranges = np.array(knobs, dtype=float)
            if self.ranges.ndim != 2 or self.ranges.shape[1] != 2:
                raise ValueError("each knob needs its lowest and its highest value")
            if not np.isfinite(self.ranges).all():
                raise ValueError("the values of the knobs must be finite")
            many = len(self.ranges)
        if many < 1 or runs < 3:
            raise ValueError("it needs at least one knob and three experiments")
        squares = np.arange(many * (runs - 1) ** 2 + 1, dtype=float)
        if apart is None:
            # The mean of the square of the distance, so that the numbers are not very small.
            usual = many * runs * (runs + 1) / 6
            price = (np.maximum(squares, 1) / usual) ** (-POWER / 2)
        else:
            price = np.maximum(apart - squares, 0.0)
        start = np.concatenate([np.tile(np.arange(runs), many), np.zeros(runs**2, int)])
        _measure(start, int(runs))
        moves = Moves(_propose, _apply)
        super().__init__(_cost, start, moves, change=_change, data=(runs, price))

    @property
    def size(self) -> int:
        """How many values there are to choose."""
        return len(self.start) - int(self.data[0]) ** 2

    def begin(self, rng: np.random.Generator) -> Array:
        """Return random experiments, with each value once."""
        state, runs = self.start.copy(), int(self.data[0])
        state[: self.size] = rng.permuted(state[: self.size].reshape(-1, runs), axis=1).ravel()
        _measure(state, runs)
        return state

    def answer(self, state: Array) -> Array:
        """Return a table with a row for each experiment and a column for each knob."""
        table = state[: self.size].reshape(-1, self.data[0]).T
        table = table[np.argsort(table[:, 0])]
        if self.ranges is None:
            return table
        low, high = self.ranges.T
        return np.asarray(low + (high - low) * table / (self.data[0] - 1))

    @staticmethod
    def nearest(table: ArrayLike) -> Any:
        """Return the square of the distance between the two rows that are nearest."""
        rows = np.asarray(table)
        squares = ((rows[:, None] - rows[None]) ** 2).sum(axis=-1)
        return squares[np.triu_indices(len(rows), 1)].min().item()
