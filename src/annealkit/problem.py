"""What to minimise, and how to go from one state to another."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[Any]
Function = Callable[..., Any]


@lru_cache(maxsize=256)
def compiled(function: Function) -> Function:
    """Compile a function with Numba, only once."""
    if isinstance(function, numba.core.dispatcher.Dispatcher):
        return function
    done: Function = numba.njit(nogil=True)(function)
    return done


@numba.njit(nogil=True)
def below(rng: Any, n: int) -> int:
    """Return a random number from 0 to n - 1."""
    return int(rng.random() * n)


@numba.njit(nogil=True)
def _even(state: Array, move: Any, *data: Any) -> float:
    """Say that a move and its way back are proposed equally."""
    return 1.0


@dataclass(frozen=True)
class Moves:
    """The small changes that go from one state to another.

    Parameters
    ----------
    propose
        ``propose(rng, state, *data)`` returns a tuple of numbers that says what to change.
        ``rng.random()`` gives a random number between 0 and 1.
    apply
        ``apply(state, move, *data)`` makes the change in the array of the state.
    odds
        ``odds(state, move, *data)`` is the probability of proposing the way back, divided by the
        probability of proposing this move. Leave it out if both are the same.
    count, pick
        The list of all the moves, that only `walk` needs. ``count(state, *data)`` says how many
        there are, and ``pick(state, k, *data)`` returns the number k, from 0.
    """

    propose: Function
    apply: Function
    odds: Function = _even
    count: Function | None = None
    pick: Function | None = None

    def __post_init__(self) -> None:
        if (self.count is None) != (self.pick is None):
            raise ValueError("the list of the moves needs both count and pick")
        for name in ("propose", "apply", "odds", "count", "pick"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, compiled(getattr(self, name)))


@numba.njit(nogil=True)
def _two(rng: Any, state: Array, *data: Any) -> tuple[int, int]:
    n = len(state)
    i = below(rng, n)
    j = below(rng, n - 1)
    return i, j + (j >= i)


@numba.njit(nogil=True)
def _pairs(state: Array, *data: Any) -> int:
    return len(state) * (len(state) - 1) // 2


@numba.njit(nogil=True)
def _pair(state: Array, k: int, *data: Any) -> tuple[int, int]:
    """Go around the list, first with the pairs of neighbours, then with the next ones."""
    n = len(state)
    return k % n, (k % n + k // n + 1) % n


@numba.njit(nogil=True)
def _places(state: Array, *data: Any) -> int:
    return len(state) * (len(state) - 1)


@numba.njit(nogil=True)
def _place(state: Array, k: int, *data: Any) -> tuple[int, int]:
    i, j = divmod(k, len(state) - 1)
    return i, j + (j >= i)


@numba.njit(nogil=True)
def _swap(state: Array, move: tuple[int, int], *data: Any) -> None:
    i, j = move
    state[i], state[j] = state[j], state[i]


@numba.njit(nogil=True)
def _reverse(state: Array, move: tuple[int, int], *data: Any) -> None:
    i, j = min(move), max(move)
    while i < j:
        state[i], state[j] = state[j], state[i]
        i += 1
        j -= 1


@numba.njit(nogil=True)
def _insert(state: Array, move: tuple[int, int], *data: Any) -> None:
    i, j = move
    item = state[i]
    step = 1 if j > i else -1
    for k in range(i, j, step):
        state[k] = state[k + step]
    state[j] = item


@numba.njit(nogil=True)
def _flip_one(rng: Any, state: Array, *data: Any) -> tuple[int, int]:
    return below(rng, len(state)), 0


@numba.njit(nogil=True)
def _flip(state: Array, move: tuple[int, int], *data: Any) -> None:
    state[move[0]] = 1 - state[move[0]]


@numba.njit(nogil=True)
def _items(state: Array, *data: Any) -> int:
    return len(state)


@numba.njit(nogil=True)
def _item(state: Array, k: int, *data: Any) -> tuple[int, int]:
    return k, 0


swap = Moves(_two, _swap, count=_pairs, pick=_pair)
"""Two items of a list change their places."""
insert = Moves(_two, _insert, count=_places, pick=_place)
"""One item of a list goes to another place, and the ones between move by one."""
reverse = Moves(_two, _reverse, count=_pairs, pick=_pair)
"""A piece of a list is turned around."""
flip = Moves(_flip_one, _flip, count=_items, pick=_item)
"""One item changes from 0 to 1, or from 1 to 0."""


def choose(options: int) -> Moves:
    """Return the moves where one item changes to another of the numbers 0, 1, ... options - 1."""
    if options < 2:
        raise ValueError("there must be at least two options")

    @numba.njit(nogil=True)
    def one(rng: Any, state: Array, *data: Any) -> tuple[int, int]:
        i = below(rng, len(state))
        return i, (int(state[i]) + 1 + below(rng, options - 1)) % options

    @numba.njit(nogil=True)
    def put(state: Array, move: tuple[int, int], *data: Any) -> None:
        state[move[0]] = move[1]

    @numba.njit(nogil=True)
    def count(state: Array, *data: Any) -> int:
        return len(state) * (options - 1)

    @numba.njit(nogil=True)
    def pick(state: Array, k: int, *data: Any) -> tuple[int, int]:
        i, more = divmod(k, options - 1)
        return i, (int(state[i]) + 1 + more) % options

    return Moves(one, put, count=count, pick=pick)


class Problem:
    """Something to minimise.

    Write the functions in plain Python: they are compiled with Numba, so they run as fast as C.

    Parameters
    ----------
    cost
        ``cost(state, *data)`` is the number to minimise. If a state is not allowed, return
        ``np.inf``.
    start
        A state that is allowed, as an array of numbers. An annealing begins there and forgets it.
    moves
        How to go from one state to another: `swap`, `insert`, `reverse`, `flip`, ``choose(n)`` or
        your own `Moves`.
    change
        ``change(state, move, *data)`` is how much the cost would change with a move. Without it the
        whole cost is calculated in each step, that is correct but slower.
    data
        What the functions need to know: a tuple of arrays, lists of numbers and numbers.
    exact
        Other moves for `equilibrium`, if the ones of ``moves`` are only good to find the best
        state, because they do not propose the way back equally.

    Examples
    --------
    Six jobs for one machine. Each one takes some hours and has a day to be ready, and nobody
    should wait:

    >>> import annealkit as ak
    >>> def late(order, hours, due):
    ...     time, total = 0.0, 0.0
    ...     for job in order:
    ...         time += hours[job]
    ...         total += max(0.0, time - due[job])
    ...     return total
    >>> hours, due = np.array([5.0, 3, 8, 2, 6, 4]), np.array([10.0, 4, 28, 6, 16, 20])
    >>> jobs = ak.Problem(late, start=np.arange(6), moves=ak.swap, data=(hours, due))
    >>> found = ak.anneal(jobs, steps=20_000, seed=0)
    >>> found.state, found.cost
    (array([1, 3, 0, 4, 5, 2]), 0.0)
    """

    alone = 5
    """A team has a copy for each ``alone * size**2`` steps. With fewer steps, one is better."""

    def __init__(
        self,
        cost: Function,
        start: ArrayLike,
        moves: Moves,
        *,
        change: Function | None = None,
        data: tuple[Any, ...] = (),
        exact: Moves | None = None,
    ) -> None:
        self.start = np.array(start, order="C")
        if self.start.ndim == 0 or len(self.start) < 2:
            raise ValueError("the state must be an array with at least two items")
        self.cost = compiled(cost)
        self.moves = moves
        self.exact: Moves | None = moves if exact is None else exact
        self.change = None if change is None else compiled(change)
        data = (data,) if isinstance(data, np.ndarray) else data
        self.data = tuple(np.array(d, order="C") if np.ndim(d) else d for d in data)

    @property
    def size(self) -> int:
        """How many items the state has."""
        return self.start.shape[-1]

    def begin(self, rng: np.random.Generator) -> Array:
        """Return the state where a run begins."""
        return self.start.copy()

    def answer(self, state: Array) -> Array:
        """Return a state as the user wants to see it."""
        return state.copy()
