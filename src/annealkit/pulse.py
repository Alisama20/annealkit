"""The signs of a pulse of radar, that must not look like itself when it is late."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from annealkit.problem import Moves, Problem, below

Array = NDArray[Any]

# A state has the signs with n zeros at each side, and then the echo at each distance. With the
# zeros the loops need no conditions, and with numbers of 32 bits the processor does many at once.

LONGEST = 1000
"""With more signs the sums could be too large for 32 bits."""
small = np.int32


@numba.njit(nogil=True)
def _cost(state: Array, n: int, near: int, half: int) -> float:
    total = 0.0
    for k in range(near):
        total += float(state[3 * n + k]) ** 2
    return total


@numba.njit(nogil=True)
def _propose(rng: Any, state: Array, n: int, near: int, half: int) -> tuple[int, int]:
    return below(rng, half), 0


@numba.njit(nogil=True)
def _count(state: Array, n: int, near: int, half: int) -> int:
    return half


@numba.njit(nogil=True)
def _pick(state: Array, k: int, n: int, near: int, half: int) -> tuple[int, int]:
    return k, 0


@numba.njit(nogil=True, inline="always")
def _one(state: Array, i: int, n: int, near: int) -> float:
    """Return the change of the cost if one sign changes."""
    twice = small(2 * state[n + i])
    after, before, echo = state[n + i + 1 : 2 * n + i], state[i + 1 : n + i], state[3 * n :]
    total = small(0)
    for k in range(near):
        less = small(twice * small(after[k] + before[n - 2 - k]))
        total = small(total + small(less * small(less - small(2 * echo[k]))))
    return float(total)


@numba.njit(nogil=True, inline="always")
def _both(state: Array, i: int, n: int, near: int) -> float:
    """Return the change of the cost if one sign and the one of its mirror change."""
    j = n - 1 - i
    one, two = small(2 * state[n + i]), small(2 * state[n + j])
    after, before, echo = state[n + i + 1 : 2 * n + i], state[i + 1 : n + i], state[3 * n :]
    after_j, before_j = state[n + j + 1 : 2 * n + j], state[j + 1 : n + j]
    total = small(0)
    for k in range(near):
        less = small(one * small(after[k] + before[n - 2 - k]))
        less = small(less + small(two * small(after_j[k] + before_j[n - 2 - k])))
        total = small(total + small(less * small(less - small(2 * echo[k]))))
    k = j - i - 1
    if k < near:  # the product of these two is still the same
        less = one * (after[k] + before[n - 2 - k]) + two * (after_j[k] + before_j[n - 2 - k])
        right = less - 2 * one * state[n + j]
        return float(total) + float(right * (right - 2 * echo[k]) - less * (less - 2 * echo[k]))
    return float(total)


@numba.njit(nogil=True)
def _change(state: Array, move: tuple[int, int], n: int, near: int, half: int) -> float:
    if half == n or 2 * move[0] == n - 1:
        return _one(state, move[0], n, near)
    return _both(state, move[0], n, near)


@numba.njit(nogil=True)
def _flip(state: Array, i: int, n: int) -> None:
    twice = 2 * state[n + i]
    for k in range(n - 1):
        state[3 * n + k] -= twice * (state[n + i + 1 + k] + state[n + i - 1 - k])
    state[n + i] *= -1


@numba.njit(nogil=True)
def _apply(state: Array, move: tuple[int, int], n: int, near: int, half: int) -> None:
    i = move[0]
    _flip(state, i, n)
    if half < n and 2 * i != n - 1:
        _flip(state, n - 1 - i, n)


_MOVES = Moves(_propose, _apply, count=_count, pick=_pick)


class Pulse(Problem):
    """A pulse of radar or sonar that is a row of +1 and -1.

    The radar sends the signs and looks for them in what comes back. If a pulse is similar to
    itself some places later, each object has false echoes at that distance, and they hide the
    small objects that are near. The cost is the sum of the squares of these echoes.

    To find the best pulse is a problem without a known answer for more than 66 signs. Use `walk`,
    because the good pulses are alone and `anneal` does not find them.

    Parameters
    ----------
    length
        How many signs. The echo of the object itself is this number.
    near
        Only the echoes at this distance or less count. The others can be as large as they want, so
        the near ones can be much smaller. By default all of them count.
    mirror
        Only look at the pulses where the second half is the first one from the end to the
        beginning, with each second sign changed. Many of the best pulses are so, and there are
        many fewer to look at. The length must be odd.

    Examples
    --------
    >>> import annealkit as ak
    >>> found = ak.walk(ak.Pulse(13), seed=0)
    >>> found.cost  # six echoes of size 1, that is the code of Barker
    6.0
    >>> print(np.abs(np.correlate(found.state, found.state, "full")[13:]).max())
    1
    """

    def __init__(self, length: int, *, near: int | None = None, mirror: bool = False) -> None:
        if not 3 <= length <= LONGEST:
            raise ValueError(f"a pulse needs from 3 to {LONGEST} signs")
        if mirror and length % 2 == 0:
            raise ValueError("a pulse with a mirror needs an odd number of signs")
        near = length - 1 if near is None else near
        if not 1 <= near < length:
            raise ValueError("near must be between 1 and the length minus one")
        self.length = length
        self.mirror = mirror
        self._half = (length + 1) // 2 if mirror else length
        super().__init__(
            _cost,
            self._state(np.ones(length, dtype=np.int32)),
            _MOVES,
            change=_change,
            data=(length, near, self._half),
        )

    def _state(self, signs: Array) -> Array:
        """Return the whole state of some signs."""
        n = self.length
        if self.mirror:
            middle = n // 2
            turn = (-1) ** np.arange(1, middle + 1)
            signs[middle + 1 :] = signs[:middle][::-1] * turn
        state = np.zeros(4 * n - 1, dtype=np.int32)
        state[n : 2 * n] = signs
        state[3 * n :] = np.correlate(signs, signs, "full")[n:]
        return state

    @property
    def size(self) -> int:
        """How many signs are free."""
        return self._half

    def begin(self, rng: np.random.Generator) -> Array:
        """Return a random pulse."""
        return self._state(rng.choice(np.array([-1, 1], dtype=np.int32), self.length))

    def answer(self, state: Array) -> Array:
        """Return the signs."""
        return state[self.length : 2 * self.length].astype(np.int64)
