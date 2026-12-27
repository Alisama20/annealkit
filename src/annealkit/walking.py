"""Look for the best state without a temperature, and never see the same state twice."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import numba
import numpy as np
from numba import types
from numba.extending import overload

from annealkit.annealing import Found, Walker, _exact
from annealkit.problem import Array, Function, Problem, below

LENGTH = 8
"""Steps of a walk for each item of the state."""
SHAKE = 4
"""Random moves for each item of the state, before a new walk."""


@numba.njit(nogil=True)
def _mix(item: float) -> Any:
    """Spread the bits of a decimal number, that are few and all at the same end."""
    x = np.uint64(hash(item))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _whole(item: Any) -> Any:
    """Return a whole number of 64 bits for a number of a state."""


def _compiled_whole(item):  # type: ignore[no-untyped-def]
    if isinstance(item, types.Float):
        return lambda item: _mix(item)
    return lambda item: np.uint64(item)


overload(_whole)(_compiled_whole)


@numba.njit(nogil=True)
def _name(state: Array) -> Any:
    """Return a number of 64 bits for a state. Two states have the same one almost never."""
    name = weight = np.uint64(0x9E3779B97F4A7C15)
    for item in state.flat:
        # Each place of the state has its own weight, that is always odd.
        weight = weight * np.uint64(0xD1342543DE82EF95) + np.uint64(2)
        name += _whole(item) * (weight ^ (weight >> np.uint64(32)) | np.uint64(1))
    name ^= name >> np.uint64(29)
    return name | np.uint64(1)  # zero is an empty place of the table


@numba.njit(nogil=True)
def _find(table: Array, name: Any) -> int:
    """Return the place of a name in the table, or the empty place where it goes."""
    last = np.uint64(len(table) - 1)
    k = (name >> np.uint64(1)) & last
    while table[k] != 0 and table[k] != name:
        k = (k + np.uint64(1)) & last
    return int(k)


@numba.njit(nogil=True)
def _walk(
    rng: Any,
    state: Array,
    kept: Array,
    steps: int,
    length: int,
    shake: int,
    table: Array,
    propose: Any,
    apply: Any,
    count: Any,
    pick: Any,
    price: Any,
    change: Any,
    data: Any,
) -> None:
    """Go always to the best state that is near and new, and begin again after some steps."""
    cost = best = price(state, *data)
    trial = state.copy()
    costs = np.empty(count(state, *data))
    done = 0
    while True:
        table[:] = 0
        name = _name(state)
        table[_find(table, name)] = name
        for _ in range(length):
            n = count(state, *data)
            if n > len(costs):
                costs = np.empty(n)
            for k in range(n):
                costs[k] = change(state, pick(state, k, *data), *data)
            done += n
            first = below(rng, n)  # to choose between two that are equal
            while True:
                k = first + int(np.argmin(costs[first:n]))
                if first:
                    other = int(np.argmin(costs[:first]))
                    k = other if costs[other] < costs[k] else k
                if costs[k] == np.inf:
                    break
                trial[:] = state
                apply(trial, pick(state, k, *data), *data)
                name = _name(trial)
                place = _find(table, name)
                if table[place] == 0:
                    break
                costs[k] = np.inf
            if costs[k] == np.inf:
                break  # there is nothing new
            table[place] = name
            state[:] = trial
            cost += costs[k]
            if cost < best:
                best = cost
                kept[:] = state
            if done >= steps:
                return
        for _ in range(shake):
            trial[:] = state
            apply(trial, propose(rng, trial, *data), *data)
            if np.isfinite(price(trial, *data)):
                state[:] = trial
        cost = price(state, *data)
        done += shake


@lru_cache(maxsize=256)
def _change(apply: Function, price: Function) -> Function:
    """Make the change of the cost from the whole cost."""

    @numba.njit(nogil=True)
    def change(state: Array, move: Any, *data: Any) -> float:
        other = state.copy()
        apply(other, move, *data)
        return float(price(other, *data) - price(state, *data))

    return change


def walk(
    problem: Problem,
    *,
    steps: int | None = None,
    length: int | None = None,
    runs: int = 1,
    seed: int | None = None,
) -> Found:
    """Look for the state with the lowest cost: go to the best neighbour that is new.

    Each step looks at all the moves and does the best one, also if it is a worse state, but it
    never goes back to a state of the same walk. So it goes out of any hole without a temperature.
    After some steps it shakes the state and begins another walk.

    It is better than `anneal` if the best state is alone, with nothing near that says where it is,
    as in `Pulse`. If good states are near other good states, that is more common, use `anneal`.

    Parameters
    ----------
    problem
        What to minimise. Its moves need a list, as `swap`, `insert`, `reverse`, `flip` and
        ``choose(n)`` have.
    steps
        How many moves to look at in each run, as in `anneal`. The default is 20 000 for each item
        of the state.
    length
        Steps of each walk. The default is 8 for each item of the state.
    runs
        How many times to do it, each one with other random numbers and in several threads.
    seed
        To repeat the same result.

    Examples
    --------
    >>> import annealkit as ak
    >>> found = ak.walk(ak.Pulse(27), runs=4, seed=0)
    >>> found.cost
    37.0
    """
    m = problem.moves
    if m.count is None:
        raise ValueError("these moves have no list, so use anneal")
    steps = 20_000 * problem.size if steps is None else int(steps)
    length = LENGTH * problem.size if length is None else int(length)
    if steps < 1 or length < 1 or runs < 1:
        raise ValueError("steps, length and runs must be at least 1")
    change = _change(m.apply, problem.cost) if problem.change is None else problem.change

    def one(rng: np.random.Generator, steps: int = steps) -> Array:
        walker = Walker(problem, m, rng)
        # The table has more than half of its places empty, to find a name soon.
        table = np.zeros(2 ** int(np.ceil(np.log2(2 * length + 2))), dtype=np.uint64)
        _walk(
            rng, walker.state, walker.kept, steps, length, SHAKE * problem.size, table,
            m.propose, m.apply, m.count, m.pick, problem.cost, change, problem.data,
        )  # fmt: skip
        return walker.kept

    if runs > 1:  # compile it before, or all the threads wait for the first one
        one(np.random.default_rng(0), 1)
    with ThreadPoolExecutor() as pool:
        states = list(pool.map(one, np.random.default_rng(seed).spawn(runs)))
    costs = np.array([_exact(problem, state) for state in states])
    best = int(np.argmin(costs))
    return Found(problem.answer(states[best]), float(costs[best]), costs)
