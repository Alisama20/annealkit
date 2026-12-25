"""The loops of Metropolis, compiled."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np


@numba.njit(nogil=True)
def with_change(
    rng: Any,
    state: Any,
    kept: Any,
    now: Any,
    temperatures: Any,
    steps: Any,
    out: Any,
    propose: Any,
    apply: Any,
    odds: Any,
    price: Any,
    change: Any,
    data: Any,
) -> None:
    """Walk at each temperature, and keep the best state.

    ``now`` has the cost of the state and the best one. Each row of ``out`` gets the mean of the
    cost, its variance and the part of the moves that changed it.
    """
    cost, best = now
    fresh = False  # the state is the best one, and it is not copied yet
    for k in range(len(temperatures)):
        temperature, zero = temperatures[k], cost
        total = squares = 0.0
        accepted = 0
        for _ in range(steps[k]):
            move = propose(rng, state, *data)
            more = change(state, move, *data)
            limit = odds(state, move, *data) * np.exp(-more / temperature)
            if limit >= 1 or rng.random() < limit:
                if fresh and more > 0:
                    kept[:] = state
                    fresh = False
                apply(state, move, *data)
                cost += more
                accepted += more != 0
                if cost < best:
                    best = cost
                    fresh = True
            total += cost - zero
            squares += (cost - zero) ** 2
        mean = total / steps[k]
        out[k, 0] = zero + mean
        out[k, 1] = squares / steps[k] - mean**2
        out[k, 2] = accepted / steps[k]
        # The changes are added many times, so begin again from the exact cost.
        cost = price(state, *data)
    if fresh:
        kept[:] = state
    now[0] = cost
    now[1] = best


@numba.njit(nogil=True)
def with_cost(
    rng: Any,
    state: Any,
    kept: Any,
    now: Any,
    temperatures: Any,
    steps: Any,
    out: Any,
    propose: Any,
    apply: Any,
    odds: Any,
    price: Any,
    data: Any,
) -> None:
    """Do the same as `with_change`, but calculate the whole cost in each step."""
    cost, best = now
    trial = state.copy()
    for k in range(len(temperatures)):
        temperature, zero = temperatures[k], cost
        total = squares = 0.0
        accepted = 0
        for _ in range(steps[k]):
            move = propose(rng, state, *data)
            limit = odds(state, move, *data)
            apply(trial, move, *data)
            new = price(trial, *data)
            limit *= np.exp(-(new - cost) / temperature)
            if limit >= 1 or rng.random() < limit:
                state[:] = trial
                accepted += new != cost
                cost = new
                if cost < best:
                    best = cost
                    kept[:] = state
            else:
                trial[:] = state
            total += cost - zero
            squares += (cost - zero) ** 2
        mean = total / steps[k]
        out[k, 0] = zero + mean
        out[k, 1] = squares / steps[k] - mean**2
        out[k, 2] = accepted / steps[k]
    now[0] = cost
    now[1] = best


@numba.njit(nogil=True)
def climb(rng: Any, state: Any, steps: int, propose: Any, apply: Any, price: Any, data: Any) -> Any:
    """Make random moves, and return the mean of the changes that make the state worse.

    An infinite cost is a state that is not allowed, so it does not go there.
    """
    cost = price(state, *data)
    total, worse = 0.0, 0
    before = state.copy()
    for _ in range(steps):
        apply(state, propose(rng, state, *data), *data)
        new = price(state, *data)
        if not np.isfinite(new):
            state[:] = before
            continue
        before[:] = state
        if new > cost:
            total += new - cost
            worse += 1
        cost = new
    return total / worse if worse else 0.0
