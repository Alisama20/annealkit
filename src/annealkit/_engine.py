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
def share(rng: Any, states: Any, now: Any, colder: float) -> None:
    """Choose the copies of a team again when 1 / T grows by ``colder``.

    A copy with a cost E is there exp(-colder E) times, divided by the mean of all of them. If it
    is not a whole number, chance decides between the two nearest ones.
    """
    team = len(states)
    lowest = now[:, 0].min()
    weight = np.exp(-colder * (now[:, 0] - lowest))
    scale = team / weight.sum()
    times = np.zeros(team, np.int64)
    total, before, offset = 0.0, 0, rng.random()
    for k in range(team):
        total += weight[k] * scale
        # The last one takes what is left, because the sum has a rounding.
        until = min(int(total + offset), team) if k < team - 1 else team
        times[k] = until - before
        before = until
    free = 0
    for k in range(team):
        for _ in range(times[k] - 1):
            while times[free] > 0:
                free += 1
            states[free] = states[k]
            now[free, 0] = now[k, 0]
            free += 1


@numba.njit(nogil=True)
def team_with_change(
    rng: Any,
    states: Any,
    kept: Any,
    now: Any,
    temperatures: Any,
    steps: Any,
    parts: Any,
    out: Any,
    propose: Any,
    apply: Any,
    odds: Any,
    price: Any,
    change: Any,
    data: Any,
) -> None:
    """Cool some copies with `with_change`, and choose them again between each two parts."""
    for part in range(len(parts) - 1):
        a, b = parts[part], parts[part + 1]
        if a:
            share(rng, states, now, 1 / temperatures[a] - 1 / temperatures[a - 1])
        for c in range(len(states)):
            with_change(
                rng, states[c], kept[c], now[c], temperatures[a:b], steps[a:b], out[c, a:b],
                propose, apply, odds, price, change, data,
            )  # fmt: skip


@numba.njit(nogil=True)
def team_with_cost(
    rng: Any,
    states: Any,
    kept: Any,
    now: Any,
    temperatures: Any,
    steps: Any,
    parts: Any,
    out: Any,
    propose: Any,
    apply: Any,
    odds: Any,
    price: Any,
    data: Any,
) -> None:
    """Do the same as `team_with_change`, with the whole cost."""
    for part in range(len(parts) - 1):
        a, b = parts[part], parts[part + 1]
        if a:
            share(rng, states, now, 1 / temperatures[a] - 1 / temperatures[a - 1])
        for c in range(len(states)):
            with_cost(
                rng, states[c], kept[c], now[c], temperatures[a:b], steps[a:b], out[c, a:b],
                propose, apply, odds, price, data,
            )  # fmt: skip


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
