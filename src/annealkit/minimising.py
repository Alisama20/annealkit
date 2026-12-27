"""The lowest cost of numbers and options of any kind, with limits, for any Python function."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from annealkit._judge import Enough, Judge, Map
from annealkit._search import search
from annealkit._space import Floats, Ints, Space

CALLS = 5000
TOGETHER = os.cpu_count() or 1  # the calls at the same time with the map of the user


@dataclass(frozen=True, eq=False)
class Best:
    """The answer of `minimise`.

    Attributes
    ----------
    values
        The variables, as the cost takes them: a dictionary or an array.
    cost
        The cost of these values.
    limits
        The numbers that must be zero or less, if the cost has them.
    calls
        How many times it called the cost.
    costs
        The cost where each search ended. With real numbers, many equal ones are a good sign. The
        best check is always to repeat it with another seed.
    sure
        If it tried all the possible values, so there is nothing better.
    """

    values: Any
    cost: float
    limits: Floats
    calls: int
    costs: Floats
    sure: bool = False

    @property
    def possible(self) -> bool:
        """If the values respect all the limits."""
        return bool((self.limits <= 0).all())


def minimise(
    cost: Callable[..., Any],
    variables: Mapping[str, Any] | Sequence[Any],
    *,
    start: Any = None,
    calls: int | None = None,
    goal: float = -np.inf,
    workers: int | Map = 1,
    model: bool | None = None,
    seed: int | None = None,
) -> Best:
    """Look for the values of some variables with the lowest cost.

    The cost is any Python function, also one that calls a simulator. It needs no derivatives, it
    can have many valleys, and its variables can be of different kinds.

    Parameters
    ----------
    cost
        A function that returns the cost. If the values must respect some limits, it returns
        ``cost, limits``, where the limits are numbers that must be zero or less: ``x <= 3`` is
        ``x - 3``. Return ``np.inf`` if there is no cost.
    variables
        A dictionary with the names of the variables, and then the cost takes them by name. Or a
        list, and then the cost takes an array. Each variable is one of these:

        - ``(low, high)``: a real number.
        - ``Log(low, high)``: a real number that can change by many decades.
        - ``range(low, high)``: a whole number, without the last one as always in Python.
        - a list: one of its options. If it has three numbers or more and they go up, as the sizes
          of a screw, it knows that the near ones are similar.
    start
        Some values that you know, to begin from them.
    calls
        How many times it can call the cost. The default is 5000 for each variable. If the cost is
        slow, say how many you can wait for: 10 or 20 for each variable are already useful.
    goal
        It stops if the cost is this or less.
    workers
        How many calls at the same time, in threads. For a cost that is slow because of Python
        itself, give the ``map`` of a pool of processes.
    model
        If it learns a model of the cost, to choose better each call. It needs some hundredths of
        a second for each one, so by itself it only does it with 100 calls or fewer for each
        variable, and 20 variables or fewer.
    seed
        To repeat the same result.

    Examples
    --------
    A can of one litre with the least metal:

    >>> import annealkit as ak
    >>> from math import pi
    >>> def can(radius, height):
    ...     metal = 2 * pi * radius**2 + 2 * pi * radius * height
    ...     return metal, [1000 - pi * radius**2 * height]
    >>> best = ak.minimise(can, dict(radius=(1, 20), height=(1, 50)), calls=1000, seed=0)
    >>> round(best.cost, 2), round(best.values["radius"], 2), round(best.values["height"], 2)
    (553.58, 5.42, 10.84)
    """
    space = Space(variables)
    calls = CALLS * len(space.kinds) if calls is None else int(calls)
    if calls < 1:
        raise ValueError("calls must be at least 1")
    if isinstance(workers, int) and workers < 1:
        raise ValueError("workers must be at least 1")
    pool = ThreadPoolExecutor(workers) if isinstance(workers, int) and workers > 1 else None
    run: Map = pool.map if pool else map if isinstance(workers, int) else workers
    judge = Judge(cost, space, calls, goal, run)
    costs: list[float] = []
    sure = space.size() <= calls
    try:
        if sure:
            judge(*space.all())
        else:
            rng = np.random.default_rng(seed)
            together = workers if isinstance(workers, int) else TOGETHER
            ends = search(
                judge,
                rng,
                first(space, start),
                known=start is not None,
                model=model,
                together=together,
            )
            for bad, low in ends:
                costs.append(np.inf if bad > 0 else low)
    except Enough:
        sure = False
    finally:
        if pool:
            pool.shutdown()
    if judge.where is None:
        raise ValueError("the cost is infinite in all the points")
    values = space.values(*judge.where)
    return Best(values, judge.best[1], judge.limits, judge.calls, np.array(costs), sure)


def first(space: Space, start: Any) -> tuple[Floats, Ints]:
    """Return where to begin: the values of the user, or the middle."""
    if start is not None:
        return space.place(start)
    return np.full(len(space.steps), 0.5), np.zeros(len(space.lists), dtype=np.intp)
