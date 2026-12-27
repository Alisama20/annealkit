"""The best compromises between several costs, for any Python function."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from annealkit._front import Jury, gather
from annealkit._judge import Enough, Map
from annealkit._search import MANY
from annealkit._space import Floats, Space
from annealkit.minimising import CALLS, TOGETHER, first


@dataclass(frozen=True, eq=False)
class Front:
    """The answer of `pareto`: the points where no cost can be better without another one worse.

    They are in order, from the lowest first cost to the highest one.

    Attributes
    ----------
    values
        The variables of each point, as the cost takes them: dictionaries or arrays.
    costs
        The costs, one point in each row.
    limits
        The numbers that must be zero or less, if the cost has them.
    calls
        How many times it called the cost.
    sure
        If it tried all the possible values, so there is nothing better.
    """

    values: list[Any]
    costs: Floats
    limits: Floats
    calls: int
    sure: bool = False

    def __len__(self) -> int:
        """Return how many points there are."""
        return len(self.values)

    @property
    def possible(self) -> bool:
        """If the points respect all the limits. If they do not, it is only the nearest one."""
        return bool((self.limits <= 0).all())

    @property
    def middle(self) -> int:
        """The point where the worst cost is as good as possible, each one from 0 to 1."""
        return int(self.scaled().max(axis=1).argmin())

    def scaled(self) -> Floats:
        """Return the costs from 0, the lowest one, to 1, the highest one of the front."""
        wide = np.ptp(self.costs, axis=0)
        return np.asarray((self.costs - self.costs.min(axis=0)) / np.where(wide > 0, wide, 1))

    def some(self, number: int) -> Front:
        """Return only some of the points, far from each other, with the ends of the front.

        A front can have thousands of points. It is easier to choose between ten of them.
        """
        if number < 1:
            raise ValueError("number must be at least 1")
        y = self.scaled()
        take = list(dict.fromkeys(y.argmin(axis=0).tolist()))[:number]
        away = np.min([((y - y[i]) ** 2).sum(axis=1) for i in take], axis=0)
        while len(take) < min(number, len(y)):
            i = int(away.argmax())
            take.append(i)
            away = np.minimum(away, ((y - y[i]) ** 2).sum(axis=1))
        take.sort()
        return replace(
            self,
            values=[self.values[i] for i in take],
            costs=self.costs[take],
            limits=self.limits[take],
        )


def pareto(
    cost: Callable[..., Any],
    variables: Mapping[str, Any] | Sequence[Any],
    *,
    start: Any = None,
    calls: int | None = None,
    workers: int | Map = 1,
    model: bool | None = None,
    seed: int | None = None,
) -> Front:
    """Look for the best compromises between two costs or more.

    The lightest bridge is not the stiffest one. It returns the front: all the points where one
    cost can only be lower if another one is higher.

    Parameters
    ----------
    cost
        A function that returns a list with the costs. If the values must respect some limits, it
        returns ``costs, limits``, where the limits are numbers that must be zero or less. To look
        for the highest value of something, return it with a minus. Return ``np.inf`` if there are
        no costs.
    variables
        A dictionary or a list of variables, as in `minimise`: real numbers, whole numbers, sizes
        and options.
    start
        Some values that you know, to begin from them.
    calls
        How many times it can call the cost. The default is 5000 for each variable. If the cost is
        slow, 20 or 50 for each variable are already useful.
    workers
        How many calls at the same time, in threads. For a cost that is slow because of Python
        itself, give the ``map`` of a pool of processes.
    model
        If it begins with a model of the costs, for the first 50 calls of each variable. It needs
        some hundredths of a second for each one. By itself it does it with 20 variables or fewer.
    seed
        To repeat the same result.

    Examples
    --------
    A can with little metal, and also with a lot of room inside:

    >>> import annealkit as ak
    >>> from math import pi
    >>> def can(radius, height):
    ...     metal = 2 * pi * radius**2 + 2 * pi * radius * height
    ...     return [metal, -pi * radius**2 * height]
    >>> front = ak.pareto(can, dict(radius=(1, 10), height=(1, 30)), calls=300, seed=0)
    >>> best = front.values[front.middle]  # the least metal for this room is with height = 2 radius
    >>> round(best["height"] / best["radius"], 1)
    2.0
    """
    space = Space(variables)
    size = len(space.kinds)
    calls = CALLS * size if calls is None else int(calls)
    if calls < 1:
        raise ValueError("calls must be at least 1")
    if isinstance(workers, int) and workers < 1:
        raise ValueError("workers must be at least 1")
    pool = ThreadPoolExecutor(workers) if isinstance(workers, int) and workers > 1 else None
    run: Map = pool.map if pool else map if isinstance(workers, int) else workers
    jury = Jury(cost, space, calls, -np.inf, run)
    sure = space.size() <= calls
    try:
        if sure:
            jury(*space.all())
        else:
            rng = np.random.default_rng(seed)
            together = workers if isinstance(workers, int) else TOGETHER
            think = size <= MANY if model is None else model
            gather(jury, rng, first(space, start), together, think)
    except Enough:
        sure = False
    finally:
        if pool:
            pool.shutdown()
    front = jury.front
    if front is None:
        raise ValueError("the costs are infinite in all the points")
    n = front.number
    if front.possible:
        order = np.lexsort(front.costs.T[::-1])
    else:
        order = np.argsort(jury.bad(front.rows[:n]), kind="stable")[:1]
    rows = front.rows[order]
    values = [space.values(front.z[i], front.options[i]) for i in order]
    return Front(values, rows[:, : jury.goals], rows[:, jury.goals :], jury.calls, sure)
