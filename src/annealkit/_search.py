"""How the methods share the calls."""

from __future__ import annotations

import math
from collections.abc import Generator, Iterator
from typing import Any

import numpy as np

from annealkit._cloud import Cloud
from annealkit._crowd import Crowd
from annealkit._descent import FUNNEL, descend
from annealkit._judge import Judge
from annealkit._model import Thinker, think
from annealkit._prices import Prices
from annealkit._space import Floats, Ints

Low = tuple[float, float]
Turns = Generator[None, None, Low]

TINY = 1e-12
STUCK = 20
FEW, MANY = 100, 20  # it uses the model with fewer calls for each variable, and fewer variables
ENOUGH = 500  # the time of each call of the model grows with the number of points


def fold(z: Floats) -> Floats:
    """Bring the points inside of the box, as in a mirror."""
    return np.asarray(1 - np.abs(1 - np.mod(z, 2)))


def anywhere(judge: Judge, rng: Any, number: int) -> tuple[Floats, Ints]:
    """Return some random points."""
    space = judge.space
    options = np.zeros((number, len(space.lists)), dtype=np.intp)
    for i, x in enumerate(space.lists):
        options[:, i] = rng.integers(len(x), size=number)
    return rng.random((number, len(space.steps))), options


def near(judge: Judge, rng: Any, number: int) -> tuple[Floats, Ints]:
    """Return the best point some times, each one with a change in one or two steps or options."""
    assert judge.where is not None
    space = judge.space
    z = np.repeat(judge.where[0][None], number, axis=0)
    options = np.repeat(judge.where[1][None], number, axis=0)
    whole = np.flatnonzero(space.steps > 0)
    items = len(whole) + len(space.lists)
    for m in range(number):
        for k in rng.permutation(items)[: 1 + int(rng.random() < 0.5)]:
            if k < len(whole):
                i = whole[k]
                jump = rng.choice([-1, 1]) * rng.geometric(rng.uniform(0.3, 0.9))
                z[m, i] = np.clip(z[m, i] + jump / space.steps[i], 0, 1)
            else:
                i = k - len(whole)
                options[m, i] = rng.integers(len(space.lists[i]))
    return z, options


def fall(judge: Judge, rng: Any) -> Turns:
    """Go down from a random point, or from a neighbour of the best one."""
    space = judge.space
    items = int((space.steps > 0).sum()) + len(space.lists)
    z, options = anywhere(judge, rng, 1)
    row, best = None, 0
    if items and judge.where is not None and rng.random() < 0.7:
        z, options = near(judge, rng, max(1, 2 * (items - 3)))
        if len(z) > 1:  # with many pieces, look at some changes and take the best one
            rows = judge(z, options)
            best = int(judge.rank(rows)[0][0])
            row = rows[best] if np.isfinite(rows[best]).all() else None
    low = descend(judge, z[best], options[best], 300 * len(space.steps), FUNNEL, row)
    yield
    return low


def scatter(judge: Judge, rng: Any, number: int, step: float, most: float = np.inf) -> Turns:
    """Search with a cloud of points from a random place, until it is very small."""
    space = judge.space
    n = len(space.steps)
    options = [len(x) for x in space.lists]
    cloud = Cloud(rng.uniform(0.1, 0.9, n), step, number, space.steps, options, rng)
    prices: Prices | None = None
    span = 10 + math.ceil(30 * n / number)
    spent = stuck = 0
    lows: list[float] = []
    middles: list[float] = []
    lowest = np.inf, np.inf
    while spent < most and stuck < STUCK:
        z, taken = cloud.ask()
        rows = judge(fold(z), taken)
        spent += judge.fresh
        stuck = 0 if judge.fresh else stuck + 1
        lowest = min(lowest, judge.lowest(rows))
        if judge.count and prices is None:
            good = rows[np.isfinite(rows).all(axis=1)]
            prices = Prices(n, good) if len(good) > 1 else None
        cost = rows[:, 0] if prices is None else prices(rows)
        order = np.argsort(cost, kind="stable")
        cloud.tell(order)
        if prices is not None:
            prices.learn(cloud.good @ rows[order[: len(cloud.good)]])
        low = float(cost[order[0]])
        lows.append(low)
        middles.append(float(cost[order[number // 2]]))
        if low == cost[order[int(0.7 * number)]]:  # it is on a flat place
            cloud.step *= math.exp(0.2 + cloud.slow / cloud.damp)
        if (cloud.spread < TINY * step).all() or cloud.narrow:
            break
        age = len(lows)
        if age > span and np.isfinite(cost).all():
            last = lows[-span:]
            if max(*last, cost.max()) - min(last) < TINY + 1e-15 * abs(low):
                break
        w = 120 + 30 * n // number + age // 5
        if age > 2 * w and all(
            np.median(x[-20:]) >= np.median(x[-w : 20 - w]) for x in (lows, middles)
        ):
            break
        yield
    return lowest


def gather(judge: Judge, rng: Any, size: int, most: int) -> Turns:
    """Search with a crowd of points that gets smaller.

    At the beginning it can go a little over the limits, as in the method of T. Takahama and
    S. Sakai.
    """
    z, options = anywhere(judge, rng, size)
    crowd = Crowd(z, options, rng)
    rows = judge(z, options)
    spent, stuck = judge.fresh, 0
    allowed = float(np.median(judge.bad(rows))) if judge.count else 0.0
    allowed = allowed if np.isfinite(allowed) else 0.0
    while spent < most and stuck < STUCK:
        limit = allowed * max(0.0, 1 - 2 * spent / most) ** 5
        order, bad, cost = judge.rank(rows, limit)
        z, options = crowd.ask(order)
        new = judge(z, options)
        spent += judge.fresh
        stuck = 0 if judge.fresh else stuck + 1
        _, new_bad, new_cost = judge.rank(new, limit)
        same = new_bad == bad
        win = (new_bad < bad) | (same & (new_cost <= cost))
        with np.errstate(invalid="ignore"):
            gain = np.where(same, cost - new_cost, bad - new_bad)
        gain = np.where(win, np.nan_to_num(gain, nan=0.0, posinf=1.0), 0.0)
        crowd.tell(z, options, win, gain)
        rows = np.where(win[:, None], new, rows)
        cost = rows[:, 0]
        flat = np.isfinite(cost).all() and np.ptp(cost) <= TINY + 1e-15 * abs(cost.min())
        if limit == 0 and flat:
            break
        want = max(4, round(size - (size - 4) * min(1.0, spent / most)))
        if want < len(rows):
            best = judge.rank(rows, limit)[0][:want]
            crowd.keep(best)
            rows = rows[best]
        yield
    return judge.lowest(rows)


def begin(judge: Judge, rng: Any, start: tuple[Floats, Ints], row: Floats | None) -> None:
    """Go down from the first point."""
    n = len(judge.space.steps)
    while not judge.known:  # the first points have no cost, so it does not know the limits
        judge(*anywhere(judge, rng, 10))
        if not judge.fresh:
            return
    if judge.best[0] == np.inf:
        return
    if row is None or not np.isfinite(row).all():
        assert judge.where is not None
        start, row = judge.where, None
    if judge.count:
        some = min(2 * (n + len(judge.space.lists)), judge.left // 10)
        rows = judge(*anywhere(judge, rng, some))
        rows = rows if row is None else np.concatenate([row[None], rows])
        good = np.abs(rows[np.isfinite(rows).all(axis=1), 1:])
        if len(good):
            size = np.median(good, axis=0)
            judge.rescale(np.where(size > 0, size, 1.0))
    if len(judge.space.real):
        descend(judge, *start, 100 * n, row=row)


def ponder(judge: Judge, rng: Any, start: tuple[Floats, Ints], row: Floats, together: int) -> None:
    """Use the model of the cost, and then go down from the best point."""
    space = judge.space
    everything = len(space.steps) + len(space.lists)
    # The descents are better at the end of the way, but only the model sees the steps.
    turns = 20 if len(space.real) == everything else 60
    think(Thinker(judge, rng), start, row, min(turns * everything, ENOUGH), together)
    if len(space.real) and judge.where is not None:
        descend(judge, *judge.where, 100 * len(space.steps))


def search(
    judge: Judge,
    rng: Any,
    start: tuple[Floats, Ints],
    *,
    known: bool = False,
    model: bool | None = None,
    together: int = 1,
) -> Iterator[Low]:
    """Share the calls between the methods, and return how each search ends.

    With few calls it begins with a model of the cost. But if the first point is `known` to be good
    and there are limits, the descents are better from the beginning.

    Then there are four methods.
    The first one is a cloud that is two times bigger in each search, and the second one is a small
    cloud, as in the method BIPOP of N. Hansen. The third one is a crowd and the last one goes down
    with derivatives. The next turn is for the method with fewer calls.
    """
    space = judge.space
    n = len(space.steps)
    everything = n + len(space.lists)
    mixed = len(space.real) < everything
    few = judge.left <= FEW * everything and everything <= MANY
    row = judge(start[0][None], start[1][None])[0]
    easy = known and judge.count > 0 and not mixed and judge.left > 20 * everything
    if model or (model is None and few and not easy):
        ponder(judge, rng, start, row, together)
    else:
        begin(judge, rng, start, row)
    base = 4 + int(3 * math.log(everything))
    # The descents only help if there are limits, or steps that they do not see.
    share = np.array([n > 0, n > 0, 1, 3 * (len(space.real) > 0 and (mixed or judge.count > 0))])
    spent = np.zeros(4)
    spent[0] = judge.calls
    if judge.count:
        spent[1:3] = judge.calls
    live: list[Turns | None] = [None] * 4
    clouds = crowds = idle = 0
    first = True
    while idle < 200:  # without this it never ends if it already knows all the points
        with np.errstate(divide="ignore", invalid="ignore"):
            who = int(np.argmin(np.where(share > 0, spent / share, np.inf)))
        if first and n:
            who = 3 if judge.count and share[3] else 0
        first = False
        turn = live[who]
        if turn is None:
            if who == 0:
                turn = scatter(judge, rng, base * 2**clouds, 0.2)
                clouds += 1
            elif who == 1:
                number = max(4, int(base * (0.5 * 2**clouds) ** (rng.random() ** 2)))
                step = 0.2 * 10 ** (-2 * rng.random())
                turn = scatter(judge, rng, number, step, max(spent[0] // 2, 50 * everything))
            elif who == 2:
                crowds += 1
                turn = gather(judge, rng, max(20, 5 * everything), 250 * everything * 2**crowds)
            else:
                turn = fall(judge, rng)
        live[who] = turn
        before = judge.calls
        try:
            next(turn)
            while not (mixed and judge.count):  # with steps and limits they go by turns
                next(turn)
        except StopIteration as end:
            live[who] = None
            yield end.value
        spent[who] += judge.calls - before + 1
        idle = 0 if judge.calls > before else idle + 1
