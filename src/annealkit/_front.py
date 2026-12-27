"""The front of several costs: all the points that no other one beats, and how they improve."""

from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from annealkit._cloud import Cloud
from annealkit._judge import Judge, flat
from annealkit._model import Point, think
from annealkit._search import ENOUGH, FEW, anywhere, fold
from annealkit._space import Floats, Ints, Space
from annealkit._weaver import Weaver

STEP = 0.2  # the first step of each point
CHILDREN = 8  # how many points it tries in each turn
ENDS = 0.05  # how many of them come from the ends of the front
FLOOR = 0.1  # the least use of each way of making points
MEMORY = 0.9
CLOUDS = 0.3  # how many calls are for the lowest value of one cost, or of a mixture
POOR = 10  # how many points it keeps while none respects the limits
SOME = 5  # how many points of the front compete to have a child, with three costs or more
MIXED = 0.75  # how many times the best one for a mixture of the costs has it, and not the loneliest
THINK, LESS = 50, 300  # how many calls for each variable are for the model, and in all
LOST = 200


class Archive:
    """The points that no other one beats. Each one has its own step, and the shape of it.

    While no point respects the limits, it keeps the ones that are nearer.
    """

    parts = ("z", "options", "rows", "steps", "shapes", "names")

    def __init__(self, space: Space, goals: int, limits: int, room: int = 256) -> None:
        r = len(space.real)
        self.goals = goals
        self.number = self.count = 0
        self.z = np.empty((room, len(space.steps)))
        self.options = np.empty((room, len(space.lists)), dtype=np.intp)
        self.rows = np.empty((room, goals + limits))
        self.steps = np.empty(room)
        self.shapes = np.empty((room, r, r))
        self.names = np.empty(room, dtype=np.intp)
        self.possible = False
        self.round = np.eye(r)

    @property
    def costs(self) -> Floats:
        """The costs of the points."""
        return self.rows[: self.number, : self.goals]

    def drop(self, out: Any) -> None:
        """Take some points out."""
        keep = np.flatnonzero(~out)
        for part in self.parts:
            data = getattr(self, part)
            data[: len(keep)] = data[: self.number][keep]
        self.number = len(keep)

    def add(self, z: Floats, options: Ints, row: Floats, size: Floats) -> int:
        """Try to put a point in the front. Return its name, or -1 if it is not good."""
        if not np.isfinite(row).all():
            return -1
        g, old = self.goals, self.costs
        over = float(np.maximum(row[g:] / size, 0).sum())
        if over > 0:
            if self.possible:
                return -1
            if self.number == POOR:
                bad = np.maximum(self.rows[: self.number, g:] / size, 0).sum(axis=1)
                if over >= bad.max():
                    return -1
                self.drop(np.arange(POOR) == bad.argmax())
        elif not self.possible:
            self.possible, self.number = True, 0
        else:
            if (old <= row[:g]).all(axis=1).any():
                return -1
            beaten = (row[:g] <= old).all(axis=1)
            if beaten.any():
                self.drop(beaten)
        i = self.number
        if i == len(self.z):
            for part in self.parts:
                data = getattr(self, part)
                setattr(self, part, np.concatenate([data, np.empty_like(data)]))
        self.z[i], self.options[i], self.rows[i] = z, options, row
        self.steps[i], self.shapes[i], self.names[i] = STEP, self.round, self.count
        self.number += 1
        self.count += 1
        return self.count - 1

    def find(self, name: int) -> int:
        """Return where a point is now, or -1 if it is out."""
        places = np.flatnonzero(self.names[: self.number] == name)
        return int(places[0]) if len(places) else -1


class Jury(Judge):
    """A judge for several costs: a row has all of them, and then the limits."""

    goals = 0  # it does not know how many costs there are until the first answer
    front: Archive | None = None
    names: list[int]  # the name in the front of each new point of the last call

    def read(self, answer: Any) -> tuple[Floats, Floats | None]:
        """Return the costs and the limits. None means that it did not say them."""
        limits = None
        if isinstance(answer, tuple) and len(answer) == 2 and np.ndim(answer[0]):
            answer, limits = answer[0], flat(answer[1])
        costs = flat(answer)
        if len(costs) > 1 and not self.goals:
            self.goals = len(costs)
        if len(costs) != self.goals:
            if np.isfinite(costs).all():
                raise ValueError("the cost must always return the same number of costs, 2 or more")
            costs = np.full(max(self.goals, 1), np.inf)
        return costs, limits

    def __call__(self, z: Floats, options: Ints) -> Floats:
        """Return the costs and the limits of some points, one in each row."""
        self.names = []
        return super().__call__(z, options)

    def keep(self, z: Floats, options: Ints, row: Floats) -> None:
        """Try to put the point in the front."""
        if self.front is None and np.isfinite(row).all():
            self.front = Archive(self.space, self.goals, self.count)
        self.names.append(-1 if self.front is None else self.front.add(z, options, row, self.size))

    def rescale(self, size: Floats) -> None:
        """Say what is a normal value of each limit."""
        self.size = size


def alone(costs: Floats, rng: Any, number: int) -> Ints:
    """Choose some points of the front, more often where it is empty.

    With many costs almost no point beats another one, so to be alone is not enough to be good.
    Then most of the points are the best ones for some importance of each cost, by chance.
    """
    many, goals = costs.shape
    if many <= goals + 1:
        return np.asarray(rng.integers(many, size=number))
    low = costs.min(axis=0)
    y = (costs - low) / np.maximum(costs.max(axis=0) - low, 1e-300)
    if goals == 2:  # the part of the area that only this point covers
        order = np.argsort(y[:, 0], kind="stable")
        a, b = y[order].T
        area = np.empty(many)
        area[1:-1] = (a[2:] - a[1:-1]) * (b[:-2] - b[1:-1])
        area[[0, -1]] = area[1:-1].max()
        total = np.cumsum(area + 1e-300)
        places = np.searchsorted(total, rng.random(number) * total[-1])
        who = order[np.minimum(places, many - 1)]
    else:
        some = rng.integers(many, size=(number, SOME))
        away = np.partition(cdist(y[some.ravel()], y), goals, axis=1)[:, 1 : goals + 1]
        far = away.mean(axis=1).reshape(some.shape)
        who = some[np.arange(number), far.argmax(axis=1)]
        for i in np.flatnonzero(rng.random(number) < MIXED):
            bad = y * rng.dirichlet(np.ones(goals)) ** 2
            who[i] = (bad.max(axis=1) + 1e-3 * bad.sum(axis=1)).argmin()
    ends = rng.random(number) < ENDS
    who[ends] = costs.argmin(axis=0)[rng.integers(goals, size=int(ends.sum()))]
    return np.asarray(who)


class Family:
    """It makes children of the points of the front in three ways, and learns which one is better.

    The first way is a normal step, where each point learns the size and the shape of its own, as
    in the method MO-CMA-ES of C. Igel, N. Hansen and S. Roth. The second one adds the difference
    of other two points of the front, and the last one takes some variables of another point, or
    changes only one.
    """

    def __init__(self, jury: Jury, front: Archive, rng: Any) -> None:
        space = jury.space
        self.jury, self.front, self.rng = jury, front, rng
        self.real, self.whole = space.real, np.flatnonzero(space.steps > 0)
        self.steps = space.steps[self.whole]
        self.sizes = np.array([len(x) for x in space.lists], dtype=np.intp)
        self.pieces = len(self.whole) + len(self.sizes)
        n = max(len(self.real), 1)
        self.learn, self.damp = 2 / (n * n + 6), 1 + n / 2
        self.ways = np.array([len(self.real) > 0, True, True])
        self.credit, self.used = self.ways * 1.0, np.ones(3)

    def normal(self, who: Ints) -> tuple[Floats, Floats]:
        """Return a step for some points, and the noise that made it."""
        front, r = self.front, self.real
        noise = self.rng.normal(size=(len(who), len(r)))
        z = front.z[who]
        moves = (front.shapes[who] @ noise[:, :, None])[:, :, 0]
        z[:, r] += front.steps[who][:, None] * moves
        return z, noise

    def pick(self, z: Floats, options: Ints) -> None:
        """Change one or two of the steps and options of a point."""
        rng, w = self.rng, len(self.whole)
        for k in rng.permutation(self.pieces)[: 1 + int(rng.random() < 0.3)]:
            if k < w:
                jump = rng.choice([-1, 1]) * rng.geometric(rng.uniform(0.3, 0.9))
                z[self.whole[k]] += jump / self.steps[k]
            else:
                options[k - w] = rng.integers(self.sizes[k - w])

    def mix(self, z: Floats, options: Ints, way: int) -> None:
        """Change a point with others of the front."""
        front, rng = self.front, self.rng
        n = len(z)
        a, b = rng.integers(front.number, size=2)
        if way == 1:
            move = rng.uniform(0.3, 0.9) * (front.z[a] - front.z[b])
            some = rng.random(n) < 0.9
            if n:
                some[rng.integers(n)] = True
            z += np.where(some, move, 0)
            swap = rng.random(len(options)) < 0.5
            options[swap] = front.options[a][swap]
            return
        if rng.random() < 0.5:
            swap = rng.random(n + len(options)) < 0.5
            z[swap[:n]] = front.z[a][swap[:n]]
            options[swap[n:]] = front.options[a][swap[n:]]
        if self.pieces and rng.random() * (n + len(options)) < self.pieces:
            self.pick(z, options)
        elif len(self.real):
            i = rng.choice(self.real)
            z[i] = rng.random() if rng.random() < 0.3 else (
                z[i] + rng.normal() * 10 ** rng.uniform(-3, -0.5)
            )  # fmt: skip

    def __call__(self, number: int) -> None:
        """Make some children, and put the good ones in the front."""
        front, rng, goals = self.front, self.rng, self.front.goals
        if front.possible:
            who = alone(front.costs, rng, number)
        else:
            who = rng.integers(front.number, size=number)
        share = self.credit / self.used
        share = np.where(self.ways, np.maximum(share / max(share.sum(), 1e-300), FLOOR), 0)
        if front.number <= goals + 1:
            share[1] = 0
        way = rng.choice(3, size=number, p=share / share.sum())
        z, noise = self.normal(who)
        options, names = front.options[who], front.names[who]
        steps, shapes = front.steps[who], front.shapes[who]
        for i in range(number):
            if way[i]:
                z[i] = front.z[who[i]]
                self.mix(z[i], options[i], int(way[i]))
            elif self.pieces and rng.random() < 0.5:
                self.pick(z[i], options[i])
        inside = fold(z)
        before = front.costs.copy() if front.possible else None
        rows = self.jury(inside, options)
        new = self.jury.names if len(self.jury.names) == number else [-1] * number
        self.used, self.credit = self.used * MEMORY, self.credit * MEMORY
        for i, (name, row) in enumerate(zip(new, rows, strict=True)):
            normal = way[i] == 0
            self.used[way[i]] += 1
            if name >= 0:
                self.credit[way[i]] += 1.0 if before is None else gain(before, row[:goals])
                place = front.find(name)
                if place < 0:
                    continue
                front.steps[place] = steps[i] * math.exp(1 / self.damp) if normal else steps[i]
                same = normal and np.array_equal(inside[i], z[i])
                front.shapes[place] = self.turn(shapes[i], noise[i]) if same else shapes[i]
            elif normal:
                place = front.find(int(names[i]))
                if place >= 0:
                    less = front.steps[place] * math.exp(-1 / (4.5 * self.damp))
                    front.steps[place] = max(less, 1e-12)

    def turn(self, shape: Floats, noise: Floats) -> Floats:
        """Make a direction that was good more likely."""
        size = float(noise @ noise)
        a = math.sqrt(1 - self.learn)
        b = a / size * (math.sqrt(1 + self.learn / (1 - self.learn) * size) - 1)
        return a * shape + b * np.outer(shape @ noise, noise)


def gain(costs: Floats, new: Floats) -> float:
    """How much a new point moves the front, with each cost in its own unit."""
    unit = np.ptp(costs, axis=0)
    unit = np.where(unit > 0, unit, 1)
    return max(0.0, float(((costs - new) / unit).max(axis=1).min()))


def lowest(jury: Jury, front: Archive, k: int, rng: Any) -> Generator[None, None, None]:
    """Look for the lowest value of one cost, or of a mixture of all of them, with clouds.

    The front keeps the good points of the way.
    """
    space, g = jury.space, front.goals
    n = len(space.steps)
    options = [len(x) for x in space.lists]
    base = 4 + int(3 * math.log(n))
    clouds = 0
    while True:
        number = base * 2**clouds if rng.random() < 0.5 else base
        clouds += 1
        share = rng.dirichlet(np.ones(g)) if rng.random() < 0.5 else np.eye(g)[k]
        wide = np.ptp(front.costs, axis=0)
        share = share / np.where(wide > 0, wide, 1)
        near = rng.random() < 0.5
        middle = rng.uniform(0.1, 0.9, n)
        if near:
            middle = front.z[int((front.costs @ share).argmin())].copy()
        cloud = Cloud(middle, 0.02 if near else STEP, number, space.steps, options, rng)
        span = 10 + math.ceil(30 * n / number)
        lows: list[float] = []
        stuck = 0
        while stuck < 20:
            z, taken = cloud.ask()
            rows = jury(fold(z), taken)
            stuck = 0 if jury.fresh else stuck + 1
            bad = np.maximum(rows[:, g:] / jury.size, 0).sum(axis=1)
            cost = np.where(share > 0, rows[:, :g], 0) @ share
            order = np.lexsort((cost, bad))
            cloud.tell(order)
            lows.append(float(cost[order[0]]))
            yield
            last = lows[-span:]
            still = len(lows) > 2 * span and max(last) - min(last) <= 1e-10 * abs(min(last))
            if still or cloud.narrow or (cloud.spread < 1e-9).all():
                break


def gather(jury: Jury, rng: Any, start: Point, together: int, model: bool) -> None:
    """Look for the front until there are no more calls, or until all the points are known."""
    space = jury.space
    n = len(space.steps)
    z, options = start[0][None], start[1][None]
    rows = jury(z, options)
    while jury.front is None:  # nothing has costs yet
        z, options = anywhere(jury, rng, 10)
        rows = jury(z, options)
        if not jury.fresh:
            return
    front = jury.front
    if model:
        i = int(np.isfinite(rows).all(axis=1).argmax())
        points = Weaver(jury, rng)
        size = n + len(space.lists)
        # With many calls the cost is fast, so the model must not be slow.
        turns = min(THINK * size, LESS if jury.left > FEW * size else ENOUGH)
        think(points, (z[i], options[i]), rows[i], turns, together)
        for i in range(front.number):  # its window says how big the first step must be
            near = np.abs(points.z - front.z[i]).sum(axis=1).argmin()
            front.steps[i] = min(max(points.windows[near], 1e-6), STEP)
    else:
        jury(*anywhere(jury, rng, 4))
    family = Family(jury, front, rng)
    ways: list[Generator[None, None, None]] = []
    if n:
        ways = [lowest(jury, front, k, rng) for k in range(front.goals)]
    begin, spent, idle = jury.calls, 0, 0
    while idle < LOST:
        before = jury.calls
        if ways and spent < CLOUDS * (before - begin):
            next(ways[int(rng.integers(len(ways)))])
            spent += jury.calls - before
        else:
            family(max(CHILDREN, together))
        idle = 0 if jury.calls > before else idle + 1
