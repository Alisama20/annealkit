"""For few calls and several costs: the model says what to try to fill the front."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from annealkit._judge import Judge
from annealkit._model import FAR, LOOKS, SMALL, TINY, WINDOW, Guess, Point, Points
from annealkit._space import Floats, Ints

ENDS, STRAY = 0.25, 0.1  # how many calls go to the lowest value of one cost, and far
SUM = 1e-3  # how much all the costs count, when it is the worst one that matters


class Target(NamedTuple):
    """A place of the front to go to: the costs that it wants, and what one unit of each is."""

    want: Floats
    unit: Floats
    near: Ints  # the points around it
    alone: bool  # if only one cost matters


class Weaver(Points):
    """It looks for the front of several costs.

    Each call goes to an empty place of the front, between points that it knows, or to the lowest
    value of one cost. Each point has its own window.
    """

    def __init__(self, judge: Judge, rng: Any) -> None:
        super().__init__(judge, rng)
        self.windows = np.zeros(0)
        self.tries: dict[tuple[int, ...], int] = {}

    def add(self, z: Floats, options: Ints, rows: Floats) -> None:
        """Keep some points, with the first window."""
        super().add(z, options, rows)
        self.windows = np.concatenate([self.windows, np.full(len(z), WINDOW)])

    def tired(self, near: list[tuple[int, ...]], empty: Floats) -> int:
        """Choose an empty place, not always the same one."""
        empty = empty * 0.6 ** np.array([self.tries.get(x, 0) for x in near]) + TINY
        half = self.rng.random() < 0.5
        i = int(empty.argmax() if half else self.rng.choice(len(near), p=empty / empty.sum()))
        self.tries[near[i]] = self.tries.get(near[i], 0) + 1
        return i

    def target(self, costs: Floats, front: Ints) -> tuple[Ints, int]:
        """Return the points around an empty place, or the end of the front of one cost."""
        goals = costs.shape[1]
        y = costs[front]
        y = (y - y.min(axis=0)) / np.maximum(np.ptp(y, axis=0), TINY)
        if len(front) <= goals or self.rng.random() < ENDS:
            k = int(self.rng.integers(goals))
            return front[[np.lexsort((y.sum(axis=1), y[:, k]))[0]]], k
        if goals == 2:
            order = np.argsort(y[:, 0], kind="stable")
            some = np.stack([order[:-1], order[1:]], axis=1)
            empty = np.abs(y[some[:, 0]] - y[some[:, 1]]).prod(axis=1)
        else:
            away = cdist(y, y)
            some = np.argsort(away, axis=1, kind="stable")[:, :goals]
            empty = np.sort(away, axis=1)[:, 1 : goals + 1].mean(axis=1)
        near = [tuple(sorted(front[x].tolist())) for x in some]
        return np.array(near[self.tired(near, empty)], dtype=np.intp), -1

    def fall(
        self, guess: Guess, z: Floats, options: Ints, box: Floats, margin: Floats, aim: Target
    ) -> Floats:
        """Go down in the model to the target: the cost that is farther from it is what counts."""
        if not len(self.real):
            return z
        x = self.places(z[None], options[None])[0]
        g, unit, want = len(aim.unit), aim.unit, aim.want
        last: dict[bytes, tuple[Floats, Floats]] = {}

        def at(v: Floats) -> tuple[Floats, Floats]:
            u = v[:-1]
            name = u.tobytes()
            if name not in last:
                x[self.real] = u
                last.clear()
                last[name] = guess.model(x[None])[0], guess.model.slope(x)[self.real].T
            return last[name]

        def rest(v: Floats) -> Floats:
            y = at(v)[0]
            most = [] if aim.alone else v[-1] - (y[:g] - want) / unit
            return np.asarray(np.concatenate([most, -(y[g:] + margin)]))

        def slopes(v: Floats) -> Floats:
            y = at(v)[1]
            costs, limits = np.c_[-y[:g] / unit[:, None], np.ones(g)], np.c_[-y[g:], 0 * y[g:, 0]]
            return np.asarray(limits if aim.alone else np.concatenate([costs, limits]))

        weight = 1.0 if aim.alone else SUM
        z = z.copy()
        begin = np.clip(z[self.real], *box)
        far = 0.0 if aim.alone else float(((at(np.append(begin, 0))[0][:g] - want) / unit).max())
        both = not aim.alone or self.judge.count > 0
        end = minimize(
            lambda v: weight * ((at(v)[0][:g] - want) / unit).sum() + (0 if aim.alone else v[-1]),
            np.append(begin, far),
            jac=lambda v: np.append(weight * (at(v)[1][:g].T / unit).sum(axis=1), not aim.alone),
            method="SLSQP",
            bounds=[*box.T, (None, None)],
            constraints=[{"type": "ineq", "fun": rest, "jac": slopes}] if both else [],
            options={"maxiter": 40, "ftol": 1e-10},
        ).x[:-1]
        z[self.real] = np.clip(np.where(np.isfinite(end), end, begin), *box)
        return z

    def look(
        self, guess: Guess, some: Point, box: Floats, margin: Floats, aim: Target
    ) -> tuple[Floats, Ints, Floats, Floats, Floats, Floats]:
        """Return the points, what the model says of them, and how far they are from the target."""
        g = len(aim.unit)

        def judge(z: Floats, options: Ints) -> tuple[Floats, Floats, Floats, Floats]:
            x = self.places(z, options)
            said = guess.model(x)
            y = (said[:, :g] - aim.want) / aim.unit
            far = y.sum(axis=1) if aim.alone else y.max(axis=1) + SUM * y.sum(axis=1)
            return x, said, far, np.maximum(said[:, g:] + margin, 0).sum(axis=1)

        z, options = some
        _, _, far, bad = judge(z, options)
        best = np.lexsort((far, bad))[:2]
        fallen = [
            self.fall(guess, z[a], options[a], np.array([np.minimum(box[0], z[a][self.real]),
                      np.maximum(box[1], z[a][self.real])]), margin, aim)
            for a in best
        ]  # fmt: skip
        z, options = np.concatenate([z, fallen]), np.concatenate([options, options[best]])
        x, said, far, bad = judge(z, options)
        return z, options, said, far, bad, cdist(x, self.places(self.z, self.options))

    def choose(self) -> tuple[Point, Floats, int]:
        """Return a point, what the model says of it, and the point where its window is."""
        g = self.judge.goals
        rows, bad, good = self.scaled()
        possible = np.flatnonzero(np.logical_and(good, bad <= 0))
        if len(possible):
            front = possible[alive(rows[possible, :g])]
        else:
            front = np.lexsort((rows[:, :g].sum(axis=1), np.where(good, bad, np.inf)))[:1]
        near, k = self.target(rows[:, :g], front)
        x = self.places(self.z, self.options)
        d = x.shape[1]
        full = (d + 1) * (d + 2) // 2
        far = self.rng.random() < STRAY
        middle = int(self.rng.choice(near))
        if far:
            guess = Guess(x, rows, g, 0.0, False)
        else:
            away = ((x - x[middle]) ** 2).sum(axis=1)
            away[near] = -1
            use = np.argsort(away, kind="stable")[: max(2 * full, 10)]
            guess = Guess(x[use], rows[use], g, 1.0, len(use) >= 1.2 * full)
        y = guess.of(rows[near])[:, :g]
        if k >= 0:
            unit = np.full(g, 1 / SUM)
            unit[k] = 1.0
            aim = Target(y.min(axis=0), unit, near, True)
        else:
            aim = Target(y.min(axis=0), np.maximum(np.ptp(y, axis=0), 1e-9), near, False)
        if far:
            box = np.array([np.zeros(len(self.real)), np.ones(len(self.real))])
            z, options, said, off, over, gap = self.look(
                guess, self.spread(LOOKS), box, np.zeros(1), aim
            )
            over = np.where(gap.min(axis=1) < FAR * np.sqrt(d), np.inf, over)
            a = np.lexsort((off, over))[0]
            return (z[a : a + 1], options[a : a + 1]), guess.rows(said[a : a + 1]), -1
        at, taken = self.z[middle], self.options[middle]
        now = ((y - aim.want) / aim.unit).sum(axis=1).min() - 1e-9 if k >= 0 else 1 + g * SUM
        while self.windows[middle] > SMALL:
            window = self.windows[middle]
            box = np.clip([at[self.real] - window, at[self.real] + window], 0, 1)
            some = self.around(at, taken, LOOKS, window)
            if len(near) > 1:  # also in the way from one to another
                a, b = self.z[near[:2]]
                way = self.snap(a + self.rng.random((LOOKS // 10, 1)) * (b - a))
                some = (
                    np.concatenate([some[0], way]),
                    np.concatenate([some[1], np.repeat(taken[None], len(way), axis=0)]),
                )
            z, options, said, off, over, gap = self.look(guess, some, box, self.margin, aim)
            over[over < 1e-12] = 0
            better = over < bad[middle] if bad[middle] > 0 else (over == 0) & (off < now)
            better &= gap.min(axis=1) > (1e-5 * window if len(self.real) else 1e-9)
            if better.any():
                a = np.lexsort((off, np.where(better, over, np.inf)))[0]
                return (z[a : a + 1], options[a : a + 1]), guess.rows(said[a : a + 1]), middle
            self.windows[middle] /= 4
        return self.spread(1), rows[middle][None], -1

    def go(self, number: int) -> None:
        """Choose some points, call the cost in all of them at the same time, and learn."""
        real, points, middles = len(self.z), [], []
        g = self.judge.goals
        for _ in range(number):
            point, row, middle = self.choose()
            points.append(point)
            middles.append(middle)
            row[:, g:] *= self.judge.size
            self.add(*point, row)
        rows, bad, good = (x[:real] for x in self.scaled())
        possible = np.logical_and(good, bad <= 0)
        self.z, self.options = self.z[:real], self.options[:real]
        self.rows, self.windows = self.rows[:real], self.windows[:real]
        new = self.ask(*(np.concatenate(x) for x in zip(*points, strict=True)))
        for i, (row, middle) in enumerate(zip(new, middles, strict=True)):
            if middle < 0 or middle >= real:
                continue
            over = np.maximum(row[g:] / self.judge.size, 0)
            window = self.windows[middle]
            if possible.any():
                better = over.sum() == 0 and not (rows[possible, :g] <= row[:g]).all(axis=1).any()
            else:
                better = over.sum() < bad.min()
            self.inside(over, window)
            if better:
                self.windows[real + i] = min(1.6 * window, 1.0)
            else:
                self.windows[real + i] = window
                self.windows[middle] = max(window / 2, SMALL)


def alive(costs: Floats) -> Ints:
    """Return the places of the points that no other one beats."""
    keep: list[int] = []
    for i in np.lexsort(costs.T[::-1]).tolist():
        if not (costs[keep] <= costs[i]).all(axis=1).any():
            keep.append(i)
    return np.array(keep, dtype=np.intp)
