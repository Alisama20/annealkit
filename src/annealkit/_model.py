"""For few calls: a model of the cost and the limits says where the next call is worth more."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from annealkit._judge import Judge
from annealkit._space import Floats, Ints

TINY = 1e-300
RIDGE = 1e-10
WINDOW, SMALL = 0.2, 1e-9  # the first size of the window, and the last one
LOOKS = 600  # how many points it tries in the model before each call
FAR = 0.03  # how far from the known points the far calls are
TURN = 4  # one of each four calls is far
IDLE = 100

Point = tuple[Floats, Ints]


def slide(cost: Any, x: Floats, **options: Any) -> Floats:
    """Go down with SLSQP in a surface of the model."""
    with warnings.catch_warnings():
        # Old versions of SciPy say it if a step goes out of the box by the last decimal.
        warnings.filterwarnings("ignore", "Values in x were outside bounds", RuntimeWarning)
        return np.asarray(minimize(cost, x, method="SLSQP", **options).x)


class Model:
    """A surface through all the points: cubes of the distances, and a polynomial.

    With few points the polynomial is a plane, and `square` adds the smallest parabola. With enough
    of them, `full` is for all the products of two variables. One matrix is enough for the cost and
    all the limits.
    """

    def __init__(self, x: Floats, y: Floats, square: float, full: bool) -> None:
        n, d = x.shape
        self.middle = x.mean(axis=0)
        self.size = max(float(np.abs(x - self.middle).max()), TINY)
        self.x = (x - self.middle) / self.size
        self.square, self.full = square, full
        self.pairs = np.triu_indices(d) if full else (np.zeros(0, int), np.zeros(0, int))
        away, inside = cdist(self.x, self.x) ** 3, self.x @ self.x.T
        p = self.powers(self.x)
        k = p.shape[1]
        matrix = np.block(
            [[away + square * inside**2 + RIDGE * np.eye(n), p], [p.T, -RIDGE * np.eye(k)]]
        )
        inverse = np.linalg.inv(matrix)
        right = np.concatenate([y, np.zeros((k, y.shape[1]))])
        weights = inverse @ right
        weights += inverse @ (right - matrix @ weights)
        self.weights, self.rest = weights[:n], weights[n:]
        # What it would say of each point without that point.
        self.without = y - self.weights / np.diag(inverse)[:n, None]

    def powers(self, x: Floats) -> Floats:
        """Return the terms of the polynomial."""
        i, j = self.pairs
        return np.concatenate([np.ones((len(x), 1)), x, x[:, i] * x[:, j]], axis=1)

    def __call__(self, x: Floats) -> Floats:
        """Return the height of the surfaces in some points."""
        x = (x - self.middle) / self.size
        kernel = cdist(x, self.x) ** 3 + self.square * (x @ self.x.T) ** 2
        return np.asarray(kernel @ self.weights + self.powers(x) @ self.rest)

    def slope(self, x: Floats) -> Floats:
        """Return the derivatives in one point: a row for each variable."""
        x = (x - self.middle) / self.size
        d, (i, j) = len(x), self.pairs
        gap = x - self.x
        far = np.sqrt((gap**2).sum(axis=1))[:, None]
        kernel = 3 * far * gap + 2 * self.square * (self.x @ x)[:, None] * self.x
        out = kernel.T @ self.weights + self.rest[1 : 1 + d]
        products = self.rest[1 + d :]
        np.add.at(out, i, products * x[j][:, None])
        np.add.at(out, j, products * x[i][:, None])
        return np.asarray(out / self.size)


class Guess:
    """The model, where each cost and each limit is in the scale that is easier to predict.

    It tries a normal scale and a logarithmic one, takes out each point, and keeps the scale where
    the model orders the points better.
    """

    def __init__(self, x: Floats, rows: Floats, goals: int, square: float, full: bool) -> None:
        self.goals = goals
        costs, limits = rows[:, :goals], rows[:, goals:]
        self.low = costs.min(axis=0)
        self.wide = np.maximum(np.ptp(costs, axis=0), TINY)
        half = np.median(costs, axis=0) - self.low
        self.half = np.maximum(np.maximum(half, 1e-15 * self.wide), TINY)
        self.tall = np.log1p(self.wide / self.half)
        inside = [-x[x < 0] if (x < 0).sum() > 1 else np.abs(x) for x in limits.T]
        self.near = np.array([max(np.median(x), TINY) for x in inside])
        plain, logs = self.scales(rows)
        k = rows.shape[1]
        self.model = Model(x, np.concatenate([plain, logs], axis=1), square, full)
        order = np.concatenate([rows, self.model.without], axis=1)
        order = order.argsort(axis=0).argsort(axis=0) - (len(x) - 1) / 2
        right = np.array([(order[:, :k] * order[:, a : a + k]).sum(axis=0) for a in (k, 2 * k)])
        self.logs = right[1] > right[0] + 0.01 * (order[:, :k] ** 2).sum(axis=0)
        for name in ("weights", "rest"):
            w = getattr(self.model, name)
            setattr(self.model, name, np.where(self.logs, w[:, k:], w[:, :k]))

    def scales(self, rows: Floats) -> tuple[Floats, Floats]:
        """Return the rows in the normal scale and in the logarithmic one."""
        g = self.goals
        plain, logs = rows.copy(), rows.copy()
        up = np.maximum(rows[:, :g] - self.low, 0)
        plain[:, :g] = (rows[:, :g] - self.low) / self.wide
        logs[:, :g] = np.log1p(up / self.half) / self.tall
        logs[:, g:] = np.arcsinh(rows[:, g:] / self.near) * self.near
        return plain, logs

    def of(self, rows: Floats) -> Floats:
        """Return the rows in the scales of the model."""
        plain, logs = self.scales(rows)
        return np.where(self.logs, logs, plain)

    def rows(self, values: Floats) -> Floats:
        """Do the contrary: from what the model says to costs and limits."""
        g = self.goals
        plain, logs = values.copy(), values.copy()
        plain[:, :g] = self.low + values[:, :g] * self.wide
        logs[:, :g] = self.low + self.half * np.expm1(np.minimum(values[:, :g] * self.tall, 300))
        logs[:, g:] = self.near * np.sinh(np.clip(values[:, g:] / self.near, -50, 50))
        return np.where(self.logs, logs, plain)


class Points:
    """All the points that it knows, and ways of making others."""

    def __init__(self, judge: Judge, rng: Any) -> None:
        space = judge.space
        self.judge, self.rng = judge, rng
        self.steps, self.real = space.steps, space.real
        self.whole = np.flatnonzero(self.steps > 0)
        self.sizes = np.array([len(x) for x in space.lists], dtype=np.intp)
        self.size = len(self.steps) + len(self.sizes)
        self.z = np.zeros((0, len(self.steps)))
        self.options = np.zeros((0, len(self.sizes)), dtype=np.intp)
        self.rows = np.zeros((0, judge.goals))
        self.margin: Floats = np.zeros(1)  # how much inside of the limits it wants to be

    def places(self, z: Floats, options: Ints) -> Floats:
        """Return the points as numbers only: each option is a direction."""
        parts = [np.eye(k)[options[:, i]] / 2 for i, k in enumerate(self.sizes)]
        return np.concatenate([z, *parts], axis=1)

    def snap(self, z: Floats) -> Floats:
        """Put the variables with steps in the middle of their step."""
        z, steps = z.copy(), self.steps[self.whole]
        z[:, self.whole] = (np.minimum(np.floor(z[:, self.whole] * steps), steps - 1) + 0.5) / steps
        return z

    def spread(self, number: int) -> Point:
        """Return some points in all the box, with one in each slice of each variable."""
        slices = np.argsort(self.rng.random((number, self.size)), axis=0)
        u = (slices + self.rng.random((number, self.size))) / number
        n = len(self.steps)
        return self.snap(u[:, :n]), (u[:, n:] * self.sizes).astype(np.intp)

    def around(self, z: Floats, options: Ints, number: int, size: float) -> Point:
        """Return some changes of a point, each one in some of the variables."""
        rng = self.rng
        some = min(1.0, max(5 / self.size, 0.1))
        out, taken = np.repeat(z[None], number, axis=0), np.repeat(options[None], number, axis=0)
        move = rng.random(out.shape) < some
        jump = rng.uniform(-size, size, out.shape)
        steps = self.steps[self.whole]
        j = np.rint(jump[:, self.whole] / size * np.maximum(size * steps, 1))
        jump[:, self.whole] = np.where(j == 0, rng.choice([-1, 1], j.shape), j) / steps
        out = np.minimum(1 - np.abs(1 - np.mod(out + move * jump, 2)), 1 - 1e-12)
        change = rng.random(taken.shape) < max(0.15, some / 2)
        taken = np.where(change, rng.integers(np.maximum(self.sizes, 1), size=taken.shape), taken)
        return self.snap(out), taken

    def add(self, z: Floats, options: Ints, rows: Floats) -> None:
        """Keep some points."""
        old = self.rows
        if old.shape[1] < rows.shape[1]:  # they had no cost, so it did not know the limits
            old = np.full((len(old), rows.shape[1]), np.inf)
        self.z = np.concatenate([self.z, z])
        self.options = np.concatenate([self.options, options])
        self.rows = np.concatenate([old, rows])

    def ask(self, z: Floats, options: Ints) -> Floats:
        """Call the cost in some points, and keep them."""
        z = self.snap(z)
        rows = self.judge(z, options)
        self.add(z, options, rows)
        return rows

    def begin(self, start: Point, row: Floats) -> None:
        """Move each variable a little from the first point, and try all the options."""
        z, options = self.snap(start[0][None]), start[1][None]
        self.add(z, options, row[None])
        n = len(self.steps)
        jump = 0.1 * self.rng.choice([-1, 1], n)
        steps = self.steps[self.whole]
        jump[self.whole] = np.sign(jump[self.whole]) * np.maximum(np.rint(0.1 * steps), 1) / steps
        jump = np.where(np.abs(z[0] + jump - 0.5) > 0.5, -jump, jump)
        moved = np.clip(z + np.diag(jump), 0, 1)
        moved = moved[np.any(self.snap(moved) != z, axis=1)]
        self.ask(moved, np.repeat(options, len(moved), axis=0))
        if len(self.sizes):
            self.ask(*self.spread(self.size))

    def scaled(self) -> tuple[Floats, Floats, Any]:
        """Return the rows, how much they go over the limits, and which ones are not infinite."""
        g, good = self.judge.goals, np.isfinite(self.rows).all(axis=1)
        if self.judge.count:
            size = np.median(np.abs(self.rows[good, g:]), axis=0)
            self.judge.rescale(np.where(size > 0, size, 1.0))
        rows = self.rows.copy()
        rows[:, g:] /= self.judge.size
        rows[~good] = rows[good].max(axis=0)
        return rows, np.maximum(rows[:, g:], 0).sum(axis=1), good

    def inside(self, over: Floats, window: float) -> None:
        """Learn how much the model is wrong about the limits."""
        if self.judge.count:
            self.margin = np.where(over > 0, np.minimum(over, window), self.margin / 2)

    def go(self, number: int) -> None:
        """Choose some points, call the cost in all of them at the same time, and learn."""
        raise NotImplementedError

    def learned(self) -> bool:
        """If there are enough points for a model."""
        return bool(np.isfinite(self.rows).all(axis=1).sum() > 1)


class Thinker(Points):
    """It looks for the lowest cost.

    Three of each four calls are in a window around the best point, which grows when it finds
    something better and gets smaller when it does not. The other one is far from all the points.
    When the window is very small, it begins again in another place.
    """

    def __init__(self, judge: Judge, rng: Any) -> None:
        super().__init__(judge, rng)
        self.window, self.fails, self.done = WINDOW, 0, False
        self.first = 0  # the points before this one are from another search
        self.turn = self.fars = 0

    def order(self) -> tuple[Floats, Floats, int]:
        """Return the rows, how bad they are, and the best one."""
        rows, bad, _ = self.scaled()
        order = np.lexsort((rows[:, 0], bad))
        return rows, bad, int(order[order >= self.first][0])

    def fall(self, guess: Guess, z: Floats, options: Ints, box: Floats, margin: Floats) -> Floats:
        """Go down in the model from a point, only with the real numbers."""
        if not len(self.real):
            return z
        x = self.places(z[None], options[None])[0]
        last: dict[bytes, tuple[Floats, Floats]] = {}

        def at(u: Floats) -> tuple[Floats, Floats]:
            name = u.tobytes()
            if name not in last:
                x[self.real] = u
                last.clear()
                last[name] = guess.model(x[None])[0], guess.model.slope(x)[self.real]
            return last[name]

        z = z.copy()
        begin = np.clip(z[self.real], *box)
        scale = max(float(np.abs(at(begin)[1][:, 0] * (box[1] - box[0])).max()), TINY)
        limits: Any = {
            "type": "ineq",
            "fun": lambda u: -(at(u)[0][1:] + margin),
            "jac": lambda u: -at(u)[1][:, 1:].T,
        }
        end = slide(
            lambda u: at(u)[0][0] / scale,
            begin,
            jac=lambda u: at(u)[1][:, 0] / scale,
            bounds=box.T,
            constraints=limits if self.judge.count else [],
            options={"maxiter": 50, "ftol": 1e-12},
        )
        z[self.real] = np.clip(np.where(np.isfinite(end), end, begin), *box)
        return z

    def best(self, guess: Guess, some: Point, box: Floats, margin: Floats) -> Any:
        """Return the points that the model likes more, with what it says of them."""
        z, options = some
        said = guess.model(self.places(z, options))
        bad = np.maximum(said[:, 1:] + margin, 0).sum(axis=1)
        for a in np.lexsort((said[:, 0], bad))[:2]:
            z = np.concatenate([z, self.fall(guess, z[a], options[a], box, margin)[None]])
            options = np.concatenate([options, options[a][None]])
        x = self.places(z, options)
        said = guess.model(x)
        bad = np.maximum(said[:, 1:] + margin, 0).sum(axis=1)
        return z, options, said, bad, cdist(x, self.places(self.z, self.options))

    def far(self, rows: Floats, best: int) -> tuple[Point, Floats]:
        """Return a point that is far from the others, with what the model says of it."""
        x = self.places(self.z, self.options)
        guess = Guess(x, rows, 1, 0.0, False)
        self.fars += 1
        if self.done or self.fars % 2 == 0:
            some = self.spread(LOOKS)
        else:
            some = self.around(self.z[best], self.options[best], LOOKS, 1.0)
        box = np.array([np.zeros(len(self.real)), np.ones(len(self.real))])
        z, options, said, bad, away = self.best(guess, some, box, np.zeros(1))
        bad = np.where(away.min(axis=1) < FAR * np.sqrt(x.shape[1]), np.inf, bad)
        a = np.lexsort((said[:, 0], bad))[0]
        if bad[a] == np.inf:
            a = away.min(axis=1).argmax()
        return (z[a : a + 1], options[a : a + 1]), guess.rows(said[a : a + 1])

    def close(self, rows: Floats, bad: Floats, best: int) -> tuple[Point, Floats] | None:
        """Return a point of the window that is better in the model, if there is one."""
        x = self.places(self.z, self.options)
        d = x.shape[1]
        full = (d + 1) * (d + 2) // 2
        use = np.argsort(((x - x[best]) ** 2).sum(axis=1), kind="stable")[: max(2 * full, 10)]
        guess = Guess(x[use], rows[use], 1, 1.0, len(use) >= 1.2 * full)
        z, options = self.z[best], self.options[best]
        lowest = guess.of(rows[best][None])[0, 0]
        while self.window > SMALL:
            box = np.clip([z[self.real] - self.window, z[self.real] + self.window], 0, 1)
            some = self.around(z, options, LOOKS, self.window)
            some = np.concatenate([z[None], some[0]]), np.concatenate([options[None], some[1]])
            fallen = self.fall(guess, z, options, box, self.margin)
            some[0][0] = fallen
            new, taken, said, over, away = self.best(guess, some, box, self.margin)
            over[over < 1e-12] = 0
            better = over < bad[best] if bad[best] > 0 else (over == 0) & (said[:, 0] < lowest)
            least = 1e-5 * self.window if len(self.real) else 1e-9
            better &= (away[:, best] >= least) & (away.min(axis=1) > 1e-12)
            if better.any():
                a = np.lexsort((said[:, 0], np.where(better, over, np.inf)))[0]
                return (new[a : a + 1], taken[a : a + 1]), guess.rows(said[a : a + 1])
            self.window /= 4
        self.done = True
        return None

    def go(self, number: int) -> None:
        """Choose some points, call the cost in all of them at the same time, and learn."""
        real, points, kinds = len(self.z), [], []
        rows, bad, best = self.order()
        old = float(bad[best]), float(rows[best, 0])
        for _ in range(number):
            # After the first point, it believes what the model says of the ones before.
            rows, bad, best = self.order()
            found = None
            if not self.done and self.turn % TURN < TURN - 1:
                found = self.close(rows, bad, best)
            kinds.append("close" if found else "again" if self.done else "far")
            point, row = found or self.far(rows, best)
            self.done = False
            self.turn += 1
            points.append(point)
            row[:, 1:] *= self.judge.size
            self.add(*point, row)
        self.z, self.options, self.rows = self.z[:real], self.options[:real], self.rows[:real]
        new = self.ask(*(np.concatenate(x) for x in zip(*points, strict=True)))
        for i, (row, kind) in enumerate(zip(new, kinds, strict=True)):
            over = np.maximum(row[1:] / self.judge.size, 0)
            better = np.isfinite(row).all() and (float(over.sum()), float(row[0])) < old
            if kind == "again":
                self.first, self.window, self.fails = real + i, WINDOW, 0
            elif kind == "far" and better:
                self.window, self.fails = max(self.window, WINDOW / 2), 0
            elif kind == "close":
                self.inside(over, self.window)
                self.fails = 0 if better else self.fails + 1
                if better:
                    self.window = min(1.6 * self.window, 1.0)
                elif self.fails == 2:
                    self.window, self.fails = self.window / 2, 0


def think(points: Points, start: Point, row: Floats, most: int, together: int) -> None:
    """Spend some calls where the model says, some of them at the same time."""
    judge = points.judge
    end = judge.calls + most
    points.begin(start, row)
    idle = 0
    while judge.calls < end and idle < IDLE:
        before = judge.calls
        if points.learned():
            points.go(min(together, end - judge.calls))
        else:
            points.ask(*points.spread(together))
        idle = 0 if judge.calls > before else idle + 1
