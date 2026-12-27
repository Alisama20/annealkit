"""Cool a problem slowly, or measure it at some temperatures."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from annealkit import _engine
from annealkit.problem import Array, Moves, Problem

Floats = NDArray[np.float64]

COOLING = 0.9
"""Each temperature of the first quick cooling, divided by the one before."""
SHARE = 0.1
"""Part of the steps for the first quick cooling."""
POWER = 0.25
"""The steps at each temperature are proportional to this power of the specific heat."""
SHARES = 100
"""How many times the copies of a team are chosen again while they cool."""
LARGEST = 32
"""Most copies of a team, if the user does not choose them."""


class Walker:
    """A state that moves, with its cost and the best state that it has seen."""

    def __init__(self, problem: Problem, moves: Moves, rng: np.random.Generator) -> None:
        self.problem = problem
        self.moves = moves
        self.rng = rng
        self.state = np.ascontiguousarray(problem.begin(rng))
        self.kept = self.state.copy()
        cost = problem.cost(self.state, *problem.data)
        if cost is None:
            raise TypeError("the cost function does not return a number")
        if not np.isfinite(cost):
            raise ValueError("the cost of the first state must be finite")
        self.now = np.array([cost, cost])

    def walk(self, temperatures: Floats, steps: NDArray[np.int64]) -> Floats:
        """Move at each temperature, and return the mean, the variance and the accepted part."""
        p, m = self.problem, self.moves
        out = np.empty((len(temperatures), 3))
        functions = (m.propose, m.apply, m.odds, p.cost)
        walk = (self.rng, self.state, self.kept, self.now, temperatures, steps, out, *functions)
        if p.change is None:
            _engine.with_cost(*walk, p.data)
        else:
            _engine.with_change(*walk, p.change, p.data)
        return out

    def climb(self, steps: int) -> float:
        """Make random moves, and return the mean of the changes that make the state worse."""
        p, m = self.problem, self.moves
        up: float = _engine.climb(self.rng, self.state, steps, m.propose, m.apply, p.cost, p.data)
        self.now[0] = p.cost(self.state, *p.data)
        return up


@dataclass(frozen=True, eq=False)
class Path:
    """What happened at each temperature.

    Attributes
    ----------
    temperature
        From the hottest to the coldest one.
    cost
        The mean of the cost.
    heat
        The specific heat: how much the mean cost changes with the temperature. It is the variance
        of the cost divided by the square of the temperature.
    accepted
        Part of the moves that changed the cost.
    """

    temperature: Floats
    cost: Floats
    heat: Floats
    accepted: Floats


@dataclass(frozen=True, eq=False)
class Found:
    """The best state of an annealing.

    Attributes
    ----------
    state
        The best state of all the runs.
    cost
        Its cost.
    costs
        The best cost of each run. If all are the same, it is probably the best possible one.
    path
        What happened at each temperature in the run that found it. `walk` has no temperatures, so
        it does not give a path.
    """

    state: Array
    cost: float
    costs: Floats
    path: Path | None = None


@dataclass(frozen=True, eq=False)
class Equilibrium(Path):
    """The means of a problem at some temperatures, with errors.

    Attributes
    ----------
    cost_error, heat_error, entropy_error
        One standard deviation of each one.
    entropy
        The logarithm of how many states the problem visits, minus the one of the first
        temperature. If the first temperature is infinite, add the logarithm of the number of
        states to have the whole entropy.
    state
        One of the states of the last temperature. It is a typical one, and not the best one.
    """

    cost_error: Floats
    heat_error: Floats
    entropy: Floats
    entropy_error: Floats
    state: Array


def geometric(hot: float, cold: float, factor: float = 0.99) -> Floats:
    """Return temperatures where each one is the one before multiplied by the same factor.

    Examples
    --------
    >>> geometric(8, 1, factor=0.5)
    array([8., 4., 2., 1.])
    """
    if not (hot > cold > 0 and 0 < factor < 1):
        raise ValueError("it needs hot > cold > 0, and a factor between 0 and 1")
    n = int(np.floor(np.log(cold / hot) / np.log(factor) + 1e-9)) + 1
    return np.asarray(hot * factor ** np.arange(n), dtype=float)


def anneal(
    problem: Problem,
    *,
    steps: int | None = None,
    temperatures: ArrayLike | None = None,
    team: int | None = None,
    runs: int = 1,
    seed: int | None = None,
) -> Found:
    """Look for the state with the lowest cost: begin hot, and cool slowly.

    Parameters
    ----------
    problem
        What to minimise.
    steps
        How many moves to try in each run. With more steps the result is better. The default is
        20 000 for each item of the state.
    temperatures
        From hot to cold, all with the same number of steps. By default they are chosen by a quick
        cooling with a tenth of the steps.
    team
        How many copies cool together in each run. They share the steps, so it does not take longer.
        While they cool, the copies that are worse leave their place to the ones that are better.
        With 1 it is the usual annealing. By default there are more copies if the problem is small
        for the steps that it has, up to 32.
    runs
        How many times to do it, each one with other random numbers and in several threads.
    seed
        To repeat the same result.

    Examples
    --------
    >>> import annealkit as ak
    >>> cities = np.random.default_rng(0).random((100, 2))
    >>> found = ak.anneal(ak.Tour(cities), runs=4, seed=0)
    >>> print(found.costs.round(3))
    [7.886 7.898 7.872 7.893]
    """
    steps = 20_000 * problem.size if steps is None else int(steps)
    if steps < 1 or runs < 1:
        raise ValueError("steps and runs must be at least 1")
    if team is None:
        team = min(max(steps // (problem.alone * problem.size**2), 1), LARGEST)
    if team < 1:
        raise ValueError("a team needs at least one copy")
    first, *others = np.random.default_rng(seed).spawn(runs + 1)
    if temperatures is None:
        begin, plan, each = _plan(problem, steps, first)
    else:
        plan = _checked(temperatures)
        each = np.full(len(plan), max(1, steps // len(plan)), dtype=np.int64)
    team = min(team, int(each.min()))
    each = each // team

    if runs > 1:  # compile it before, or all the threads wait for the first one
        _cool(problem, plan[:1], np.ones(1, dtype=np.int64), 1, np.random.default_rng(0))
    with ThreadPoolExecutor() as pool:
        done = list(pool.map(lambda rng: _cool(problem, plan, each, team, rng), others))
    states = [state for state, _ in done]
    costs = np.array([_exact(problem, state) for state in states])
    best = int(np.argmin(costs))
    winner = states[best]
    if temperatures is None and _exact(problem, begin.kept) < costs[best]:
        winner = begin.kept  # the quick cooling was lucky
    return Found(problem.answer(winner), _exact(problem, winner), costs, done[best][1])


def _cool(
    problem: Problem, plan: Floats, each: NDArray[np.int64], team: int, rng: np.random.Generator
) -> tuple[Array, Path]:
    """Cool a team of copies, and return the best state that they saw."""
    copies = [Walker(problem, problem.moves, rng) for _ in range(team)]
    states, kept, now = (
        np.stack([getattr(one, name) for one in copies]) for name in ("state", "kept", "now")
    )
    parts = np.linspace(0, len(plan), min(SHARES, len(plan)) + 1).astype(np.int64)
    out = np.empty((team, len(plan), 3))
    m = problem.moves
    functions = (m.propose, m.apply, m.odds, problem.cost)
    walk = (rng, states, kept, now, plan, each, parts, out, *functions)
    if problem.change is None:
        _engine.team_with_cost(*walk, problem.data)
    else:
        _engine.team_with_change(*walk, problem.change, problem.data)
    cost, variance, accepted = out.transpose(2, 0, 1)
    heat = (variance.mean(axis=0) + cost.var(axis=0)) / plan**2
    path = Path(plan, cost.mean(axis=0), heat, accepted.mean(axis=0))
    return kept[np.argmin(now[:, 1])], path


def _exact(problem: Problem, state: Array) -> float:
    return float(problem.cost(state, *problem.data))


def _checked(temperatures: ArrayLike) -> Floats:
    plan = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if plan.ndim != 1 or not len(plan) or not (plan > 0).all():
        raise ValueError("the temperatures must be a list of positive numbers")
    return plan


def _plan(
    problem: Problem, steps: int, rng: np.random.Generator
) -> tuple[Walker, Floats, NDArray[np.int64]]:
    """Cool quickly, and return the temperatures and how many steps to do at each one."""
    walker = Walker(problem, problem.moves, rng)
    n = max(100, int(steps * SHARE / 60))
    rows = []
    temperature = walker.climb(1000) or 1.0  # it is 0 if no move made the state worse
    for _ in range(300):
        ((cost, variance, _),) = walker.walk(np.array([temperature]), np.array([n]))
        rows.append((temperature, cost, variance / temperature**2))
        # The rest of the way down is about the heat for the temperature.
        if rows[-1][2] * temperature <= 1e-4 * (rows[0][1] - rows[-1][1]):
            break
        temperature *= COOLING
    t, _, heat = np.array(rows).T
    x = np.linspace(np.log(t[0]), np.log(t[-1]), max(1, min(200, steps)))
    # The heat is noisy, so take the mean of the temperatures that are near.
    near = np.exp(-(((x[:, None] - np.log(t)) / 0.2) ** 2))
    weight = (near @ heat / near.sum(axis=1)) ** POWER
    weight = np.maximum(weight, 0.05 * weight.max()) if weight.max() > 0 else np.ones(len(x))
    each = np.maximum(1, (1 - SHARE) * steps * weight / weight.sum()).astype(np.int64)
    return walker, np.exp(x), each


def equilibrium(
    problem: Problem,
    temperatures: ArrayLike,
    *,
    steps: int = 1_000_000,
    seed: int | None = None,
) -> Equilibrium:
    """Measure the mean of the cost and the specific heat at some temperatures.

    Parameters
    ----------
    problem
        What to measure.
    temperatures
        From hot to cold. The first one can be infinite.
    steps
        How many moves to do at each temperature. A fifth more are done before, to forget the
        temperature before.
    seed
        To repeat the same result.

    Notes
    -----
    The errors come from 30 parts of the walk. They are too small if the state needs more steps
    than one of these parts to change, that happens at low temperatures.
    """
    plan = _checked(temperatures)
    if (np.diff(plan) >= 0).any():
        raise ValueError("the temperatures must go from hot to cold")
    if problem.exact is None:
        raise ValueError("this problem has no moves with a way back, so it has no equilibrium")
    parts = 30
    each = int(steps) // parts
    if each < 1:
        raise ValueError(f"it needs at least {parts} steps")
    walker = Walker(problem, problem.exact, np.random.default_rng(seed))
    first = max(1, int(steps) // 5)
    rows = []
    for temperature in plan:
        blocks = walker.walk(
            np.full(parts + 1, temperature), np.append(first, np.full(parts, each))
        )[1:]
        cost, variance, accepted = blocks.T
        # The error of the variance, leaving out one part each time.
        less = [_variance(np.delete(cost, k), np.delete(variance, k)) for k in range(parts)]
        t2 = temperature**2
        rows.append(
            (
                temperature,
                cost.mean(),
                _variance(cost, variance) / t2,
                accepted.mean(),
                cost.std(ddof=1) / np.sqrt(parts),
                np.sqrt((parts - 1) * np.var(less)) / t2,
                _variance(cost, variance),
            )
        )
    t, cost, heat, moved, cost_error, heat_error, var = np.array(rows, dtype=float).T
    # The entropy is log Z + cost / T, and the slope of log Z with 1 / T is minus the cost. So it is
    # a sum of the costs, and each row has how much of each one.
    beta = 1 / t
    width = np.diff(beta)
    part = np.diag(beta)
    part[:, 0] -= beta[0]
    for k, one in enumerate(width):
        part[k + 1 :, k : k + 2] -= one / 2
    # The slope of the cost is minus the variance, and that corrects the integral.
    curve = np.append(0.0, np.cumsum(width**2 / 12 * np.diff(var)))
    entropy = part @ cost - curve
    entropy_error = np.sqrt(part**2 @ cost_error**2)
    return Equilibrium(
        t, cost, heat, moved, cost_error, heat_error, entropy, entropy_error,
        problem.answer(walker.state),
    )  # fmt: skip


def _variance(means: Floats, variances: Floats) -> float:
    return float(variances.mean() + means.var())
