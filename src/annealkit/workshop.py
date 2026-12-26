"""Which machine does each task, and when."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

from annealkit.problem import Moves, Problem, below

Array = NDArray[Any]

# The rows of a state. Each column is a task, but the first row is a list of tasks: each one goes
# after the tasks that it has to wait for.
ORDER, START, BEFORE, AFTER, CHOICE = range(5)
# The rows where a move is tried. `_change` leaves the result there, and `_apply` only copies it.
TRIED, BEGIN, LATE, NOTE = range(5, 9)
ROWS = 12
ANYWHERE = 0.2
"""How often a move takes any task to another machine, and not one that a job waits for."""


class Task(NamedTuple):
    """One task of a plan."""

    job: int
    step: int
    machine: int
    start: float
    end: float


@numba.njit(nogil=True)
def _price(start: Array, choice: Array, hours: Array, last: Array, due: Array, fine: Array) -> Any:
    """Return the fines of the jobs that are late or, without fines, when the last one ends."""
    total = 0.0
    for j in range(len(last)):
        end = start[last[j]] + hours[last[j], int(choice[last[j]])]
        if len(fine):
            total += fine[j] * max(0.0, end - due[j])
        else:
            total = max(total, end)
    return total


@numba.njit(nogil=True)
def _decode(state: Array, hours: Array, machine: Array, first: Array, ready: Array) -> None:
    """Begin each task as soon as its job and its machine are free, in the order of the list."""
    order, start, before, after, choice = state[:5]
    free = np.full(machine.max() + 1, -1)
    for k in range(len(order)):
        o = int(order[k])
        c = int(choice[o])
        p = free[machine[o, c]]
        when = ready[o]
        if not first[o]:
            when = max(when, start[o - 1] + hours[o - 1, int(choice[o - 1])])
        if p >= 0:
            when = max(when, start[p] + hours[p, int(choice[p])])
            after[p] = o
        before[o], after[o], start[o] = p, -1, when
        free[machine[o, c]] = o


@numba.njit(nogil=True)
def _cost(state: Array, hours: Array, machine: Array, options: Array, first: Array, last: Array,
          ready: Array, due: Array, fine: Array) -> Any:  # fmt: skip
    copy = state[:5].copy()
    _decode(copy, hours, machine, first, ready)
    return _price(copy[START], copy[CHOICE], hours, last, due, fine)


@numba.njit(nogil=True)
def _propose(rng: Any, state: Array, hours: Array, machine: Array, options: Array, first: Array,
             last: Array, ready: Array, due: Array, fine: Array) -> Any:  # fmt: skip
    """Choose something that a job is waiting for.

    Go back from the end of the last job, or of one that is late, through the tasks without a pause
    between them. Only a change in this path can end it earlier: two tasks that are neighbours in a
    machine, or a task that can go to another machine. Sometimes choose any task that can go to
    another machine, to leave more room in its own.
    """
    start, before, choice = state[START], state[BEFORE], state[CHOICE]
    if rng.random() < ANYWHERE:
        o = below(rng, len(options))
        if options[o] > 1:
            other = below(rng, options[o] - 1)
            return 2, o, other + (other >= int(choice[o]))
    total, latest, o = 0.0, 0.0, -1
    for j in range(len(last)):
        end = start[last[j]] + hours[last[j], int(choice[last[j]])]
        if len(fine):
            if fine[j] > 0 and end > due[j]:
                costs = fine[j] * (end - due[j])
                total += costs
                if rng.random() * total < costs:
                    o = last[j]
        elif end > latest:
            latest, o = end, last[j]
    move, seen, held = (0, -1, -1), 0, False
    while o >= 0:
        if options[o] > 1:
            seen += 1
            if rng.random() * seen < 1:
                other = below(rng, options[o] - 1)
                move = (2, o, other + (other >= int(choice[o])))
        p, when = int(before[o]), start[o]
        by_machine = p >= 0 and start[p] + hours[p, int(choice[p])] == when
        by_job = not first[o] and start[o - 1] + hours[o - 1, int(choice[o - 1])] == when
        same = p == o - 1 and not first[o]  # they are of the same job, so the order is fixed
        if by_machine and not same and (not by_job or rng.random() < 0.5):
            q = int(before[p])
            inside = held and q >= 0 and start[q] + hours[q, int(choice[q])] == start[p]
            # A change in the middle of a block of tasks does not end it earlier, but it can be good
            # for other jobs that are late.
            if not inside or len(fine):
                seen += 1
                if rng.random() * seen < 1:
                    move = (1, p, o)
            held, o = True, p
        elif by_job:
            held, o = False, o - 1
        else:
            break
    return move


@numba.njit(nogil=True)
def _try(state: Array, move: Any, hours: Array, machine: Array, first: Array, ready: Array) -> bool:
    """Find when each task begins after a move, and leave it in the last rows of the state.

    It returns False if the second task has to wait for the first one, so it cannot go before.
    """
    kind, u, v = move
    order, start, before, after, choice, tried, begin, late = state[:8]
    n = len(order)
    a = 0
    while order[a] != u:
        a += 1
    b = a
    # The new neighbours before three tasks at most.
    x, y, z, new_x, new_y, new_z, c = -1, -1, -1, -1, -1, -1, -1
    if kind == 1:
        # The second task goes before the first one, and what waits for the first one after them.
        late[u] = 1.0
        held, put = 1, a
        begin[0] = u
        while True:
            b += 1
            o = int(order[b])
            if o == v:
                break
            p = int(before[o])
            if (not first[o] and late[o - 1]) or (p >= 0 and late[p]):
                late[o] = 1.0
                begin[held] = o
                held += 1
            else:
                tried[put] = o
                put += 1
        allowed = first[v] or late[v - 1] == 0
        tried[put] = v
        for k in range(held):
            tried[put + 1 + k] = begin[k]
            late[int(begin[k])] = 0.0
        if not allowed:
            return False
        x, new_x, y, new_y, z, new_z = v, int(before[u]), u, v, int(after[v]), u
    else:
        # The task goes to the other machine, between the ones before and after it in the list.
        c = v
        tried[a] = u
        x, new_x = int(after[u]), int(before[u])
        y, new_y = u, -1
        k = a - 1
        while k >= 0:
            o = int(order[k])
            if machine[o, int(choice[o])] == machine[u, c]:
                new_y = o
                break
            k -= 1
        if new_y >= 0:
            z = int(after[new_y])
        else:
            k = a + 1
            while k < n:
                o = int(order[k])
                if machine[o, int(choice[o])] == machine[u, c]:
                    z = o
                    break
                k += 1
        new_z = u
    begin[:] = start
    for k in range(a, n):
        o = int(tried[k]) if k <= b else int(order[k])
        p = new_x if o == x else new_y if o == y else new_z if o == z else int(before[o])
        when = ready[o]
        if not first[o]:
            q = o - 1
            when = max(when, begin[q] + hours[q, c if q == u and kind == 2 else int(choice[q])])
        if p >= 0:
            when = max(when, begin[p] + hours[p, c if p == u and kind == 2 else int(choice[p])])
        begin[o] = when
    note = state[NOTE:]
    note[0, 0], note[1, 0], note[2, 0] = kind, u, v
    note[0, 1], note[1, 1], note[2, 1] = a, b, z
    return True


@numba.njit(nogil=True)
def _change(state: Array, move: Any, hours: Array, machine: Array, options: Array, first: Array,
            last: Array, ready: Array, due: Array, fine: Array) -> Any:  # fmt: skip
    kind, u, v = move
    if kind == 0:
        return 0.0
    if not _try(state, move, hours, machine, first, ready):
        return np.inf
    old = _price(state[START], state[CHOICE], hours, last, due, fine)
    if kind == 1:
        return _price(state[BEGIN], state[CHOICE], hours, last, due, fine) - old
    kept = state[CHOICE, u]
    state[CHOICE, u] = v
    new = _price(state[BEGIN], state[CHOICE], hours, last, due, fine)
    state[CHOICE, u] = kept
    return new - old


@numba.njit(nogil=True)
def _apply(state: Array, move: Any, hours: Array, machine: Array, options: Array, first: Array,
           last: Array, ready: Array, due: Array, fine: Array) -> None:  # fmt: skip
    kind, u, v = move
    if kind == 0:
        return
    note = state[NOTE:]
    ready_made = note[0, 0] == kind and note[1, 0] == u and note[2, 0] == v
    if not ready_made and not _try(state, move, hours, machine, first, ready):
        return
    a, b, z = int(note[0, 1]), int(note[1, 1]), int(note[2, 1])
    before, after = state[BEFORE], state[AFTER]
    state[ORDER, a : b + 1] = state[TRIED, a : b + 1]
    state[START] = state[BEGIN]
    p, q = int(before[u]), int(after[v] if kind == 1 else after[u])
    if kind == 1:
        before[v], after[v], before[u], after[u] = p, u, v, q
        if p >= 0:
            after[p] = v
        if q >= 0:
            before[q] = u
    else:
        if p >= 0:
            after[p] = q
        if q >= 0:
            before[q] = p
        p = int(before[z]) if z >= 0 else -2
        if p == -2:  # it is the last one of its new machine
            p = -1
            for k in range(a - 1, -1, -1):
                o = int(state[ORDER, k])
                if machine[o, int(state[CHOICE, o])] == machine[u, v]:
                    p = o
                    break
        before[u], after[u] = p, z
        if p >= 0:
            after[p] = u
        if z >= 0:
            before[z] = u
        state[CHOICE, u] = v
    note[0, 0] = 0


class Workshop(Problem):
    """When to do each task of some jobs, so that the last one ends as soon as possible.

    Parameters
    ----------
    jobs
        A list for each job, with its tasks in order. A task is a pair ``(machine, hours)``. If
        some machines can do it, it is a list of these pairs.
    due
        When each job must be ready. With it, the cost is the sum of the fines, and not the end of
        the last job.
    fines
        How much it costs that a job is late, for each hour. By default 1 for all of them.
    ready
        When each job arrives. By default all of them are there at the beginning.

    Notes
    -----
    The machines are the numbers 0, 1, 2... A machine does one task at a time, and does not stop in
    the middle.

    Examples
    --------
    >>> import annealkit as ak
    >>> chair, table = [(0, 3), (1, 2)], [(1, 4), (0, 2)]
    >>> found = ak.anneal(ak.Workshop([chair, table]), seed=0)
    >>> found.cost
    6.0
    >>> found.state[0]
    Task(job=0, step=0, machine=0, start=0.0, end=3.0)
    """

    alone = 20

    def __init__(
        self,
        jobs: Sequence[Sequence[Any]],
        *,
        due: ArrayLike | None = None,
        fines: ArrayLike | None = None,
        ready: ArrayLike | None = None,
    ) -> None:
        tasks = [
            [task] if np.ndim(task[0]) == 0 else list(task)  # one machine, or some of them
            for job in jobs
            for task in job
        ]
        if len(tasks) < 2 or any(not len(job) for job in jobs) or not all(tasks):
            raise ValueError("it needs at least two tasks, and no job or task can be empty")
        options = np.array([len(task) for task in tasks])
        hours, machine = np.zeros((2, len(tasks), options.max()))
        for o, task in enumerate(tasks):
            for c, (where, long) in enumerate(task):
                machine[o, c], hours[o, c] = where, long
        if (machine < 0).any() or (machine % 1).any():
            raise ValueError("the machines are the numbers 0, 1, 2...")
        given = np.arange(options.max()) < options[:, None]
        if not np.isfinite(hours).all() or (hours[given] < 0).any():
            raise ValueError("the hours must be finite, and not negative")
        if any(len({where for where, _ in task}) < len(task) for task in tasks):
            raise ValueError("a task has the same machine twice")
        if fines is not None and due is None:
            raise ValueError("the fines need to know when each job is due")
        many = len(jobs)
        ends = np.cumsum([len(job) for job in jobs])
        first = np.zeros(len(tasks), dtype=bool)
        first[np.r_[0, ends[:-1]]] = True
        arrive = np.zeros(len(tasks))
        arrive[first] = _for_each(ready, many, 0.0, "ready")
        self._job = np.repeat(np.arange(many), np.diff(ends, prepend=0))
        self._machines = np.unique(machine[given]).astype(int)
        # Inside, the machines have numbers without gaps.
        machine = np.searchsorted(self._machines, np.where(given, machine, self._machines[0]))
        limit = np.empty(0) if due is None else _for_each(due, many, 0.0, "due")
        fine = np.empty(0) if due is None else _for_each(fines, many, 1.0, "fines")
        if (fine < 0).any():
            raise ValueError("a fine cannot be negative")
        super().__init__(
            _cost,
            np.zeros((ROWS, len(tasks))),
            Moves(_propose, _apply),
            change=_change,
            data=(hours, machine, options, first, ends - 1, arrive, limit, fine),
        )
        self.exact = None  # the moves only go where a job waits, and that changes with them
        self.start = self.begin(np.random.default_rng(0))

    def begin(self, rng: np.random.Generator) -> Array:
        """Return a random plan."""
        hours, machine, options, first, _, ready, *_ = self.data
        state = np.zeros((ROWS, len(first)))
        turns = rng.permutation(self._job)
        # The first turn of a job is for its first task, and so on.
        state[ORDER, np.argsort(turns, kind="stable")] = np.arange(len(first))
        state[CHOICE] = rng.integers(options)
        _decode(state, hours, machine, first, ready)
        return state

    def answer(self, state: Array) -> list[Task]:  # type: ignore[override]
        """Return the tasks in the order that they begin."""
        hours, machine, _, first, *_ = self.data
        steps = np.arange(len(first)) - np.flatnonzero(first)[self._job]
        choice = state[CHOICE].astype(int)
        tasks = [
            Task(
                int(self._job[o]),
                int(steps[o]),
                int(self._machines[machine[o, choice[o]]]),
                float(state[START, o]),
                float(state[START, o] + hours[o, choice[o]]),
            )
            for o in state[ORDER].astype(int)
        ]
        return sorted(tasks, key=lambda task: (task.start, task.end, task.job))


def _for_each(values: ArrayLike | None, many: int, usual: float, name: str) -> Array:
    if values is None:
        return np.full(many, usual)
    each = np.array(values, dtype=float)
    if each.shape != (many,) or not np.isfinite(each).all():
        raise ValueError(f"{name} needs a number for each job")
    return each
