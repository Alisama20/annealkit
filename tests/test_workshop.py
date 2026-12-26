from itertools import pairwise, product

import numpy as np
import pytest

import annealkit as ak

# The problem of Fisher and Thompson with six jobs and six machines. The best plan takes 55 hours.
SIX = """2 1 0 3 1 6 3 7 5 3 4 6
1 8 2 5 4 10 5 10 0 10 3 4
2 5 3 4 5 8 0 9 1 1 4 7
1 5 0 5 2 5 3 3 4 8 5 9
2 9 1 3 4 5 5 4 0 3 3 1
1 3 3 3 5 9 0 10 4 4 2 1"""


def orders(left):
    """Give each way to mix the tasks of some jobs, from how many tasks each one has."""
    if not any(left):
        yield ()
    for j, many in enumerate(left):
        if many:
            for rest in orders([*left[:j], many - 1, *left[j + 1 :]]):
                yield (j, *rest)


def price(ends, due, fines):
    if due is None:
        return max(ends)
    return sum(f * max(0, end - d) for end, d, f in zip(ends, due, fines, strict=True))


def best_plan(jobs, due=None, fines=None, ready=None):
    """Try all the orders with all the machines."""
    best = np.inf
    ready = [0] * len(jobs) if ready is None else ready
    for turns in orders([len(job) for job in jobs]):
        for picks in product(*(task for job in jobs for task in job)):
            left = iter(picks)
            chosen = [[next(left) for _ in job] for job in jobs]
            ends, free, step = list(ready), {}, [0] * len(jobs)
            for j in turns:
                machine, hours = chosen[j][step[j]]
                ends[j] = free[machine] = max(ends[j], free.get(machine, 0)) + hours
                step[j] += 1
            best = min(best, price(ends, due, fines))
    return best


def check(jobs, found, due=None, fines=None, ready=None):
    """Check that the plan can be done, and that it costs what it says."""
    plan = found.state
    assert plan == sorted(plan, key=lambda task: task.start)
    ends = [0.0] * len(jobs) if ready is None else list(ready)
    for j, job in enumerate(jobs):
        mine = [task for task in plan if task.job == j]
        assert [task.step for task in mine] == list(range(len(job)))
        for task, options in zip(mine, job, strict=True):
            assert task.start >= ends[j]
            assert (task.machine, task.end - task.start) in options
            ends[j] = task.end
    for machine in {task.machine for task in plan}:
        mine = [task for task in plan if task.machine == machine]
        assert all(b.start >= a.end for a, b in pairwise(mine))
    assert found.cost == price(ends, due, fines)


def some_jobs(rng, tasks, options):
    machines = rng.permutation([0, 2, 7])  # the numbers can have gaps
    return [
        [
            [
                (int(machines[k]), int(rng.integers(1, 9)))
                for k in rng.permutation(3)[: rng.integers(1, options + 1)]
            ]
            for _ in range(many)
        ]
        for many in tasks
    ]


@pytest.mark.parametrize("seed", range(8))
def test_the_best_plan(seed):
    rng = np.random.default_rng(seed)
    if seed % 2:
        jobs, extra = some_jobs(rng, [2, 2, 2], 2), {}
    else:
        jobs, extra = some_jobs(rng, [3, 3, 2], 1), {}
    if seed >= 4:
        extra = {"due": [6, 8, 7], "fines": [1, 3, 2], "ready": [2, 0, 1]}
    found = ak.anneal(ak.Workshop(jobs, **extra), steps=20_000, runs=4, seed=seed)
    check(jobs, found, **extra)
    assert found.cost == best_plan(jobs, **extra)


def test_six_jobs_and_six_machines():
    rows = [np.array(row.split(), int).reshape(-1, 2) for row in SIX.splitlines()]
    found = ak.anneal(ak.Workshop(rows), steps=100_000, runs=4, seed=0)
    assert found.cost == 55
    check([[[(m, h)] for m, h in row] for row in rows], found)


@pytest.mark.parametrize("late", [False, True])
def test_a_move_changes_the_cost_as_it_says(late):
    rng = np.random.default_rng(0)
    jobs = some_jobs(rng, [5, 4, 5, 3, 4, 5], 3)
    jobs[1][2] = [(2, 0), (7, 0)]  # tasks that take no time
    jobs[3][1] = [(2, 0)]
    extra = {"due": rng.integers(5, 25, 6), "ready": rng.integers(0, 9, 6)} if late else {}
    problem = ak.Workshop(jobs, **extra)
    data = problem.data
    state = problem.begin(rng)
    kinds = set()
    for k in range(2000):
        move = problem.moves.propose(rng, state, *data)
        kinds.add(move[0])
        before = problem.cost(state, *data)
        change = 0.0
        if k % 5:  # and sometimes the move is made without asking
            change = problem.change(state, move, *data)
        if k % 3 and np.isfinite(change):
            problem.moves.apply(state, move, *data)
            after = problem.cost(state, *data)
            assert k % 5 == 0 or after - before == change
            # The state knows when each task begins, and it is the same as from zero.
            ends = [0.0] * len(jobs)
            for task in problem.answer(state):
                ends[task.job] = max(ends[task.job], task.end)
            assert after == price(ends, extra.get("due"), [1] * 6)
    assert kinds >= {1, 2}


def test_a_task_that_takes_no_time_does_not_make_a_circle():
    # The first job goes twice through the machine 0, and between them there is nothing to wait.
    jobs = [[(0, 0), (1, 0), (0, 4)], [(1, 3), (0, 2)], [(0, 1), (1, 1)]]
    found = ak.anneal(ak.Workshop(jobs), steps=5000, seed=0)
    options = [[[task] for task in job] for job in jobs]
    check(options, found)
    assert found.cost == best_plan(options)


@pytest.mark.parametrize(
    ("jobs", "options", "message"),
    [
        ([[(0, 1)]], {}, "at least two tasks"),
        ([[(0, 1), (1, 1)], []], {}, "at least two tasks"),
        ([[(0, 1), (-1, 1)]], {}, "machines are the numbers"),
        ([[(0, 1), (0.5, 1)]], {}, "machines are the numbers"),
        ([[(0, 1), (1, -1)]], {}, "finite, and not negative"),
        ([[(0, 1), [(1, 1), (1, 2)]]], {}, "the same machine twice"),
        ([[(0, 1), (1, 1)]], {"fines": [1]}, "when each job is due"),
        ([[(0, 1), (1, 1)]], {"due": [1], "fines": [-1]}, "cannot be negative"),
        ([[(0, 1), (1, 1)]], {"due": [1, 2]}, "due needs a number for each job"),
        ([[(0, 1), (1, 1)]], {"ready": [np.nan]}, "ready needs a number for each job"),
    ],
)
def test_wrong_workshops(jobs, options, message):
    with pytest.raises(ValueError, match=message):
        ak.Workshop(jobs, **options)


def test_it_has_no_equilibrium():
    with pytest.raises(ValueError, match="no equilibrium"):
        ak.equilibrium(ak.Workshop([[(0, 1), (1, 1)], [(1, 2), (0, 1)]]), [2, 1])
