import numpy as np
import pytest

import annealkit as ak
from annealkit import _engine, annealing


def test_the_copies_have_the_right_probability():
    # From one temperature to a colder one, each copy is there exp(-(1/T2 - 1/T1) cost) times.
    costs, colder = np.array([0.3, 1.0, 0.1, 2.5, 0.9, 0.4]), 1.7
    right = np.exp(-colder * costs)
    right *= len(costs) / right.sum()
    rng, times = np.random.default_rng(0), np.zeros(6)
    for _ in range(20_000):
        states, now = np.arange(6)[:, None], np.c_[costs, costs]
        _engine.share(rng, states, now, colder)
        count = np.bincount(states[:, 0], minlength=6)
        assert (np.abs(count - right) < 1).all()
        np.testing.assert_array_equal(now[:, 0], costs[states[:, 0]])
        np.testing.assert_array_equal(now[:, 1], costs)  # each one remembers its best cost
        times += count
    np.testing.assert_allclose(times / 20_000, right, atol=0.015)


def test_a_cold_team_goes_to_the_best_one():
    rng = np.random.default_rng(0)
    states, now = np.arange(5)[:, None], np.array([[3.0, 3], [1, 1], [4, 4], [1.5, 1.5], [9, 9]])
    _engine.share(rng, states, now, 1e6)
    np.testing.assert_array_equal(states, np.ones((5, 1)))


def test_the_team_shares_the_steps():
    # Each step of a walk calls the cost once, so count the steps with it.
    def cost(order, count):
        count[0] += 1
        return float(order[0])

    for team in (1, 4, 10):
        problem = ak.Problem(cost, np.arange(6), ak.swap, data=(np.zeros(1),))
        assert ak.anneal(problem, steps=100_000, team=team, seed=0).cost == 0
        assert 0.85 * 100_000 < problem.data[0][0] < 1.05 * 100_000


def test_better_than_one_copy():
    tours = [ak.Tour(np.random.default_rng(seed).random((100, 2))) for seed in range(3)]
    options = {"steps": 1_000_000, "runs": 16, "seed": 0}
    one, many = (
        np.mean([ak.anneal(tour, team=team, **options).costs for tour in tours]) for team in (1, 16)
    )
    assert many < 0.999 * one


def test_the_size_of_the_team(monkeypatch):
    teams = []
    cool = annealing._cool

    def look(problem, plan, each, team, rng):
        teams.append(team)
        return cool(problem, plan, each, team, rng)

    monkeypatch.setattr(annealing, "_cool", look)
    small, large = (ak.Tour(np.random.default_rng(0).random((n, 2))) for n in (20, 400))
    ak.anneal(small, seed=0)
    ak.anneal(small, steps=20_000, seed=0)
    ak.anneal(large, steps=2_000_000, seed=0)
    ak.anneal(large, steps=400_000, seed=0)
    ak.anneal(small, temperatures=[1.0, 0.5, 0.2], steps=30, team=100, seed=0)
    assert teams == [32, 10, 2, 1, 10]


def test_bad_team():
    with pytest.raises(ValueError, match="at least one copy"):
        ak.anneal(ak.Tour(np.eye(5)), team=0)
