"""The simulation must visit each state as often as the law of Boltzmann says."""

from itertools import permutations, product

import numpy as np
import pytest

import annealkit as ak


def boltzmann(costs, temperature):
    """Return the exact mean, variance and entropy."""
    costs = np.asarray(costs)
    weight = np.exp(-(costs - costs.min()) / temperature)
    p = weight / weight.sum()
    mean = p @ costs
    return mean, p @ (costs - mean) ** 2, -p @ np.log(np.where(p > 0, p, 1))


def tours(tour):
    """Return the length of all the different tours."""
    n = tour.size
    return [tour.length((0, *rest)) for rest in permutations(range(1, n)) if rest[0] < rest[-1]]


def check(problem, costs, temperatures, steps=600_000):
    """Compare the means with the exact ones. The limit is 4.5 times the error."""
    found = ak.equilibrium(problem, [np.inf, *temperatures], steps=steps, seed=1)
    exact = [boltzmann(costs, t) for t in (1e9, *temperatures)]
    mean, variance, entropy = np.array(exact).T
    assert (abs(found.cost - mean) < 4.5 * found.cost_error + 1e-12).all()
    heat = variance[1:] / np.array(temperatures) ** 2
    assert (abs(found.heat[1:] - heat) < 4.5 * found.heat_error[1:] + 1e-12).all()
    assert found.heat[0] == 0
    return found, entropy


MAP = np.random.default_rng(3).random((7, 2))
CUBE = np.random.default_rng(4).random((6, 3))


@pytest.mark.parametrize(
    "tour",
    [
        ak.Tour(MAP, neighbours=0),
        ak.Tour(MAP, neighbours=3),
        ak.Tour(MAP, neighbours=6),
        ak.Tour(MAP, box=1.0, neighbours=2),
        ak.Tour(CUBE, neighbours=2),
        ak.Tour(distances=np.ones((6, 6))),
    ],
    ids=["any two", "near", "all near", "box", "3D", "all the same"],
)
def test_tour_is_exact(tour):
    check(tour, tours(tour), (1.0, 0.3, 0.1))


def test_each_tour_is_visited_as_it_should():
    # Five places have 12 tours. Each step of this walk is a measure.
    tour = ak.Tour(MAP[:5], neighbours=2)
    exact = {
        tuple(int(k) for k in (0, *rest)): tour.length((0, *rest))
        for rest in permutations(range(1, 5))
        if rest[0] < rest[-1]
    }
    weight = np.exp(-np.array(list(exact.values())) / 0.2)
    seen = dict.fromkeys(exact, 0)
    walks = 3000
    for seed in range(walks):
        end = ak.equilibrium(tour, [0.2], steps=150, seed=seed).state
        seen[tuple(end.tolist())] += 1
    expected = walks * weight / weight.sum()
    chi2 = ((np.array(list(seen.values())) - expected) ** 2 / expected).sum()
    assert chi2 < 35  # 11 degrees of freedom: more than this once in 4000 times


def test_entropy_counts_the_tours():
    tour = ak.Tour(MAP)
    temperatures = 1 / np.linspace(0.25, 40, 60)
    costs = tours(tour)
    found, exact = check(tour, costs, temperatures, steps=200_000)
    # At an infinite temperature it visits the 360 tours, and at the end almost only one.
    wrong = np.log(360) + found.entropy - exact
    assert (abs(wrong) < 4.5 * found.entropy_error + 1e-3).all()
    assert found.entropy_error.max() < 0.1
    assert exact[-1] < 0.5


WEIGHT = np.random.default_rng(6).random((5, 5))


def assign(state, weight):
    total = 0.0
    for i in range(len(state)):
        total += weight[i, state[i]] * (1 + 0.3 * state[i - 1])
    return total


@pytest.mark.parametrize("moves", [ak.swap, ak.insert, ak.reverse], ids=["swap", "insert", "turn"])
def test_lists(moves):
    problem = ak.Problem(assign, np.arange(5), moves, data=(WEIGHT,))
    costs = [assign(order, WEIGHT) for order in permutations(range(5))]
    check(problem, costs, (1.0, 0.3))


@pytest.mark.parametrize(("moves", "options"), [(ak.flip, 2), (ak.choose(3), 3)])
def test_choices(moves, options):
    problem = ak.Problem(assign, np.zeros(5, int), moves, data=(WEIGHT,))
    costs = [assign(state, WEIGHT) for state in product(range(options), repeat=5)]
    check(problem, costs, (1.0, 0.3))


@pytest.mark.parametrize("quick", [False, True])
def test_states_that_are_not_allowed(quick):
    def cost(state):
        return np.inf if state[0] == 2 and state[1] == 2 else 0.5 * state[0] + state[1]

    def change(state, move):
        new = state.copy()
        new[move[0]] = move[1]
        if new[0] == 2 and new[1] == 2:
            return np.inf
        return 0.5 * (new[0] - state[0]) + new[1] - state[1]

    problem = ak.Problem(cost, np.zeros(2, int), ak.choose(3), change=change if quick else None)
    costs = [0.5 * a + b for a, b in product(range(3), repeat=2) if (a, b) != (2, 2)]
    check(problem, costs, (1.0, 0.3))


def test_odds_correct_moves_that_are_not_symmetric():
    # The states 0, 1, 2 and 3. It proposes to go up three times more than to go down.
    def cost(state):
        return 0.5 * state[0]

    def propose(rng, state):
        return (1 if rng.random() < 0.75 else -1,)

    def apply(state, move):
        state[0] = (state[0] + move[0]) % 4

    def odds(state, move):
        return 1 / 3 if move[0] == 1 else 3.0

    start = np.zeros(2, int)
    costs = [0, 0.5, 1, 1.5]
    check(ak.Problem(cost, start, ak.Moves(propose, apply, odds)), costs, (1.0, 0.4))
    ring = ak.Problem(cost, start, ak.Moves(propose, apply))
    wrong = ak.equilibrium(ring, [0.4], steps=600_000, seed=0)
    assert abs(wrong.cost[0] - boltzmann(costs, 0.4)[0]) > 20 * wrong.cost_error[0]
    both = ak.Problem(cost, start, ak.Moves(propose, apply), exact=ak.Moves(propose, apply, odds))
    check(both, costs, (0.4,))


def test_change_gives_the_same_walk():
    def change(state, move, weight):
        new = state.copy()
        new[move[0]], new[move[1]] = state[move[1]], state[move[0]]
        before = after = 0.0
        for i in range(len(state)):
            before += weight[i, state[i]] * (1 + 0.3 * state[i - 1])
            after += weight[i, new[i]] * (1 + 0.3 * new[i - 1])
        return after - before

    slow = ak.Problem(assign, np.arange(5), ak.swap, data=(WEIGHT,))
    fast = ak.Problem(assign, np.arange(5), ak.swap, change=change, data=(WEIGHT,))
    one, two = (ak.equilibrium(p, [0.5], steps=3000, seed=2) for p in (slow, fast))
    np.testing.assert_allclose(one.cost, two.cost, rtol=1e-10)
    np.testing.assert_array_equal(one.state, two.state)
    a, b = (ak.anneal(p, steps=5000, seed=2) for p in (slow, fast))
    np.testing.assert_array_equal(a.state, b.state)


def test_errors_are_true():
    # 60 measures: the real value should be inside one error 68 % of the times.
    tour = ak.Tour(MAP)
    exact = boltzmann(tours(tour), 0.3)
    found = [ak.equilibrium(tour, [0.3], steps=60_000, seed=k) for k in range(60)]
    z = np.array([(f.cost[0] - exact[0]) / f.cost_error[0] for f in found])
    heat = np.array([(f.heat[0] - exact[1] / 0.09) / f.heat_error[0] for f in found])
    for one in (z, heat):
        assert abs(one.mean()) < 0.5
        assert 0.7 < one.std() < 1.4


@pytest.mark.parametrize("temperatures", [[], [0.1, 0.2], [0.1, 0.1], [-1.0], [0.0]])
def test_bad_temperatures(temperatures):
    with pytest.raises(ValueError, match="temperatures"):
        ak.equilibrium(ak.Tour(MAP), temperatures)


def test_few_steps():
    with pytest.raises(ValueError, match="at least 30 steps"):
        ak.equilibrium(ak.Tour(MAP), [1.0], steps=10)
