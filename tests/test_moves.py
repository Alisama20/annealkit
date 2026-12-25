import numpy as np
import pytest

import annealkit as ak

RNG = np.random.default_rng


def after(moves, state, move):
    state = np.array(state)
    moves.apply(state, move)
    return state.tolist()


def test_what_each_move_does():
    assert after(ak.swap, [0, 1, 2, 3, 4], (3, 1)) == [0, 3, 2, 1, 4]
    assert after(ak.reverse, [0, 1, 2, 3, 4], (3, 1)) == [0, 3, 2, 1, 4]
    assert after(ak.reverse, [0, 1, 2, 3, 4], (0, 3)) == [3, 2, 1, 0, 4]
    assert after(ak.insert, [0, 1, 2, 3, 4], (3, 1)) == [0, 3, 1, 2, 4]
    assert after(ak.insert, [0, 1, 2, 3, 4], (1, 3)) == [0, 2, 3, 1, 4]
    assert after(ak.flip, [0, 1, 0], (1, 0)) == [0, 0, 0]
    assert after(ak.choose(4), [0, 1, 0], (1, 3)) == [0, 3, 0]


@pytest.mark.parametrize("moves", [ak.swap, ak.insert, ak.reverse])
def test_pairs_have_the_same_probability(moves):
    rng, state = RNG(0), np.arange(5)
    seen = np.zeros((5, 5), int)
    for _ in range(20_000):
        seen[moves.propose(rng, state)] += 1
    assert (np.diag(seen) == 0).all()
    others = seen[~np.eye(5, dtype=bool)]
    assert ((others - 1000) ** 2 / 1000).sum() < 50  # 19 degrees of freedom


def test_choose_never_stays():
    rng, state, moves = RNG(0), np.array([0, 1, 2]), ak.choose(3)
    seen = np.zeros((3, 3), int)
    for _ in range(6000):
        seen[moves.propose(rng, state)] += 1
    assert (np.diag(seen) == 0).all()
    assert ((seen[~np.eye(3, dtype=bool)] - 1000) ** 2 / 1000).sum() < 25  # 5 degrees of freedom


@pytest.mark.parametrize("places", [4, 5, 7, 30])
@pytest.mark.parametrize("neighbours", [0, 3])
@pytest.mark.parametrize("many", [False, True])
def test_moves_of_a_tour(places, neighbours, many, monkeypatch):
    # The change of the length is right, it is always a tour, and the way back exists.
    if many:
        monkeypatch.setattr("annealkit.tour.SMALL", 3)
    tour = ak.Tour(RNG(places).random((places, 2)), box=1.0, neighbours=neighbours)
    for moves in (tour.moves, tour.exact):
        rng = RNG(0)
        state = tour.begin(rng)
        length = tour.cost(state, *tour.data)
        kinds = set()
        for _ in range(3000):
            move = moves.propose(rng, state, *tour.data)
            change = tour.change(state, move, *tour.data)
            assert moves.odds(state, move, *tour.data) >= 0
            before = tour.answer(state)
            moves.apply(state, move, *tour.data)
            new = tour.cost(state, *tour.data)
            assert new - length == pytest.approx(change, abs=1e-12)
            order, place = state
            assert sorted(order) == list(range(places))
            assert (order[place] == np.arange(places)).all()
            kinds.add(not np.array_equal(before, tour.answer(state)))
            length = new
        assert True in kinds


def test_the_answer_of_a_tour():
    # It begins in the place 0 and goes first to the neighbour with the smaller number.
    tour = ak.Tour(RNG(0).random((8, 2)))
    for seed in range(20):
        state = tour.begin(RNG(seed))
        answer = tour.answer(state)
        assert answer[0] == 0
        assert answer[1] < answer[-1]
        assert tour.length(answer) == pytest.approx(tour.cost(state, *tour.data))
