from itertools import product

import numpy as np
import pytest

import annealkit as ak

# The lowest sum of squares of the echoes. T. Packebusch and S. Mertens (2016), tables 1 and 3.
BEST = {3: 1, 7: 3, 11: 5, 13: 6, 16: 24, 20: 26, 24: 36, 27: 37}
MIRROR = {31: 79, 37: 106}


def echoes(signs):
    return np.correlate(signs, signs, "full")[len(signs) :]


@pytest.mark.parametrize(("length", "best"), BEST.items())
def test_exact(length, best):
    found = ak.walk(ak.Pulse(length), runs=4, seed=0)
    assert found.cost == best
    assert found.state.shape == (length,)
    assert set(np.abs(found.state)) == {1}
    assert (echoes(found.state) ** 2).sum() == best


@pytest.mark.parametrize(("length", "best"), MIRROR.items())
def test_mirror(length, best):
    found = ak.walk(ak.Pulse(length, mirror=True), runs=4, seed=0)
    assert found.cost == best
    middle = length // 2
    turn = (-1) ** np.arange(1, middle + 1)
    np.testing.assert_array_equal(
        found.state[middle + 1 :], found.state[middle - 1 :: -1] * turn if middle else []
    )
    assert not echoes(found.state)[::2].any()  # half of the echoes are zero


@pytest.mark.parametrize("near", [1, 3, 6])
def test_only_the_near_echoes(near):
    everyone = [np.array(p) for p in product((-1, 1), repeat=12)]
    best = min((echoes(p)[:near] ** 2).sum() for p in everyone)
    found = ak.walk(ak.Pulse(12, near=near), runs=2, seed=0)
    assert found.cost == best == (echoes(found.state)[:near] ** 2).sum()


@pytest.mark.parametrize(("length", "mirror"), [(3, True), (12, False), (31, True), (40, False)])
@pytest.mark.parametrize("near", [None, 2])
def test_change(length, mirror, near):
    pulse = ak.Pulse(length, near=near, mirror=mirror)
    rng = np.random.default_rng(1)
    state = pulse.begin(rng)
    moves = pulse.moves
    for k in range(moves.count(state, *pulse.data)):
        move = moves.pick(state, k, *pulse.data)
        change = pulse.change(state, move, *pulse.data)
        before = pulse.cost(state, *pulse.data)
        moves.apply(state, move, *pulse.data)
        assert pulse.cost(state, *pulse.data) - before == change
        np.testing.assert_array_equal(state[3 * length :], echoes(pulse.answer(state)))
        assert not state[:length].any()
        assert not state[2 * length : 3 * length].any()


def test_anneal_also_works():
    assert ak.anneal(ak.Pulse(13), runs=4, seed=0).cost == 6


@pytest.mark.parametrize(
    ("length", "options", "message"),
    [
        (2, {}, "from 3 to 1000"),
        (1001, {}, "from 3 to 1000"),
        (10, {"mirror": True}, "odd"),
        (10, {"near": 0}, "near"),
        (10, {"near": 10}, "near"),
    ],
)
def test_errors(length, options, message):
    with pytest.raises(ValueError, match=message):
        ak.Pulse(length, **options)
