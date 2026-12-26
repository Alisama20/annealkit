from itertools import pairwise, permutations, product

import numpy as np
import pytest

import annealkit as ak


def lines(cuts):
    """Give the places where a cut could begin, in one direction."""
    return sorted({c.x for c in cuts}), sorted({c.y for c in cuts})


def with_a_saw(cuts, gap=0.0):
    """Check that cuts from one side to the other can take out all the pieces."""
    if len(cuts) < 2:
        return True
    for low, long in ((1, 3), (2, 4)):
        for at in sorted({c[low + 1] for c in cuts})[1:]:
            one = [c for c in cuts if c[low + 1] + c[long + 1] + gap <= at + 1e-9]
            two = [c for c in cuts if c[low + 1] >= at]
            if one and two and len(one) + len(two) == len(cuts):
                return with_a_saw(one, gap) and with_a_saw(two, gap)
    return False


def check(pieces, size, found, cut=0, turn=True, saw=False):
    """Check that the cuts can be done, and that they cost what they say."""
    many = [row[2] if len(row) == 3 else 1 for row in pieces]
    counts = np.bincount([c.piece for c in found.state], minlength=len(pieces))
    assert counts.tolist() == many
    wide, high = size if np.ndim(size) else (size, np.inf)
    for c in found.state:
        width, height = pieces[c.piece][:2]
        sides = {(width, height), (height, width)} if turn else {(width, height)}
        assert (c.width, c.height) in sides
        assert c.x >= 0
        assert c.y >= 0
        assert c.x + c.width <= wide + 1e-9
        assert c.y + c.height <= high + 1e-9
    used = max(c.plate for c in found.state) + 1
    areas = np.zeros(used)
    for plate in range(used):
        mine = [c for c in found.state if c.plate == plate]
        assert mine
        areas[plate] = sum((c.width + cut) * (c.height + cut) for c in mine)
        for k, a in enumerate(mine):
            for b in mine[:k]:
                across = a.x + a.width + cut <= b.x + 1e-9 or b.x + b.width + cut <= a.x + 1e-9
                above = a.y + a.height + cut <= b.y + 1e-9 or b.y + b.height + cut <= a.y + 1e-9
                assert across or above
        assert not saw or with_a_saw(mine, cut)
    assert all(a >= b for a, b in pairwise(areas))
    if np.ndim(size):
        part = areas[-1] / ((wide + cut) * (high + cut))
        assert found.cost == pytest.approx(used - 1 + part)
    else:
        assert found.cost == pytest.approx(max(c.y + c.height for c in found.state))


def shortest(pieces, wide, turn):
    """Find the shortest piece of a roll, trying each corner that is a sum of sides."""
    best = sum(max(p) for p in pieces)

    def put(placed, left, long):
        nonlocal best
        if long >= best:
            return
        if not left:
            best = long
            return
        for k, piece in enumerate(left):
            for w, h in {piece, piece[::-1]} if turn else {piece}:
                corners = product(
                    [0] + [x + a for x, _, a, _ in placed], [0] + [y + b for _, y, _, b in placed]
                )
                for x, y in corners:
                    if x + w <= wide and all(
                        x + w <= p or p + a <= x or y + h <= q or q + b <= y
                        for p, q, a, b in placed
                    ):
                        rest = left[:k] + left[k + 1 :]
                        put([*placed, (x, y, w, h)], rest, max(long, y + h))

    put([], [tuple(p) for p in pieces], 0)
    return best


@pytest.mark.parametrize("turn", [False, True])
def test_the_shortest_piece_of_a_roll(turn):
    rng = np.random.default_rng(1)
    for _ in range(6):
        pieces = rng.integers(1, 8, (5, 2)).tolist()
        found = ak.anneal(ak.Plates(pieces, 8, turn=turn), steps=3000, runs=4, seed=0)
        check(pieces, 8, found, turn=turn)
        assert found.cost == shortest(pieces, 8, turn)


@pytest.mark.parametrize("saw", [False, True])
def test_pieces_without_waste(saw):
    # A plate of 12 x 10 in seven pieces, with cuts of a saw.
    pieces = [(5, 4), (5, 6), (7, 3), (3, 7), (4, 2), (4, 5), (12, 10, 2)]
    for turn in (False, True):
        plates = ak.Plates(pieces, (12, 10), turn=turn, saw=saw)
        found = ak.anneal(plates, steps=20_000, runs=4, seed=0)
        check(pieces, (12, 10), found, turn=turn, saw=saw)
        assert found.cost == 3


@pytest.mark.parametrize("saw", [False, True])
@pytest.mark.parametrize("size", [(60, 45), 60])
@pytest.mark.parametrize("cut", [0, 0.4])
def test_the_cuts_can_be_done(saw, size, cut):
    rng = np.random.default_rng(3)
    for turn in (False, True):
        pieces = [(int(a), int(b) / 2, int(n)) for a, b, n in rng.integers(4, [40, 80, 7], (9, 3))]
        plates = ak.Plates(pieces, size, cut=cut, turn=turn, saw=saw)
        found = ak.anneal(plates, steps=2000, seed=0)
        check(pieces, size, found, cut, turn, saw)


def test_a_wheel_needs_more_than_a_saw():
    # Four pieces around a small one: no cut can go from one side to the other.
    pieces = [(2, 1), (1, 2), (2, 1), (1, 2), (1, 1)]
    wheel = ak.anneal(ak.Plates(pieces, 3, turn=False), seed=0, steps=5000)
    assert wheel.cost == 3
    assert not with_a_saw(wheel.state)
    assert ak.anneal(ak.Plates(pieces, 3, turn=False, saw=True), seed=0, steps=5000).cost == 4


def test_the_saw_finds_the_best_order():
    # All the orders of five pieces, with all the answers.
    pieces = [(3, 5), (4, 2), (2, 6), (5, 3), (2, 2)]
    problem = ak.Plates(pieces, (8, 7), turn=False, saw=True)
    costs = []
    for order in permutations(range(5)):
        for rest in product((0, 1), repeat=5):
            for rule in (0, 1):
                state = np.array([order, [0] * 5, [0] * 5, rest, [rule] * 5])
                costs.append(problem.cost(state, *problem.data))
    found = ak.anneal(problem, steps=5000, runs=2, seed=0)
    assert found.cost <= min(costs)
    check(pieces, (8, 7), found, turn=False, saw=True)


def test_a_cut_that_does_not_fit():
    # Two pieces of 5 fit in 10 only if the saw has no width.
    assert ak.anneal(ak.Plates([(5, 10, 2)], (10, 10)), steps=100, seed=0).cost == 1
    assert ak.anneal(ak.Plates([(5, 10, 2)], (10, 10), cut=0.1), steps=100, seed=0).cost > 1
    assert ak.anneal(ak.Plates([(5, 10, 2)], (10.1, 10), cut=0.1), steps=100, seed=0).cost == 1


def test_only_one_piece():
    found = ak.anneal(ak.Plates([(2, 3)], (3, 3), turn=False), steps=10, seed=0)
    assert found.state == [ak.Cut(0, 0, 0.0, 0.0, 2.0, 3.0)]
    assert found.cost == pytest.approx(2 / 3)


def test_the_temperature_of_a_problem():
    problem = ak.Plates([(2, 3), (3, 2), (1, 4), (2, 2)], 5, turn=False)
    costs = []
    for order in permutations(range(4)):
        for how in product((0, 1), repeat=4):
            state = np.array([order, how, [0] * 4, [0] * 4, [0] * 4])
            costs.append(problem.cost(state, *problem.data))
    costs = np.array(costs)
    weights = np.exp(-(costs - costs.min()) / 0.7)
    exact = (costs * weights).sum() / weights.sum()
    found = ak.equilibrium(problem, [0.7], seed=0)
    assert abs(found.cost[0] - exact) < 5 * found.cost_error[0]


@pytest.mark.parametrize(
    ("pieces", "size", "options", "message"),
    [
        ([], 3, {}, "its width"),
        ([(1, 2, 3, 4)], 3, {}, "its width"),
        ([(1, np.inf)], 3, {}, "finite"),
        ([(1, 2)], (3, 3, 3), {}, "finite"),
        ([(0, 2)], 3, {}, "positive"),
        ([(1, 2, 1.5)], 3, {}, "a part of a piece"),
        ([(1, 2)], 3, {"cut": -1}, "positive"),
        ([(1, 2), (4, 5)], 3, {}, "piece 1 is larger"),
        ([(2, 4)], (4, 2), {"turn": False}, "piece 0 is larger"),
        ([(1 / 3, 1)], 3, {}, "decimals"),
    ],
)
def test_pieces_that_are_not_possible(pieces, size, options, message):
    with pytest.raises(ValueError, match=message):
        ak.Plates(pieces, size, **options)
