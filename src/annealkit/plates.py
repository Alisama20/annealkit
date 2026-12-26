"""How to cut some pieces from plates, or from a roll, with little waste."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

from annealkit.problem import Moves, Problem, below

Array = NDArray[Any]

# The rows of a state. ORDER is a list of pieces, and the others are answers of yes or no.
# FIRST: take the first piece of the list that fits, and not the one that fits best.
# TURN: begin with the other side of the piece.
# REST: with a saw, cut what is left in the other way.
# RULE: with a saw, fill one plate after another. It has only one answer.
ORDER, FIRST, TURN, REST, RULE = range(5)
SWAP, INSERT = 5, 6
FLIPS = 0.15
"""How often a move changes one of the answers, and not the list."""
SCALES = 10.0 ** np.arange(7)


class Cut(NamedTuple):
    """Where to cut one piece. The corner of the plate is x = y = 0."""

    piece: int
    plate: int
    x: float
    y: float
    width: float
    height: float


@numba.njit(nogil=True)
def _join(ground: Array, k: int, many: int) -> int:
    """Join a piece of the ground with its neighbours, if they are at the same height."""
    for i in (k, k - 1):
        if 0 <= i < many - 1 and ground[1, i] == ground[1, i + 1]:
            ground[2, i] += ground[2, i + 1]
            ground[:, i + 1 : many - 1] = ground[:, i + 2 : many].copy()
            many -= 1
    return many


@numba.njit(nogil=True)
def _fill(state: Array, sizes: Array, wide: int, high: int, turn: bool, cuts: Array) -> Any:
    """Put the pieces with any cut, and return how many plates they use, or the length of a roll.

    It fills one plate after another. It goes always to the lowest place, and there it puts the
    piece that fits best: the one that leaves no step at its sides.
    """
    n = len(sizes)
    ground = np.zeros((3, n + 2), dtype=np.int64)  # x, y and width of each step, from the left
    used = np.zeros(n, dtype=np.bool_)
    left, plate, top, least, next_one = n, -1, 0, 1.0, 0
    while left:
        plate += 1
        many, area = 1, 0.0
        ground[0, 0], ground[1, 0], ground[2, 0] = 0, 0, wide
        while left:
            k = int(np.argmin(ground[1, :many]))
            x, y, room = ground[0, k], ground[1, k], ground[2, k]
            at_left = ground[1, k - 1] - y if k else high - y
            at_right = ground[1, k + 1] - y if k < many - 1 else high - y
            while used[next_one]:
                next_one += 1
            best, hit, w, h = -1, 0, 0, 0
            for q in range(next_one, n):
                if used[q]:
                    continue
                piece = state[ORDER, q]
                for other in range(2 if turn else 1):
                    side = abs(state[TURN, piece] - other)
                    a, b = sizes[piece, side], sizes[piece, 1 - side]
                    if a > room or y + b > high:
                        continue
                    if a < room:
                        fit = int(b == max(at_left, at_right))
                    else:
                        fit = 2 + int(b == at_left) + int(b == at_right)
                    if fit > best:
                        best, hit, w, h = fit, q, a, b
                if best == 4 or (best >= 0 and state[FIRST, left - 1]):
                    break
            if best < 0:  # nothing fits there, so it is waste
                if many == 1:
                    break
                ground[1, k] = y + min(at_left, at_right)
                many = _join(ground, k, many)
                continue
            piece = state[ORDER, hit]
            used[hit] = True
            left -= 1
            area += float(w) * h
            top = max(top, y + h)
            if w < room:
                ground[:, k + 1 : many + 1] = ground[:, k:many].copy()
                many += 1
                # It goes next to the highest side.
                if at_left < at_right:
                    ground[2, k] = room - w
                    k += 1
                    x += room - w
                    ground[0, k] = x
                else:
                    ground[0, k + 1], ground[2, k + 1] = x + w, room - w
                ground[2, k] = w
            ground[1, k] = y + h
            many = _join(ground, k, many)
            cuts[piece, 0], cuts[piece, 1], cuts[piece, 2] = plate, x, y
            cuts[piece, 3], cuts[piece, 4] = w, h
        least = min(least, area / (float(wide) * high))
    return plate + least, top


@numba.njit(nogil=True)
def _saw_in_order(state: Array, sizes: Array, wide: int, high: int, turn: bool, cuts: Array) -> Any:
    """Do the same, but one plate after another, and each rest takes the piece that fits it best.

    The best one has the width or the height of the rest, or both.
    """
    n = len(sizes)
    rests = np.zeros((2 * n + 2, 4), dtype=np.int64)
    pieces = state[ORDER].copy()
    # No piece fits in a rest that is narrower than all of them, or lower.
    narrow, low = sizes[:, 0].min(), sizes[:, 1].min()
    if turn:
        narrow = low = min(narrow, low)
    roll = cuts[0, 0] < 0
    left, plate, top, least = n, -1, 0, 1.0
    while left:
        plate += 1
        many, area = 1, 0.0
        rests[0, 0], rests[0, 1], rests[0, 2], rests[0, 3] = 0, 0, wide, high
        if roll:
            piece = pieces[0]
            side = state[TURN, piece] if turn else 0
            if sizes[piece, side] > wide:
                side = 1 - side
            rests[0, 1], rests[0, 3] = top, sizes[piece, 1 - side]
            top += rests[0, 3]
        while many and left:
            many -= 1
            x, y, w, h = rests[many]
            if w < narrow or h < low:
                continue
            best, hit, a, b = -1, 0, 0, 0
            for q in range(left):
                piece = pieces[q]
                for other in range(2 if turn else 1):
                    side = abs(state[TURN, piece] - other)
                    c, d = sizes[piece, side], sizes[piece, 1 - side]
                    fit = int(c == w) + int(d == h)
                    if c <= w and d <= h and fit > best:
                        best, hit, a, b = fit, q, c, d
                if best == 2 or (best >= 0 and state[FIRST, left - 1]):
                    break
            if best < 0:
                continue
            piece = pieces[hit]
            left -= 1
            for q in range(hit, left):
                pieces[q] = pieces[q + 1]
            area += float(a) * b
            if not roll:
                cuts[piece, 0] = plate
            cuts[piece, 1], cuts[piece, 2], cuts[piece, 3], cuts[piece, 4] = x, y, a, b
            along = state[REST, piece] == 0
            if h > b:
                rests[many] = x, y + b, w if along else a, h - b
                many += 1
            if w > a:
                rests[many] = x + a, y, w - a, b if along else h
                many += 1
        least = min(least, area / (float(wide) * high))
    return plate + least, top


@numba.njit(nogil=True)
def _saw(state: Array, sizes: Array, wide: int, high: int, turn: bool, cuts: Array) -> Any:
    """Put the pieces with cuts that go from one side to the other.

    Each piece goes to the rest where it leaves the narrowest strip, and to a new plate if it does
    not fit in any. Two cuts take it out, and they leave two rests. The first cut is the one that
    leaves the larger rest in one piece, or the other one.

    A roll is a plate for each cut across it. The first piece says how long this plate is.
    """
    if state[RULE, 0]:
        return _saw_in_order(state, sizes, wide, high, turn, cuts)
    n = len(sizes)
    rests = np.zeros((2 * n + 2, 5), dtype=np.int64)  # x, y, width, height and plate
    area = np.zeros(n)
    many, plate, top = 0, -1, 0
    for piece in state[ORDER]:
        best, k, turned = -1, -1, 0
        for i in range(many):
            w, h = rests[i, 2], rests[i, 3]
            for side in range(2 if turn else 1):
                a, b = sizes[piece, side], sizes[piece, 1 - side]
                if a <= w and b <= h and (k < 0 or min(w - a, h - b) < best):
                    best, k, turned = min(w - a, h - b), i, side
        if k < 0:
            plate += 1
            k = many
            many += 1
            if turn:
                fits = sizes[piece, 0] <= wide and sizes[piece, 1] <= high
                fits_turned = sizes[piece, 1] <= wide and sizes[piece, 0] <= high
                turned = int(fits_turned and (state[TURN, piece] == 1 or not fits))
            rests[k, 0], rests[k, 1], rests[k, 2], rests[k, 3] = 0, 0, wide, high
            rests[k, 4] = plate
            if cuts[0, 0] < 0:  # a roll
                rests[k, 1], rests[k, 3] = top, sizes[piece, 1 - turned]
                top += rests[k, 3]
        x, y, w, h, on = rests[k]
        many -= 1
        rests[k] = rests[many]
        a, b = sizes[piece, turned], sizes[piece, 1 - turned]
        area[on] += float(a) * b
        cuts[piece, 1], cuts[piece, 2], cuts[piece, 3], cuts[piece, 4] = x, y, a, b
        if cuts[0, 0] >= 0:
            cuts[piece, 0] = on
        along = (w - a < h - b) != (state[REST, piece] == 1)
        if w > a:
            rests[many] = x + a, y, w - a, b if along else h, on
            many += 1
        if h > b:
            rests[many] = x, y + b, w if along else a, h - b, on
            many += 1
    return plate + area[: plate + 1].min() / (float(wide) * high), top


@numba.njit(nogil=True)
def _cost(state: Array, sizes: Array, wide: int, high: int, turn: bool, saw: bool, roll: bool,
          scale: float, tail: float) -> Any:  # fmt: skip
    cuts = np.zeros((len(sizes), 5), dtype=np.int64)
    cuts[0, 0] = -int(roll)
    if saw:
        plates, top = _saw(state, sizes, wide, high, turn, cuts)
    else:
        plates, top = _fill(state, sizes, wide, high, turn, cuts)
    return top / scale - tail if roll else plates


@numba.njit(nogil=True)
def _propose(rng: Any, state: Array, sizes: Array, wide: int, high: int, turn: bool, saw: bool,
             roll: bool, scale: float, tail: float) -> Any:  # fmt: skip
    """Change two pieces of the list, or take one to another place of it, or change an answer."""
    n = state.shape[1]
    if n == 1 or rng.random() < FLIPS:
        if saw and rng.random() < 0.02:
            return RULE, 0, -1
        row = TURN if turn and rng.random() < 0.5 else FIRST
        return (REST if saw and rng.random() < 0.5 else row), below(rng, n), -1
    i, j = below(rng, n), below(rng, n - 1)
    return (SWAP if rng.random() < 0.5 else INSERT), i, j + (j >= i)


@numba.njit(nogil=True)
def _apply(state: Array, move: Any, sizes: Array, wide: int, high: int, turn: bool, saw: bool,
           roll: bool, scale: float, tail: float) -> None:  # fmt: skip
    kind, i, j = move
    order = state[ORDER]
    if kind < SWAP:
        state[kind, i] = 1 - state[kind, i]
    elif kind == SWAP:
        order[i], order[j] = order[j], order[i]
    else:
        piece, step = order[i], 1 if j > i else -1
        for q in range(i, j, step):
            order[q] = order[q + step]
        order[j] = piece


class Plates(Problem):
    """Where to cut some rectangles, so that they use few plates or a short piece of a roll.

    Parameters
    ----------
    pieces
        The width and the height of each piece. If there are some equal ones, the third number is
        how many.
    size
        The width and the height of a plate. With only the width, it is a roll.
    cut
        How much the tool eats in each cut.
    turn
        If a piece can turn. Say no if the plate has a direction, as wood or a printed cloth.
    saw
        If each cut goes from one side to the other, as in a panel saw or a guillotine. In a roll,
        the first cuts go across it.

    Notes
    -----
    The cost is the number of plates, but the emptiest one counts only for the part of it that is
    used: 2.3 are two plates and a third one with 30 % of pieces. In a roll, it is the length.

    Examples
    --------
    >>> import annealkit as ak
    >>> doors, shelves = (600, 700, 4), (560, 300, 6)
    >>> found = ak.anneal(ak.Plates([doors, shelves], size=(1220, 2440)), seed=0)
    >>> round(found.cost, 2)
    0.9
    >>> found.state[0]
    Cut(piece=0, plate=0, x=0.0, y=0.0, width=600.0, height=700.0)
    """

    def __init__(
        self,
        pieces: ArrayLike | Sequence[Sequence[float]],
        size: float | Sequence[float],
        *,
        cut: float = 0,
        turn: bool = True,
        saw: bool = False,
    ) -> None:
        rows = [tuple(float(x) for x in row) for row in pieces]  # type: ignore[union-attr, arg-type]
        if not rows or not all(len(row) in (2, 3) for row in rows):
            raise ValueError("each piece needs its width and its height, and maybe how many")
        table = np.array([row if len(row) == 3 else (*row, 1.0) for row in rows])
        plate = np.array(size, dtype=float).ravel()
        if not np.isfinite(table).all() or not np.isfinite(plate).all() or len(plate) not in (1, 2):
            raise ValueError("the sizes must be finite, and a plate has a width and a height")
        many = table[:, 2]
        if (table <= 0).any() or (plate <= 0).any() or cut < 0 or (many % 1).any():
            raise ValueError("the sizes must be positive, and there cannot be a part of a piece")
        # Inside all of them are integers, because two pieces have to be exactly at the same height.
        numbers = np.r_[table[:, :2].ravel(), plate, cut]
        whole = (abs(numbers * s - np.round(numbers * s)).max() < 1e-6 for s in SCALES)
        scale = next((s for s, yes in zip(SCALES, whole, strict=True) if yes), None)
        if scale is None:
            raise ValueError("give the sizes with 6 decimals or less")
        self._name = np.repeat(np.arange(len(table)), many.astype(int))
        self._cut = float(cut)
        # The cut goes with the piece. The last one can be out of the plate.
        sizes = np.round((table[self._name, :2] + cut) * scale).astype(np.int64)
        roll = len(plate) == 1
        wide = int(np.round((plate[0] + cut) * scale))
        high = int(sizes.max(axis=1).sum()) if roll else int(np.round((plate[1] + cut) * scale))
        fits = (sizes <= (wide, high)).all(axis=1)
        if turn:
            fits |= (sizes[:, ::-1] <= (wide, high)).all(axis=1)
        if not fits.all():
            raise ValueError(f"piece {self._name[~fits][0]} is larger than the plate")
        start = np.zeros((5, len(sizes)), dtype=np.int64)
        start[ORDER] = np.argsort(-sizes.prod(axis=1, dtype=float), kind="stable")
        super().__init__(
            _cost,
            start,
            Moves(_propose, _apply),
            data=(sizes, wide, high, bool(turn), bool(saw), roll, float(scale), float(cut)),
        )

    @property
    def size(self) -> int:
        """How many pieces there are."""
        return len(self._name)

    def answer(self, state: Array) -> list[Cut]:  # type: ignore[override]
        """Return where each piece is. The first plate is the fullest one."""
        sizes, *numbers = self.data
        wide, high, turn, saw, roll, scale, _ = map(float, numbers)
        cuts = np.zeros((len(sizes), 5), dtype=np.int64)
        cuts[0, 0] = -int(roll)
        (_saw if saw else _fill)(state, sizes, int(wide), int(high), bool(turn), cuts)
        cuts[0, 0] = max(cuts[0, 0], 0)
        area = np.bincount(cuts[:, 0], cuts[:, 3:].prod(axis=1, dtype=float))
        place = np.argsort(np.argsort(-area, kind="stable"))
        found = [
            Cut(
                int(name),
                int(place[on]),
                *(float(v) for v in np.round((x / scale, y / scale), 9)),
                *(float(v) for v in np.round((w / scale - self._cut, h / scale - self._cut), 9)),
            )
            for name, (on, x, y, w, h) in zip(self._name, cuts.tolist(), strict=True)
        ]
        return sorted(found, key=lambda one: (one.plate, one.y, one.x))
