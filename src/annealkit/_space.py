"""The variables of a problem, as numbers from 0 to 1 and as places in a list of options."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise, product
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.intp]


@dataclass(frozen=True)
class Log:
    """A real number between two positive numbers, where each decade has the same space.

    Examples
    --------
    >>> import annealkit as ak
    >>> best = ak.minimise(lambda x: abs(x - 1e-7), dict(x=ak.Log(1e-12, 1.0)), calls=500, seed=0)
    >>> round(best.values["x"], 9)
    1e-07
    """

    low: float
    high: float


class Space:
    """The variables as numbers from 0 to 1, and as places in a list of options."""

    def __init__(self, variables: Mapping[str, Any] | Sequence[Any]) -> None:
        self.names = list(variables) if isinstance(variables, Mapping) else None
        kinds = list(variables.values()) if isinstance(variables, Mapping) else list(variables)
        if not kinds:
            raise ValueError("there must be one variable or more")
        self.kinds = [self.read(kind) for kind in kinds]
        self.numbers = [i for i, kind in enumerate(self.kinds) if kind[0] != "option"]
        self.options = [i for i, kind in enumerate(self.kinds) if kind[0] == "option"]
        self.steps = np.array(
            [len(self.kinds[i][1]) if self.kinds[i][0] == "step" else 0 for i in self.numbers],
            dtype=float,
        )
        self.lists = [self.kinds[i][1] for i in self.options]
        self.real = np.flatnonzero(self.steps == 0)
        self.finite = len(self.real) == 0

    @staticmethod
    def read(kind: Any) -> tuple[str, Any]:
        """Say what a variable is."""
        if isinstance(kind, Log):
            low, high = float(kind.low), float(kind.high)
            if not 0 < low < high < np.inf:
                raise ValueError("Log needs two positive numbers, the low one first")
            return "log", (math.log(low), math.log(high))
        if isinstance(kind, tuple) and len(kind) == 2:
            low, high = float(kind[0]), float(kind[1])
            if not -np.inf < low < high < np.inf:
                raise ValueError("a real variable is (low, high), with the low one first")
            return "real", (low, high)
        if isinstance(kind, (range, list)):
            if len(kind) == 0:
                raise ValueError("a list of options cannot be empty")
            whole = isinstance(kind, range) or (
                len(kind) > 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in kind)
                and all(a < b for a, b in pairwise(kind))
            )
            return ("step" if whole else "option"), kind
        raise ValueError("a variable is (low, high), Log(low, high), a range or a list of options")

    def values(self, z: Floats, options: Ints) -> Any:
        """Return the variables as the cost takes them."""
        out: list[Any] = [None] * len(self.kinds)
        for u, i in zip(z.tolist(), self.numbers, strict=True):
            kind, data = self.kinds[i]
            if kind == "step":
                out[i] = data[min(int(u * len(data)), len(data) - 1)]
            else:
                x = data[0] + u * (data[1] - data[0])
                out[i] = x if kind == "real" else math.exp(x)
        for k, i in zip(options.tolist(), self.options, strict=True):
            out[i] = self.kinds[i][1][k]
        if self.names is not None:
            return dict(zip(self.names, out, strict=True))
        numbers = all(isinstance(x, (int, float, np.number)) for x in out)
        if numbers:
            return np.array(out)
        array = np.empty(len(out), dtype=object)
        for i, x in enumerate(out):
            array[i] = x
        return array

    def place(self, values: Any) -> tuple[Floats, Ints]:
        """Do the contrary of `values`."""
        if self.names is not None:
            if set(values) != set(self.names):
                raise ValueError("start must have the same names as the variables")
            values = [values[name] for name in self.names]
        if len(values) != len(self.kinds):
            raise ValueError("start must have one value for each variable")
        z = np.empty(len(self.numbers))
        for j, i in enumerate(self.numbers):
            kind, data = self.kinds[i]
            if kind == "step":
                z[j] = (int(np.argmin(np.abs(np.array(data) - values[i]))) + 0.5) / len(data)
            else:
                x = math.log(values[i]) if kind == "log" else float(values[i])
                z[j] = (x - data[0]) / (data[1] - data[0])
        if not ((z >= 0) & (z <= 1)).all():
            raise ValueError("start is out of the variables")
        lists = [self.kinds[i][1].index(values[i]) for i in self.options]
        return z, np.array(lists, dtype=np.intp)

    def size(self) -> float:
        """How many different values there are."""
        if not self.finite:
            return np.inf
        return float(np.prod([float(len(kind[1])) for kind in self.kinds]))

    def all(self) -> tuple[Floats, Ints]:
        """Return all the values."""
        numbers = [[(k + 0.5) / n for k in range(int(n))] for n in self.steps]
        points = np.array(list(product(*numbers, *[range(len(x)) for x in self.lists])))
        return points[:, : len(numbers)], points[:, len(numbers) :].astype(np.intp)
