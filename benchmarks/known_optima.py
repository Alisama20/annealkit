"""Problems of four kinds with a published best result.

The data are downloaded the first time and kept in ``benchmarks/data``.

- Tours: TSPLIB (G. Reinelt, 1991), https://doi.org/10.1287/ijoc.3.4.376
- Jobs: 125 problems of weighted tardiness of the OR-Library (J. E. Beasley, 1990),
  https://doi.org/10.1057/jors.1990.166
- Factories: nug30, of QAPLIB (R. E. Burkard and others, 1997),
  https://doi.org/10.1023/A:1008293323270
- A network in two parts: G1, of the G-set of Y. Ye
"""

import time
import urllib.request
from pathlib import Path

import numpy as np

import annealkit as ak

DATA = Path(__file__).parent / "data"
TSPLIB = "https://raw.githubusercontent.com/mastqe/tsplib/775541365dc3f7f3cd6faa8d0e206036d2c45e0e/"
QAPLIB = "https://coral.ise.lehigh.edu/wp-content/uploads/2014/07/data.d/"
ORLIB = "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/"
GSET = "https://web.stanford.edu/~yyye/yyye/Gset/"
TOURS = {"berlin52": 7542, "kroA100": 21282, "ch150": 6528, "a280": 2579, "pcb442": 50778}


def fetch(site: str, name: str) -> Path:
    """Return where a file is, and download it if it is the first time."""
    path = DATA / Path(name).name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        for wait in (2, 10, 30, 60, 0):
            try:
                with urllib.request.urlopen(site + name, timeout=30) as answer:
                    path.write_bytes(answer.read())
                break
            except OSError:
                if not wait:
                    raise
                time.sleep(wait)
    return path


def read(site: str, name: str) -> str:
    return fetch(site, name).read_text()


def places(name: str) -> np.ndarray:
    lines = read(TSPLIB, name + ".tsp").split("NODE_COORD_SECTION")[1].split("EOF")[0]
    return np.array(lines.split(), dtype=float).reshape(-1, 3)[:, 1:]


def rounded(points: np.ndarray) -> np.ndarray:
    """Return the distances as TSPLIB defines them: rounded to a whole number."""
    return np.floor(np.hypot(*(points[:, None] - points[None]).transpose(2, 0, 1)) + 0.5)


def tardiness(order, hours, weight, due):
    """Add how late each job is, multiplied by its importance."""
    now = total = 0.0
    for job in order:
        now += hours[job]
        if now > due[job]:
            total += weight[job] * (now - due[job])
    return total


def transport(site, flow, distance):
    """Add what goes between each two factories, multiplied by the distance."""
    total = 0.0
    for i in range(len(site)):
        for j in range(len(site)):
            total += flow[i, j] * distance[site[i], site[j]]
    return total


def transport_change(site, move, flow, distance):
    """Return how much `transport` changes if two factories change their sites."""
    i, j = move
    a, b = site[i], site[j]
    total = 0.0
    for k in range(len(site)):
        if k != i and k != j:
            total += (flow[k, i] - flow[k, j]) * (distance[site[k], b] - distance[site[k], a])
    return 2 * total


def uncut(side, first, links):
    """Count the links between the two parts, with a minus sign."""
    total = 0.0
    for i in range(len(side)):
        for k in links[first[i] : first[i + 1]]:
            total -= side[i] != side[k]
    return total / 2


def uncut_change(side, move, first, links):
    i = move[0]
    total = 0.0
    for k in links[first[i] : first[i + 1]]:
        total += 1.0 if side[i] != side[k] else -1.0
    return total


def line(name: str, best: float, found: ak.Found, seconds: float) -> None:
    excess = 100 * (found.costs / best - 1)
    print(
        f"{name:10s} best known {best:7.0f}   found {found.cost:7.0f}   "
        f"mean of the runs {excess.mean():+.2f} %   {seconds:.1f} s"
    )


def main() -> None:
    ak.anneal(ak.Tour(np.random.default_rng(0).random((9, 2))), steps=1000)  # compile it
    for name, best in TOURS.items():
        tour = ak.Tour(distances=rounded(places(name)))
        start = time.perf_counter()
        found = ak.anneal(tour, steps=50_000 * tour.size, runs=16, seed=0)
        line(name, best, found, time.perf_counter() - start)
        assert found.cost <= 1.01 * best

    numbers = np.array(read(QAPLIB, "nug30.dat").split(), dtype=float)
    a, b = numbers[1:].reshape(2, 30, 30)
    factories = ak.Problem(transport, np.arange(30), ak.swap, change=transport_change, data=(a, b))
    start = time.perf_counter()
    found = ak.anneal(factories, runs=32, seed=0)
    line("nug30", 6124, found, time.perf_counter() - start)
    assert found.cost <= 1.005 * 6124

    rows = np.array(read(GSET, "G1").split(), dtype=int)
    ends = rows[2:].reshape(-1, 3)[:, :2] - 1
    ends = np.concatenate([ends, ends[:, ::-1]])
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    first = np.searchsorted(ends[:, 0], np.arange(rows[0] + 1))
    network = ak.Problem(
        uncut, np.zeros(rows[0], int), ak.flip, change=uncut_change, data=(first, ends[:, 1])
    )
    start = time.perf_counter()
    found = ak.anneal(network, steps=4_000_000, runs=16, seed=0)
    line("G1", -11624, found, time.perf_counter() - start)
    assert found.cost <= -0.998 * 11624

    rows = np.array(read(ORLIB, "wt40.txt").split(), dtype=float).reshape(125, 3, 40)
    best = np.array(read(ORLIB, "wtopt40.txt").split(), dtype=float)
    start = time.perf_counter()
    found = [
        ak.anneal(ak.Problem(tardiness, np.arange(40), ak.insert, data=tuple(one)), runs=8, seed=0)
        for one in rows
    ]
    hits = sum(f.cost == b for f, b in zip(found, best, strict=True))
    print(
        f"jobs       {hits} of the 125 problems with the best result, "
        f"{time.perf_counter() - start:.0f} s"
    )
    assert hits >= 115


if __name__ == "__main__":
    main()
