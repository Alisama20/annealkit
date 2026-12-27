"""The 102 test functions of COCO, compared with the published results of other programs.

Each program has 51 targets in each function: to be at 100, 63, 40, ... and 1e-8 from the best
value. The result is how many targets it reaches with some calls, on average of all the functions.

``uv run --group coco python benchmarks/coco.py`` is a short version with 5 variables. With ``all``
it has 5, 10 and 20 variables and 10 000 calls for each variable, and it draws the figure. ``few``
is the same with only 100 calls for each variable, where annealkit learns a model of the cost. With
``published`` it reads again the results of the other programs from the archive of COCO.
"""

import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cocoex
import numpy as np

import annealkit as ak

HERE = Path(__file__).parent
IMAGE = HERE.parent / "docs" / "images" / "coco.png"
PUBLISHED, OURS = HERE / "published.json", HERE / "coco.json"
TARGETS = 10.0 ** np.linspace(2, -8, 51)
CALLS = [10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10_000]  # for each variable

# How many functions there are, and the name in the archive of the programs of the table.
SUITES: dict[str, tuple[int, dict[str, str]]] = {
    "bbob": (24, {
        "HCMA": "HCMA_losh",
        "BIPOP-CMA-ES": "2009/BIPOP-CMA-ES_hansen",
        "SLSQP + lq-CMA-ES": "2020/SLSQP+lq",
        "Differential evolution of SciPy": "2019/DE-scipy",
        "Nelder-Mead of SciPy": "2019/Nelder-Mead-scipy",
    }),
    "bbob-mixint": (24, {
        "Differential evolution, Tanabe": "DE-NO-r1-B",
        "CMA-ES with margin": "CMA-ESwM_Hamano",
        "CMA-ES of pycma": "CMA-ES-pycma",
        "Differential evolution of SciPy": "DE-scipy",
        "TPE of hyperopt": "TPE-hyperopt",
    }),
    "bbob-constrained": (54, {
        "COBYLA": "COBYLA_Dufosse",
        "CMA-ES with prices": "AL1-CMA-ES",
        "SQP of Matlab": "fmincon_Hellwig",
        "epsMAg-ES": "2022/epsMAg_Hellwig",
        "Random points": "RandomSearch-5",
    }),
}  # fmt: skip


class Done(Exception):
    """All the targets are reached."""


def reached(calls: np.ndarray, n: int) -> list[float]:
    """Return which part of the targets is reached with each number of calls."""
    return [round(float((calls <= many * n).mean()), 4) for many in CALLS]


def solve(job: tuple[str, int, int, int, int]) -> list[float]:
    """Run some versions of one function."""
    suite, function, n, most, versions = job
    calls = []
    options = f"dimensions:{n} function_indices:{function} instance_indices:1-{versions}"
    for problem in cocoex.Suite(suite, "", options):
        limited = problem.number_of_constraints > 0
        each = 2 if limited else 1  # COCO counts the cost and the limits as two calls
        when = np.full(len(TARGETS), np.inf)
        count = 0

        def cost(x: np.ndarray, problem: Any = problem, limited: bool = limited,
                 each: int = each, when: np.ndarray = when) -> Any:  # fmt: skip
            nonlocal count
            count += each
            x = np.asarray(x, float)
            value = problem(x)
            limits = problem.constraint(x) if limited else np.zeros(0)
            if (limits <= 0).all():
                when[(value - problem._best_value <= TARGETS) & (when == np.inf)] = count
                if when[-1] < np.inf:
                    raise Done
            return (value, limits) if limited else value

        whole = problem.number_of_integer_variables
        box = [
            range(int(low), int(high) + 1) if i < whole else (float(low), float(high))
            for i, (low, high) in enumerate(
                zip(problem.lower_bounds, problem.upper_bounds, strict=True)
            )
        ]
        start = np.clip(problem.initial_solution, -5, 5) if limited else None
        seed = problem.id_instance
        with contextlib.suppress(Done):
            ak.minimise(cost, box, start=start, calls=most * n // each, seed=seed)
        calls.append(when)
    return reached(np.array(calls), n)


def measure(sizes: list[int], most: int, versions: int) -> dict[str, dict[str, list[float]]]:
    """Run annealkit in all the functions, and return the average for each number of variables."""
    results: dict[str, dict[str, list[float]]] = {}
    for suite, (functions, _) in SUITES.items():
        jobs = [(suite, f, n, most, versions) for n in sizes for f in range(1, functions + 1)]
        # A new process for each function, because the library of COCO does not free its memory.
        with ProcessPoolExecutor(max_tasks_per_child=1) as pool:
            parts = np.array(list(pool.map(solve, jobs))).reshape(len(sizes), functions, -1)
        results[suite] = {
            str(n): (100 * part.mean(0)).round(1).tolist()
            for n, part in zip(sizes, parts, strict=True)
        }
        print(suite, "done", flush=True)
    return results


def archive() -> None:
    """Read the results of the other programs."""
    import cocopp

    results: dict[str, dict[str, dict[str, list[float]]]] = {}
    for suite, (functions, programs) in SUITES.items():
        data = getattr(cocopp.archives, suite.replace("-", "_"))
        for program, name in programs.items():
            with contextlib.redirect_stdout(io.StringIO()):
                sets = cocopp.load(data.get(name))
            for n in (5, 10, 20):
                parts = [
                    reached(np.nan_to_num(np.array(x.detEvals(TARGETS), float), nan=np.inf), n)
                    for x in sets
                    if x.dim == n
                ]
                assert len(parts) == functions, (program, n, len(parts))
                average = (100 * np.mean(parts, axis=0)).round(1).tolist()
                results.setdefault(suite, {}).setdefault(program, {})[str(n)] = average
            print(suite, program, flush=True)
    PUBLISHED.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")


def table(ours: dict[str, dict[str, list[float]]], most: int) -> None:
    """Print the results of all the programs."""
    published = json.loads(PUBLISHED.read_text(encoding="utf8"))
    some = (10, 20, 30, 50, 100) if most <= 100 else (30, 100, 300, 1000, 3000, 10_000)
    shown = [i for i, many in enumerate(CALLS) if many in some]
    for suite, sizes in ours.items():
        for n, line in sizes.items():
            print(f"\n{suite}, {n} variables: % of the targets with these calls for each variable")
            print(f"{'':32s}", *[f"{CALLS[i]:6d}" for i in shown if CALLS[i] <= most])
            for program, lines in {"annealkit": {n: line}, **published[suite]}.items():
                print(f"{program:32s}",
                      *[f"{lines[n][i]:6.1f}" for i in shown if CALLS[i] <= most])  # fmt: skip


def draw() -> None:
    """Draw the results with 10 variables."""
    import matplotlib.pyplot as plt

    ours = json.loads(OURS.read_text(encoding="utf8"))
    published = json.loads(PUBLISHED.read_text(encoding="utf8"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained", sharey=True)
    titles = {
        "bbob": "Real numbers, 24 functions",
        "bbob-mixint": "Real and whole numbers, 24 functions",
        "bbob-constrained": "With limits, 54 functions",
    }
    colors = ["#d1495b", "#e6a02e", "#3c9d6b", "#8a5fbf", "#8a93a0"]
    for ax, (suite, title) in zip(axes, titles.items(), strict=True):
        for color, (program, lines) in zip(colors, published[suite].items(), strict=True):
            line = np.array(lines["10"])
            last = int(np.argmax(line == line[-1])) + 1  # where that program stopped
            ax.plot(CALLS[:last], line[:last], color=color, lw=1.3, label=program)
        ax.plot(CALLS, ours["all"][suite]["10"], color="#2878d8", lw=2.8, label="annealkit")
        few = ours["few"][suite]["10"][:5]
        ax.plot(CALLS[:5], few, color="#0b3d7a", lw=2.8, ls=(0, (1.5, 0.7)),
                label="annealkit, if it can only do 100")  # fmt: skip
        ax.set(xscale="log", xlabel="calls for each variable", ylim=(0, 142), xlim=(10, 10_000),
               yticks=range(0, 101, 20))  # fmt: skip
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="0.92")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("targets reached (%)")
    fig.savefig(IMAGE, dpi=140)


def main() -> None:
    if "published" in sys.argv:
        archive()
    results = json.loads(OURS.read_text(encoding="utf8"))
    for word, most, versions in (("few", 100, 5), ("all", CALLS[-1], 15)):
        if word in sys.argv:
            results[word] = measure([5, 10, 20], most, versions)
            OURS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
            table(results[word], most)
    if len(sys.argv) == 1:
        few = measure([5], 50, 3)
        table(few, 50)
        many = measure([5], 300, 5)
        table(many, 300)
        for ours, calls, least in ((few, 50, (32, 33, 55)), (many, 300, (45, 50, 65))):
            for suite, low in zip(SUITES, least, strict=True):
                assert ours[suite]["5"][CALLS.index(calls)] > low, (suite, calls)
    else:
        draw()


if __name__ == "__main__":
    main()
