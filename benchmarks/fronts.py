"""The front of several costs, compared with other programs in two collections of problems.

``uv run --group coco python benchmarks/fronts.py coco`` runs the 55 functions with two costs of
COCO. The archive of COCO has the published results of many programs, and ``published`` reads them
again.

``uv run --group others python benchmarks/fronts.py real`` runs the 16 designs of engineering with 2
to 9 costs of R. Tanabe and H. Ishibuchi, and also pymoo and Optuna. It downloads the problems, with
the best fronts that are known. ``draw`` draws the figure with the results.

Without any of these words there is a short check that needs nothing more: fronts that are known.
"""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import annealkit as ak

HERE = Path(__file__).parent
IMAGE = HERE.parent / "docs" / "images" / "fronts.png"
RESULTS = HERE / "fronts.json"

# The 58 targets of COCO for the area that the front covers.
TARGETS = np.concatenate(
    [10.0 ** np.arange(0, -5.01, -0.1), [0], -(10.0 ** np.linspace(-5, -4, 6))]
)
CALLS = [10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10_000]  # for each variable
VERSIONS = 5
PUBLISHED = {
    "HMO-CMA-ES": "HMO-CMA-ES",
    "COMO-CMA-ES": "COMO-100",
    "MO-CMA-ES": "MO-CMA-ES-100",
    "RM-MEDA": "RM-MEDA",
    "SMS-EMOA": "SMS-EMOA-SA",
    "NSGA-II": "NSGA-II-platypus",
}

PAGE = "https://github.com/ryojitanabe/reproblems"
COMMIT = "7876b4e465eac381a256e461d1310b8bb2b92846"
REAL = HERE / "data" / "reproblems"
NAMES = ["RE21", "RE22", "RE23", "RE24", "RE25", "RE31", "RE32", "RE33", "RE34", "RE35", "RE36",
         "RE37", "RE41", "RE42", "RE61", "RE91"]  # fmt: skip
SEEDS = 5
BUDGETS = {
    200: ["annealkit", "NSGA-II", "AGE-MOEA2", "Optuna"],
    2000: ["annealkit", "NSGA-II", "NSGA-III", "AGE-MOEA2"],
    10_000: ["annealkit", "NSGA-II", "NSGA-III", "AGE-MOEA2"],
}


def hits(data: Any, n: int) -> list[float]:
    """Return which part of the targets is reached with each number of calls."""
    calls = np.nan_to_num(np.array(data.detEvals(TARGETS), float), nan=np.inf)
    return [round(float((calls <= many * n).mean()), 4) for many in CALLS]


def solve(job: tuple[int, int]) -> list[float]:
    """Run some versions of one function of COCO, and read the file that COCO writes."""
    import cocoex
    import cocopp

    function, n = job
    here = Path.cwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.chdir(folder)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                observer = cocoex.Observer(
                    "bbob-biobj", "result_folder: x log_decision_variables: none"
                )
                options = (
                    f"dimensions:{n} function_indices:{function} instance_indices:1-{VERSIONS}"
                )
                for problem in cocoex.Suite("bbob-biobj", "", options):
                    problem.observe_with(observer)
                    ak.pareto(problem, [(-100.0, 100.0)] * n, calls=CALLS[-1] * n,
                              seed=problem.id_instance)  # fmt: skip
                    problem.free()
                return hits(cocopp.load("exdata/x")[0], n)
        finally:
            os.chdir(here)


def average(parts: list[list[float]]) -> list[float]:
    """Return the average of all the functions, in %."""
    assert len(parts) == 55
    return [round(float(x), 1) for x in 100 * np.mean(parts, axis=0)]


def coco() -> dict[str, list[float]]:
    """Run annealkit in the functions of COCO."""
    jobs = [(f, n) for n in (5, 10) for f in range(1, 56)]
    # A new process for each function, because the library of COCO does not free its memory.
    with ProcessPoolExecutor(max_tasks_per_child=1) as pool:
        parts = list(pool.map(solve, jobs))
    return {"5": average(parts[:55]), "10": average(parts[55:])}


def published() -> dict[str, dict[str, list[float]]]:
    """Read the results of the other programs from the archive of COCO."""
    import cocopp

    results = {}
    for program, name in PUBLISHED.items():
        with contextlib.redirect_stdout(io.StringIO()):
            sets = cocopp.load(cocopp.archives.bbob_biobj.get(name))
        results[program] = {
            str(n): average([hits(x, n) for x in sets if x.dim == n]) for n in (5, 10)
        }
        print(program, "done", flush=True)
    return results


def download() -> None:
    """Get the collection of real problems, always the same version."""
    if not REAL.exists():
        subprocess.run(["git", "clone", "--quiet", PAGE, str(REAL)], check=True)
        subprocess.run(["git", "-C", str(REAL), "checkout", "--quiet", COMMIT], check=True)


def problem(name: str) -> Any:
    """Return one of the real problems."""
    file = REAL / "reproblem_python_ver" / "reproblem.py"
    spec = importlib.util.spec_from_file_location("reproblem", file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)()


def size(costs: np.ndarray, name: str) -> float:
    """Return the volume that a front covers, with each cost from 0 to 1 in the best front."""
    import moocore

    low, high = (
        np.loadtxt(REAL / "ideal_nadir_points" / f"{end}_point_{name}.dat")
        for end in ("ideal", "nadir")
    )
    y = (costs - low) / (high - low)
    y = y[(y < 1.1).all(axis=1)]
    if not len(y):
        return 0.0
    y = y[moocore.is_nondominated(y, keep_weakly=False)]
    corner = np.full(y.shape[1], 1.1)
    if y.shape[1] > 4:  # the exact volume needs too much time
        return float(moocore.hv_approx(y, ref=corner))
    return float(moocore.hypervolume(y, ref=corner))


def with_pymoo(kind: str) -> Callable[..., None]:
    """Return a search with one of the methods of pymoo."""

    def search(cost: Callable[..., Any], box: list[Any], goals: int, calls: int, seed: int) -> None:
        from pymoo.algorithms.moo.age2 import AGEMOEA2
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize
        from pymoo.util.ref_dirs import get_reference_directions

        low, high = np.array(box).T

        class Costs(ElementwiseProblem):
            def __init__(self) -> None:
                super().__init__(n_var=len(box), n_obj=goals, xl=low, xu=high)

            def _evaluate(self, x: np.ndarray, out: dict[str, Any], *_: Any, **__: Any) -> None:
                out["F"] = cost(x)

        many = 100 if calls > 500 else 20
        if kind == "NSGA-III":
            method: Any = NSGA3(get_reference_directions("energy", goals, many, seed=1), many)
        else:
            method = {"NSGA-II": NSGA2, "AGE-MOEA2": AGEMOEA2}[kind](pop_size=many)
        minimize(Costs(), method, ("n_eval", calls), seed=seed)

    return search


def with_optuna(
    cost: Callable[..., Any], box: list[Any], goals: int, calls: int, seed: int
) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(
        directions=["minimize"] * goals, sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(
        lambda t: cost(np.array([t.suggest_float(str(i), *x) for i, x in enumerate(box)])),
        n_trials=calls,
    )


def with_annealkit(
    cost: Callable[..., Any], box: list[Any], goals: int, calls: int, seed: int
) -> None:
    ak.pareto(cost, box, calls=calls, seed=seed)


def run(job: tuple[str, str, int, int]) -> tuple[float, float]:
    """Return the volume of all the points of one search, and the seconds."""
    program, name, calls, seed = job
    p = problem(name)
    costs: list[np.ndarray] = []

    def cost(x: np.ndarray) -> list[float]:
        costs.append(np.array(p.evaluate(np.asarray(x, float)), float))
        return costs[-1].tolist()

    search = {"annealkit": with_annealkit, "Optuna": with_optuna}.get(program) or with_pymoo(
        program
    )
    box = [(float(a), float(b)) for a, b in zip(p.lbound, p.ubound, strict=True)]
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search(cost, box, p.n_objectives, calls, seed)
    seconds = time.perf_counter() - start
    best = np.loadtxt(REAL / "approximated_Pareto_fronts" / f"reference_points_{name}.dat")
    return size(np.array(costs[:calls]), name) / size(best, name), seconds


def real() -> dict[str, Any]:
    """Run all the programs in the real problems."""
    download()
    results: dict[str, Any] = {}
    for calls, programs in BUDGETS.items():
        for program in programs:
            jobs = [(program, name, calls, seed) for name in NAMES for seed in range(SEEDS)]
            with ProcessPoolExecutor() as pool:
                out = np.array(list(pool.map(run, jobs))).reshape(len(NAMES), SEEDS, 2)
            volume, seconds = np.median(out, axis=1).T
            results.setdefault(str(calls), {})[program] = (100 * volume).round(2).tolist()
            print(
                f"{calls:6d} calls  {program:10s} {100 * volume.mean():6.2f} % of the best front, "
                f"{seconds.mean():.1f} s",
                flush=True,
            )
    return results


def draw(results: dict[str, Any]) -> None:
    """Draw the two collections."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    colors = ["#d1495b", "#e6a02e", "#3c9d6b", "#8a5fbf", "#c06fa0", "#8a93a0"]
    for ax, n in zip(axes, ("5", "10"), strict=False):
        for color, (program, lines) in zip(colors, results["published"].items(), strict=True):
            ax.plot(CALLS, lines[n], color=color, lw=1.3, label=program)
        ax.plot(CALLS, results["coco"][n], color="#2878d8", lw=2.8, label="annealkit")
        ax.set(xscale="log", xlabel="calls for each variable", ylim=(0, 60), xlim=(10, 10_000))
        ax.set_title(f"55 functions with 2 costs, {n} variables", loc="left", fontsize=10.5)
        ax.grid(axis="y", color="0.92")
    axes[0].set_ylabel("targets reached (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[2]
    looks = {"annealkit": "#2878d8", "NSGA-II": "#8a93a0", "NSGA-III": "#4b5563",
             "AGE-MOEA2": "#a0673c", "Optuna": "#14919b"}  # fmt: skip
    seen: set[str] = set()
    for k, (calls, programs) in enumerate(results["real"].items()):
        for i, (program, volume) in enumerate(programs.items()):
            value = float(np.mean(volume))
            ax.bar(k + 0.2 * (i - 1.5), value, 0.18, color=looks[program],
                   label=None if program in seen else program)  # fmt: skip
            ax.text(k + 0.2 * (i - 1.5), value + 1, f"{value:.0f}", ha="center", fontsize=8)
            seen.add(program)
        ax.text(k, -7, f"{int(calls):,} calls".replace(",", " "), ha="center")
    ax.set(
        ylim=(0, 125),
        xticks=[],
        yticks=range(0, 101, 20),
        ylabel="volume of the best known front (%)",
    )
    ax.set_title("16 designs of engineering, 2 to 9 costs", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper left")
    fig.savefig(IMAGE, dpi=140)


def known() -> None:
    """Check some fronts that have a formula."""
    # Two bowls: the best points are in the line between the two middles.
    a, b = np.full(4, -0.5), np.full(4, 0.5)
    front = ak.pareto(
        lambda x: [((x - a) ** 2).sum(), ((x - b) ** 2).sum()], [(-1, 1)] * 4, calls=2000, seed=0
    )
    exact = (2 - np.sqrt(front.costs[:, 0])) ** 2
    error = float(np.median(front.costs[:, 1] - exact))
    print(f"two bowls: {len(front)} points, {error:.1e} from the exact front")
    assert error < 0.02
    assert len(front) > 300
    # The can: the least metal for some room is with the height equal to the width.
    volume = np.linspace(100, 6000, 200)

    def can(radius: float, height: float) -> list[float]:
        return [2 * np.pi * radius * (radius + height), -np.pi * radius**2 * height]

    front = ak.pareto(can, {"radius": (1, 10), "height": (1, 30)}, calls=1000, seed=0)
    metal = 6 * np.pi * (volume / (2 * np.pi)) ** (2 / 3)
    ours = np.array([front.costs[-front.costs[:, 1] >= v, 0].min() for v in volume])
    print(f"the can: {len(front)} points, {100 * np.median(ours / metal - 1):.2f} % more metal")
    assert np.median(ours / metal) < 1.01


def main() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf8")) if RESULTS.exists() else {}
    for word, part in {"published": published, "coco": coco, "real": real}.items():
        if word in sys.argv:
            results[word] = part()
            RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
    if len(sys.argv) == 1:
        known()
    if "draw" in sys.argv:
        draw(results)


if __name__ == "__main__":
    main()
