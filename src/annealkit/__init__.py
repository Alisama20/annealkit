"""Optimisation: write what you want to minimise, and it finds the best answer."""

from annealkit._space import Log
from annealkit.annealing import Equilibrium, Found, Path, anneal, equilibrium, geometric
from annealkit.experiments import Experiments
from annealkit.fronts import Front, pareto
from annealkit.minimising import Best, minimise
from annealkit.plates import Cut, Plates
from annealkit.problem import Moves, Problem, choose, flip, insert, reverse, swap
from annealkit.pulse import Pulse
from annealkit.routes import Routes
from annealkit.theory import expected_length
from annealkit.tour import Tour
from annealkit.walking import walk
from annealkit.workshop import Task, Workshop

__version__ = "0.7.0"

__all__ = [
    "Best",
    "Cut",
    "Equilibrium",
    "Experiments",
    "Found",
    "Front",
    "Log",
    "Moves",
    "Path",
    "Plates",
    "Problem",
    "Pulse",
    "Routes",
    "Task",
    "Tour",
    "Workshop",
    "anneal",
    "choose",
    "equilibrium",
    "expected_length",
    "flip",
    "geometric",
    "insert",
    "minimise",
    "pareto",
    "reverse",
    "swap",
    "walk",
]
