# annealkit

[![CI](https://github.com/Alisama20/annealkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/annealkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/annealkit)](https://pypi.org/project/annealkit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/annealkit/blob/main/examples/annealkit.ipynb)

**Optimisation in Python: write what you want to minimise, and it finds the best state.**

In which order to do the jobs, who sits at each table, where to put each machine, the shortest trip: there are too many options to try all of them. Nature has the same problem when a hot metal becomes a crystal, and it solves it by cooling slowly. `annealkit` does the same with your problem.

<img width="860" alt="A tour of 400 places at three temperatures. When it is hot the roads cross everywhere, and when it is cold it is the best tour. Below, the length and the specific heat at each temperature: the simulation and the theory are the same" src="docs/images/salesman.png">

- **Any problem.** You write the cost as a Python function. [Numba](https://numba.pydata.org) compiles it, so it does millions of moves in a second.
- **Nothing to adjust.** It finds the temperatures of your problem. You only choose how long to wait.
- **A team, and not only one.** Some copies cool together, and the bad ones leave their place to the good ones. With the same steps it is closer to the best state.
- **The best known results.** In published problems of five kinds: tours, vehicles, jobs, factories and networks. See the [table](#accuracy).
- **A problem is also a piece of matter.** Measure its specific heat and its entropy at any temperature, with errors that are true.
- **A theory without simulation.** For a tour, `expected_length` gives the mean length at any temperature, and it has no parameters.

## Installation

```bash
pip install annealkit
```

## Quick start

The shortest way to visit 100 places and go back home:

```python
import numpy as np
import annealkit as ak

places = np.random.default_rng(0).random((100, 2))
found = ak.anneal(ak.Tour(places), runs=8, seed=0)

found.state  # the places, in the order of the tour
found.cost  # 7.872, its length
found.costs  # the length of each one of the 8 runs
```

The first time it takes some seconds, because it compiles the functions. Then this takes half a second.

If you have a table with times or prices, and not points, use `ak.Tour(distances=table)`.

## Vehicles that deliver something

Four vans leave from a depot with 30 boxes each. Which places does each one visit, and in which order?

```python
rng = np.random.default_rng(4)
places = rng.random((25, 2))  # the first one is the depot
boxes = rng.integers(1, 9, 24)  # what each one of the others needs

vans = ak.Routes(places, load=boxes, capacity=30, vehicles=4)
found = ak.anneal(vans, runs=8, seed=0)

found.state  # the places of each van, in order
found.cost  # 6.06, the length of all of them
```

<img width="860" alt="The routes of four vans from a depot to 24 places. If each one goes always to the nearest place, they cross everywhere and do 9.80 km. The best ones do 6.06 km" src="docs/images/routes.png">

A route can also have a maximum length, with `longest`. And with `distances` you can give a table of times, that can be different in each direction.

## Your own problem

A workshop has 50 jobs. Each one takes some hours, has a day to be ready, and a fine for each hour of delay. In which order? Write the price of an order:

```python
def price(order, hours, due, fine):
    now = total = 0.0
    for job in order:
        now += hours[job]
        total += fine[job] * max(0.0, now - due[job])
    return total


rng = np.random.default_rng(0)
hours = rng.integers(1, 20, 50).astype(float)
due = rng.uniform(0.2, 0.9, 50) * hours.sum()
fine = rng.integers(1, 10, 50).astype(float)

jobs = ak.Problem(price, start=np.arange(50), moves=ak.insert, data=(hours, due, fine))
found = ak.anneal(jobs, runs=8, seed=0)
found.cost  # 785.5 euros
```

The usual rule is to do first what is due first, and it costs 4840 euros.

`moves` says how to go from one state to another:

| Moves | The state is | One move |
|---|---|---|
| `ak.swap` | a list in some order | two items change their places |
| `ak.insert` | a list in some order | one item goes to another place |
| `ak.reverse` | a list in some order | a piece turns around |
| `ak.flip` | a list of 0 and 1 | one item changes |
| `ak.choose(n)` | a list of numbers from 0 to n - 1 | one item changes |
| `ak.Moves(propose, apply)` | any array | what you want |

Another one: [who sits at each table](examples/dinner.py) in a dinner where some guests should not meet.

**Rules that nobody can break.** Return `np.inf` if a state is not allowed, and it never goes there. The first state has to be allowed.

**What can be in the function.** Numba compiles it, so use numbers, arrays and loops, and not dictionaries or other packages. Give the arrays in `data`.

**Make it faster.** By default it calculates the whole cost in each step. If you also write how much the cost changes with one move, it is much faster:

```python
def cut(side, links):
    """Links between the two parts of a network, with a minus sign: we want many."""
    total = 0.0
    for a, b in links:
        total -= side[a] != side[b]
    return total


def cut_change(side, move, links):
    total = 0.0
    for a, b in links:
        if move[0] in (a, b):
            total += 1.0 if side[a] != side[b] else -1.0
    return total


links = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2]])
network = ak.Problem(cut, np.zeros(5, int), ak.flip, change=cut_change, data=(links,))
ak.anneal(network, seed=0).cost  # -5.0: only one of the six links is inside a part
```

## Is it the best one?

An annealing does not give a proof. But it is easy to be suspicious: do several `runs`, that use all the cores of your computer. If many of them end with the same cost, it is probably the best one. If all are different, use more `steps`.

## A team of copies

One annealing can stop in a state that is good but not the best one. The usual answer is to repeat it. Here the copies help each other: they cool at the same time, and at each temperature the ones with a high cost are replaced by copies of the ones with a low cost [12, 13]. They share the steps, so it takes the same time.

This is how much longer than the best known state is the mean of the runs, with 20 000 steps for each item:

| Copies | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| Tours of 100 places | 0.43 % | 0.23 % | 0.11 % | 0.10 % |
| Tours of 200 places | 0.76 % | 0.50 % | 0.36 % | 0.31 % |
| 30 factories | 0.37 % | 0.26 % | 0.20 % | 0.17 % |
| Spin glass of 6 × 6 × 6 | 0.59 % | 0.38 % | 0.18 % | 0.14 % |
| Tours of 1000 places | 0.37 % | 0.47 % | 0.77 % | 1.17 % |

A large problem needs all the steps for only one copy. So `anneal` chooses how many from the size and the steps, and you can change it with `team`. The script is [`benchmarks/team.py`](benchmarks/team.py).

## The temperature of a problem

At a temperature $T$ a problem visits each state with a probability proportional to $e^{-\mathrm{cost}/T}$, as a piece of matter does. `equilibrium` measures it:

```python
tour = ak.Tour(np.random.default_rng(1).random((400, 2)))
real = ak.equilibrium(tour, [0.5, 0.05, 0.02], seed=0)

real.cost  # [167.6   39.1   20.1 ], the mean length
real.cost_error  # [  0.1    0.1    0.1 ]
real.heat / 400  # [  0.21   1.65   1.47], the specific heat of each place
real.entropy  # how many states it still visits, as a logarithm
```

And for tours there is a theory [1, 2], so the simulation is not necessary:

```python
ak.expected_length(tour, [0.5, 0.05, 0.02])  # [167.6   38.3   19.3 ]
```

It is the black line of the figure. Each place decides which two roads it uses from what the other ones need. It has no parameters, and it is right at any temperature except the last 5 % when it is very cold.

The heat says where the problem decides. In a tour the maximum is where the temperature is as large as the distance between neighbours. Above it any road is good. Below it, the tour is almost decided.

## The shortest tour of many places

The shortest tour of $N$ random places in a square is $\beta \sqrt{N A}$ long if there are many of them, where $A$ is the area. In 1959 they estimated $\beta$ = 0.749 [3], and many texts still have this number.

<img width="560" alt="The length of the shortest tour divided by the square root of the number of places. In maps without borders it is 0.713 from 15 places. In a square with borders it goes down from 0.81 with 50 places to 0.745 with 400, and the old estimate is there" src="docs/images/limit.png">

`annealkit` finds **0.7127 ± 0.0005** with 1000 small maps, and the value of today is 0.7124 [4, 5]. With borders the tour is longer. For 400 places it is close to 0.749, so with a map like that it is easy to believe the old number.

## Accuracy

Each row is a script in [`benchmarks/`](benchmarks), and CI runs all of them.

| | annealkit | Compared with |
|---|---|---|
| Tours of 52, 100, 150 and 280 places | the best one | the shortest one [6] |
| Tour of 442 places | 50 827 | 50 778, the shortest one [6] |
| 27 problems of vehicles with 31 to 79 places | the best one in 21 | the best ones [14] |
| 7 problems of vehicles with 50 to 199 places | the best one in 3, and the others 0.1 to 2 % longer | the best known ones [15] |
| 125 workshops with 40 jobs | the best one in 122 | the best known ones [7] |
| 30 factories, `nug30` | 6124 | 6124, the best one [8] |
| Network of 800 points in two parts, `G1` | 11 624 links | 11 624, the best known one [9] |
| Mean, heat and entropy of small problems | the same | all the states, one by one |
| Shortest tour of many places | 0.7127 ± 0.0005 | 0.7124 [4], 0.7120 ± 0.0002 [5] |

The tours are the best of 16 runs. One run alone is 0.3 % longer in `ch150`, and 0.5 % longer in the one of 442 places.

The simplest annealing turns around a piece between any two places. With 400 places and 7 million steps its tours are 4 % longer than the best one, and the ones of `annealkit` 1 %. The difference is to join places that are near, and to move also small pieces. See [how it works](docs/method.md).

## Other libraries

How much longer than the shortest tour, with the algorithms of the examples of each package. If somebody adjusts their options for each problem, they can do it better. The script is [`benchmarks/other_libraries.py`](benchmarks/other_libraries.py).

| | `berlin52` | `kroA100` | `a280` |
|---|---|---|---|
| [simanneal](https://github.com/perrygeo/simanneal) | 9.1 % | 38.7 % | 125 % |
| [scikit-opt](https://github.com/guofei9987/scikit-opt) | 3.4 % | 9.3 % | 151 % |
| [python-tsp](https://github.com/fillipe-gsm/python-tsp) | 7.7 % | 5.2 % | 13.6 % |
| **annealkit**, one run | 0.0 % | 0.0 % | 0.1 %, 1 s |
| LKH, with [elkai](https://github.com/fikisipi/elkai) | 0.0 % | 0.0 % | 0.0 %, 3 s |

- If you only want a tour, use LKH: it is made for that, and with thousands of places it is better than this package.
- If you only want routes of vehicles, use [PyVRP](https://github.com/PyVRP/PyVRP), that is also made for that.
- If your problem has many rules and you need a proof, [OR-Tools](https://github.com/google/or-tools) is a good option.
- If your cost is a smooth function of a few numbers, use [`scipy.optimize`](https://docs.scipy.org/doc/scipy/reference/optimize.html).
- `annealkit` is for the rest: a cost that you can write, and nobody has a program for it.

## References

1. W. Krauth and M. Mézard, *The cavity method and the travelling-salesman problem*, Europhysics Letters 8, 213 (1989). [doi:10.1209/0295-5075/8/3/002](https://doi.org/10.1209/0295-5075/8/3/002)
2. D. S. Dean, D. Lancaster and S. N. Majumdar, *Statistical mechanics of combinatorial optimization problems with site disorder*, Physical Review E 72, 026125 (2005). [doi:10.1103/PhysRevE.72.026125](https://doi.org/10.1103/PhysRevE.72.026125)
3. J. Beardwood, J. H. Halton and J. M. Hammersley, *The shortest path through many points*, Mathematical Proceedings of the Cambridge Philosophical Society 55, 299 (1959). [doi:10.1017/S0305004100034095](https://doi.org/10.1017/S0305004100034095)
4. D. S. Johnson, L. A. McGeoch and E. E. Rothberg, *Asymptotic experimental analysis for the Held-Karp traveling salesman bound*, Proceedings of the 7th ACM-SIAM Symposium on Discrete Algorithms, 341 (1996).
5. A. G. Percus and O. C. Martin, *Finite size and dimensional dependence in the Euclidean traveling salesman problem*, Physical Review Letters 76, 1188 (1996). [doi:10.1103/PhysRevLett.76.1188](https://doi.org/10.1103/PhysRevLett.76.1188)
6. G. Reinelt, *TSPLIB: a traveling salesman problem library*, ORSA Journal on Computing 3, 376 (1991). [doi:10.1287/ijoc.3.4.376](https://doi.org/10.1287/ijoc.3.4.376)
7. J. E. Beasley, *OR-Library: distributing test problems by electronic mail*, Journal of the Operational Research Society 41, 1069 (1990). [doi:10.1057/jors.1990.166](https://doi.org/10.1057/jors.1990.166)
8. R. E. Burkard, S. E. Karisch and F. Rendl, *QAPLIB: a quadratic assignment problem library*, Journal of Global Optimization 10, 391 (1997). [doi:10.1023/A:1008293323270](https://doi.org/10.1023/A:1008293323270)
9. Y. Ye, *The G-set of graphs*, Stanford University. [web.stanford.edu/~yyye/yyye/Gset](https://web.stanford.edu/~yyye/yyye/Gset/)
10. S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, *Optimization by simulated annealing*, Science 220, 671 (1983). [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
11. E. Bonomi and J.-L. Lutton, *The N-city travelling salesman problem: statistical mechanics and the Metropolis algorithm*, SIAM Review 26, 551 (1984). [doi:10.1137/1026105](https://doi.org/10.1137/1026105)
12. K. Hukushima and Y. Iba, *Population annealing and its application to a spin glass*, AIP Conference Proceedings 690, 200 (2003). [doi:10.1063/1.1632130](https://doi.org/10.1063/1.1632130)
13. W. Wang, J. Machta and H. G. Katzgraber, *Comparing Monte Carlo methods for finding ground states of Ising spin glasses: population annealing, simulated annealing, and parallel tempering*, Physical Review E 92, 013303 (2015). [doi:10.1103/PhysRevE.92.013303](https://doi.org/10.1103/PhysRevE.92.013303)
14. P. Augerat and others, *Computational results with a branch and cut code for the capacitated vehicle routing problem*, Université Joseph Fourier, Grenoble (1995). The files are the ones of [CVRPLIB](http://vrp.atd-lab.inf.puc-rio.br).
15. N. Christofides, A. Mingozzi and P. Toth, *The vehicle routing problem*, in *Combinatorial Optimization*, Wiley, 315 (1979).

The annealing is the one of Kirkpatrick, Gelatt and Vecchi [10], and Bonomi and Lutton [11] were the first to join only near places in a tour.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Author

**A. S. Amari Rabah**

The idea comes from a project proposed in *Physics of Complex Systems* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
