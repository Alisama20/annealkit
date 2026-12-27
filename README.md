# annealkit

[![CI](https://github.com/Alisama20/annealkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/annealkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/annealkit)](https://pypi.org/project/annealkit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/annealkit/blob/main/examples/annealkit.ipynb)

**Optimisation in Python: write what you want to minimise, and it finds the best answer.**

The lightest bridge that does not break, the order of the jobs in a workshop, how to cut a plate, the shortest trip. They are the same question: there are too many options to try all of them, and only a computer has the patience. Write the cost as a function, say what it can change, and `annealkit` does the rest.

<img width="860" alt="Three bridges for bicycles. With one tube for each family of bars it weighs 940 kg, with a tube for each bar 793 kg, and if the program also chooses the shape 759 kg" src="docs/images/bridge.png">

A bridge of 24 metres with tubes of a catalogue. The program chooses the tube of each bar and the shape, and the steel cannot break or buckle. The script is [`examples/bridge.py`](examples/bridge.py).

| What you look for | Use |
|---|---|
| Numbers, whole numbers and options, with limits, for any function or simulator | [`ak.minimise`](#numbers-options-and-limits) |
| The same, if each call is slow and you can only do a hundred | [`ak.minimise`](#a-slow-simulator), with a model |
| The best compromises between several costs | [`ak.pareto`](#several-costs-at-the-same-time) |
| The best order, or who goes where, for any cost | [`ak.Problem`](#your-own-problem) |
| The shortest tour, or the routes of some vehicles | [`ak.Tour`](#the-shortest-tour), [`ak.Routes`](#vehicles-that-deliver-something) |
| The plan of a workshop | [`ak.Workshop`](#a-workshop-with-some-machines) |
| How to cut pieces from plates or rolls | [`ak.Plates`](#pieces-of-a-plate) |
| Which experiments to do | [`ak.Experiments`](#which-experiments-to-do) |
| A pulse of radar or sonar | [`ak.Pulse`](#a-pulse-of-radar) |

- **Nothing to adjust.** No first guess, no step, no temperature. You only choose how long to wait.
- **Fast functions and slow simulators.** With millions of calls it looks everywhere. With fifty it learns a model of your problem, and thinks before each call.
- **Compared with published results**: 157 test functions, 31 designs of engineering and ten kinds of problems with lists and orders. See the [tables](#accuracy).
- **The limits are exact.** A design that breaks a little is not an answer.
- **It helps you to trust the answer.** You see where each search ended, and it says if it tried all the options.
- **A problem is also a piece of matter.** Measure its specific heat and its entropy at any temperature, with errors that are true.

## Installation

```bash
pip install annealkit
```

## Numbers, options and limits

A tank for gas. Its plates are sold each 1/16 of an inch, and the radius and the length can be any number. Which is the cheapest one that is strong enough and has the volume that we need?

```python
import annealkit as ak
from math import pi


def tank(shell, head, radius, length):
    price = 0.6224 * shell * radius * length + 1.7781 * head * radius**2
    price += 3.1661 * shell**2 * length + 19.84 * shell**2 * radius
    volume = pi * radius**2 * length + 4 / 3 * pi * radius**3
    return price, [0.0193 * radius - shell, 0.00954 * radius - head, 1_296_000 - volume]


plates = [k / 16 for k in range(1, 100)]
best = ak.minimise(
    tank, {"shell": plates, "head": plates, "radius": (10, 200), "length": (10, 200)}, seed=0
)
best.cost  # 6059.71
best.values  # {'shell': 0.8125, 'head': 0.4375, 'radius': 42.098, 'length': 176.637}
best.limits  # the three are zero or less
```

It takes one second, and nobody can make a cheaper one [32].

**The variables** have a name, and the cost takes them by name. With a list of variables, and not a dictionary, the cost takes an array.

| Write | It is |
|---|---|
| `(low, high)` | a real number |
| `ak.Log(low, high)` | a real number that can change by many decades, as a current or a concentration |
| `range(low, high)` | a whole number |
| `[1, 2.5, 4, 8]` | a size of a catalogue. The numbers go up, so it knows which ones are similar |
| `["steel", "copper"]` | one of some options |

**The limits** go next to the cost, as numbers that must be zero or less. If a pipe has to be under 80 °C, return `temperature - 80`. Where there is no cost, return `np.inf`.

**Is it the best one?** Do it again with another `seed`. If the cost is the same, probably yes: with this tank, five seeds of five give 6059.71. If there are fewer options than calls, it tries all of them and `best.sure` is true.

It is a team of four methods that share the calls: a cloud of points that learns the shape of the valley, a crowd, descents with derivatives, and changes of one piece. See [how it works](docs/method.md#numbers-options-and-limits).

## A slow simulator

A bar of wood that is equally thick everywhere sounds bad: its overtones are 2.7 and 5.2 times the first tone. The makers of marimbas cut wood from under the middle until they are 4 and 10 times [46, 47]. But where, and how much? Each question is a simulation of the bar, and the answer comes after 100 of them:

<img width="860" alt="The bar with a cut under the middle. Its three tones are 1, 4 and 10 times the first one. With the model the median search has them within 2 cents after 33 simulations, and without it after 65" src="docs/images/marimba.png">

```python
def cut(length, **knots):
    error = cents(length, shape(**knots))  # the simulation: how far each tone is from the good one
    return wood(**knots), [*(error - 2), *(-error - 2)]


best = ak.minimise(cut, {"length": (0.25, 0.45), "middle": (0.005, 0.022), ...}, calls=100)
```

The three tones are right within 2 cents, that nobody can hear, and it takes away as little wood as possible. The script is [`examples/marimba.py`](examples/marimba.py).

- **You only say how many calls there are.** With 100 or fewer for each variable, and 20 variables or fewer, it learns a model of the cost and of each limit. The model says where the next call is worth more. See [how it works](docs/method.md#a-model-for-slow-costs). It needs some hundredths of a second to think, so `model=False` is better if your function is fast.
- **The cost can be anything.** It can read files, use other packages or start a program, because nothing is compiled.
- **Some calls at the same time**: `workers=8`. These are threads. If the slow part is Python itself, give `workers=pool.map`, where `pool` is a `ProcessPoolExecutor`.
- **Write a limit as a number that changes smoothly.** For an error between -2 and 2, `[error - 2, -error - 2]` is easier to learn than `abs(error) - 2`.

## Several costs at the same time

The lightest bridge is not the stiffest one. How many kilos does each millimetre cost? Return a list of costs, and `ak.pareto` finds the front: all the designs where one cost can only be lower if another one is higher. Then you choose.

<img width="860" alt="1277 bridges, from 778 kg that go down 39 mm to 3937 kg that go down 4 mm. The front is under five separate searches, and there is a drawing of three of the bridges" src="docs/images/compromises.png">

It is the bridge of the first figure, with the same variables. One search gives 1277 bridges. The red crosses are five searches with `minimise`, each one with its own limit of millimetres, and they are all a little heavier. But if you only want the lightest one, ask only for it: in the first figure it is 759 kg. The script is [`examples/compromises.py`](examples/compromises.py).

What does each size of the tank of above cost? Now the volume is not a limit but another cost, with a minus because more is better:

```python
def tank(shell, head, radius, length):
    price = 0.6224 * shell * radius * length + 1.7781 * head * radius**2
    price += 3.1661 * shell**2 * length + 19.84 * shell**2 * radius
    volume = pi * radius**2 * length + 4 / 3 * pi * radius**3
    return [price, -volume], [0.0193 * radius - shell, 0.00954 * radius - head]


front = ak.pareto(
    tank, {"shell": plates, "head": plates, "radius": (10, 60), "length": (10, 200)}, seed=0
)
len(front)  # some 1500 tanks, from the cheapest one to the largest one
front.costs  # the price and the volume of each one
front.values[0]  # the variables of the first one
front.some(5)  # only five of them, far from each other
front.values[front.middle]  # the one in the middle, if you do not know what to choose
```

There can be more than two costs, with the same variables and limits as in `minimise`. With few calls it also learns a model. See [how it works](docs/method.md#several-costs).

## The shortest tour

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

This one is an annealing. Nature has the same problem when a hot metal becomes a crystal, and it solves it by cooling slowly. `ak.anneal` does the same with an order or a list. [Numba](https://numba.pydata.org) compiles the cost, so it does millions of moves in a second, and some copies cool together, where the bad ones leave their place to the good ones.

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

## A workshop with some machines

Three bicycles go through the saw, a welder and the paint, in this order. There are two welders, and the old one is slower. Which machine does each task, and when?

```python
SAW, WELDER, OLD_WELDER, PAINT = range(4)
bicycles = [
    [(SAW, 3), [(WELDER, 6), (OLD_WELDER, 9)], (PAINT, 2)],  # the machine and the hours
    [(SAW, 2), [(WELDER, 5), (OLD_WELDER, 7)], (PAINT, 4)],
    [(SAW, 1), [(WELDER, 4), (OLD_WELDER, 6)], (PAINT, 3)],
]

found = ak.anneal(ak.Workshop(bicycles), seed=0)

found.cost  # 16.0, the hour when everything is ready
found.state[0]  # Task(job=2, step=0, machine=0, start=0.0, end=1.0)
```

If somebody waits for them, give the hour when each one is `due`. Then the cost is how late they are, and with `fines` an hour is not equally bad for all:

```python
ak.anneal(ak.Workshop(bicycles, due=[12, 10, 8], fines=[1, 5, 1]), seed=0).cost  # 15.0
```

<img width="860" alt="Two plans for eight bicycles and five machines. If the first one is what is due first, they are 17 hours late in total. With annealkit, 11 hours" src="docs/images/workshop.png">

## Pieces of a plate

You need the boards of two bookcases, a cupboard and a desk. How many plates of wood do you buy, and where do you cut?

```python
boards = [  # width, height and how many, in millimetres
    (300, 1800, 4),
    (300, 764, 10),
    (560, 900, 2),
    (560, 564, 2),
    (400, 360, 2),
    (180, 760, 4),
    (600, 1400, 1),
]
wood = ak.Plates(boards, size=(1220, 2440), cut=4, turn=False, saw=True)
found = ak.anneal(wood, seed=0)

found.cost  # 2.73, two plates and 73 % of another one
found.state[0]  # Cut(piece=2, plate=0, x=0.0, y=0.0, width=560.0, height=900.0)
```

<img width="860" alt="The same boards in two ways. In strips, from the tallest board to the lowest one, they need four plates, and the last one is almost empty. With annealkit, three" src="docs/images/furniture.png">

Here `cut` is what the saw turns into dust, and the boards do not `turn` because the wood has a grain. A panel `saw` cuts from one side to the other. With a laser or with scissors leave it out, and a cut can stop anywhere.

If `size` is only a width, it is a roll of cloth, paper or metal, and the cost is the length that you need.

## Which experiments to do

You want to know how a cake depends on the temperature and the time of the oven, and you can bake twelve. If you use a grid, you only try four temperatures. It is better to try twelve of each, and to have the experiments far from each other:

```python
oven = [(160, 215), (10, 65)]  # degrees and minutes
found = ak.anneal(ak.Experiments(oven, runs=12), seed=0)

found.state[:3]  # [[160, 45], [165, 20], [170, 60]]
```

<img width="860" alt="Twelve experiments in three ways. A grid has 4 temperatures, and the nearest experiment is at 15. At random with each value once there are 12 temperatures, but some are at 7. The ones of annealkit also have 12, and all are at 18 or more" src="docs/images/experiments.png">

It is also what you want for the first points of a slow simulation. With 20 of them, the error of the prediction between the points goes down from 32 % to 18 % in a function that is common in the tests, if you compare it with points at random. In a table that other people published [21], 29 of the 184 designs are now better: they are in [`benchmarks/designs.json`](benchmarks/designs.json).

## A pulse of radar

A radar sends a row of +1 and -1, and looks for it in what comes back. If the row is similar to itself some places later, a truck has false echoes around it, and they hide a bicycle. Which row has the smallest echoes?

```python
pulse = ak.Pulse(101, near=12)  # 101 signs, and only the first 12 echoes are important
found = ak.walk(pulse, runs=8, seed=0)

found.state  # the signs
found.cost  # 6.0, the sum of the squares of these echoes
```

<img width="860" alt="What a radar sees with three pulses of 101 signs. With random signs the bicycle is under the false echoes of the truck. With low echoes everywhere it is as high as them. With almost no echoes up to 18 metres, the bicycle is alone" src="docs/images/radar.png">

The echo of a truck is 101, and here the near ones are 0 or 1. The other ones are larger, so a post that is far is easier to see with the second pulse. The same rows are in sonar, in ultrasound of the body and in radios that look for each other.

Without `near` all the echoes count, and this is an open problem: nobody knows the best row for more than 66 signs [29]. It is also a famous model of a glass, although nothing in it is random [31].

<img width="560" alt="How many moves the search needs for the best pulse. From 20 to 50 signs it goes from a hundred thousand to some hundred millions, and to look at all the pulses it would be a thousand billions. The pulses with a mirror are easier, and the search needs the same moves as the best method published" src="docs/images/pulses.png">

`ak.walk` finds the best one of all the lengths from 3 to 50 signs. It needs about 1.4 times more moves for each sign, so for more than 35 signs give it more `steps`. With `mirror=True` it only looks at the rows where one half gives the other one. There it finds the best one of 101 signs, with the same number of moves as the best method that I know [30].

## Your own problem

A machine has 50 jobs. Each one takes some hours, has a day to be ready, and a fine for each hour of delay. In which order? Write the price of an order:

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

**Two ways to search.** `ak.walk` has no temperature. It looks at all the moves, does the best one, and never sees the same state twice. This is how many runs find the best state if both look at the same number of moves:

| | `ak.anneal` | `ak.walk` |
|---|---|---|
| 30 factories | 50 % | 9 % |
| Network of 800 points in two parts | 56 % | 0 % |
| Machines with 40 jobs | 43 % | 37 % |
| Pulse of 40 signs | 8 % | 47 % |
| Pulse of 59 signs, with a mirror | 11 % | 91 % |

In most problems the good states are near other good states, and the heat finds the way. A pulse is as a golf course: the hole is in a flat place and nothing says where. So begin with `anneal`, and try `walk` if each run ends with a different cost.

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

<img width="860" alt="A tour of 400 places at three temperatures. When it is hot the roads cross everywhere, and when it is cold it is the best tour. Below, the length and the specific heat at each temperature: the simulation and the theory are the same" src="docs/images/salesman.png">

It is the black line. Each place decides which two roads it uses from what the other ones need. It has no parameters, and it is right at any temperature except the last 5 % when it is very cold.

The heat says where the problem decides. In a tour the maximum is where the temperature is as large as the distance between neighbours. Above it any road is good. Below it, the tour is almost decided.

## The shortest tour of many places

The shortest tour of $N$ random places in a square is $\beta \sqrt{N A}$ long if there are many of them, where $A$ is the area. In 1959 they estimated $\beta$ = 0.749 [3], and many texts still have this number.

<img width="560" alt="The length of the shortest tour divided by the square root of the number of places. In maps without borders it is 0.713 from 15 places. In a square with borders it goes down from 0.81 with 50 places to 0.745 with 400, and the old estimate is there" src="docs/images/limit.png">

`annealkit` finds **0.7127 ± 0.0005** with 1000 small maps, and the value of today is 0.7124 [4, 5]. With borders the tour is longer. For 400 places it is close to 0.749, so with a map like that it is easy to believe the old number.

## Accuracy

### Numbers

[COCO](https://coco-platform.org) [33, 34] has functions that are difficult for different reasons, and an archive with the results of many programs. For each function there are 51 targets, from far away to 0.00000001 over the best cost. The figure says how many of them each program reaches, with 10 variables:

<img width="860" alt="Targets that each program reaches, from 10 to 10 000 calls for each variable. With real numbers annealkit is between the other ones that are good, and HCMA is the best one. With real and whole numbers annealkit is the best one almost always, and with a model it reaches twice the targets of the others with few calls. With limits COBYLA is a little better" src="docs/images/coco.png">

- **With real numbers** it goes with the good ones, but the best one is HCMA, that makes a model of the cost. With 300 calls for each variable it reaches 20 % more of the targets.
- **With real and whole numbers** it is the best one of the six, or at most 2 % behind.
- **With only 100 calls for each variable** it learns a model, and that is the dotted line. With real and whole numbers it reaches at least twice the targets of any of the other ones until 30 calls, and almost twice at 100. With real numbers it is similar to SLSQP with lq-CMA-ES, that also has a model.
- **With limits** the best one of the others is COBYLA, that begins again many times. With 5 and 10 variables it is ahead, by 14 % at most with 30 calls and by 6 % at most from 100. At the end they are equal, and with 20 variables `annealkit` is a little better.

And 15 designs of engineering that people use to compare programs [32, 35, 36, 37]: beams, springs, gears, a tank, a clutch. This is how many searches find the best known design, with 20 000 calls, that are about one second:

| | annealkit | [pycma](https://github.com/CMA-ES/pycma) | [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html) | [pymoo](https://github.com/anyoptimization/pymoo) |
|---|---|---|---|---|
| 8 designs with real numbers | **100 %** | 94 % | 88 % | 17 % |
| 7 designs with whole numbers or a catalogue | **89 %** | 73 % | 64 % | 55 % |

The other packages have the options that they recommend for this, and somebody who adjusts them for each design can do it better. The scripts are [`benchmarks/coco.py`](benchmarks/coco.py) and [`benchmarks/engineering.py`](benchmarks/engineering.py).

### Few calls

The same 15 designs, but now each search has only 50 or 100 calls. The other program is [Optuna](https://github.com/optuna/optuna), that is made for this, with its two models. In how many designs is the median of nine searches better?

| | 50 calls | 100 calls | One search of 100 calls |
|---|---|---|---|
| annealkit, or Optuna with TPE | **15** - 0 | **15** - 0 | 1 s, or 0.2 s |
| annealkit, or Optuna with a Gaussian process | **11** - 2 | **10** - 2 | 1 s, or 80 s |

In the other designs both find the same. The Gaussian process is better in the tank: after 100 calls it costs 6091 with it, 6773 with `annealkit`, and the best one 6060. With 100 calls it is also better in a truss with bars of a catalogue.

### Several costs

COCO also has 55 functions with two costs [43], and there each program tries to cover the front. And R. Tanabe and H. Ishibuchi have 16 designs with 2 to 9 costs [44]: beams, a car in a crash, the injector of a rocket. For them the figure says how much of the best known front each program covers.

<img width="860" alt="Left and middle: targets of COCO that each program reaches with 5 and 10 variables. annealkit is the best one until 200 calls for each variable, and then HMO-CMA-ES is similar or better. Right: in the 16 designs annealkit covers 90, 95 and 97 % of the front with 200, 2000 and 10 000 calls, and the other ones from 74 to 96 %" src="docs/images/fronts.png">

- **In the functions of COCO** it is the best one of the seven until 100 calls for each variable. Later HMO-CMA-ES [45] is as good with 5 variables, and better with 10.
- **In the designs** it is the best one with 200 and 2000 calls. With 10 000 calls the four programs are almost equal, and in the design with nine costs AGE-MOEA2 is better.

The other results of COCO are the ones that their authors published, and the ones of the designs are from [pymoo](https://github.com/anyoptimization/pymoo) and Optuna. The script is [`benchmarks/fronts.py`](benchmarks/fronts.py).

### Lists and orders

Each row is a script in [`benchmarks/`](benchmarks), and CI runs all of them. The numbers say how much worse the result is than the best known one, for one run and for the best of some runs.

| | One run, on average | Best run | Best known result |
|---|---|---|---|
| Tours of 52 and 100 places | 0 % | the same, of 16 | the shortest one [6] |
| Tours of 150 and 280 places | 0.3 % and 0.01 % | the same, of 16 | the shortest one [6] |
| Tour of 442 places | 0.5 % | 0.1 %, of 16 | the shortest one [6] |
| 27 problems of vehicles with 31 to 79 places | 0.3 % | the same in 21, of 16 | the shortest ones [14] |
| 7 problems of vehicles with 50 to 199 places | 0.8 % | the same in 3, and 0.1 to 2 % in the others, of 16 | [15] |
| 125 machines with 40 jobs | | the same in 122, of 8 | [7] |
| 80 workshops of 15 × 15 to 100 × 20 | 0.1 to 3.6 % | 0 to 3.1 %, of 4 | [16, 17] |
| 10 workshops where some machines can do a task | 1.9 % | the same in 6, of 16 | [17, 18] |
| 22 workshops with fines | 3.9 % | the same in 18, of 16 | [19] |
| 21 rolls, with 16 to 197 pieces | 1.4 % | 0.9 %, of 8 | 0.8 % [24] over the length without waste [23] |
| The same, if the pieces can turn | 1.1 % | 0.7 %, of 8 | 0.6 % [25] over the same length |
| Plates for 500 orders of 20 to 100 pieces [22, 26, 27] | 0.6 % | 0.5 %, of 8 | 7233 plates in total [28] |
| The same with a saw | 1.2 % | 0.8 %, of 8 | 7233 plates in total [28] |
| 48 pulses of 3 to 50 signs | | the same, of 32 | the best ones [29] |
| 9 pulses with a mirror, of 61 to 101 signs | | the same, of 32 | the best ones [29] |
| 184 designs of experiments | | better in 29, the same in 114, and at most 1.2 % worse in 41 | [21] |
| 30 factories, `nug30` | 0.2 % | the same, of 32 | the best one [8] |
| Network of 800 points in two parts, `G1` | 0.1 % | the same, of 16 | [9] |

And what it measures at a temperature:

| | annealkit | Compared with |
|---|---|---|
| Mean, heat and entropy of small problems | the same | all the states, one by one |
| Shortest tour of many places | 0.7127 ± 0.0005 | 0.7124 [4], 0.7120 ± 0.0002 [5] |

The best run depends on luck, so look at the average if you compare two programs. In the 80 workshops, a run of 4 seconds in the small ones and 3 minutes in the largest ones is closer to the best plan than a neural network that was trained for this [20]:

| Jobs × machines | 15 × 15 | 20 × 15 | 20 × 20 | 30 × 15 | 30 × 20 | 50 × 15 | 50 × 20 | 100 × 20 |
|---|---|---|---|---|---|---|---|---|
| annealkit, one run | 1.6 % | 2.6 % | 2.4 % | 2.2 % | 3.6 % | 0.4 % | 0.5 % | 0.1 % |
| Neural network [20] | 6.2 % | 8.3 % | 9.0 % | 9.0 % | 12.6 % | 4.6 % | 6.5 % | 3.0 % |
| CP-SAT, up to one hour [20] | 0.1 % | 0.2 % | 0.7 % | 2.1 % | 2.8 % | 0.0 % | 2.8 % | 3.9 % |

The simplest annealing turns around a piece between any two places. With 400 places and 7 million steps its tours are 4 % longer than the best one, and the ones of `annealkit` 1 %. The difference is to join places that are near, and to move also small pieces. See [how it works](docs/method.md).

## Other libraries

For numbers, the table is [above](#numbers). For tours, this is how much longer than the shortest tour, with the algorithms of the examples of each package. If somebody adjusts their options for each problem, they can do it better. The script is [`benchmarks/other_libraries.py`](benchmarks/other_libraries.py).

| | `berlin52` | `kroA100` | `a280` |
|---|---|---|---|
| [simanneal](https://github.com/perrygeo/simanneal) | 9.1 % | 38.7 % | 125 % |
| [scikit-opt](https://github.com/guofei9987/scikit-opt) | 3.4 % | 9.3 % | 151 % |
| [python-tsp](https://github.com/fillipe-gsm/python-tsp) | 7.7 % | 5.2 % | 13.6 % |
| **annealkit**, one run | 0.0 % | 0.0 % | 0.1 %, 1 s |
| LKH, with [elkai](https://github.com/fikisipi/elkai) | 0.0 % | 0.0 % | 0.0 %, 3 s |

- If you only want a tour, use LKH: it is made for that, and with thousands of places it is better than this package.
- If you only want routes of vehicles, use [PyVRP](https://github.com/PyVRP/PyVRP), that is also made for that.
- If your problem has many rules or you need a proof, use CP-SAT, that is in [OR-Tools](https://github.com/google/or-tools). For a workshop with less than 20 jobs, it finds the best plan and it proves it.
- If you only cut plates, [PackingSolver](https://github.com/fontanf/packingsolver) is made for that. If you want an answer in milliseconds, use [rectpack](https://github.com/secnot/rectpack): for the 500 orders of above it needs 7380 plates, or 7875 with a saw, and `annealkit` 7267 and 7293.
- If you want experiments in a second, [`scipy.stats.qmc`](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html) has good ones: with 60 or 80 of them they predict as well as the ones of this package.
- If your cost is smooth and has only one valley, [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/optimize.html) finds the bottom with the fewest calls. `ak.minimise` begins with it.
- If you adjust a neural network with many computers, [Optuna](https://github.com/optuna/optuna) keeps all the results in a database and shows them in a page. This package has nothing like that.
- If all your formulas are linear or convex, a solver as [HiGHS](https://github.com/ERGO-Code/HiGHS) gives the best answer with a proof, also with thousands of variables.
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
16. É. Taillard, *Benchmarks for basic scheduling problems*, European Journal of Operational Research 64, 278 (1993). [doi:10.1016/0377-2217(93)90182-M](https://doi.org/10.1016/0377-2217(93)90182-M)
17. ScheduleOpt, *Benchmarks*, with the best plans that are known today. [github.com/ScheduleOpt/benchmarks](https://github.com/ScheduleOpt/benchmarks)
18. P. Brandimarte, *Routing and scheduling in a flexible job shop by tabu search*, Annals of Operations Research 41, 157 (1993). [doi:10.1007/BF02023073](https://doi.org/10.1007/BF02023073)
19. K. Bülbül, *A hybrid shifting bottleneck-tabu search heuristic for the job shop total weighted tardiness problem*, Computers & Operations Research 38, 967 (2011). [doi:10.1016/j.cor.2010.09.015](https://doi.org/10.1016/j.cor.2010.09.015)
20. C. Zhang and others, *Deep reinforcement learning guided improvement heuristic for job shop scheduling*, International Conference on Learning Representations (2024). [arXiv:2211.10936](https://arxiv.org/abs/2211.10936)
21. P. Bergé, K. Le Guiban, A. Rimmel and J. Tomasik, *On simulated annealing dedicated to maximin Latin hypercube designs* (2016). [arXiv:1608.07225](https://arxiv.org/abs/1608.07225)
22. M. Iori, V. L. de Lima, S. Martello and M. Monaci, *2DPackLib: a two-dimensional cutting and packing library*, Optimization Letters 16, 471 (2022). [doi:10.1007/s11590-021-01808-y](https://doi.org/10.1007/s11590-021-01808-y)
23. E. Hopper and B. C. H. Turton, *An empirical investigation of meta-heuristic and heuristic algorithms for a 2D packing problem*, European Journal of Operational Research 128, 34 (2001). [doi:10.1016/S0377-2217(99)00357-4](https://doi.org/10.1016/S0377-2217(99)00357-4)
24. R. Alvarez-Valdes, F. Parreño and J. M. Tamarit, *Reactive GRASP for the strip-packing problem*, Computers & Operations Research 35, 1065 (2008). [doi:10.1016/j.cor.2006.07.004](https://doi.org/10.1016/j.cor.2006.07.004)
25. A. Bortfeldt, *A genetic algorithm for the two-dimensional strip packing problem with rectangular pieces*, European Journal of Operational Research 172, 814 (2006). [doi:10.1016/j.ejor.2004.11.016](https://doi.org/10.1016/j.ejor.2004.11.016)
26. J. O. Berkey and P. Y. Wang, *Two-dimensional finite bin-packing algorithms*, Journal of the Operational Research Society 38, 423 (1987). [doi:10.1057/jors.1987.70](https://doi.org/10.1057/jors.1987.70)
27. S. Martello and D. Vigo, *Exact solution of the two-dimensional finite bin packing problem*, Management Science 44, 388 (1998). [doi:10.1287/mnsc.44.3.388](https://doi.org/10.1287/mnsc.44.3.388)
28. J. Gardeyn and T. Wauters, *A goal-driven ruin and recreate heuristic for the 2D variable-sized bin packing problem with guillotine constraints*, European Journal of Operational Research 301, 432 (2022). [doi:10.1016/j.ejor.2021.11.031](https://doi.org/10.1016/j.ejor.2021.11.031), [arXiv:2508.19306](https://arxiv.org/abs/2508.19306)
29. T. Packebusch and S. Mertens, *Low autocorrelation binary sequences*, Journal of Physics A 49, 165001 (2016). [doi:10.1088/1751-8113/49/16/165001](https://doi.org/10.1088/1751-8113/49/16/165001), [arXiv:1512.02475](https://arxiv.org/abs/1512.02475)
30. B. Bošković, F. Brglez and J. Brest, *Low-autocorrelation binary sequences: on improved merit factors and runtime predictions to achieve them*, Applied Soft Computing 56, 262 (2017). [doi:10.1016/j.asoc.2017.02.024](https://doi.org/10.1016/j.asoc.2017.02.024), [arXiv:1406.5301](https://arxiv.org/abs/1406.5301)
31. J. Bernasconi, *Low autocorrelation binary sequences: statistical mechanics and configuration space analysis*, Journal de Physique 48, 559 (1987). [doi:10.1051/jphys:01987004804055900](https://doi.org/10.1051/jphys:01987004804055900)
32. X.-S. Yang, C. Huyck, M. Karamanoglu and N. Khan, *True global optimality of the pressure vessel design problem: a benchmark for bio-inspired optimisation algorithms*, International Journal of Bio-Inspired Computation 5, 329 (2013). [arXiv:1403.7793](https://arxiv.org/abs/1403.7793)
33. N. Hansen, A. Auger, R. Ros, O. Mersmann, T. Tušar and D. Brockhoff, *COCO: a platform for comparing continuous optimizers in a black-box setting*, Optimization Methods and Software 36, 114 (2021). [doi:10.1080/10556788.2020.1808977](https://doi.org/10.1080/10556788.2020.1808977)
34. T. Tušar, D. Brockhoff and N. Hansen, *Mixed-integer benchmark problems for single- and bi-objective optimization*, Genetic and Evolutionary Computation Conference, 718 (2019). [doi:10.1145/3321707.3321868](https://doi.org/10.1145/3321707.3321868)
35. A. H. Gandomi, X.-S. Yang and A. H. Alavi, *Cuckoo search algorithm: a metaheuristic approach to solve structural optimization problems*, Engineering with Computers 29, 17 (2013). [doi:10.1007/s00366-011-0241-y](https://doi.org/10.1007/s00366-011-0241-y)
36. A. Kumar and others, *A test-suite of non-convex constrained optimization problems from the real-world and some baseline results*, Swarm and Evolutionary Computation 56, 100693 (2020). [doi:10.1016/j.swevo.2020.100693](https://doi.org/10.1016/j.swevo.2020.100693)
37. M. Sonmez, *Discrete optimum design of truss structures using artificial bee colony algorithm*, Structural and Multidisciplinary Optimization 43, 85 (2011). [doi:10.1007/s00158-010-0551-5](https://doi.org/10.1007/s00158-010-0551-5)
38. N. Hansen, *The CMA evolution strategy: a tutorial* (2016). [arXiv:1604.00772](https://arxiv.org/abs/1604.00772)
39. R. Tanabe and A. S. Fukunaga, *Improving the search performance of SHADE using linear population size reduction*, IEEE Congress on Evolutionary Computation, 1658 (2014). [doi:10.1109/CEC.2014.6900380](https://doi.org/10.1109/CEC.2014.6900380)
40. H.-M. Gutmann, *A radial basis function method for global optimization*, Journal of Global Optimization 19, 201 (2001). [doi:10.1023/A:1011255519438](https://doi.org/10.1023/A:1011255519438)
41. R. G. Regis, *Constrained optimization by radial basis function interpolation for high-dimensional expensive black-box problems with infeasible initial points*, Engineering Optimization 46, 218 (2014). [doi:10.1080/0305215X.2013.765000](https://doi.org/10.1080/0305215X.2013.765000)
42. C. Igel, N. Hansen and S. Roth, *Covariance matrix adaptation for multi-objective optimization*, Evolutionary Computation 15, 1 (2007). [doi:10.1162/evco.2007.15.1.1](https://doi.org/10.1162/evco.2007.15.1.1)
43. D. Brockhoff, A. Auger, N. Hansen and T. Tušar, *Using well-understood single-objective functions in multiobjective black-box optimization test suites*, Evolutionary Computation 30, 165 (2022). [doi:10.1162/evco_a_00298](https://doi.org/10.1162/evco_a_00298)
44. R. Tanabe and H. Ishibuchi, *An easy-to-use real-world multi-objective optimization problem suite*, Applied Soft Computing 89, 106078 (2020). [doi:10.1016/j.asoc.2020.106078](https://doi.org/10.1016/j.asoc.2020.106078)
45. I. Loshchilov and T. Glasmachers, *Anytime bi-objective optimization with a hybrid multi-objective CMA-ES (HMO-CMA-ES)*, Genetic and Evolutionary Computation Conference, 1169 (2016). [doi:10.1145/2908961.2931698](https://doi.org/10.1145/2908961.2931698)
46. F. Orduña-Bustamante, *Nonuniform beams with harmonically related overtones for use in percussion instruments*, The Journal of the Acoustical Society of America 90, 2935 (1991). [doi:10.1121/1.401768](https://doi.org/10.1121/1.401768)
47. J. Petrolito and K. A. Legge, *Optimal undercuts for the tuning of percussive beams*, The Journal of the Acoustical Society of America 102, 2432 (1997). [doi:10.1121/1.419625](https://doi.org/10.1121/1.419625)

The annealing is the one of Kirkpatrick, Gelatt and Vecchi [10], and Bonomi and Lutton [11] were the first to join only near places in a tour. The walk that never goes back is the one of Bošković, Brglez and Brest [30]. In `minimise` the cloud is the one of Hansen [38] and the crowd the one of Tanabe and Fukunaga [39]. The model with cubes of the distances is the one of Gutmann [40] and Regis [41], and in `pareto` each point has its own steps as in the method of Igel, Hansen and Roth [42]. [`docs/method.md`](docs/method.md#numbers-options-and-limits) has the rest.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Author

**A. S. Amari Rabah**

The idea comes from a project proposed in *Physics of Complex Systems* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
