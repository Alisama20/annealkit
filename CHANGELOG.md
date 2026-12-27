# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.7.0] - 2026-12-27

- `minimise` learns a model of the cost and of each limit if there are few calls, 100 or fewer for each variable. It is for slow simulators. `model` turns it on or off (#24).
- `pareto` finds the best compromises between two costs or more, with the same variables and limits as `minimise`. The answer is a `Front`, and it can choose some of its points (#25).
- Comparisons with few calls: the functions of COCO, and Optuna in 15 designs of engineering (#24).
- Comparisons with several costs: six programs of the archive of COCO in 55 functions, and pymoo and Optuna in 16 designs of engineering (#25).
- An example with a bar of a marimba that is in tune after 100 simulations, another one with 1277 bridges, and a new part of the notebook.
- A descent does not stop while it comes closer to the limits, so `minimise` is a little better in the functions of COCO with limits.
- If the cost of `minimise` returns a list, the error says to use `pareto`.
- With `workers` and the model, the answer also depends on the number of workers. With `model=False` it does not, as before.

## [0.6.0] - 2026-12-27

- `minimise` finds the best numbers, whole numbers and options for any Python function. It needs no first guess, no step and no derivatives (#20).
- `Log` is for a number that can change by many decades.
- The cost can return limits next to it, as numbers that must be zero or less, and the answer respects them exactly (#21).
- The cost does not need Numba, so it can be a simulator. `calls` says how many times it can be used, and `workers` how many at the same time (#22).
- Comparisons with programs of the archive of COCO in 102 functions, and with SciPy, pycma, pymoo and Optuna in 15 designs of engineering.
- An example with a bridge for bicycles, and a new part of the notebook with two fire stations and a lake.
- The README begins with the kinds of problems and which function to use for each one.

## [0.5.0] - 2026-12-27

- `walk` is another way to search, without a temperature: it goes to the best neighbour and never sees the same state twice. It is for problems where the best state is alone (#17).
- `Pulse` finds the pulses of radar and sonar with the smallest false echoes, all of them or only the near ones (#18).
- Comparisons with the best pulses that are known, from 3 to 50 signs and up to 101 with a mirror, and of `walk` with `anneal` in five problems.
- An example with a radar that looks for a bicycle behind a truck, and a new part of the notebook.
- `Moves` can have the list of all the moves, with `count` and `pick`.
- With more than one run, the first one does not make the other ones wait.

## [0.4.0] - 2026-12-26

- `Plates` cuts pieces from plates or from a roll with little waste. The pieces can turn or not, and it counts what the tool takes away (#14).
- With `saw=True` each cut goes from one side to the other, as in a panel saw or a guillotine (#15).
- Comparisons with the best known results of 21 rolls and of 500 problems of plates, and with rectpack.
- An example with the boards of some furniture, and a new part of the notebook.

## [0.3.0] - 2026-12-26

- `Workshop` finds which machine does each task and when, with the hour when everything is ready, or with fines for what is late (#10).
- `Experiments` finds the experiments that are far from each other, and each knob has a different value in each one (#11).
- Comparisons with the best known plans of 116 published workshops, and with a published table of 184 designs of experiments. 29 of the designs are better than the ones of the table, and they are in `benchmarks/designs.json`.
- The table of the README has the average of the runs, and not only the best one (#12).
- A class can say how large it has to be for a team, with `alone`.
- `equilibrium` gives an error if the moves of a problem do not have a way back.

## [0.2.0] - 2026-12-26

- `anneal` cools a team of copies, and the bad ones are replaced by the good ones. They share the steps, so it takes the same time. `team` chooses how many, and with `team=1` it is the annealing of 0.1.0.
- `Routes` finds the shortest routes of some vehicles with a capacity, and also with a maximum length for each route.
- Comparisons with the best known routes of 34 published problems.
- With the same seed the results are not the ones of 0.1.0.

## [0.1.0] - 2026-12-26

First version of the package.

- `Problem` has any problem of optimisation: a cost that you write as a Python function, a first state and the moves. `swap`, `insert`, `reverse`, `flip` and `choose` are ready. An infinite cost is a state that is not allowed.
- `anneal` finds the best state. It chooses the temperatures alone, and it does several runs at the same time.
- `Tour` is the travelling salesman, with points, with a table of distances or without borders.
- `equilibrium` measures the mean cost, the specific heat and the entropy at any temperature, with errors.
- `expected_length` calculates the mean length of a tour at any temperature without a simulation.
- Comparisons with the best known results of tours, jobs, factories and networks, with other packages, and with the length of the shortest tour of many places.
