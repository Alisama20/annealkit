# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-25

First version of the package.

- `Problem` has any problem of optimisation: a cost that you write as a Python function, a first state and the moves. `swap`, `insert`, `reverse`, `flip` and `choose` are ready. An infinite cost is a state that is not allowed.
- `anneal` finds the best state. It chooses the temperatures alone, and it does several runs at the same time.
- `Tour` is the travelling salesman, with points, with a table of distances or without borders.
- `equilibrium` measures the mean cost, the specific heat and the entropy at any temperature, with errors.
- `expected_length` calculates the mean length of a tour at any temperature without a simulation.
- Comparisons with the best known results of tours, jobs, factories and networks, with other packages, and with the length of the shortest tour of many places.
