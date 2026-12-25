"""Decide in which order a workshop does its jobs.

Each job takes some hours, has a day to be ready, and a price for each hour of delay. The usual
rule is to do first what is due first.
"""

import numpy as np

import annealkit as ak


def price(order, hours, due, fine):
    """Add the fines of the jobs that are late."""
    now = total = 0.0
    for job in order:
        now += hours[job]
        total += fine[job] * max(0.0, now - due[job])
    return total


def main() -> None:
    rng = np.random.default_rng(0)
    hours = rng.integers(1, 20, 50).astype(float)
    due = rng.uniform(0.2, 0.9, 50) * hours.sum()
    fine = rng.integers(1, 10, 50).astype(float)

    jobs = ak.Problem(price, start=np.arange(50), moves=ak.insert, data=(hours, due, fine))
    found = ak.anneal(jobs, runs=8, seed=0)
    rule = price(np.argsort(due), hours, due, fine)
    print(f"first what is due first: {rule:.0f} euros of fines")
    print(f"annealkit: {found.cost:.0f} euros. The 8 runs: {found.costs.round(1).tolist()}")
    print("the first ten jobs:", found.state[:10].tolist())
    assert found.cost < 0.6 * rule


if __name__ == "__main__":
    main()
