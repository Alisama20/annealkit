"""Decide who sits at each table of a dinner.

24 guests and 4 tables with 6 seats. Friends want to be together, and some people should not meet.
"""

import numpy as np

import annealkit as ak

GUESTS, SEATS = 24, 6


def sadness(order, likes):
    """Add how little the guests of each table like each other."""
    total = 0.0
    for i in range(len(order)):
        for j in range(i):
            if i // SEATS == j // SEATS:  # the same table
                total -= likes[order[i], order[j]]
    return total


def main() -> None:
    rng = np.random.default_rng(4)
    likes = rng.choice([-5, 0, 0, 0, 0, 0, 1, 1, 3], size=(GUESTS, GUESTS)).astype(float)
    likes = np.triu(likes, 1) + np.triu(likes, 1).T

    dinner = ak.Problem(sadness, start=np.arange(GUESTS), moves=ak.swap, data=(likes,))
    found = ak.anneal(dinner, runs=8, seed=0)
    lucky = [-sadness(rng.permutation(GUESTS), likes) for _ in range(1000)]
    print(
        f"points of a random dinner: {np.mean(lucky):.0f}, and the best of 1000: {max(lucky):.0f}"
    )
    print(f"points of this one: {-found.cost:.0f}")
    for k, table in enumerate(found.state.reshape(-1, SEATS)):
        enemies = sum(likes[a, b] < 0 for a in table for b in table) // 2
        print(f"table {k + 1}: {sorted(table.tolist())}, {enemies} pairs that should not meet")
    assert -found.cost > max(lucky)


if __name__ == "__main__":
    main()
