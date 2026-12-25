import numpy as np
import pytest

import annealkit as ak


def hot_theory(distances, temperature):
    """Return the length for many places and a high temperature, that is exact.

    D. S. Dean, D. Lancaster and S. N. Majumdar, Phys. Rev. E 72, 026125 (2005), equations 65 and
    66, with a sum over the places instead of the integral.
    """
    weight = np.exp(-distances / temperature)
    np.fill_diagonal(weight, 0)
    s = np.ones(len(distances))
    for _ in range(1000):
        s = np.sqrt(s * (weight @ (1 / s)))
    return float(((weight * distances) @ (1 / s)) @ (1 / s))


def test_hot():
    tour = ak.Tour(np.random.default_rng(0).random((300, 2)))
    for t in (2.0, 0.5, 0.2):
        assert ak.expected_length(tour, [t])[0] == pytest.approx(
            hot_theory(tour.distances, t), rel=1e-3
        )


def test_the_simulation_gives_the_same():
    tour = ak.Tour(np.random.default_rng(0).random((200, 2)))
    temperatures = np.array([12, 6, 3, 1.5]) / np.sqrt(200)
    real = ak.equilibrium(tour, temperatures, steps=600_000, seed=0)
    theory = ak.expected_length(tour, temperatures)
    # The theory is for many places, and here it is a bit short when it is colder.
    np.testing.assert_allclose(theory[:3], real.cost[:3], rtol=0.01)
    np.testing.assert_allclose(theory[3], real.cost[3], rtol=0.03)


def test_circle():
    # At a low temperature each place uses the roads to the next ones, and that is the tour.
    angle = np.arange(40) * 2 * np.pi / 40
    tour = ak.Tour(np.c_[np.cos(angle), np.sin(angle)])
    np.testing.assert_allclose(ak.expected_length(tour, [0.003]), 80 * np.sin(np.pi / 40))


def test_units():
    places = np.random.default_rng(0).random((80, 2))
    one = ak.expected_length(ak.Tour(places), [0.3, 0.1, 0.02])
    many = ak.expected_length(ak.Tour(1000 * places), [300, 100, 20])
    np.testing.assert_allclose(many, 1000 * one, rtol=1e-6)


def test_the_order_of_the_temperatures_is_not_important():
    tour = ak.Tour(np.random.default_rng(0).random((60, 2)))
    a = ak.expected_length(tour, [0.1, 0.5, 0.03])
    b = ak.expected_length(tour, [0.5, 0.1, 0.03])
    np.testing.assert_allclose(a, b[[1, 0, 2]])
    assert ak.expected_length(tour, 0.1) == pytest.approx(a[:1])


def test_bad_temperatures():
    tour = ak.Tour(np.random.default_rng(0).random((20, 2)))
    with pytest.raises(ValueError, match="positive"):
        ak.expected_length(tour, [0.0])
