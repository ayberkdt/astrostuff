"""Winding numbers of black hole states against the published numbers of [WeiLiuMann2022] and [Wu2023]."""

import numpy as np
import pytest

from kozmos.black_holes import (
    kerr_newman_ads_mass,
    kerr_newman_ads_temperature,
    thermodynamic_number,
    thermodynamic_states,
)


def _radius(state):
    """Horizon radius of a black hole that does not rotate: S = pi r^2."""
    return np.sqrt(state.entropy / np.pi)


def test_mass_and_temperature_in_closed_cases():
    s = np.array([0.3, 4.0 * np.pi, 90.0])
    r = np.sqrt(s / np.pi)
    assert kerr_newman_ads_mass(s) == pytest.approx(r / 2.0)
    assert kerr_newman_ads_temperature(s) == pytest.approx(1.0 / (4.0 * np.pi * r))
    # [WeiLiuMann2022] Eq. (17): E = (8 pi P r^4 + 3 r^2 + 3 Q^2) / (6 r)
    pressure, charge = 0.0022, 1.0
    expected = (8.0 * np.pi * pressure * r**4 + 3.0 * r**2 + 3.0 * charge**2) / (6.0 * r)
    assert kerr_newman_ads_mass(s, 0.0, charge, 8.0 * np.pi * pressure / 3.0) == pytest.approx(expected)
    # Kerr: M = 1, a = 0.6: r = 1.8, S = pi (r^2 + a^2), T = (r^2 - a^2) / (4 pi r (r^2 + a^2))
    r, a = 1.8, 0.6
    entropy = np.pi * (r**2 + a**2)
    assert kerr_newman_ads_mass(entropy, a) == pytest.approx(1.0)
    assert kerr_newman_ads_temperature(entropy, a) == pytest.approx((r**2 - a**2) / (4.0 * np.pi * r * (r**2 + a**2)))


def test_the_temperature_is_the_derivative_of_the_mass():
    rng = np.random.default_rng(1)
    for _ in range(50):
        s, j, q, k = rng.uniform(0.5, 30.0), rng.uniform(0, 2), rng.uniform(0, 2), rng.uniform(0, 0.3)
        h = 1e-4 * s
        slope = (kerr_newman_ads_mass(s + h, j, q, k) - kerr_newman_ads_mass(s - h, j, q, k)) / (2.0 * h)
        assert kerr_newman_ads_temperature(s, j, q, k) == pytest.approx(slope, rel=1e-6, abs=1e-8)


def test_schwarzschild_and_reissner_nordstrom():
    """[WeiLiuMann2022] pages 2-4: figure 1, Eq. (15), (16), heat capacities, tau_c = 6 sqrt(3) pi Q."""
    (state,) = thermodynamic_states(4.0 * np.pi)
    assert (_radius(state), state.winding) == (pytest.approx(1.0), -1)
    assert state.heat_capacity == pytest.approx(-2.0 * np.pi)  # - 8 pi M^2
    small, large = thermodynamic_states(34.48, charge=1.0)
    assert (_radius(small), _radius(large)) == (pytest.approx(1.46, abs=0.005), pytest.approx(2.15, abs=0.005))
    assert (small.winding, large.winding) == (1, -1)
    assert small.heat_capacity == pytest.approx(18.01, rel=0.01)
    assert large.heat_capacity == pytest.approx(-64.81, rel=0.01)
    critical = 6.0 * np.sqrt(3.0) * np.pi
    assert thermodynamic_states(critical * 0.999, charge=1.0) == []
    assert [s.winding for s in thermodynamic_states(critical * 1.001, charge=1.0)] == [1, -1]


def test_charged_black_holes_in_anti_de_sitter_space():
    """[WeiLiuMann2022] page 4: three states between tau = 25.84 and 27.62 for P = 0.0022, Q = 1, one outside.

    The free energy (17) of the source has its turning points at 25.869 and 27.616.
    """
    curvature = 8.0 * np.pi * 0.0022 / 3.0
    for tau, windings in ((25.86, [1]), (25.88, [1, -1, 1]), (27.61, [1, -1, 1]), (27.62, [1])):
        assert [s.winding for s in thermodynamic_states(tau, charge=1.0, curvature=curvature)] == windings


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({}, -1),
        ({"charge": 1.0}, 0),
        ({"angular_momentum": 1.0}, 0),
        ({"angular_momentum": 1.0, "charge": 1.0}, 0),
        ({"curvature": 0.02}, 0),
        ({"charge": 1.0, "curvature": 0.02}, 1),
        ({"angular_momentum": 1.0, "curvature": 0.02}, 1),
    ],
)
def test_the_topological_number_does_not_depend_on_the_temperature(parameters, expected):
    """Table I of [WeiLiuMann2022] (Schwarzschild, RN, RN-AdS) and of [Wu2023] (Kerr, Kerr-Newman)."""
    for tau in (5.0, 20.0, 27.0, 45.0, 200.0):
        assert thermodynamic_number(tau, **parameters).number == expected
        states = thermodynamic_states(tau, **parameters)
        assert sum(s.winding for s in states) == expected
        for s in states:
            assert kerr_newman_ads_temperature(s.entropy, **parameters) == pytest.approx(1.0 / tau)
            assert np.sign(s.heat_capacity) == s.winding


def test_input():
    for wrong in (lambda: thermodynamic_states(0.0), lambda: thermodynamic_number(-1.0)):
        with pytest.raises(ValueError, match="temperature"):
            wrong()
    with pytest.raises(ValueError, match="curvature"):
        thermodynamic_states(1.0, curvature=-0.1)
    with pytest.raises(ValueError, match="entropies"):
        thermodynamic_number(1.0, entropy_range=(2.0, 1.0))
