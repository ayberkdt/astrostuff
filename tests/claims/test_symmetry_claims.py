"""Evidence for the claims about hidden symmetries, conserved quantities and light rings (``claims/``).

The expected numbers are from the publications named in the claims, never from the code.
"""

from fractions import Fraction as F
from functools import partial

import numpy as np
import pytest
from ykn_case import observe_scenario

from kozmos.core.finite_field import ExactNumber, RationalAngle
from kozmos.mechanics import (
    discrete_noether_charge,
    planar_rotation_generator,
    polynomial_integral_bound,
    variational_path,
)
from kozmos.relativity import (
    kerr_metric,
    killing_tensor_bound,
    killing_tensors,
    killing_yano_forms,
    komar_mass,
    light_ring_charge,
    minkowski_metric,
    reissner_nordstrom_metric,
    schwarzschild_metric,
    tomimatsu_sato_metric,
    zipoy_voorhees_metric,
)

PROLATE = [0, F(1, 2), 2, 0]


@pytest.mark.ykn_claim("relativity.killing_exact.killing_tensor_bound#zipoy_voorhees")
@pytest.mark.parametrize("valence", range(1, 12))
def test_deformed_black_hole(valence):
    observe_scenario(valence=valence)
    found = killing_tensor_bound(zipoy_voorhees_metric, PROLATE, valence, ignorable=(0, 3))
    products = sum(valence - 2 * power + 1 for power in range(valence // 2 + 1))
    assert found.bound == products


@pytest.mark.ykn_claim("relativity.killing_exact.killing_tensor_bound#tomimatsu_sato")
@pytest.mark.parametrize("valence", range(1, 9))
def test_deformed_rotating_black_hole(valence):
    observe_scenario(valence=valence)
    metric = partial(tomimatsu_sato_metric, p=ExactNumber("3/5"), q=ExactNumber("4/5"))
    found = killing_tensor_bound(metric, PROLATE, valence, ignorable=(0, 3))
    assert found.bound == sum(valence - 2 * power + 1 for power in range(valence // 2 + 1))


@pytest.mark.ykn_claim("relativity.killing_exact.killing_tensor_bound#kerr")
@pytest.mark.parametrize(("valence", "expected"), [(1, 2), (2, 5), (3, 8), (4, 14)])
def test_rotating_black_hole(valence, expected):
    observe_scenario(valence=valence)
    metric = partial(kerr_metric, mass_geometric_m=1, spin_a_m=ExactNumber("9/10"))
    place = [0, 3, RationalAngle(F(1, 2)), 0]
    assert killing_tensor_bound(metric, place, valence, ignorable=(0, 3)).bound == expected


@pytest.mark.ykn_claim("relativity.killing.killing_tensors#table_1")
@pytest.mark.parametrize(
    ("spacetime", "metric", "expected"),
    [
        ("flat", minkowski_metric, 50),
        ("schwarzschild", partial(schwarzschild_metric, mass_geometric_m=1.0), 11),
        ("reissner_nordstrom", partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=0.5), 11),
        ("kerr", partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7), 5),
    ],
)
def test_published_numbers(spacetime, metric, expected):
    observe_scenario(spacetime=spacetime)
    assert killing_tensors(metric, [0.1, 5.0, 1.1, 0.2]).dimension == expected


@pytest.mark.ykn_claim("relativity.killing_yano.killing_yano_forms#kerr")
@pytest.mark.parametrize("spin", [0.3, 0.9])
def test_killing_yano_form_of_kerr(spin):
    observe_scenario(spin=spin)
    metric = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=spin)
    assert killing_yano_forms(metric, [0.1, 4.0, 1.1, 0.2], 2).dimension == 1


def _cubic(beta, w1, w2):
    return lambda q: (w1 * q[0] ** 2 + w2 * q[1] ** 2) / 2 + q[0] * q[1] ** 2 - F(beta) * q[0] ** 3 / 3 + 1 / q[1] ** 2


def _quartic(a, b, c, w1, w2, alpha, beta, gamma):
    return lambda q: (
        (w1 * q[0] ** 2 + w2 * q[1] ** 2) / 2
        + (c * q[0] ** 4 + b * q[0] ** 2 * q[1] ** 2 + a * q[1] ** 4)
        + (F(alpha) / q[0] ** 2 + F(beta) / q[1] ** 2) / 2
        - gamma * q[0]
    )


@pytest.mark.ykn_claim("mechanics.integrability.polynomial_integral_bound#henon_heiles")
@pytest.mark.parametrize(
    ("case", "potential", "degree"),
    [
        ("SK", _cubic(-1, 3, 3), 4),
        ("KdV5", _cubic(-6, 3, 5), 2),
        ("KK", _cubic(-16, 16, 1), 4),
        ("1:2:1", _quartic(1, 2, 1, 3, 5, 1, 2, 0), 2),
        ("1:6:1", _quartic(1, 6, 1, 3, 3, 1, 2, 0), 4),
        ("1:6:8", _quartic(1, 6, 8, 4, 1, 0, 2, 3), 4),
        ("1:12:16", _quartic(1, 12, 16, 4, 1, 1, 2, 0), 4),
    ],
)
def test_integrable_potentials(case, potential, degree):
    observe_scenario(case=case)
    assert polynomial_integral_bound(potential, [F(2, 3), F(5, 7)], degree).undecided == 1


@pytest.mark.ykn_claim("mechanics.integrability.polynomial_integral_bound#nothing_else")
@pytest.mark.parametrize("degree", [2, 4, 6, 8, 10])
def test_the_original_potential(degree):
    observe_scenario(degree=degree)

    def potential(q):
        return (q[0] ** 2 + q[1] ** 2) / 2 + q[0] ** 2 * q[1] - q[1] ** 3 / 3

    assert polynomial_integral_bound(potential, [F(2, 3), F(5, 7)], degree).excluded


def _kepler(q, v, t):
    return 0.5 * (v[0] ** 2 + v[1] ** 2) + 1.0 / np.sqrt(q[0] ** 2 + q[1] ** 2)


@pytest.mark.ykn_claim("mechanics.variational.variational_path#order")
@pytest.mark.parametrize("quadrature", ["gauss", "lobatto"])
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_order_of_the_integrator(stages, quadrature):
    """The orbit is closed: after one period the exact solution is at its start."""
    observe_scenario(stages=stages, quadrature=quadrature)
    errors = []
    for steps in (200, 400):
        path = variational_path(
            _kepler, [0.4, 0.0], [0.0, 2.0], 2 * np.pi / steps, steps, stages=stages, quadrature=quadrature
        )
        errors.append(np.linalg.norm(path.q[-1] - path.q[0]))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2 * stages, abs=0.12)


@pytest.mark.ykn_claim("mechanics.variational.variational_path#noether")
@pytest.mark.parametrize("steps_per_period", [30, 100, 300])
def test_discrete_noether_theorem(steps_per_period):
    observe_scenario(steps_per_period=steps_per_period)
    path = variational_path(_kepler, [0.4, 0.0], [0.0, 2.0], 2 * np.pi / steps_per_period, 2 * steps_per_period)
    charge = discrete_noether_charge(path, planar_rotation_generator())
    assert np.max(np.abs(charge - 0.8)) < 1e-12  # 0.4 times 2


def _dented(u):
    return [
        0.5 * np.sin(u[0]) * np.cos(u[1]),
        5.0 + np.sin(u[0]) ** 2 * np.cos(2.0 * u[1]) + 0.7 * np.cos(u[0]),
        u[0],
        u[1],
    ]


@pytest.mark.ykn_claim("relativity.charges.komar_mass#kerr")
@pytest.mark.parametrize(
    ("surface", "points"),
    [("near", lambda u: [0.0, 3.0, u[0], u[1]]), ("far", lambda u: [0.0, 300.0, u[0], u[1]]), ("dented", _dented)],
)
def test_mass_of_a_rotating_black_hole(surface, points):
    observe_scenario(surface=surface)
    metric = partial(kerr_metric, mass_geometric_m=1.3, spin_a_m=0.7)
    assert komar_mass(metric, points).value == pytest.approx(1.3, rel=1e-8)


@pytest.mark.ykn_claim("relativity.charges.komar_mass#charged")
@pytest.mark.parametrize("radius", [3, 10, 50])
def test_mass_of_a_charged_black_hole(radius):
    observe_scenario(radius=radius)
    metric = partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=0.6)
    found = komar_mass(metric, lambda u: [0.0, float(radius), u[0], u[1]])
    assert found.value == pytest.approx(1.0 - 0.36 / radius, rel=1e-8)


@pytest.mark.ykn_claim("relativity.light_rings.light_ring_charge#black_holes")
@pytest.mark.parametrize("sense", [-1, 1])
@pytest.mark.parametrize("spin", [0, 0.5, 0.95])
def test_charge_of_the_light_rings(spin, sense):
    observe_scenario(spin=spin, sense=sense)
    horizon = 1.0 + np.sqrt(1.0 - spin**2)
    metric = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=float(spin))
    found = light_ring_charge(metric, (horizon + 0.02, 40.0), sense=sense)
    assert getattr(found, "number", found) == -1
