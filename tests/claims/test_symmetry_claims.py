"""Evidence for the claims about hidden symmetries, conserved quantities and light rings (``claims/``).

The expected numbers are from the publications named in the claims, never from the code.
"""

from fractions import Fraction as F
from functools import partial

import numpy as np
import pytest
from scipy.special import ellipj, ellipk
from ykn_case import observe_scenario

from kozmos.black_holes import thermodynamic_number, thermodynamic_states
from kozmos.core.finite_field import ExactNumber, RationalAngle
from kozmos.mechanics import (
    discrete_noether_charge,
    planar_rotation_generator,
    polynomial_integral_bound,
    variational_path,
)
from kozmos.relativity import (
    conformal_killing_tensor_bound,
    johannsen_psaltis_metric,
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


def _accelerating(x):
    """[KubiznakKrtous2007] Eq. (8)-(10) with unit mass, no charges and p = a cos(theta); (tau, r, theta, sigma)."""
    spin, acceleration = ExactNumber("1/2"), ExactNumber("1/10")
    r, p = x[1], spin * np.cos(x[2])
    q = -((spin * acceleration) ** 2) * r**4 + r**2 - 2 * r + spin**2
    big_p = -((spin * acceleration) ** 2) * p**4 + 2 * acceleration * p**3 - p**2 + spin**2
    s, o, zero = r**2 + p**2, 1 / (1 - acceleration * p * r) ** 2, 0 * r
    return np.array(
        [
            [o * (big_p - q) / s, zero, zero, o * (q * p**2 + big_p * r**2) / s],
            [zero, o * s / q, zero, zero],
            [zero, zero, o * s / big_p * (spin * np.sin(x[2])) ** 2, zero],
            [o * (q * p**2 + big_p * r**2) / s, zero, zero, o * (big_p * r**4 - q * p**4) / s],
        ],
        dtype=object,
    )


@pytest.mark.ykn_claim("relativity.killing_exact.conformal_killing_tensor_bound#accelerated")
@pytest.mark.parametrize("valence", [2, 3, 4, 5, 6])
def test_light_around_an_accelerated_black_hole(valence):
    observe_scenario(valence=valence)
    found = conformal_killing_tensor_bound(_accelerating, [0, 4, RationalAngle(F(1, 2)), 0], valence, ignorable=(0, 3))
    # products of energy, angular momentum and one quantity of degree 2
    assert found.bound == sum(valence - 2 * power + 1 for power in range(valence // 2 + 1))


@pytest.mark.ykn_claim("relativity.killing_exact.conformal_killing_tensor_bound#deformed")
@pytest.mark.parametrize("valence", [2, 4, 6])
@pytest.mark.parametrize("spacetime", ["johannsen_psaltis", "zipoy_voorhees", "tomimatsu_sato"])
def test_light_around_deformed_black_holes(spacetime, valence):
    observe_scenario(spacetime=spacetime, valence=valence)
    half, three, four = ExactNumber("1/2"), ExactNumber("3/5"), ExactNumber("4/5")
    metric, place = {
        "johannsen_psaltis": (
            partial(johannsen_psaltis_metric, mass_geometric_m=1, spin_a_m=half, epsilon_3=ExactNumber("1/4")),
            [0, 4, RationalAngle(F(1, 2)), 0],
        ),
        "zipoy_voorhees": (zipoy_voorhees_metric, PROLATE),
        "tomimatsu_sato": (partial(tomimatsu_sato_metric, p=three, q=four), PROLATE),
    }[spacetime]
    assert conformal_killing_tensor_bound(metric, place, valence, ignorable=(0, 3)).bound == valence + 1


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


@pytest.mark.ykn_claim("mechanics.variational.variational_path#rest")
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_a_pendulum_released_from_rest(stages):
    """sin(theta / 2) = k sn(K - t, k) with k = sin(1); the momentum vanishes at the start and at every turning point."""
    observe_scenario(stages=stages)
    modulus = np.sin(1.0)
    quarter = float(ellipk(modulus**2))
    path = variational_path(
        lambda q, v, t: 0.5 * v[0] ** 2 + np.cos(q[0]), [2.0], [0.0], quarter / 20, 200, stages=stages
    )
    exact = 2.0 * np.arcsin(modulus * ellipj(quarter - path.t, modulus**2)[0])
    assert np.max(np.abs(path.q[:, 0] - exact)) < {1: 2e-3, 2: 2e-6, 3: 1e-9}[stages]


def _straight(x):
    """Flat space with the coordinates x, z, t and sqrt(3) y."""
    return np.diag([1, 1, -1, 3]).astype(object)


def _oblique(x):
    """The same with u = y - x^2 z in place of y, so that dy = du + 2 x z dx + x^2 dz."""
    slope, flat = [2 * x[0] * x[1], x[0] * x[0], 0, 1], np.diag([1, 1, -1, 0])
    return np.array([[flat[i, j] + 3 * slope[i] * slope[j] for j in range(4)] for i in range(4)], dtype=object)


@pytest.mark.ykn_claim("relativity.killing_exact.conformal_killing_tensor_bound#coordinates")
@pytest.mark.parametrize("coordinates", ["straight", "oblique"])
@pytest.mark.parametrize("valence", [1, 2])
def test_light_does_not_know_the_coordinates(valence, coordinates):
    """For light p_y^2 follows from the other momenta, so what commutes with p_y is a Killing tensor of the flat space x, z, t of

    this valence, or one of the valence below times p_y; there are 1, 6 and 20 of the valences 0, 1 and 2.
    """
    observe_scenario(valence=valence, coordinates=coordinates)
    metric = {"straight": _straight, "oblique": _oblique}[coordinates]
    found = conformal_killing_tensor_bound(metric, [F(1, 3), F(2, 5), F(1, 7), 0], valence, ignorable=(3,))
    assert found.bound == {1: 6 + 1, 2: 20 + 6}[valence]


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


HOLES = {
    "schwarzschild": ({}, -1),
    "reissner_nordstrom": ({"charge": 1.0}, 0),
    "kerr": ({"angular_momentum": 1.0}, 0),
    "kerr_newman": ({"angular_momentum": 1.0, "charge": 1.0}, 0),
    "rn_ads": ({"charge": 1.0, "curvature": 8.0 * np.pi * 0.0022 / 3.0}, 1),
}


@pytest.mark.ykn_claim("black_holes.thermodynamic_topology.thermodynamic_number#classes")
@pytest.mark.parametrize("inverse_temperature", [5, 27, 200])
@pytest.mark.parametrize("black_hole", list(HOLES))
def test_topological_classes_of_black_holes(black_hole, inverse_temperature):
    observe_scenario(black_hole=black_hole, inverse_temperature=inverse_temperature)
    parameters, expected = HOLES[black_hole]
    assert thermodynamic_number(float(inverse_temperature), **parameters).number == expected


@pytest.mark.ykn_claim("black_holes.thermodynamic_topology.thermodynamic_states#reissner_nordstrom")
@pytest.mark.parametrize(("state", "radius", "winding", "capacity"), [(1, 1.46, 1, 18.01), (2, 2.15, -1, -64.81)])
def test_two_charged_black_holes(state, radius, winding, capacity):
    observe_scenario(state=state)
    found = thermodynamic_states(34.48, charge=1.0)
    assert len(found) == 2
    chosen = found[state - 1]
    assert np.sqrt(chosen.entropy / np.pi) == pytest.approx(radius, abs=0.005)
    assert chosen.winding == winding
    assert chosen.heat_capacity == pytest.approx(capacity, rel=0.01)
