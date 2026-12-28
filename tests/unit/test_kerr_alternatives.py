"""Alternatives to the Kerr metric: limits, printed conserved quantities, and which of them have a Carter constant."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kozmos.relativity.curvature import kretschmann_scalar
from kozmos.relativity.geodesics import integrate_geodesic, normalize_tangent
from kozmos.relativity.kerr_alternatives import (
    johannsen_metric,
    johannsen_psaltis_metric,
    kerr_sen_metric,
    rotating_bounce_metric,
)
from kozmos.relativity.killing import killing_tensors, killing_vectors
from kozmos.relativity.killing_yano import killing_yano_forms
from kozmos.relativity.metrics import kerr_metric

X = np.array([0.3, 4.0, 1.1, 0.4])
M, A = 1.0, 0.7
DEVIATIONS = {"alpha_13": 0.8, "alpha_22": 0.6, "alpha_52": 0.5, "epsilon_3": 0.9}
JOHANNSEN = partial(johannsen_metric, mass_geometric_m=M, spin_a_m=A, **DEVIATIONS)
JOHANNSEN_PSALTIS = partial(johannsen_psaltis_metric, mass_geometric_m=M, spin_a_m=A, epsilon_3=0.9)
KERR_SEN = partial(kerr_sen_metric, mass_geometric_m=M, spin_a_m=0.6, twist_b_m=0.2)
BOUNCE = partial(rotating_bounce_metric, mass_geometric_m=M, spin_a_m=A, bounce_length_m=0.8)


def test_all_become_the_kerr_metric():
    kerr = kerr_metric(X, M, A)
    for g in (
        johannsen_metric(X, M, A),
        johannsen_psaltis_metric(X, M, A, 0.0),
        kerr_sen_metric(X, M, A, 0.0),
        kerr_sen_metric(X, M, A, 0.0, "string"),
        rotating_bounce_metric(X, M, A, 0.0),
    ):
        assert np.allclose(g, kerr, rtol=1e-14, atol=1e-15)


def test_limits_without_rotation():
    r, sin2 = X[1], np.sin(X[2]) ** 2
    # [JohannsenPsaltis2011] Eq. (3): f (1 + h) with h = epsilon_3 M^3 / r^3
    h, f = 0.9 * M**3 / r**3, 1.0 - 2.0 * M / r
    g = johannsen_psaltis_metric(X, M, 0.0, 0.9)
    assert np.allclose(g, np.diag([-f * (1.0 + h), (1.0 + h) / f, r**2, r**2 * sin2]), rtol=1e-14)
    # Kerr-Sen: with R = r + 2 b the metric is -(1 - 2 M / R) dt^2 + dR^2 / (1 - 2 M / R) + R (R - 2 b) dOmega^2
    b = 0.2
    area, f = (r + 2.0 * b) * r, 1.0 - 2.0 * M / (r + 2.0 * b)
    assert np.allclose(kerr_sen_metric(X, M, 0.0, b), np.diag([-f, 1.0 / f, area, area * sin2]), rtol=1e-14)
    # the string frame differs by the factor e^Phi = r / R
    assert np.allclose(kerr_sen_metric(X, M, 0.0, b, "string"), r**2 / area * np.diag([-f, 1.0 / f, area, area * sin2]))
    # Simpson-Visser: f = 1 - 2 M / sqrt(r^2 + l^2)
    big = np.sqrt(r**2 + 0.8**2)
    f = 1.0 - 2.0 * M / big
    assert np.allclose(
        rotating_bounce_metric(X, M, 0.0, 0.8), np.diag([-f, 1.0 / f, big**2, big**2 * sin2]), rtol=1e-14
    )
    with pytest.raises(ValueError, match="frame"):
        kerr_sen_metric(X, M, A, 0.1, "jordan")


def _johannsen_parts(x):
    r, theta = x[1], x[2]
    a_1 = 1.0 + DEVIATIONS["alpha_13"] * (M / r) ** 3
    a_2, a_5 = 1.0 + DEVIATIONS["alpha_22"] * (M / r) ** 2, 1.0 + DEVIATIONS["alpha_52"] * (M / r) ** 2
    s = r**2 + A**2 * np.cos(theta) ** 2 + DEVIATIONS["epsilon_3"] * M**3 / r
    return a_1, a_2, a_5, s, r**2 - 2.0 * M * r + A**2, np.sin(theta) ** 2


def test_the_inverse_and_the_determinant_of_the_johannsen_metric():
    """[Johannsen2013] Eq. (10) and (71), which are printed separately from the metric (51)."""
    a_1, a_2, a_5, s, delta, sin2 = _johannsen_parts(X)
    wide = X[1] ** 2 + A**2
    first = np.array([wide * a_1, 0.0, 0.0, A * a_2])
    second = np.array([A * sin2, 0.0, 0.0, 1.0])
    inverse = -np.outer(first, first) / (delta * s) + np.outer(second, second) / (s * sin2)
    inverse += np.diag([0.0, delta * a_5 / s, 1.0 / s, 0.0])
    g = JOHANNSEN(X)
    assert np.allclose(g @ inverse, np.eye(4), atol=1e-13)
    determinant = -(s**4) * sin2 / (a_5 * (a_1 * wide - A**2 * a_2 * sin2) ** 2)
    assert np.linalg.det(g) == pytest.approx(determinant, rel=1e-12)


def _johannsen_constant(x, p):
    """Eq. (32) with A_3 = A_4 = A_6 = 1 and g = 0; the mass squared is -g^ab p_a p_b."""
    energy, lz, sin2 = -p[0], p[3], np.sin(x[2]) ** 2
    mass2 = -p @ np.linalg.solve(np.asarray(JOHANNSEN(x), dtype=float), p)
    return p[2] ** 2 - (lz - A * energy) ** 2 + mass2 * A**2 * np.cos(x[2]) ** 2 + (lz - A * energy * sin2) ** 2 / sin2


def _as_tensor(quadratic):
    """Components K^ab of a quadratic function of the momenta."""
    e = np.eye(4)
    return np.array([[0.25 * (quadratic(a + b) - quadratic(a - b)) for b in e] for a in e])


# At one point the five Killing tensors span every tensor with the same principal directions, right or wrong. Only the
# comparison at several points together tests the functions of r and theta.
NEAR = [
    X,
    X + np.array([0.0, 0.08, 0.02, 0.0]),
    X + np.array([0.0, -0.07, 0.03, 0.0]),
    X + np.array([0.0, 0.03, -0.04, 0.0]),
]


def _defect(found, tensor_at):
    """Largest part of the tensor field outside the span of the Killing tensors found, and its part among the new ones."""
    space = np.array([np.concatenate([found.tensor(i, x).ravel() for x in NEAR]) for i in range(found.dimension)]).T
    tensor = np.concatenate([tensor_at(x).ravel() for x in NEAR])
    size = np.abs(tensor).max()

    def rest(columns):
        return np.abs(tensor - columns @ np.linalg.lstsq(columns, tensor, rcond=None)[0]).max() / size

    return rest(space), rest(space[:, : found.reducible])


def test_the_printed_constant_of_the_johannsen_metric():
    x0 = np.array([0.0, 9.0, 1.1, 0.4])
    x, u = integrate_geodesic(
        JOHANNSEN, x0, normalize_tangent(JOHANNSEN, x0, [-0.02, 0.012, 0.055]), np.linspace(0.0, 400.0, 41)
    )
    values = [_johannsen_constant(y, np.asarray(JOHANNSEN(y)) @ v) for y, v in zip(x, u, strict=True)]
    assert np.ptp(x[:, 1]) > 1.0 and np.ptp(x[:, 2]) > 0.8 and np.ptp(values) < 1e-9 * abs(values[0])
    found = killing_tensors(JOHANNSEN, X, extra=4)
    outside, new = _defect(found, lambda x: _as_tensor(partial(_johannsen_constant, x)))
    assert (found.dimension, found.irreducible) == (5, 1) and outside < 1e-8 and new > 1e-3


def _kerr_sen_tensor(x, metric, weight=1.0):
    """[Houri2010] Eq. (3.4), (3.10): K = a^2 cos^2 (e0 e0 - e1 e1) + r^2 (e2 e2 + e3 e3), contravariant components."""
    r, a, b = x[1], 0.6, 0.2
    s, c = np.sin(x[2]), np.cos(x[2])
    rho2 = r**2 + a**2 * c**2
    big, delta, rho = rho2 + 2.0 * b * r, r**2 - 2.0 * (M - b) * r + a**2, np.sqrt(rho2)
    basis = np.array(
        [
            rho * np.sqrt(delta) / big * np.array([1.0, 0.0, 0.0, -a * s**2]),
            [0.0, rho / np.sqrt(delta), 0.0, 0.0],
            rho * s / big * np.array([a, 0.0, 0.0, -(r**2 + 2.0 * b * r + a**2)]),
            [0.0, 0.0, rho, 0.0],
        ]
    )
    g = np.asarray(metric(x), dtype=float)
    assert np.allclose(basis.T @ np.diag([-1.0, 1.0, 1.0, 1.0]) @ basis, g, rtol=1e-13, atol=1e-14)
    along, across = a**2 * c**2, r**2 * weight
    up = np.linalg.inv(g)
    return up @ (basis.T @ np.diag([along, -along, across, across]) @ basis) @ up


def test_the_printed_killing_tensor_of_the_kerr_sen_metric():
    metric = partial(KERR_SEN, frame="string")
    found = killing_tensors(metric, X, extra=4)
    outside, new = _defect(found, partial(_kerr_sen_tensor, metric=metric))
    assert (found.dimension, found.irreducible) == (5, 1) and outside < 1e-8 and new > 1e-3
    wrong, _ = _defect(found, lambda x: _kerr_sen_tensor(x, metric, 1.0 + 0.01 * x[1]))
    assert wrong > 1e-5  # the comparison does tell a tensor that is not conserved


@pytest.mark.parametrize(
    ("name", "metric", "constant", "root"),
    [
        ("Kerr", partial(kerr_metric, mass_geometric_m=M, spin_a_m=A), 1, 1),
        ("Johannsen", JOHANNSEN, 1, 0),
        ("Johannsen-Psaltis", JOHANNSEN_PSALTIS, 0, 0),
        ("Kerr-Sen", KERR_SEN, 1, 0),
        ("Kerr-Sen, string frame", partial(KERR_SEN, frame="string"), 1, 0),
        ("bounce", BOUNCE, 1, 0),
    ],
)
def test_who_has_a_carter_constant_and_its_root(name, metric, constant, root):
    """Two symmetries each; the constant survives in three alternatives, the Killing-Yano form in none."""
    assert killing_vectors(metric, X).dimension == 2
    found = [killing_tensors(metric, X, d, ignorable=(0, 3)) for d in (2, 3, 4)]
    assert [f.irreducible for f in found] == [constant, 0, 0]
    assert [killing_yano_forms(metric, X, p).dimension for p in (2, 3)] == [root, 0]


def test_every_single_deviation_of_johannsen_keeps_the_constant_and_destroys_the_form():
    for name in DEVIATIONS:
        metric = partial(johannsen_metric, mass_geometric_m=M, spin_a_m=A, **{name: 0.5})
        assert killing_tensors(metric, X).irreducible == 1
        assert killing_yano_forms(metric, X, 2).dimension == 0


def test_the_bounce_has_no_singularity():
    values = [kretschmann_scalar(BOUNCE, [0.0, r, np.pi / 2.0 - 0.3, 0.0], method="taylor") for r in (-0.01, 0.0, 0.01)]
    assert np.all(np.isfinite(values)) and values[0] == pytest.approx(values[2], rel=1e-9)
    kerr = partial(kerr_metric, mass_geometric_m=M, spin_a_m=A)
    near_ring = abs(kretschmann_scalar(kerr, [0.0, 0.1, np.pi / 2.0 - 0.05, 0.0], method="taylor"))
    at_ring = abs(kretschmann_scalar(BOUNCE, [0.0, 0.0, np.pi / 2.0, 0.0], method="taylor"))
    assert near_ring > 1e6 and at_ring < 1e3
