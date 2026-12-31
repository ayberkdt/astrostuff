"""Axisymmetric fields: their potentials, and the theorems on a third integral."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kozmos.core.taylor import partial_derivatives
from kozmos.mechanics.axisymmetric import (
    axisymmetric_integrals,
    two_centre_potential,
    vinti_potential,
    zonal_potential,
)

RNG = np.random.default_rng(3)
PLACE = (1.1, 0.43)


def _laplacian(potential, x):
    """In cartesian coordinates, from the exact second derivatives."""
    second = partial_derivatives(lambda q: potential(np.sqrt(q[0] ** 2 + q[1] ** 2), q[2]), x, 2)[2]
    return np.trace(second), np.max(np.abs(second))


@pytest.mark.parametrize(
    "potential",
    [
        partial(zonal_potential, gm=1.3, reference_radius=0.9, coefficients={2: 0.1, 3: -0.03, 6: 0.02}),
        partial(vinti_potential, gm=1.3, focal_radius=0.4),
        partial(two_centre_potential, gm_1=1.0, gm_2=0.6, half_distance=0.5),
    ],
    ids=["zonal", "Vinti", "two centres"],
)
def test_the_potentials_satisfy_laplaces_equation(potential):
    for _ in range(5):
        x = RNG.normal(size=3)
        x *= 1.5 / np.linalg.norm(x)
        trace, scale = _laplacian(potential, x)
        assert abs(trace) < 1e-13 * scale


def test_the_multipole_moments_of_two_centres_and_of_vintis_field():
    """[Markakis2014] Eq. (31): M_L = a^L M_0, with a imaginary for Vinti's field; J_L = -M_L / (M_0 R^L)."""
    a = 0.3
    even = range(2, 41, 2)
    radius, height = 1.2, 0.7
    prolate = zonal_potential(radius, height, 1.0, 1.0, {n: -(a**n) for n in even})
    assert two_centre_potential(radius, height, 0.5, 0.5, a) == pytest.approx(prolate, rel=1e-14, abs=0.0)
    oblate = zonal_potential(radius, height, 1.0, 1.0, {n: -((-1.0) ** (n // 2)) * a**n for n in even})
    assert vinti_potential(radius, height, 1.0, a) == pytest.approx(oblate, rel=1e-14, abs=0.0)
    # unequal masses also have odd moments
    odd = {n: -(a**n) * (0.4 if n % 2 else 1.0) for n in range(1, 41)}
    assert two_centre_potential(radius, height, 0.7, 0.3, a) == pytest.approx(
        zonal_potential(radius, height, 1.0, 1.0, odd), rel=1e-14, abs=0.0
    )
    with pytest.raises(ValueError, match="at least 1"):
        zonal_potential(1.0, 0.5, 1.0, 1.0, {0: 0.1})
    assert zonal_potential(3.0, 4.0, 2.0, 1.0, {}) == pytest.approx(-0.4, rel=1e-15, abs=0.0)


def _new(potential, degrees):
    return [axisymmetric_integrals(potential, *PLACE, d).irreducible for d in degrees]


def test_a_quadratic_integral_exists_exactly_for_the_moments_of_the_theorem():
    """[Markakis2014] section 2.5: if and only if M_{L+2} = a^2 M_L."""
    assert _new(partial(two_centre_potential, gm_1=0.5, gm_2=0.5, half_distance=0.4), (1, 2, 3, 4)) == [0, 1, 0, 0]
    assert _new(partial(two_centre_potential, gm_1=1.0, gm_2=0.6, half_distance=0.4), (1, 2)) == [0, 1]
    assert _new(partial(vinti_potential, gm=1.0, focal_radius=0.4), (1, 2, 3, 4)) == [0, 1, 0, 0]
    for coefficients in ({2: 0.16}, {2: 0.16, 4: -(0.16**2)}, {4: 0.05}):
        field = partial(zonal_potential, gm=1.0, reference_radius=1.0, coefficients=coefficients)
        assert _new(field, (1, 2)) == [0, 0]


def test_no_vacuum_field_has_a_quartic_integral_of_its_own():
    """[Markakis2014] section 3; J_2 alone up to degree 6, beyond the source."""
    field = partial(zonal_potential, gm=1.0, reference_radius=1.0, coefficients={2: 0.1})
    assert _new(field, (3, 4, 5, 6)) == [0, 0, 0, 0]
    # M_{L+4} = (a^2 + b^2) M_{L+2} - a^2 b^2 M_L: part of the quartic conditions hold, but not all
    a2, b2, moments = 0.09, 0.2, {0: 1.0, 2: 0.13}
    for degree in range(4, 41, 2):
        moments[degree] = (a2 + b2) * moments[degree - 2] - a2 * b2 * moments[degree - 4]
    coefficients = {n: -m for n, m in moments.items() if n}
    field = partial(zonal_potential, gm=1.0, reference_radius=1.0, coefficients=coefficients)
    assert _new(field, (2, 3, 4)) == [0, 0, 0]


@pytest.mark.parametrize("source", ["Cariglia2014", "Markakis2014"])
def test_the_printed_third_integral_of_two_centres_is_the_one_found(source):
    a = 0.4
    gm_1, gm_2 = (1.0, 0.6) if source == "Cariglia2014" else (0.5, 0.5)
    found = axisymmetric_integrals(
        partial(two_centre_potential, gm_1=gm_1, gm_2=gm_2, half_distance=a), *PLACE, 2, extra=4
    )

    def printed(q, p):
        r, z = q[0], q[1]
        near, far = np.hypot(r, z - a), np.hypot(r, z + a)
        l2 = (z * p[0] - r * p[1]) ** 2 + p[2] ** 2 * (1.0 + z**2 / r**2)
        if source == "Cariglia2014":  # Eq. (78)
            return l2 + a**2 * p[1] ** 2 - 2.0 * a * (gm_1 * z / near - gm_2 * z / far)
        # [Markakis2014] Eq. (35), (36), M_0 = 1
        return l2 - a**2 * (p[0] ** 2 + p[2] ** 2 / r**2) + a * (z + a) / far - a * (z - a) / near

    rows, target = [], []
    for _ in range(60):
        q, p = np.array([*PLACE, 0.0]) + RNG.normal(size=3) * [0.01, 0.01, 1.0], RNG.normal(size=3)
        rows.append([found.value(i, q, p) for i in range(found.dimension)])
        target.append(printed(q, p))
    rows, target = np.array(rows), np.array(target)
    combination = np.linalg.lstsq(rows, target, rcond=None)[0]
    assert np.max(np.abs(rows @ combination - target)) < 1e-10
    assert abs(combination[found.reducible]) > 1e-2


def test_a_sphere_has_the_total_angular_momentum():
    assert _new(lambda radius, height: np.log(1.0 + radius**2 + height**2), (1, 2, 3, 4)) == [0, 1, 0, 0]
