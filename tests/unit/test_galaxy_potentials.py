"""Potentials of galaxies against published numbers, and their third integral."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from kozmos.core.taylor import partial_derivatives
from kozmos.galaxies.potentials import (
    hernquist_potential,
    kuzmin_kutuzov_potential,
    logarithmic_potential,
    milky_way_potential_km2_s2,
    miyamoto_nagai_potential,
    spheroidal_coordinates,
)
from kozmos.mechanics.axisymmetric import axisymmetric_integrals


def _circular_velocity(potential, radius):
    slope = partial_derivatives(lambda q: potential(q[0], 0.0), [radius], 1)[1][0]
    return np.sqrt(radius * slope)


def test_the_rotation_curve_of_the_milky_way_model():
    """[Helmi2004] page 2: 186 km/s far out. The 229 km/s it states for the Sun are 2 % more than its parameters give."""
    assert _circular_velocity(milky_way_potential_km2_s2, 1e5) == pytest.approx(186.0, abs=0.5)
    # at 8 kpc by hand: V^2 = GM R^2 / (R^2 + (a + b)^2)^(3/2) + Gm R / (R + c)^2 + 2 v^2 R^2 / (R^2 + d^2)
    g, r = 4.30091e-6, 8.0
    squares = [
        1e11 * g * r**2 / (r**2 + 6.76**2) ** 1.5,
        3.4e10 * g * r / (r + 0.7) ** 2,
        2.0 * 131.5**2 * r**2 / (r**2 + 144.0),
    ]
    assert _circular_velocity(milky_way_potential_km2_s2, r) == pytest.approx(np.sqrt(sum(squares)), rel=1e-5)
    assert np.sqrt(sum(squares)) == pytest.approx(229.0, rel=0.025)
    # Fig. 1 of the source: between 200 and 250 km/s from 3 to 100 kpc
    curve = [_circular_velocity(milky_way_potential_km2_s2, r) for r in (3.0, 10.0, 30.0, 60.0, 100.0)]
    assert 199.0 < min(curve) and max(curve) < 250.0


def test_limits_of_the_potentials():
    r, z = 0.7, 0.4
    far = 1e5
    for potential in (
        partial(miyamoto_nagai_potential, gm=2.0, a=1.0, b=0.3),
        partial(hernquist_potential, gm=2.0, c=0.5),
        partial(kuzmin_kutuzov_potential, gm=2.0, a=1.0, c=0.3),
    ):
        assert potential(0.6 * far, 0.8 * far) * far == pytest.approx(-2.0, rel=2e-5)
    assert miyamoto_nagai_potential(r, z, 1.0, 0.0, 0.3) == pytest.approx(
        -1.0 / np.sqrt(r**2 + z**2 + 0.09), rel=1e-15, abs=0.0
    )
    assert miyamoto_nagai_potential(r, z, 1.0, 1.0, 0.0) == pytest.approx(
        -1.0 / np.hypot(r, 1.0 + z), rel=1e-15, abs=0.0
    )
    # a = c: isochrone, -GM / (a + sqrt(a^2 + r^2))
    assert kuzmin_kutuzov_potential(r, z, 1.0, 0.6, 0.6) == pytest.approx(
        -1.0 / (0.6 + np.sqrt(0.36 + r**2 + z**2)), rel=1e-15, abs=0.0
    )
    assert logarithmic_potential(r, z, 2.0, 0.1, 0.8) == pytest.approx(
        4.0 * np.log(0.49 + 0.25 + 0.01), rel=1e-15, abs=0.0
    )
    # the density of the disc is positive: Poisson's equation with exact derivatives
    second = partial_derivatives(
        lambda q: miyamoto_nagai_potential(np.sqrt(q[0] ** 2 + q[1] ** 2), q[2], 1.0, 1.0, 0.3), [0.5, 0.4, 0.1], 2
    )[2]
    assert np.trace(second) > 0.0


def test_the_spheroidal_coordinates_separate_the_model():
    a, c = 1.0, 0.1
    r, z = np.array([0.2, 0.8, 1.5]), np.array([0.3, 0.05, 0.9])
    lower, upper = spheroidal_coordinates(r, z, a, c)
    assert np.all((c**2 <= lower) & (lower <= a**2) & (upper >= a**2))
    assert np.allclose(-1.0 / (np.sqrt(lower) + np.sqrt(upper)), kuzmin_kutuzov_potential(r, z, 1.0, a, c), rtol=1e-14)
    # [VieiraRamosCaro2014] Eq. (6), (7) as printed, for 2 lambda and 2 nu
    root = np.sqrt(z**4 - 2.0 * (a**2 - c**2 - r**2) * z**2 + (a**2 - c**2 + r**2) ** 2)
    assert np.allclose(2.0 * lower, a**2 + c**2 + r**2 + z**2 - root, rtol=1e-12)
    # confocal: r^2 / (l - a^2) + z^2 / (l - c^2) = 1 on both families
    for level in (lower, upper):
        assert np.allclose(r**2 / (level - a**2) + z**2 / (level - c**2), 1.0, rtol=1e-10)


@pytest.mark.parametrize(
    ("energy", "r0", "z0", "inner", "outer"),
    [
        (-0.7, 0.85, 0.01, (0.17, 0.021), (0.85, 0.027)),
        (-0.6, 1.0, 0.1, (0.17, 0.22), (1.0, 0.303)),
        (-0.55, 1.0, 0.1, (0.18, 0.38), (1.0, 0.54)),
    ],
    ids=["a", "b", "c"],
)
def test_the_orbits_of_the_published_figure(energy, r0, z0, inner, outer):
    """[VieiraRamosCaro2014] Fig. 4: L_z = 0.1, c/a = 0.1. The heights of the envelope are read off the figure."""
    a, c, lz, h = 1.0, 0.1, 0.1, 1e-30

    def potential(r, z):
        return kuzmin_kutuzov_potential(r, z, 1.0, a, c)

    def rates(_, y):  # complex-step derivatives of the potential
        r, z, pr, pz = y
        return [pr, pz, lz**2 / r**3 - potential(r + 1j * h, z).imag / h, -potential(r, z + 1j * h).imag / h]

    pz = np.sqrt(2.0 * (energy - 0.5 * lz**2 / r0**2 - potential(r0, z0)))
    times = np.linspace(0.0, 200.0, 12001)
    r, z, pr, pz = solve_ivp(
        rates, (0.0, 200.0), [r0, z0, 0.0, pz], method="DOP853", t_eval=times, rtol=1e-10, atol=1e-12
    ).y
    assert np.ptp(0.5 * (pr**2 + pz**2 + lz**2 / r**2) + potential(r, z)) < 1e-9
    # the orbit fills a box: every oscillation reaches the same hyperbola
    lower, _ = spheroidal_coordinates(r, z, a, c)
    peaks = np.flatnonzero((lower[1:-1] > lower[:-2]) & (lower[1:-1] >= lower[2:])) + 1
    assert peaks.size > 30 and np.ptp(lower[peaks]) < 1e-3 * lower.max()
    for radius, height in (inner, outer):
        envelope = np.sqrt((lower.max() - c**2) * (1.0 - radius**2 / (lower.max() - a**2)))
        assert envelope == pytest.approx(height, rel=0.03)
    assert r.max() == pytest.approx(r0, rel=0.01) and r.min() == pytest.approx(0.165, abs=0.015)


def _new(potential, degrees, radius=1.1, height=0.43):
    return [axisymmetric_integrals(potential, radius, height, d).irreducible for d in degrees]


def test_which_galaxies_have_a_third_integral():
    assert _new(partial(kuzmin_kutuzov_potential, gm=1.0, a=1.0, c=0.1), (1, 2, 3, 4), 0.7, 0.2) == [0, 1, 0, 0]
    assert _new(partial(kuzmin_kutuzov_potential, gm=1.0, a=0.6, c=0.6), (1, 2)) == [0, 1]  # a sphere
    # a razor-thin disc has more than one: above the disc the field is that of a point mass
    assert _new(partial(miyamoto_nagai_potential, gm=1.0, a=1.0, b=0.0), (1, 2, 3)) == [0, 2, 1]
    for potential in (
        partial(miyamoto_nagai_potential, gm=1.0, a=1.0, b=0.3),
        partial(logarithmic_potential, v=1.0, d=0.3, q=0.8),
    ):
        assert _new(potential, (1, 2, 3, 4, 5, 6)) == [0] * 6
    assert _new(milky_way_potential_km2_s2, (2, 3, 4, 5), 8.0, 0.5) == [0] * 4
