"""kozmos.relativity.charges: the same charge on every surface around the source."""

from functools import partial

import numpy as np
import pytest

from kozmos.geometry import exterior_derivative
from kozmos.relativity import (
    electric_charge,
    kerr_eddington_finkelstein_metric,
    kerr_metric,
    killing_flux_form,
    komar_angular_momentum,
    komar_mass,
    minkowski_metric,
    reissner_nordstrom_metric,
    schwarzschild_metric,
    tomimatsu_sato_metric,
)

KERR = partial(kerr_metric, mass_geometric_m=1.3, spin_a_m=0.7)


def _sphere(radius):
    return lambda u: [0.0, radius, u[0], u[1]]


def _dented(u):
    """No sphere, no symmetry, and not at one time."""
    theta, phi = u
    radius = 5.0 + np.sin(theta) ** 2 * np.cos(2.0 * phi) + 0.7 * np.cos(theta)
    return [0.8 * np.sin(theta) * np.cos(phi), radius, theta + 0.2 * np.sin(theta) * np.sin(theta), phi]


def test_mass_and_angular_momentum_of_a_rotating_black_hole():
    for surface in (_sphere(3.0), _sphere(200.0), _dented):
        assert komar_mass(KERR, surface).value == pytest.approx(1.3, rel=1e-8)
        assert komar_angular_momentum(KERR, surface).value == pytest.approx(0.7 * 1.3, rel=1e-8)
    still = partial(schwarzschild_metric, mass_geometric_m=2.0)
    assert komar_angular_momentum(still, _sphere(7.0)).value == pytest.approx(0.0, abs=1e-12)


def test_other_coordinates_give_the_same_charges():
    ingoing = partial(kerr_eddington_finkelstein_metric, mass_geometric_m=1.3, spin_a_m=0.7)
    assert komar_mass(ingoing, _sphere(1.0), rtol=1e-5).value == pytest.approx(1.3, rel=1e-6)  # inside the horizon
    assert abs(komar_angular_momentum(ingoing, _sphere(6.0), rtol=1e-5).value) == pytest.approx(0.91, rel=1e-6)


def test_the_flux_form_is_closed_in_vacuum_only():
    place = np.array([0.0, 4.0, 1.0, 0.3])
    for vector in ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)):
        form = killing_flux_form(KERR, vector)
        assert np.max(np.abs(exterior_derivative(form)(place))) < 1e-13 * np.max(np.abs(form(place)))
    charged = partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=0.6)
    form = killing_flux_form(charged, (1.0, 0.0, 0.0, 0.0))
    assert np.max(np.abs(exterior_derivative(form)(place))) > 1e-3


def test_a_charged_black_hole():
    """The field outside a sphere carries the energy Q^2 / r of the difference to the total mass."""
    charge = 0.6
    metric = partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=charge)
    for radius in (3.0, 10.0):
        assert komar_mass(metric, _sphere(radius)).value == pytest.approx(1.0 - charge**2 / radius, rel=1e-9)

    def potential(x):
        return [-charge / x[1], 0.0, 0.0, 0.0]

    assert electric_charge(metric, potential, _sphere(4.0)).value == pytest.approx(charge, rel=1e-10)
    assert electric_charge(metric, potential, _dented).value == pytest.approx(charge, rel=1e-8)


def test_the_charge_counts_what_is_inside():
    """Two charges in flat space, Cartesian coordinates."""
    charges, places = (2.0, -0.5), (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]))

    def potential(x):
        total = 0.0
        for q, place in zip(charges, places, strict=True):
            total = total - q / np.sqrt((x[1] - place[0]) ** 2 + (x[2] - place[1]) ** 2 + (x[3] - place[2]) ** 2)
        return [total, 0.0, 0.0, 0.0]

    def around(centre, radius):
        def surface(u):
            s = np.sin(u[0])
            return [0.0, radius * s * np.cos(u[1]), radius * s * np.sin(u[1]), centre + radius * np.cos(u[0])]

        return surface

    for centre, radius, inside in ((1.0, 0.6, 2.0), (-1.0, 0.6, -0.5), (0.0, 3.0, 1.5), (5.0, 1.0, 0.0)):
        found = electric_charge(minkowski_metric, potential, around(centre, radius), rtol=1e-8)
        assert found.value == pytest.approx(inside, abs=1e-6)


def test_tomimatsu_sato_has_the_charges_of_its_asymptotic_field():
    """M = 2 kappa / p and |J| = q M^2 in the coordinates (t, x, y, phi); y = cos(theta) runs from 1 to -1."""
    p, q, kappa = 0.6, 0.8, 1.0
    metric = partial(tomimatsu_sato_metric, p=p, q=q, kappa=kappa)
    # the orientation of (x, -y, phi) is the usual one
    limits = ((-1.0, 1.0), (0.0, 2.0 * np.pi))
    mass = komar_mass(metric, lambda u: [0.0, 4.0, u[0], u[1]], limits).value
    spin = komar_angular_momentum(metric, lambda u: [0.0, 4.0, u[0], u[1]], limits).value
    assert abs(mass) == pytest.approx(2.0 * kappa / p, rel=1e-8)
    assert abs(spin) == pytest.approx(q * mass**2, rel=1e-8)
