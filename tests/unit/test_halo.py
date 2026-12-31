"""NFW haloes and the discs in them."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

from kozmos.core.constants import GRAVITATIONAL_CONSTANT
from kozmos.galaxies import halo


def test_virial_relations():
    v, h = 220.0, 70.0
    r, m = halo.virial_radius_kpc(v, h), halo.virial_mass_msun(v, h)
    kpc, msun = 3.0856775814913673e19, 1.98841e30
    critical = 3.0 * (h * 1e3 / (1e3 * kpc)) ** 2 / (8.0 * np.pi * GRAVITATIONAL_CONSTANT.value)
    assert m * msun / (4.0 / 3.0 * np.pi * (r * kpc) ** 3) == pytest.approx(200.0 * critical, rel=1e-4, abs=0)


def test_nfw_mass_is_the_integral_of_the_density():
    c = 9.0
    norm, _ = quad(lambda x: x**2 / (c * x * (1 + c * x) ** 2), 0, 1)
    for x in (1e-5, 1e-3, 0.2, 1.0, 3.0):
        part, _ = quad(lambda y: y**2 / (c * y * (1 + c * y) ** 2), 0, x, epsabs=0)
        assert halo.nfw_mass_fraction(x, c) == pytest.approx(part / norm, rel=1e-8, abs=0)
    assert halo.nfw_mass_fraction(np.array([0.0, 1.0]), c).tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="concentration"):
        halo.nfw_mass_fraction(0.5, 0.0)
    with pytest.raises(ValueError, match="negative"):
        halo.nfw_mass_fraction(-0.5, 5.0)


@pytest.mark.parametrize("c", [5.5, 10.0, 20.0, 29.0])
def test_nfw_energy(c):
    assert halo.nfw_energy_factor(c) == pytest.approx(2 / 3 + (c / 21.5) ** 0.7, rel=0.01)  # the fit of the source
    # circular orbits and the virial theorem: E = -K = -(1/2) integral V^2 dM
    kinetic, _ = quad(lambda x: halo.nfw_mass_fraction(x, c) / x * c**2 * x / (1 + c * x) ** 2, 0, 1)
    kinetic /= 2.0 * (np.log1p(c) - c / (1 + c))
    assert halo.nfw_energy_factor(c) == pytest.approx(2.0 * kinetic, rel=1e-9)


def _ring_force(r, s):
    """Radial force of a ring of unit mass and radius s in its plane at the radius r, towards the centre (G = 1)."""
    m = 4.0 * r * s / (r + s) ** 2
    return (ellipk(m) / (r + s) + ellipe(m) / (r - s)) / (np.pi * r)


@pytest.mark.parametrize("r", [0.5, 2.2, 5.0])
def test_disc_velocity_against_the_forces_of_rings(r):
    def pair(d):  # rings inside and outside of r together: the poles cancel
        inner = _ring_force(r, r - d) * (r - d) * np.exp(-(r - d)) if d < r else 0.0
        return inner + _ring_force(r, r + d) * (r + d) * np.exp(-(r + d))

    force = quad(pair, 1e-7, r, limit=400)[0] + quad(pair, r, 60.0, limit=400)[0]
    assert halo.exponential_disc_velocity(r) == pytest.approx(np.sqrt(r * force), rel=1e-5)


def test_disc_velocity_limits():
    r = np.linspace(0.0, 8.0, 4001)
    v = halo.exponential_disc_velocity(r)
    assert (
        v[0] == 0.0 and v.max() == pytest.approx(0.6221, abs=1e-4) and r[np.argmax(v)] == pytest.approx(2.15, abs=0.01)
    )
    assert halo.exponential_disc_velocity(400.0) == pytest.approx(400.0**-0.5, rel=1e-4)


def test_the_number_of_the_source_for_a_light_disc():
    """[MoMaoWhite1998] Eq. (12): R_d = 8.8 kpc / h for lambda = 0.05, V_c = 250 km/s and H = H0."""
    r_200 = halo.virial_radius_kpc(250.0, 100.0)
    assert halo.isothermal_disc_scale_length_kpc(0.05, r_200) == pytest.approx(8.8, abs=0.05)


def _published_fits(lam, c, m_d):
    """Eq. (32) and Eq. (34) of the source."""
    f_r = (lam / 0.1) ** (-0.06 + 2.71 * m_d + 0.0047 / lam) * (1 - 3 * m_d + 5.2 * m_d**2)
    f_r *= 1 - 0.019 * c + 0.00025 * c**2 + 0.52 / c
    f_v = (lam / 0.1) ** (-2.67 * m_d - 0.0038 / lam + 0.2 * lam) * (1 + 4.35 * m_d - 3.76 * m_d**2)
    return f_r, f_v * (1 + 0.057 * c - 0.00034 * c**2 - 1.54 / c) / np.sqrt(np.log1p(c) - c / (1 + c))


@pytest.mark.parametrize("lam", [0.03, 0.05, 0.1, 0.19])
@pytest.mark.parametrize("c", [5.5, 10.0, 29.0])
@pytest.mark.parametrize("m_d", [0.03, 0.1, 0.19])
def test_the_published_fits(lam, c, m_d):
    """ "Accurate to within 15 %" for 5 < c < 30, 0.02 < lambda' < 0.2, 0.02 < m_d < 0.2."""
    disc = halo.disc_in_nfw_halo(lam, c, m_d)
    f_r, f_v = _published_fits(lam, c, m_d)
    assert disc.size_factor == pytest.approx(f_r, rel=0.15) and disc.velocity_factor == pytest.approx(f_v, rel=0.15)


def test_the_corner_where_the_published_fits_are_worse_than_stated():
    """lambda' = m_d = 0.02: an independent solution (adaptive quadrature, root finder) gives the same 0.9109, 1.1612."""
    disc = halo.disc_in_nfw_halo(0.02, 5.0, 0.02)
    assert (disc.size_factor, disc.velocity_factor) == pytest.approx((0.910892, 1.161198), rel=5e-6)
    assert disc.size_factor / _published_fits(0.02, 5.0, 0.02)[0] - 1 == pytest.approx(0.377, abs=0.001)


def test_angular_momentum_of_the_solution():
    """Eq. (27) with the definition of lambda and E = -G M^2 f_c / (2 r_200)."""
    lam, c, m_d, keep = 0.06, 12.0, 0.07, 0.8
    disc = halo.disc_in_nfw_halo(lam, c, m_d, keep)
    u = disc.radius_ratio / disc.scale_length_ratio
    per_mass = disc.scale_length_ratio * np.trapezoid(u**2 * np.exp(-u) * disc.velocity_ratio, u)  # l_d / (r_200 V_200)
    assert per_mass == pytest.approx(keep * lam / np.sqrt(0.5 * halo.nfw_energy_factor(c)), rel=1e-9)


def test_a_disc_without_mass_follows_the_halo():
    disc = halo.disc_in_nfw_halo(0.05, 10.0, 0.0)
    expected = np.sqrt(halo.nfw_mass_fraction(disc.radius_ratio, 10.0) / disc.radius_ratio)
    assert np.allclose(disc.velocity_ratio, expected, rtol=1e-10)
    assert halo.disc_in_nfw_halo(0.05, 10.0, 0.1).scale_length_ratio < disc.scale_length_ratio


def test_bad_parameters_are_rejected():
    for bad in ((0.0, 10.0, 0.05), (0.05, 10.0, 1.0), (0.05, 10.0, -0.1)):
        with pytest.raises(ValueError, match="need spin"):
            halo.disc_in_nfw_halo(*bad)
    with pytest.raises(ValueError, match="concentration"):
        halo.disc_in_nfw_halo(0.05, -1.0, 0.05)
