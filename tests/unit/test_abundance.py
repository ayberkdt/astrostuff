"""Numbers of haloes and galaxies."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from kozmos.cosmology.power_spectrum import linear_power, top_hat_sigma
from kozmos.galaxies.abundance import (
    COLLAPSE_THRESHOLD,
    halo_bias,
    halo_mass_function,
    halo_multiplicity_function,
    lagrangian_radius_mpc,
    match_abundance,
    schechter_luminosity_density,
    stellar_mass_of_halo,
)

OMEGA = 0.31 * 0.68**2


@pytest.fixture(scope="module")
def power():
    return linear_power(0.31, 0.68, 0.0224, 0.966, 0.81)


def test_radius_of_a_mass():
    mean = 2.77536627e11 * OMEGA
    assert lagrangian_radius_mpc(4.0 / 3.0 * np.pi * mean * 8.0**3, OMEGA) == pytest.approx(8.0, rel=1e-5)
    with pytest.raises(ValueError, match="positive"):
        lagrangian_radius_mpc(0.0, OMEGA)


@pytest.mark.parametrize("kind", ["sheth_tormen", "press_schechter"])
def test_all_mass_is_in_haloes_and_unbiased(kind):
    # integrals over ln(1/sigma)
    x = np.linspace(-60.0, 4.0, 400001)
    s = np.exp(-x)
    f = halo_multiplicity_function(s, kind)
    assert np.trapezoid(f, x) == pytest.approx(1.0, abs=2e-5)
    assert np.trapezoid(f * halo_bias(s, kind), x) == pytest.approx(1.0, abs=2e-5)


def test_forms_agree_where_they_overlap():
    s = np.linspace(0.8, 2.0, 30)
    a, b = halo_multiplicity_function(s), halo_multiplicity_function(s, "sheth_tormen")
    assert np.max(np.abs(a / b - 1.0)) < 0.25
    # the original argument has too few massive haloes
    assert halo_multiplicity_function(0.45, "press_schechter") < 0.6 * halo_multiplicity_function(0.45)


def test_parameters_of_the_simulations():
    # Table 2 of the source for Delta = 200 and 800; fewer haloes of a given peak height at high redshift
    assert halo_multiplicity_function(1.0) == pytest.approx(
        0.186 * (2.57**1.47 + 1) * np.exp(-1.19), rel=1e-12, abs=0.0
    )
    assert halo_multiplicity_function(1.0, overdensity=800) == pytest.approx(
        0.248 * (1.59**1.87 + 1) * np.exp(-1.58), rel=1e-12, abs=0.0
    )
    assert halo_multiplicity_function(1.0, redshift=1.25) / halo_multiplicity_function(1.0) == pytest.approx(
        0.85, abs=0.04
    )
    for bad in ({"overdensity": 100.0}, {"kind": "round"}, {"redshift": -1.0}):
        with pytest.raises(ValueError):
            halo_multiplicity_function(1.0, **bad)
    with pytest.raises(ValueError, match="sigma"):
        halo_multiplicity_function(0.0)


def test_mass_function(power):
    m = np.geomspace(1e10, 1e16, 400)
    n = halo_mass_function(m, power, OMEGA)
    clusters = np.trapezoid(np.where(m > 1e15, n, 0.0), np.log(m))
    assert 1e-8 < clusters < 1e-6
    milky_way = halo_mass_function(1e12, power, OMEGA)
    assert milky_way == pytest.approx(1.9e-3, rel=0.15)
    # the slope at small masses is nearly -1 per ln M
    slope = np.polyfit(np.log(m[:60]), np.log(n[:60]), 1)[0]
    assert -1.0 < slope < -0.8
    # directly from the definition for one mass
    r = lagrangian_radius_mpc(np.array([0.99e13, 1e13, 1.01e13]), OMEGA)
    s = top_hat_sigma(r, power)
    direct = halo_multiplicity_function(s[1]) * 2.77536627e11 * OMEGA / 1e13 * np.log(s[0] / s[2]) / np.log(1.01 / 0.99)
    assert halo_mass_function(1e13, power, OMEGA) == pytest.approx(direct, rel=2e-3)


def test_bias():
    assert halo_bias(COLLAPSE_THRESHOLD, "press_schechter") == pytest.approx(1.0, abs=1e-12)
    assert halo_bias(0.5) > halo_bias(1.0) > halo_bias(2.5) > 0.5
    with pytest.raises(ValueError):
        halo_bias(1.0, "tinker")


@pytest.mark.parametrize("slope", [-1.2, -2.0, -2.3])
def test_schechter_integral(slope):
    direct = quad(lambda x: x ** (slope + 1.0) * np.exp(-x), 0.03, 60.0, epsabs=1e-12, limit=200)[0]
    assert schechter_luminosity_density(2.0, 3.0, slope) == pytest.approx(6.0 * direct, rel=1e-8)
    with pytest.raises(ValueError):
        schechter_luminosity_density(-1.0, 1.0, slope)


def test_schechter_without_limit():
    assert schechter_luminosity_density(1.0, 1.0, -1.0, 0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="diverges"):
        schechter_luminosity_density(1.0, 1.0, -2.0, 0.0)


def test_stars_in_haloes():
    m = np.geomspace(1e10, 1e15, 4001)
    share = stellar_mass_of_halo(m) / m
    best = 10**11.590 * (1.376 / 0.608) ** (1.0 / (1.376 + 0.608))  # [Moster2013] Eq. (3)
    assert m[np.argmax(share)] == pytest.approx(best, rel=5e-3)
    assert stellar_mass_of_halo(10**11.590) == pytest.approx(0.0351 * 10**11.590, rel=1e-12)
    assert stellar_mass_of_halo(1e12, 3.0) < stellar_mass_of_halo(1e12)
    with pytest.raises(ValueError):
        stellar_mass_of_halo(1e12, -1.0)


def test_abundance_matching(power):
    haloes = lambda m: halo_mass_function(m, power, OMEGA)  # noqa: E731
    m = np.geomspace(3e11, 1e14, 20)
    assert match_abundance(m, haloes, haloes, (10.0, 16.5)) == pytest.approx(m, rel=1e-3)

    # galaxies with a known mass m = 1e-2 M (M / 1e12)^0.2 in every halo
    def galaxies(s):
        halo = 1e12 * (s / 1e10) ** (1 / 1.2)
        return haloes(halo) / 1.2

    assert match_abundance(m, haloes, galaxies, (7.0, 14.5)) == pytest.approx(1e10 * (m / 1e12) ** 1.2, rel=2e-3)
    with pytest.raises(ValueError, match="more haloes"):
        match_abundance(m, haloes, galaxies, (12.0, 13.0))
