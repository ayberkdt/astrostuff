"""Cosmic star formation history and what follows from it."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import zeta

from kozmos.star_formation.cosmic_history import (
    core_collapse_efficiency,
    ionized_volume_fraction,
    madau_dickinson_rate,
    reionization_optical_depth,
    stellar_mass_density,
    supernova_neutrino_background,
)


def hubble(z):
    return 70.0 * np.sqrt(0.3 * (1.0 + np.asarray(z)) ** 3 + 0.7)  # the cosmology of [MadauDickinson2014]


def test_fit_of_the_rate():
    z = np.linspace(0.0, 8.0, 8001)
    psi = madau_dickinson_rate(z)
    assert z[np.argmax(psi)] == pytest.approx(1.86, abs=0.02)
    assert psi.max() / psi[0] == pytest.approx(8.7, abs=0.3)
    assert np.log10(madau_dickinson_rate(0.0)) == pytest.approx(-1.825, abs=2e-3)
    assert madau_dickinson_rate(7.0) == pytest.approx(madau_dickinson_rate(0.0), rel=0.15)  # stated in the source
    with pytest.raises(ValueError, match="negative"):
        madau_dickinson_rate(-0.5)


def test_constant_rate_gives_the_age():
    # 70 km/s/Mpc, 0.3, 0.7: 13.47 Gyr
    mass = stellar_mass_density(0.0, lambda z: np.ones_like(z), hubble, 0.0, first_redshift=1e5)
    age = 2.0 / (3.0 * np.sqrt(0.7)) * np.arcsinh(np.sqrt(0.7 / 0.3)) * 977.79222e9 / 70.0
    assert mass == pytest.approx(age, rel=1e-6)


def test_stellar_mass_density_of_the_source():
    rho = stellar_mass_density(np.array([0.0, 1.3, 3.0]), madau_dickinson_rate, hubble)
    assert rho[0] == pytest.approx(5.8e8, rel=0.03)
    assert rho[1] / rho[0] == pytest.approx(0.5, abs=0.03)  # "half of the stellar mass formed before z = 1.3"
    assert np.all(np.diff(rho) < 0.0)
    more = stellar_mass_density(0.0, madau_dickinson_rate, hubble, 0.41)
    assert more / rho[0] == pytest.approx(0.59 / 0.73, rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="return fraction"):
        stellar_mass_density(0.0, madau_dickinson_rate, hubble, 1.0)


def test_core_collapse_efficiency():
    assert core_collapse_efficiency() == pytest.approx(0.0068, abs=5e-5)
    assert core_collapse_efficiency(8.0, 50.0) == pytest.approx(0.0070, abs=6e-5)
    assert core_collapse_efficiency(8.0, 40.0, slope=2.0) == pytest.approx((1 / 8 - 1 / 40) / np.log(1000.0), rel=1e-6)
    with pytest.raises(ValueError, match="ordered"):
        core_collapse_efficiency(50.0, 8.0)


def test_neutrino_background():
    k = core_collapse_efficiency(8.0, 50.0)

    def rate(z):
        return k * madau_dickinson_rate(z)

    e = np.linspace(0.05, 120.0, 4000)
    flux = supernova_neutrino_background(e, rate, hubble, 5.0)
    # every supernova emits E / (3.15 T) neutrinos, which are still there
    numbers = 5e52 / 1.602176634e-6 / (7 * np.pi**4 / (180 * zeta(3)) * 5.0)
    z = np.linspace(0.0, 6.0, 20001)
    total = (
        numbers
        * np.trapezoid(rate(z) / hubble(z) / (1.0 + z), z)
        * 299792.458
        / (3.0856775814913673e24) ** 2
        / 3.15576e7
    )
    assert np.trapezoid(flux, e) == pytest.approx(total, rel=2e-3)
    detectable = np.trapezoid(flux[e > 17.3], e[e > 17.3])
    assert 0.6 < detectable < 2.0
    hot = supernova_neutrino_background(30.0, rate, hubble, 8.0)
    assert hot > supernova_neutrino_background(30.0, rate, hubble, 5.0)
    with pytest.raises(ValueError, match="energies"):
        supernova_neutrino_background(0.0, rate, hubble)


def test_reionization():
    z = np.linspace(0.0, 25.0, 251)
    q = ionized_volume_fraction(z, madau_dickinson_rate, hubble)
    assert np.all(np.diff(q) <= 1e-9)
    assert 5.0 < np.interp(-0.99, -q, z) < 8.5
    tau = reionization_optical_depth(lambda x: np.interp(x, z, q), hubble)
    assert 0.045 < tau < 0.07
    # without recombination every photon ionizes one atom
    free = ionized_volume_fraction(9.0, madau_dickinson_rate, hubble, clumping=0.0, escape_fraction=0.05)
    born = stellar_mass_density(9.0, madau_dickinson_rate, hubble, 0.0)  # solar masses per Mpc^3
    photons = 0.05 * 10**53.14 * 3.15576e7 * born / (3.0856775814913673e22) ** 3 / 0.19
    assert free == pytest.approx(photons, rel=1e-4)
    with pytest.raises(ValueError, match="escape_fraction"):
        ionized_volume_fraction(6.0, madau_dickinson_rate, hubble, escape_fraction=1.5)
    with pytest.raises(ValueError, match="beginning"):
        ionized_volume_fraction(50.0, madau_dickinson_rate, hubble)


def test_optical_depth_agrees_with_the_solver_of_the_microwave_background():
    from kozmos.cmb import Universe, reionization_fraction

    u = Universe(optical_depth=None, reionization_redshift=7.0)
    n, f = u.history.hydrogen_density, u.history.helium_per_hydrogen

    def ionized(z):
        return reionization_fraction(z, 7.0, f) / (1.0 + f * np.where(z < 4.0, 2.0, 1.0))

    tau = reionization_optical_depth(ionized, u.hubble_km_s_mpc, n, f)
    assert tau == pytest.approx(u.optical_depth, rel=2e-4)
