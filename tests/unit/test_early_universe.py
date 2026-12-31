"""Densities of photons and neutrinos, the sound horizon and the compressed microwave background."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import zeta

from kozmos.cosmology import early_universe as eu


def test_photon_density():
    assert eu.photon_density_h2(2.725) == pytest.approx(2.469e-5, rel=2e-3)  # [Komatsu2011], text after Eq. (27)
    assert eu.photon_density_h2(5.0) / eu.photon_density_h2(2.5) == pytest.approx(16.0, rel=1e-14, abs=0.0)


def test_neutrino_mass_factor():
    for y in (0.0, 0.3, 2.5, 10.0, 300.0):
        exact, _ = quad(lambda x, y=y: x**2 * np.sqrt(x**2 + y**2) * np.exp(-x) / (1 + np.exp(-x)), 0, 60, epsabs=1e-12)
        assert eu.neutrino_mass_factor(y) == pytest.approx(120 / (7 * np.pi**4) * exact, rel=1e-6)
    assert eu.neutrino_mass_factor(0.0) == pytest.approx(1.0, rel=1e-9)
    assert eu.neutrino_mass_factor(1e5) / 1e5 == pytest.approx(180 * zeta(3) / (7 * np.pi**4), rel=1e-6)
    # Eq. (26) of the source and its stated errors: 0.1 % too low at y = 2.5, 0.35 % too high at y = 10
    fit = [(1 + (0.3173 * y) ** 1.83) ** (1 / 1.83) for y in (2.5, 10.0)]
    assert fit[0] / eu.neutrino_mass_factor(2.5) - 1 == pytest.approx(-0.001, abs=5e-4)
    assert fit[1] / eu.neutrino_mass_factor(10.0) - 1 == pytest.approx(0.0035, abs=5e-4)
    with pytest.raises(ValueError, match="negative"):
        eu.neutrino_mass_factor(-1.0)


def test_neutrino_density():
    massless = eu.neutrino_density_h2(0.0, (0.0, 0.0, 0.0))
    assert massless == pytest.approx(0.2271 * eu.N_EFF * eu.photon_density_h2(), rel=1e-4)  # Eq. (23)
    # [DESI2025DR2] Eq. (7): Omega_nu h^2 = sum(m) / 93.14 eV
    assert eu.neutrino_density_h2(0.0, (0.1, 0.1, 0.1)) == pytest.approx(0.3 / 93.14, rel=2e-3)
    # relativistic at high redshift, matter at low redshift
    ratio = eu.neutrino_density_h2(np.array([1e5, 1e6]), (0.06, 0.06, 0.06))
    assert ratio[1] / ratio[0] == pytest.approx((1e6 + 1) ** 4 / (1e5 + 1) ** 4, rel=1e-6)
    with pytest.raises(ValueError, match="three neutrino masses"):
        eu.neutrino_density_h2(0.0, (0.06,))


def test_sound_horizon_without_baryons_and_neutrinos_has_a_closed_form():
    """c_s = c / sqrt(3), H^2 = matter + photons: r_s = (2 c / sqrt(3) / H100 / wm) [sqrt(wm a + wr) - sqrt(wr)]."""
    wm, wr, a = 0.14, eu.photon_density_h2(), 1.0 / 1061.0
    exact = 2997.92458 / np.sqrt(3.0) * 2.0 / wm * (np.sqrt(wm * a + wr) - np.sqrt(wr))
    assert eu.sound_horizon_mpc(1060.0, 1e-12, wm, n_eff=1e-12) == pytest.approx(exact, rel=1e-9)


def test_sound_horizon_near_the_published_scaling():
    """[DESI2025DR2] Eq. (2): r_d = 147.05 Mpc (wb / 0.02236)^-0.13 (wbc / 0.1432)^-0.23 (N_eff / 3.04)^-0.1."""
    for wb, wbc in ((0.02236, 0.1432), (0.0220, 0.1400), (0.0228, 0.1450)):
        z = eu.drag_redshift(wb, wbc + 0.06 / 93.14)
        published = 147.05 * (wb / 0.02236) ** -0.13 * (wbc / 0.1432) ** -0.23
        assert eu.sound_horizon_mpc(z, wb, wbc) == pytest.approx(published, rel=2e-3)
    with pytest.raises(ValueError, match="omega_b_h2"):
        eu.sound_horizon_mpc(1060.0, 0.2, 0.1)


def test_radiation_is_added_to_the_history():
    omega_m, h = 0.31, 0.68

    def matter_and_lambda(z):
        return np.sqrt(omega_m * (1 + z) ** 3 + 1 - omega_m)

    e = eu.with_radiation(matter_and_lambda, h)
    assert e(np.array(0.0)) == pytest.approx(1.0, abs=1e-14)
    z = np.array([1.0, 1e3, 1e8])
    radiation = (eu.photon_density_h2() + eu.neutrino_density_h2(0.0, (0.0,) * 3)) / h**2
    assert e(z)[2] ** 2 / (radiation * (1 + z[2]) ** 4) == pytest.approx(1.0, rel=1e-3)
    assert 0.0 < e(z)[0] / matter_and_lambda(z)[0] - 1.0 < 1e-3
    with pytest.raises(ValueError, match="hubble_h"):
        eu.with_radiation(matter_and_lambda, 0.0)


def test_cmb_prior():
    assert eu.cmb_prior_chi2(*eu.CMB_PRIOR_MEAN) == 0.0
    sigma = np.sqrt(np.diag(eu.CMB_PRIOR_COVARIANCE))
    assert sigma[1] == pytest.approx(1.46e-4, rel=1e-2) and sigma[2] == pytest.approx(1.22e-3, rel=1e-2)
    draws = np.random.default_rng(3).multivariate_normal(eu.CMB_PRIOR_MEAN, eu.CMB_PRIOR_COVARIANCE, 4000)
    assert np.mean([eu.cmb_prior_chi2(*d) for d in draws]) == pytest.approx(3.0, abs=0.2)
