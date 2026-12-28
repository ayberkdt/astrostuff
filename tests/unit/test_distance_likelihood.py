"""Chi-squares of acoustic oscillations and supernovae for a given expansion history."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from kozmos.cosmology import distance_likelihood as dl
from kozmos.cosmology.distances import (
    Cosmology,
    comoving_distance_mpc,
    distance_modulus,
    e_function,
    hubble_distance_mpc,
)
from kozmos.cosmology.hubble_diagram import best_absolute_magnitude, prepare_data

COSMOLOGY = Cosmology.flat(68.0, 0.31, w=-0.9)


def _e(z):
    return e_function(z, COSMOLOGY)


def _covariance(n, scale, rng):
    a = rng.normal(0.0, 0.4, (n, 3))
    return scale**2 * (np.eye(n) + a @ a.T)


def test_bao_distances_against_the_library():
    z = np.array([0.3, 0.5, 0.5, 2.33])
    ours = dl.bao_distance_hubble_units(z, ("DV", "DM", "DH", "DH"), _e) * hubble_distance_mpc(COSMOLOGY)
    dm, dh = comoving_distance_mpc(z, COSMOLOGY), hubble_distance_mpc(COSMOLOGY) / _e(z)
    assert np.allclose(ours, [np.cbrt(z[0] * dm[0] ** 2 * dh[0]), dm[1], dh[2], dh[3]], rtol=1e-9)


def test_bao_fit_recovers_the_sound_horizon():
    rng = np.random.default_rng(8)
    z = np.repeat([0.3, 0.7, 1.1, 1.5, 2.3], 2)
    quantity = ("DM", "DH") * 5
    r_d = 147.0
    truth = dl.bao_distance_hubble_units(z, quantity, _e) * hubble_distance_mpc(COSMOLOGY) / r_d
    c = _covariance(10, 0.05, rng)
    exact = dl.bao_fit(dl.BaoData(z, quantity, truth, c), _e)
    assert exact.chi2 < 1e-20
    assert dl.acoustic_scale_h_mpc(exact.amplitude) == pytest.approx(0.68 * r_d, rel=1e-9)
    # with noise: chi-square with 9 degrees of freedom, and the scatter of the amplitude is the stated error
    fits = [
        dl.bao_fit(dl.BaoData(z, quantity, rng.multivariate_normal(truth, c), c), _e) for _ in range(400)
    ]  # fmt: skip
    assert np.mean([f.chi2 for f in fits]) == pytest.approx(9.0, abs=4 * np.sqrt(18 / 400))
    pull = [(f.amplitude - exact.amplitude) / f.amplitude_sigma for f in fits]
    assert np.std(pull) == pytest.approx(1.0, abs=0.12) and abs(np.mean(pull)) < 0.2


def test_the_amplitude_is_the_minimum():
    rng = np.random.default_rng(2)
    z, quantity = np.array([0.4, 0.8, 1.2]), ("DV", "DM", "DH")
    c = _covariance(3, 0.3, rng)
    data = dl.BaoData(z, quantity, np.array([10.0, 19.0, 15.0]), c)
    fit = dl.bao_fit(data, _e)
    model = dl.bao_distance_hubble_units(z, quantity, _e)

    def chi2(p):
        r = data.ratio - p[0] * model
        return float(r @ np.linalg.solve(c, r))

    best = minimize(chi2, [25.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12})
    assert fit.amplitude == pytest.approx(best.x[0], rel=1e-6) and fit.chi2 == pytest.approx(best.fun, rel=1e-9)
    assert chi2([fit.amplitude + fit.amplitude_sigma]) - fit.chi2 == pytest.approx(1.0, rel=1e-8)


def test_supernova_fit_agrees_with_the_existing_likelihood():
    rng = np.random.default_rng(4)
    z = np.sort(rng.uniform(0.02, 1.4, 120))
    c = _covariance(120, 0.12, rng)
    magnitude = rng.multivariate_normal(distance_modulus(z, COSMOLOGY) - 19.3, c)
    columns = {"zHD": z, "IS_CALIBRATOR": np.zeros(120), "m_b_corr": magnitude, "CEPH_DIST": np.zeros(120)}
    m, sigma, chi2 = best_absolute_magnitude(prepare_data(columns, c, calibrators=False), COSMOLOGY)
    fit = dl.supernova_fit(dl.supernova_data(z, magnitude, covariance=c), _e)
    assert fit.chi2 == pytest.approx(chi2, rel=1e-9) and fit.amplitude_sigma == pytest.approx(sigma, rel=1e-9)
    # the offset is M + 25 + 5 log10(c / H0 / Mpc)
    assert fit.amplitude == pytest.approx(m + 25.0 + 5.0 * np.log10(hubble_distance_mpc(COSMOLOGY)), abs=1e-7)


def test_covariance_and_its_inverse_are_equivalent():
    rng = np.random.default_rng(6)
    z = np.sort(rng.uniform(0.02, 1.4, 30))
    c = _covariance(30, 0.12, rng)
    magnitude = rng.normal(size=30)
    z_hel = z + rng.normal(0.0, 1e-3, 30)
    one = dl.supernova_data(z, magnitude, z_heliocentric=z_hel, covariance=c)
    two = dl.supernova_data(z, magnitude, z_heliocentric=z_hel, inverse_covariance=np.linalg.inv(c))
    a, b = dl.supernova_fit(one, _e), dl.supernova_fit(two, _e)
    assert a.chi2 == pytest.approx(b.chi2, rel=1e-8) and a.amplitude == pytest.approx(b.amplitude, rel=1e-9)
    assert len(one) == 30


def test_bad_input_is_rejected():
    z, m, c = np.array([0.1, 0.2]), np.array([1.0, 2.0]), np.eye(2)
    with pytest.raises(ValueError, match="exactly one"):
        dl.supernova_data(z, m)
    with pytest.raises(ValueError, match="exactly one"):
        dl.supernova_data(z, m, covariance=c, inverse_covariance=c)
    with pytest.raises(ValueError, match="matching lengths"):
        dl.supernova_data(z, m, covariance=np.eye(3))
    with pytest.raises(ValueError, match="symmetric"):
        dl.supernova_data(z, m, covariance=np.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="unknown quantity"):
        dl.BaoData(z, ("DM", "DX"), m, c)
    with pytest.raises(ValueError, match="matching lengths"):
        dl.BaoData(z, ("DM",), m, c)
    with pytest.raises(ValueError, match="quantity must name"):
        dl.bao_distance_hubble_units(z, ("DM",), _e)
