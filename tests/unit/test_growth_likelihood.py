"""Growth of structure as data: f sigma_8 from the Sloan Digital Sky Survey."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kozmos.archives.growth_data import load_sdss_growth, read_growth_table
from kozmos.cosmology.growth_likelihood import GrowthData, growth_fit, growth_residuals
from kozmos.cosmology.history import linear_growth

CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "distance_data"


def _lcdm(omega_m):
    return lambda z: np.sqrt(omega_m * (1.0 + z) ** 3 + 1.0 - omega_m)


def test_the_amplitude_is_recovered_and_the_chi_square_is_that_of_the_residuals():
    rng = np.random.default_rng(2)
    z = np.array([0.15, 0.4, 0.7, 1.5])
    growth = linear_growth(z, _lcdm(0.3), 0.3)
    root = rng.normal(size=(4, 4)) * 0.02
    covariance = root @ root.T + 0.02**2 * np.eye(4)
    noise = rng.multivariate_normal(np.zeros(4), covariance)
    exact = GrowthData(z, 0.81 * growth.factor * growth.rate, covariance)
    fit = growth_fit(exact, _lcdm(0.3), 0.3)
    assert fit.amplitude == pytest.approx(0.81, rel=1e-9) and fit.chi2 < 1e-15
    noisy = GrowthData(z, exact.f_sigma8 + noise, covariance)
    fit = growth_fit(noisy, _lcdm(0.3), 0.3)
    residual = growth_residuals(noisy, fit.amplitude * growth.factor * growth.rate)
    assert residual @ residual == pytest.approx(fit.chi2, rel=1e-9)
    assert growth_residuals(noisy, exact.f_sigma8) @ growth_residuals(noisy, exact.f_sigma8) == pytest.approx(
        noise @ np.linalg.solve(covariance, noise), rel=1e-9
    )
    with pytest.raises(ValueError, match="every redshift"):
        growth_residuals(noisy, [0.4])
    with pytest.raises(ValueError, match="matching lengths"):
        GrowthData(z, z[:2], covariance)


# [Alam2021] Table III, "RSD-only measurements"
TABLE_III = GrowthData(
    np.array([0.15, 0.38, 0.51, 0.70, 0.85, 1.48]),
    np.array([0.53, 0.500, 0.455, 0.448, 0.315, 0.462]),
    np.diag(np.array([0.16, 0.047, 0.039, 0.043, 0.095, 0.045]) ** 2),
)


def test_sigma8_from_the_growth_measurements_alone():
    """The source finds 0.836 (+0.053, -0.062) for flat LCDM, with priors on n_s and omega_b that are not used here."""
    fits = [growth_fit(TABLE_III, _lcdm(m), m) for m in np.linspace(0.05, 0.95, 46)]
    chi2, best, sigma = np.array(fits).T
    grid = np.linspace(0.4, 1.6, 601)
    density = np.sum(
        np.exp(-0.5 * (chi2 - chi2.min()))[:, None] * np.exp(-0.5 * ((grid - best[:, None]) / sigma[:, None]) ** 2),
        axis=0,
    )
    low, median, high = np.interp([0.15866, 0.5, 0.84134], np.cumsum(density) / density.sum(), grid)
    assert median == pytest.approx(0.851, abs=0.005)
    assert (high - median, median - low) == (pytest.approx(0.076, abs=0.005), pytest.approx(0.065, abs=0.005))
    assert abs(median - 0.836) < 0.3 * 0.062  # far less than the published error


def test_reader_keeps_the_growth_rows(tmp_path):
    table, covariance = tmp_path / "t.dat", tmp_path / "c.txt"
    table.write_text("0.38 10.27 DM_over_rs\n0.38 0.497 f_sigma8\n0.51 0.459 f_sigma8\n\n", encoding="utf-8")
    matrix = np.array([[4.0, 0.3, 0.2], [0.3, 1.0, 0.5], [0.2, 0.5, 2.0]])
    np.savetxt(covariance, matrix)
    data = read_growth_table(table, covariance)
    assert np.array_equal(data.z, [0.38, 0.51]) and np.array_equal(data.f_sigma8, [0.497, 0.459])
    assert np.array_equal(data.covariance, matrix[1:, 1:]) and len(data) == 2
    table.write_text("0.38 10.27 DM_over_rs\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no f_sigma8"):
        read_growth_table(table, covariance)


@pytest.mark.network
def test_the_measurements_of_the_survey():
    data = load_sdss_growth(CACHE)
    assert np.allclose(data.z, [0.15, 0.38, 0.51, 0.698, 0.85, 1.48])
    # [Alam2021] Table III, "BAO+RSD measurements"
    assert np.allclose(data.f_sigma8, [0.53, 0.497, 0.459, 0.473, 0.315, 0.462], atol=6e-4)
    assert np.allclose(np.sqrt(np.diag(data.covariance)), [0.16, 0.045, 0.038, 0.044, 0.095, 0.045], atol=8e-4)
