"""Transfer function, top-hat variance and the normalized linear power spectrum."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import spherical_jn

from kozmos.cosmology.power_spectrum import linear_power, no_wiggle_transfer, top_hat_sigma, top_hat_window


def test_transfer_function_limits():
    k = np.array([1e-6, 1e-4])
    assert np.allclose(no_wiggle_transfer(k, 0.14, 0.022), 1.0, atol=1e-3)
    # small scales: T falls like ln(k) / k^2
    a, b = no_wiggle_transfer(np.array([1e3, 1e4]), 0.14, 0.022)
    assert b / a == pytest.approx(1e-2, rel=0.25)
    # baryons suppress the small scales
    assert no_wiggle_transfer(1.0, 0.14, 0.03) < no_wiggle_transfer(1.0, 0.14, 0.01)
    with pytest.raises(ValueError, match="omega_b_h2"):
        no_wiggle_transfer(1.0, 0.02, 0.03)


def test_window():
    x = np.array([0.0, 1e-3, 0.049, 0.051, 1.0, 30.0])
    exact = np.ones(6)
    exact[1:] = 3.0 * spherical_jn(1, x[1:]) / x[1:]
    assert np.allclose(top_hat_window(x), exact, rtol=1e-9)


def test_variance_of_a_power_law():
    """P = A / k: sigma^2 = (A / 2 pi^2 R^2) integral x W^2 dx, and the integral is 9 / 4."""
    sigma = top_hat_sigma(np.array([2.0, 8.0]), lambda k: 5.0 / k)
    assert np.allclose(sigma, np.sqrt(5.0 / (2 * np.pi**2) * 9 / 4) / np.array([2.0, 8.0]), rtol=1e-4)


def test_normalization():
    power = linear_power(0.31, 0.68, 0.0224, 0.966, 0.81)
    assert top_hat_sigma(8.0 / 0.68, power) == pytest.approx(0.81, rel=1e-12, abs=0.0)
    assert power(np.array([1e-5]))[0] / power(np.array([2e-5]))[0] == pytest.approx(2**-0.966, rel=1e-3)
