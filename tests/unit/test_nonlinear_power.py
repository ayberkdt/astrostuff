"""The halofit formula: limits and definitions that need no other code."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.nonlinear_power import _smoothed, nonlinear_power
from kozmos.cosmology.power_spectrum import no_wiggle_transfer, top_hat_sigma

K = np.geomspace(1e-4, 80.0, 700)


def shape(k):
    return k**0.965 * no_wiggle_transfer(k, 0.1424, 0.0224) ** 2


def linear(growth):
    """A spectrum with sigma_8 = 0.81 today."""
    return (0.81 * growth / top_hat_sigma(8.0 / 0.674, shape)) ** 2 * shape(K)


def test_long_waves_and_early_times_stay_linear():
    today, early = nonlinear_power(K, np.stack([linear(1.0), linear(1e-3)]), np.array([0.31, 1.0]))
    assert today[K < 1e-3] == pytest.approx(linear(1.0)[K < 1e-3], rel=2e-3)
    assert np.array_equal(early, linear(1e-3))
    ratio = today / linear(1.0)
    assert np.interp(0.2, K, ratio) == pytest.approx(1.5, abs=0.1)  # as in the simulations for 0.3 h / Mpc
    assert np.all(np.diff(ratio[(K > 0.15) & (K < 10.0)]) > 0.0)


def test_slope_and_curvature_of_a_gaussian_average():
    # for Delta^2 = k^m the variance goes as R^-m: the effective index of Eq. (A5) is m - 3 and there is no curvature
    ln_k, delta = np.linspace(-14.0, 14.0, 4001), np.exp(1.6 * np.linspace(-14.0, 14.0, 4001))
    variance, first, second = _smoothed(delta[None], ln_k, np.array([0.3]))
    assert 2.0 * first / variance == pytest.approx(1.6, rel=1e-9)
    assert (first - second) / variance + (first / variance) ** 2 == pytest.approx(0.0, abs=1e-9)


def test_dark_energy_that_changes_raises_the_haloes():
    plain = nonlinear_power(K, linear(1.0), 0.31)
    moving = nonlinear_power(K, linear(1.0), 0.31, 0.1 * 0.69)
    assert np.all(moving[(K > 0.5) & (K < 5.0)] > plain[(K > 0.5) & (K < 5.0)] * 1.005)
    assert moving[K < 0.01] == pytest.approx(plain[K < 0.01], rel=1e-4)


def test_wrong_input():
    with pytest.raises(ValueError, match="wavenumbers"):
        nonlinear_power(K[::-1], linear(1.0), 0.3)
    with pytest.raises(ValueError, match="positive"):
        nonlinear_power(K, -linear(1.0), 0.3)
    with pytest.raises(ValueError, match="omega_matter"):
        nonlinear_power(K, linear(1.0), 0.0)
