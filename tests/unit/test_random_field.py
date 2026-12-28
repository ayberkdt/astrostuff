"""Gaussian fields, displacements, tides and the Zel'dovich approximation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jv

from kozmos.cosmology import random_field as rf

N, BOX = 32, 50.0


def _wave(amplitude=0.4):
    x = np.arange(N) * BOX / N
    return np.broadcast_to((amplitude * np.cos(2 * np.pi * x / BOX))[:, None, None], (N, N, N)), x


def test_power_spectrum_of_the_random_field():
    def power(k):
        return 300.0 * np.exp(-((k / 0.8) ** 2))

    rng = np.random.default_rng(7)
    k1 = 2 * np.pi * np.fft.fftfreq(N, BOX / N)
    k = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k1[None, None, :] ** 2)
    measured = np.zeros((N, N, N))
    for _ in range(60):
        delta = rf.gaussian_random_field(power, N, BOX, rng=rng)
        assert abs(delta.mean()) < 1e-12
        measured += np.abs(np.fft.fftn(delta)) ** 2 * BOX**3 / N**6 / 60
    for low, high in ((0.1, 0.3), (0.3, 0.6), (0.6, 1.0)):
        shell = (k > low) & (k < high)
        error = np.sqrt(2.0 / 60 / np.count_nonzero(shell))
        assert np.mean(measured[shell] / power(k[shell])) == pytest.approx(1.0, abs=4 * error)
    with pytest.raises(ValueError, match="4 cells"):
        rf.gaussian_random_field(power, 2, BOX, rng=rng)


def test_displacement_and_tide_of_a_plane_wave():
    delta, x = _wave()
    k = 2 * np.pi / BOX
    s = rf.displacement_field(delta, BOX)
    assert np.allclose(s[0, :, 3, 5], -0.4 / k * np.sin(k * x), atol=1e-12) and np.allclose(s[1:], 0.0, atol=1e-12)
    tide = rf.tidal_tensor(delta, BOX)
    assert np.allclose(tide[0, 0], delta, atol=1e-13) and np.allclose(tide[1:], 0.0, atol=1e-13)


def test_trace_symmetry_and_derivative_of_the_tide():
    delta = rf.gaussian_random_field(lambda k: np.exp(-(k**2)), N, BOX, rng=np.random.default_rng(1))
    tide = rf.tidal_tensor(delta, BOX)
    assert np.allclose(np.trace(tide), delta, atol=1e-12) and np.array_equal(tide[0, 2], tide[2, 0])
    s = rf.displacement_field(delta, BOX)
    k = 2 * np.pi * np.fft.fftfreq(N, BOX / N)
    k[N // 2] = 0.0
    derivative = np.fft.ifft(1j * k[None, :, None] * np.fft.fft(s[0], axis=1), axis=1).real
    assert np.allclose(derivative, -tide[0, 1], atol=1e-12)


def test_cloud_in_cell():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 2.0, (3, 500)) * BOX
    delta = rf.cloud_in_cell(x, N, BOX)
    assert abs(delta.mean()) < 1e-12 and delta.min() >= -1.0
    # one particle: total weight 1, centre of mass at its position
    one = (rf.cloud_in_cell(np.array([[10.3], [20.1], [30.9]]), N, BOX) + 1.0) / N**3
    grid = np.indices((N, N, N)) * BOX / N
    assert np.count_nonzero(one) == 8 and np.sum(one) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(np.sum(one * grid, axis=(1, 2, 3)), [10.3, 20.1, 30.9], rtol=1e-12)
    assert np.allclose(rf.cloud_in_cell(grid, N, BOX), 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="shape"):
        rf.cloud_in_cell(np.zeros((2, 5)), N, BOX)


def test_zeldovich_approximation_of_a_plane_wave():
    """For x = q - (A/k) sin(k q) the m-th harmonic of the density has the amplitude 2 J_m(m A), before the flows cross."""
    n, amplitude, growth = 64, 0.4, 1.5
    x = np.arange(n) * BOX / n
    cube = np.broadcast_to((amplitude * np.cos(2 * np.pi * x / BOX))[:, None, None], (n, n, n))
    assert np.allclose(rf.zeldovich_density(cube, BOX, 0.0), 0.0, atol=1e-12)
    density = rf.zeldovich_density(cube, BOX, growth)
    harmonics = 2.0 * np.fft.rfft(density[:, 0, 0]).real / n
    m = np.arange(1, 7)
    window = np.sinc(m / n) ** 2  # of the cloud-in-cell assignment, [Sefusatti2016] Eq. (27)
    assert np.allclose(harmonics[m] / window, 2.0 * jv(m, m * growth * amplitude), atol=7e-3)
    assert density.max() > 1.3  # linear theory: 0.6


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="cube"):
        rf.displacement_field(np.zeros((4, 4, 5)), BOX)
    with pytest.raises(ValueError, match="cube"):
        rf.tidal_tensor(np.zeros((8, 8)), BOX)
