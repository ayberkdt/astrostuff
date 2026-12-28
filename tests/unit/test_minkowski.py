"""Minkowski functionals of bodies and of Gaussian random fields."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter

from kozmos.topology.minkowski import gaussian_minkowski_functionals, gaussian_wavenumber, minkowski_functionals


def test_a_sphere():
    n, radius, a = 70, 30.0, 0.5
    x = np.arange(n) - (n - 1) / 2
    ball = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2 <= radius**2
    r = radius * a
    exact = np.array([4 / 3 * np.pi * r**3, 4 * np.pi * r**2 / 6, 4 * np.pi * r / (3 * np.pi), 1.0])
    measured = minkowski_functionals(ball, a) * (n * a) ** 3
    assert np.allclose(measured, exact, rtol=0.01) and measured[3] == pytest.approx(1.0, abs=1e-9)


def test_wavenumber_of_plane_waves():
    n, box = 24, 3.0
    x = np.arange(n) * box / n
    k = 2 * np.pi * np.array([2, 3, 1]) / box
    phase = k[0] * x[:, None, None] + k[1] * x[None, :, None] + k[2] * x[None, None, :]
    expected = np.sqrt(np.sum(k**2) / (6 * np.pi))
    assert gaussian_wavenumber(5.0 + np.cos(phase + 0.3), box / n) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="constant"):
        gaussian_wavenumber(np.zeros((4, 4, 4)))


def test_gaussian_field_in_a_periodic_box():
    """The published mean values, with the scatter between boxes as the error."""
    rng = np.random.default_rng(2)
    nu = np.array([-1.6, -0.7, 0.0, 0.7, 1.6])
    measured, predicted = [], []
    for _ in range(8):
        f = gaussian_filter(rng.normal(size=(72,) * 3), 3.0, mode="wrap")
        f /= f.std()
        measured.append([minkowski_functionals(f >= t, periodic=True) for t in nu])
        predicted.append(gaussian_minkowski_functionals(nu, gaussian_wavenumber(f)))
    difference = np.array(measured) - np.array(predicted)
    size = np.abs(np.array(predicted)).max(axis=(0, 1))
    # the lattice cuts off up to 2 % of the curvature of structures of three cells
    assert np.all(np.abs(difference.mean(axis=0)) < 4.5 * difference.std(axis=0, ddof=1) / np.sqrt(8) + 0.02 * size)
    # the test is sharp: the statistical error is a few per cent of the size of each functional
    assert np.all(difference.std(axis=0, ddof=1) / np.sqrt(8) < 0.06 * size)


def test_gaussian_formulas_belong_together():
    """d v_0 / d nu is the density of the Gaussian, and v_3 changes sign at nu = 1."""
    slope, _ = quad(lambda x: np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi), 0.8, np.inf)
    assert gaussian_minkowski_functionals(0.8, 1.0)[0] == pytest.approx(slope, rel=1e-10)
    v = gaussian_minkowski_functionals(np.array([[-1.0, 1.0], [0.0, 2.0]]), 0.4)
    assert v.shape == (2, 2, 4) and np.allclose(v[0, :, 3], 0.0) and v[1, 0, 3] < 0.0 < v[1, 1, 3]
    assert v[0, 0, 2] == -v[0, 1, 2] and v[0, 0, 1] == v[0, 1, 1]


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="three dimensions"):
        minkowski_functionals(np.ones((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="spacing"):
        minkowski_functionals(np.ones((3, 3, 3), dtype=bool), 0.0)
    with pytest.raises(ValueError, match="three dimensions"):
        gaussian_wavenumber(np.ones(5))
