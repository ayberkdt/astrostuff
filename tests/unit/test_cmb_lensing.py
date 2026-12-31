"""Wigner functions and the lensing of the spectra."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import eval_legendre, spherical_jn

from kozmos.cmb import lens_spectra, reduced_wigner_d
from kozmos.cmb._tools import gauss_legendre, spherical_bessel_table


def test_spherical_bessel_table():
    orders = np.array([0, 1, 2, 7, 40, 300])
    x = np.concatenate([[0.0, 1e-3], np.linspace(0.5, 900.0, 700)])
    j, d = spherical_bessel_table(orders, x)
    for i, ell in enumerate(orders):
        assert j[i] == pytest.approx(spherical_jn(ell, x), abs=2e-14)
        assert d[i] == pytest.approx(spherical_jn(ell, x, derivative=True), abs=2e-14)
    alone, _ = spherical_bessel_table(np.array([5]), x)
    assert alone[0] == pytest.approx(spherical_jn(5, x), abs=2e-14)


def test_gauss_legendre():
    x, w = gauss_legendre(40)
    a, b = np.polynomial.legendre.leggauss(40)
    assert np.sort(x) == pytest.approx(a, abs=1e-14)
    assert np.sum(w * x**20) == pytest.approx(2 / 21, rel=1e-13, abs=0.0)
    assert np.sort(w) == pytest.approx(np.sort(b), rel=1e-11, abs=0.0)
    with pytest.raises(ValueError, match="even"):
        gauss_legendre(5)


def test_wigner_closed_forms():
    x = np.linspace(-1.0, 1.0, 41)
    beta = np.arccos(x)
    assert reduced_wigner_d(30, 0, 0, x)[30] == pytest.approx(eval_legendre(30, x), abs=1e-13)
    one = reduced_wigner_d(2, 1, 1, x)
    assert one[1] == pytest.approx((1 + x) / 2, abs=1e-14)
    assert one[2] == pytest.approx((1 + x) * (2 * x - 1) / 2, abs=1e-14)
    assert reduced_wigner_d(1, 1, 0, x)[1] == pytest.approx(-np.sin(beta) / np.sqrt(2), abs=1e-14)
    assert reduced_wigner_d(2, 2, 0, x)[2] == pytest.approx(np.sqrt(6) / 4 * np.sin(beta) ** 2, abs=1e-14)
    assert reduced_wigner_d(2, 2, -2, x)[2] == pytest.approx(((1 - x) / 2) ** 2, abs=1e-14)
    assert np.all(reduced_wigner_d(3, 4, 0, x) == 0.0)
    # symmetries: d_{mn} = d_{-n,-m} = (-1)^(m-n) d_{nm}
    a = reduced_wigner_d(12, 3, -1, x)
    assert a == pytest.approx(reduced_wigner_d(12, 1, -3, x), abs=1e-13)
    assert a == pytest.approx(reduced_wigner_d(12, -1, 3, x), abs=1e-13)


def test_wigner_is_a_rotation():
    # the matrix d^l is orthogonal, and functions of different l are orthogonal on the sphere
    ell, x = 6, np.array([0.3])
    m = np.array([[reduced_wigner_d(ell, i, k, x)[ell, 0] for k in range(-ell, ell + 1)] for i in range(-ell, ell + 1)])
    assert m @ m.T == pytest.approx(np.eye(2 * ell + 1), abs=1e-13)
    nodes, w = gauss_legendre(60)
    d = reduced_wigner_d(20, 2, -2, nodes)[2:]
    gram = (d * w) @ d.T
    assert gram == pytest.approx(np.diag(2.0 / (2 * np.arange(2, 21) + 1)), abs=1e-13)
    with pytest.raises(ValueError, match="between -1 and 1"):
        reduced_wigner_d(3, 0, 0, 1.5)


@pytest.fixture(scope="module")
def toy():
    ell = np.arange(901.0)
    s = np.maximum(ell * (ell + 1), 1.0)
    tt = 6000.0 / s * (1 + 0.8 * np.cos(ell / 45.0)) * np.exp(-((ell / 350.0) ** 2))
    ee = 30.0 / s * (1 - 0.8 * np.cos(ell / 45.0)) * (ell / 300.0) ** 2 * np.exp(-((ell / 350.0) ** 2))
    te = -0.5 * np.sqrt(tt * ee) * np.sin(ell / 45.0)
    for c in (tt, te, ee):
        c[:2] = 0.0
    potential = 6e-7 / s**2 / (1 + (ell / 60.0) ** 1.6)
    potential[0] = 0.0
    return ell, tt, te, ee, potential


def test_no_lens_no_change(toy):
    ell, tt, te, ee, potential = toy
    out = lens_spectra(tt, te, ee, 0.0 * potential, 700)
    for new, old in zip(out[:3], (tt, te, ee), strict=True):
        assert new[2:] == pytest.approx(old[2:701], rel=1e-9, abs=1e-15)
    assert np.max(np.abs(out[3])) < 1e-15


def test_lensing_moves_power_but_creates_none(toy):
    ell, tt, te, ee, potential = toy
    a, _, e, b = lens_spectra(tt, te, ee, potential, 899)
    weight = 2 * ell[:900] + 1
    assert np.sum(weight * a) == pytest.approx(np.sum(weight * tt[:900]), rel=2e-4)
    assert np.sum(weight * (e + b)) == pytest.approx(np.sum(weight * ee[:900]), rel=1e-3)
    assert np.all(b[2:700] > 0.0)
    # the peaks become smoother: the relative change is opposite to the oscillation
    ratio = a[250:650] / tt[250:650] - 1.0
    wiggle = np.cos(ell[250:650] / 45.0)
    assert np.corrcoef(ratio, wiggle)[0, 1] < -0.5


def test_first_order_in_the_potential(toy):
    _, tt, te, ee, potential = toy
    small = lens_spectra(tt, te, ee, 1e-3 * potential, 600)
    smaller = lens_spectra(tt, te, ee, 5e-4 * potential, 600)
    change, half = small[3][50:600], smaller[3][50:600]
    assert change == pytest.approx(2.0 * half, rel=1e-3, abs=0.0)


def test_several_spectra_behind_the_same_lenses(toy):
    _, tt, te, ee, potential = toy
    even = np.arange(901) % 2 == 0
    parts = [np.stack([c * even, c * ~even]) for c in (tt, te, ee)]
    together = lens_spectra(*parts, potential, 300)
    whole = lens_spectra(tt, te, ee, potential, 300)
    for a, b in zip(together, whole, strict=True):
        assert a.shape == (2, 301)
        assert a.sum(axis=0) == pytest.approx(b, rel=1e-10, abs=1e-16)
    alone = lens_spectra(*(c[1] for c in parts), potential, 300)
    assert together[3][1] == pytest.approx(alone[3], rel=1e-10, abs=1e-18)


def test_distant_pairs_hardly_matter(toy):
    _, tt, te, ee, potential = toy
    near = lens_spectra(tt, te, ee, potential, 700)
    everything = lens_spectra(tt, te, ee, potential, 700, largest_angle_rad=np.pi)
    size = np.sqrt(everything[0][2:] * everything[2][2:])
    for i in (0, 2):
        assert near[i][30:] == pytest.approx(everything[i][30:], rel=1e-4)
    assert np.max(np.abs(near[1][2:] - everything[1][2:])[28:] / size[28:]) < 1e-4
    assert near[3][30:] == pytest.approx(everything[3][30:], rel=2e-3)


def test_guards(toy):
    _, tt, te, ee, potential = toy
    with pytest.raises(ValueError, match="one lensing potential"):
        lens_spectra(tt, te, ee, np.stack([potential, potential]), 100)
    with pytest.raises(ValueError, match="same shape"):
        lens_spectra(tt, te[:-1], ee, potential, 100)
    with pytest.raises(ValueError, match="l_max"):
        lens_spectra(tt, te, ee, potential, 5000)
    with pytest.raises(ValueError, match="finite"):
        lens_spectra(tt, te, ee, np.nan * potential, 100)
    with pytest.raises(ValueError, match="angle"):
        lens_spectra(tt, te, ee, potential, 100, largest_angle_rad=0.0)
