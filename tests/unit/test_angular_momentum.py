"""Spin of a cloud from the tides around it."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.core.constants import GRAVITATIONAL_CONSTANT
from kozmos.galaxies.angular_momentum import (
    G_KPC_KM2_S2_MSUN,
    halo_spin_parameter,
    second_moments,
    spin_parameter,
    tidal_angular_momentum,
    turnaround_spin_parameter,
)
from kozmos.mechanics.noether import rotation_generator, symmetry_defect


def _tilted_box(rng, n=9):
    """A box of particles with three different sides, turned at random, and a random symmetric tide."""
    x = (np.indices((n, n, n)).reshape(3, -1) - (n - 1) / 2) / n
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a = rng.normal(size=(3, 3))
    return turn @ (x * np.array([[1.0], [0.6], [0.3]])) + rng.normal(size=(3, 1)), 0.1 * (a + a.T)


def test_second_moments():
    x, _ = _tilted_box(np.random.default_rng(1))
    # a row of n points of spacing s has the variance s^2 (n^2 - 1) / 12
    expected = np.sort((np.array([1.0, 0.6, 0.3]) / 9) ** 2 * (81 - 1) / 12)
    assert np.allclose(np.linalg.eigvalsh(second_moments(x)), expected, rtol=1e-12)
    heavy = np.r_[np.ones(x.shape[1]), 0.0]
    assert np.allclose(second_moments(np.c_[x, [9.0, 9.0, 9.0]], heavy), second_moments(x))
    with pytest.raises(ValueError, match="shape"):
        second_moments(x.T)
    with pytest.raises(ValueError, match="weights"):
        second_moments(x, -np.ones(x.shape[1]))


def test_the_formula_and_its_sign_against_a_sum_over_particles():
    """[Schaefer2009] Eq. (25) for x = q - D grad Psi with a quadratic Psi: exact at first order in D.

    The printed Eq. (29) has the opposite sign.
    """
    rng = np.random.default_rng(2)
    for _ in range(5):
        q, psi = _tilted_box(rng)
        a, growth_rate = 0.4, 1.7
        d = q - q.mean(axis=1, keepdims=True)
        velocity = -growth_rate * psi @ q  # dx/dt = -dD/dt grad Psi, grad Psi = Psi_ij q_j
        direct = a**2 * np.mean(np.cross(d, velocity, axis=0), axis=1)
        ours = tidal_angular_momentum(second_moments(q), psi, a**2 * growth_rate)
        assert np.allclose(ours, direct, rtol=1e-12, atol=1e-15) and np.linalg.norm(direct) > 1e-4


def test_the_torque_is_the_violation_of_the_rotation_symmetry():
    """Noether's theorem with a broken symmetry: dL/dt is what is left over when the Lagrangian is rotated."""
    rng = np.random.default_rng(3)
    q, psi = _tilted_box(rng, n=3)
    strength = 1.5  # (3/2) Omega_m H^2 a^2 D: the potential of the tide is strength * Psi
    x = q - q.mean(axis=1, keepdims=True)
    n = x.shape[1]

    def lagrangian(position, velocity, t):
        p = position.reshape(n, 3)
        return (0.5 * np.sum(velocity**2) - strength * np.sum(0.5 * p * (p @ psi))) / n

    velocity = rng.normal(size=3 * n)
    expected = tidal_angular_momentum(second_moments(q), psi, strength)
    for axis in np.eye(3):
        defect = symmetry_defect(lagrangian, x.T.ravel(), velocity, 0.0, rotation_generator(axis))
        assert defect == pytest.approx(axis @ expected, rel=1e-9, abs=1e-12)


def test_no_spin_for_a_sphere_or_an_aligned_cloud():
    q, psi = _tilted_box(np.random.default_rng(4))
    assert np.allclose(tidal_angular_momentum(np.eye(3), psi), 0.0, atol=1e-16)
    moments = second_moments(q)
    _, axes = np.linalg.eigh(moments)
    aligned = axes @ np.diag([0.3, -0.1, 0.2]) @ axes.T
    assert np.allclose(tidal_angular_momentum(moments, aligned), 0.0, atol=1e-16)
    # only the traceless parts count
    shifted = tidal_angular_momentum(moments + 2.0 * np.eye(3), psi - 0.7 * np.eye(3))
    assert np.allclose(shifted, tidal_angular_momentum(moments, psi), atol=1e-14)
    with pytest.raises(ValueError, match="shape"):
        tidal_angular_momentum(np.eye(2), psi)


def test_spin_parameters_of_an_isothermal_sphere_agree():
    """Truncated at R: E = -M V^2 / 2 ([MoMaoWhite1998] Eq. (11)); lambda equals lambda' ([Bullock2001] page 3)."""
    v, r = 200.0, 260.0
    mass = v**2 * r / G_KPC_KM2_S2_MSUN
    spin = 1800.0
    assert spin_parameter(spin, -0.5 * v**2, mass) == pytest.approx(halo_spin_parameter(spin, v, r), rel=1e-12, abs=0.0)
    # a cold disc of flat rotation curve and M = V^2 R / G with l = V R / 2
    assert halo_spin_parameter(0.5 * v * r, v, r) == pytest.approx(0.5 / np.sqrt(2.0), rel=1e-12, abs=0.0)
    assert G_KPC_KM2_S2_MSUN == pytest.approx(4.30091e-6, rel=1e-5)


def test_spin_at_turnaround_from_the_definition_in_physical_units():
    q, psi = _tilted_box(np.random.default_rng(5))
    psi = psi + np.eye(3)
    mpc, msun, km_s = 3.0856775814913673e22, 1.98841e30, 1e3
    g = GRAVITATIONAL_CONSTANT.value
    mean_density = 2.775e11 * 0.7**2 * msun / mpc**3  # matter only
    delta, radius = 2.4, 1.3 * mpc
    moments = second_moments(q) * mpc**2
    mass = 4.0 / 3.0 * np.pi * mean_density * radius**3
    a = 0.6 * (0.75 * np.pi) ** (2 / 3) / delta
    hubble = np.sqrt(8.0 / 3.0 * np.pi * g * mean_density / a**3)
    spin = np.linalg.norm(tidal_angular_momentum(moments, psi, a**2 * a * hubble))  # dD/dt = a H for D = a
    energy = 0.6 * g * mass / (radius * a / (0.75 * np.pi) ** (2 / 3))
    kpc = mpc / 1e3
    expected = spin_parameter(spin / kpc / km_s, energy / km_s**2, g * mass / kpc / km_s**2 / G_KPC_KM2_S2_MSUN)
    assert turnaround_spin_parameter(moments, psi, delta, radius) == pytest.approx(expected, rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="positive"):
        turnaround_spin_parameter(moments, psi, -1.0, radius)
