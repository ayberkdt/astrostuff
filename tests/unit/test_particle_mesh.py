"""The particle-mesh code against exact solutions: Poisson equation, Newton's law, growth, Zel'dovich's plane wave."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.history import linear_growth
from kozmos.cosmology.particle_mesh import (
    Particles,
    evolve,
    lagrangian_growth,
    lagrangian_start,
    mesh_force,
    mesh_potential,
)


def einstein_de_sitter(z):
    return (1.0 + np.asarray(z, dtype=float)) ** 1.5


def concordance(z):
    return np.sqrt(0.3 * (1.0 + np.asarray(z, dtype=float)) ** 3 + 0.7)


def test_the_growth_functions():
    for a in (0.02, 0.3, 1.0):
        growth = lagrangian_growth(a, einstein_de_sitter, 1.0)
        assert growth.first == pytest.approx(a, rel=1e-9)
        assert growth.second == pytest.approx(-3.0 / 7.0 * a**2, rel=1e-8)
        # a^2 dD/dt = a^3 E dD/da with E = a^(-3/2)
        assert growth.first_momentum == pytest.approx(a**1.5, rel=1e-8)
        assert growth.second_momentum == pytest.approx(-6.0 / 7.0 * a**2.5, rel=1e-8, abs=0.0)
    for a in (0.1, 0.5, 1.0):
        growth, linear = lagrangian_growth(a, concordance, 0.3), linear_growth(1.0 / a - 1.0, concordance, 0.3)
        assert growth.first == pytest.approx(linear.factor, rel=1e-7)
        assert growth.first_momentum == pytest.approx(
            a**2 * concordance(1.0 / a - 1.0) * linear.rate * linear.factor, rel=1e-7
        )
    # the known weak dependence on the matter density, D_2 = -3/7 D_1^2 Omega_m(a)^(-1/143)
    assert growth.second == pytest.approx(-3.0 / 7.0 * 0.3 ** (-1.0 / 143.0), rel=3e-4)
    with pytest.raises(ValueError, match="scale factor"):
        lagrangian_growth(1.2, concordance, 0.3)


def test_the_potential_satisfies_the_difference_equation():
    rng = np.random.default_rng(4)
    for n, precision in ((12, np.float64), (15, np.float64), (12, np.float32)):
        delta = rng.normal(size=(n, n, n)).astype(precision)
        delta -= delta.mean()
        box = 3.0
        phi = mesh_potential(delta, box)
        assert phi.dtype == precision
        laplacian = sum(np.roll(phi, s, axis) for axis in range(3) for s in (1, -1)) - 6.0 * phi
        assert np.allclose(laplacian * (n / box) ** 2, delta, atol=1e-12 if precision == np.float64 else 1e-4)
    # one Fourier mode: -delta / k^2 with the wavenumber of the difference operator
    n, mode = 16, 3
    wave = np.broadcast_to(np.cos(2.0 * np.pi * mode * np.arange(n) / n)[:, None, None], (n, n, n))
    k2 = (2.0 - 2.0 * np.cos(2.0 * np.pi * mode / n)) * n**2
    assert np.allclose(mesh_potential(wave, 1.0), -wave / k2, atol=1e-15)


def test_no_net_force_and_no_force_of_a_particle_on_itself():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 7.0, size=(3, 500))
    g = mesh_force(x, 20, 7.0)
    assert np.max(np.abs(g.sum(axis=1))) < 1e-12 * np.sum(np.abs(g))
    alone = mesh_force(rng.uniform(0.0, 7.0, size=(3, 1)), 20, 7.0)
    assert np.max(np.abs(alone)) < 1e-12 * np.max(np.abs(g)) * 500
    single = mesh_force(x, 20, 7.0, single_precision=True)
    assert np.max(np.abs(single - g)) < 1e-5 * np.max(np.abs(g))


def test_two_particles_attract_each_other_as_newton_says():
    """delta of one of two particles is V / 2 times a point mass: g = V / (8 pi r^2) - r / 6 with the uniform background."""
    rng = np.random.default_rng(6)
    n, box = 32, 32.0
    mean, scatter = {}, {}
    for r in (0.5, 2.0, 4.0, 8.0):
        ratios = []
        for _ in range(60):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            first = rng.uniform(0.0, box, size=3)
            g = mesh_force(np.mod(np.column_stack([first, first + r * direction]), box), n, box)
            ratios.append(g[:, 0] @ direction / (box**3 / (8.0 * np.pi * r**2) - r / 6.0))
        mean[r], scatter[r] = np.mean(ratios), np.std(ratios)
    assert mean[0.5] < 0.15  # inside one cell there is hardly any force
    assert abs(mean[2.0] - 1.0) < 0.06 and scatter[2.0] < 0.2
    assert abs(mean[4.0] - 1.0) < 0.02 and scatter[4.0] < 0.06
    assert abs(mean[8.0] - 1.0) < 0.005 and scatter[8.0] < 0.02


def _plane_wave(n, amplitude, mode=1):
    """delta = amplitude cos(k x) along the first axis, box of side 1."""
    return np.broadcast_to(amplitude * np.cos(2.0 * np.pi * mode * np.arange(n) / n)[:, None, None], (n, n, n)).copy()


def test_a_plane_wave_follows_the_exact_solution_until_the_flows_cross():
    """Zel'dovich's solution x = q - D grad phi is exact in one dimension; the flows cross for D * amplitude = 1."""
    n = 32
    delta = _plane_wave(n, 0.8)
    start = lagrangian_start(delta, 1.0, 0.1, concordance, 0.3)
    end = evolve(start, np.linspace(0.12, 1.0, 45), concordance, 0.3, 2 * n, 1.0)
    exact = lagrangian_start(delta, 1.0, 1.0, concordance, 0.3)
    difference = end.positions - exact.positions
    difference -= np.round(difference)
    largest = np.max(np.abs(delta)) / (2.0 * np.pi)  # largest displacement
    assert np.max(np.abs(difference)) < 0.01 * largest
    momentum = lagrangian_growth(1.0, concordance, 0.3).first_momentum * largest
    assert np.max(np.abs(end.momenta - exact.momenta)) < 0.03 * momentum


@pytest.mark.parametrize("mode", [1, 2, 4])
@pytest.mark.parametrize(("e_function", "omega_m"), [(einstein_de_sitter, 1.0), (concordance, 0.3)])
def test_small_perturbations_grow_as_linear_theory_says(e_function, omega_m, mode):
    """Waves of 24, 12 and 6 particles, 2 cells per particle: 0.2 %."""
    n, amplitude = 24, 1e-3
    start = lagrangian_start(_plane_wave(n, amplitude, mode), 1.0, 0.05, e_function, omega_m)
    end = evolve(start, np.geomspace(0.054, 1.0, 40), e_function, omega_m, 2 * n, 1.0)
    q, k = np.arange(n) / n, 2.0 * np.pi * mode
    displacement = end.positions[0].reshape(n, n, n)[:, 0, 0] - q
    displacement -= np.round(displacement)
    growth = -displacement @ np.sin(k * q) / (0.5 * n) * k / amplitude
    assert growth == pytest.approx(1.0, abs=2.5e-3)


def test_the_second_order_start_removes_the_leading_error():
    """Crossed waves: the simulation departs from the second-order solution much less than from the first-order one."""
    n = 16
    q = np.arange(n) / n
    waves = 0.06 * (
        np.cos(2.0 * np.pi * q)[:, None, None]
        + np.cos(2.0 * np.pi * q)[None, :, None]
        + np.cos(2.0 * np.pi * q)[None, None, :]
    )
    start = lagrangian_start(waves, 1.0, 0.02, einstein_de_sitter, 1.0)
    end = evolve(start, np.geomspace(0.022, 1.0, 60), einstein_de_sitter, 1.0, 2 * n, 1.0)

    def distance(order):
        d = end.positions - lagrangian_start(waves, 1.0, 1.0, einstein_de_sitter, 1.0, order=order).positions
        d -= np.round(d)
        return np.sqrt(np.mean(d**2))

    assert distance(2) < 0.1 * distance(1)


def test_momentum_is_conserved_and_time_can_be_reversed():
    rng = np.random.default_rng(7)
    delta = rng.normal(size=(8, 8, 8)) * 0.5
    start = lagrangian_start(delta - delta.mean(), 1.0, 0.2, concordance, 0.3)
    end = evolve(start, [0.25, 0.3, 0.35], concordance, 0.3, 16, 1.0)
    assert np.max(np.abs(end.momenta.sum(axis=1) - start.momenta.sum(axis=1))) < 1e-12 * np.sum(np.abs(end.momenta))
    assert end.a == 0.35 and np.all((end.positions >= 0.0) & (end.positions < 1.0))
    # the steps are symmetric: with reversed momenta and the times read backwards the particles return
    from kozmos.cosmology.particle_mesh import _factors

    x, p, a = end.positions.copy(), end.momenta.copy(), 0.35
    for a_next in (0.3, 0.25, 0.2):
        middle = np.sqrt(a * a_next)
        p += 0.45 * _factors(a, middle, concordance)[0] * mesh_force(x, 16, 1.0)
        x = np.mod(x + _factors(a, a_next, concordance)[1] * p, 1.0)
        p += 0.45 * _factors(middle, a_next, concordance)[0] * mesh_force(x, 16, 1.0)
        a = a_next
    back = x - start.positions
    assert np.max(np.abs(back - np.round(back))) < 1e-12


def test_misuse_is_refused():
    state = Particles(0.5, np.zeros((3, 8)), np.zeros((3, 8)))
    for bad in ([0.4], [0.6, 0.55], []):
        with pytest.raises(ValueError, match="scale factors"):
            evolve(state, bad, concordance, 0.3, 8, 1.0)
    with pytest.raises(ValueError, match="shape"):
        mesh_force(np.zeros((8, 3)), 8, 1.0)
    with pytest.raises(ValueError, match="at least 4"):
        mesh_force(np.zeros((3, 8)), 2, 1.0)
    with pytest.raises(ValueError, match="cube"):
        mesh_potential(np.zeros((4, 4)), 1.0)
    with pytest.raises(ValueError, match="order"):
        lagrangian_start(np.zeros((4, 4, 4)), 1.0, 0.1, concordance, 0.3, order=3)
