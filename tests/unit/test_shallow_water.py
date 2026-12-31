"""kozmos.waves.shallow_water: Matsuno's closed solutions, and the two waves that every equator must have."""

import numpy as np
import pytest

from kozmos.topology import berry_curvature, monopole_charges
from kozmos.waves import (
    equatorial_wave_frequencies,
    shallow_water_matrix,
    waves_at_frequency,
    zonal_waves,
)


def test_the_three_bands_of_the_f_plane():
    for k, f, m, c in ((0.3, 1.1, -0.7, 1.0), (2.0, -0.4, 0.1, 3.0)):
        expected = np.sqrt(f**2 + c**2 * (k**2 + m**2))
        assert np.allclose(np.linalg.eigvalsh(shallow_water_matrix(k, f, m, c)), [-expected, 0.0, expected], atol=1e-13)


def test_curvature_and_charges_of_delplace_marston_and_venaille():
    """[Delplace2017] figure 3 and its caption, for waves exp(i (omega t - k x - m y)) and the order (k, m, f)."""
    c, f = 1.7, -0.6

    def family(p):
        return np.conj(np.array(shallow_water_matrix(p[0], p[2], p[1], c)))

    def plane(p):  # conj() of a series with real coefficients in p
        z = 0.0 * (p[0] + p[1])
        return np.array([[z, c * p[0], c * p[1]], [c * p[0], z, -1j * f + z], [c * p[1], 1j * f + z, z]])

    for k, m in ((0.0, 0.0), (0.4, -0.2), (1.5, 0.3)):
        size = f * c**2 / (f**2 + c**2 * (k**2 + m**2)) ** 1.5
        assert np.allclose(berry_curvature(plane, [k, m])[:, 0, 1], [-size, 0.0, size], atol=1e-13)
    assert monopole_charges(family, [0.0, 0.0, 0.0], 1.0).values == (-2, 0, 2)


def test_matsunos_frequencies_solve_his_equation():
    k = np.linspace(-6.0, 6.0, 25)
    for n in (1, 2, 7):
        omega = equatorial_wave_frequencies(k, n)
        assert omega.shape == (3, 25)
        assert np.all(np.diff(omega, axis=0) > 0.0)
        assert np.max(np.abs(omega**3 - (k**2 + 2 * n + 1) * omega - k)) < 1e-11
    yanai = equatorial_wave_frequencies(k, 0)
    assert np.max(np.abs(yanai**2 - k * yanai - 1.0)) < 1e-12
    assert np.array_equal(equatorial_wave_frequencies(k, -1)[0], k)
    rossby = equatorial_wave_frequencies(1e6, 3)[1]
    assert rossby == pytest.approx(-1e6 / (1e12 + 7.0), rel=1e-12, abs=0.0)  # no loss of digits
    with pytest.raises(ValueError):
        equatorial_wave_frequencies(1.0, -2)


def test_the_discrete_operator_converges_to_matsunos_frequencies():
    k = 0.8
    exact = np.sort(np.concatenate([equatorial_wave_frequencies(k, n) for n in range(-1, 5)]))
    exact = exact[np.abs(exact) > 0.06]
    errors = []
    for points in (100, 200, 400):
        waves = zonal_waves(k, lambda y: y, 9.0, points=points)
        near = waves.frequencies[waves.inside(6.0) > 0.99]
        errors.append(max(np.min(np.abs(near - omega)) for omega in exact))
    assert errors[2] < 3e-3
    assert 3.6 < errors[0] / errors[1] < 4.4
    assert 3.6 < errors[1] / errors[2] < 4.4


def test_the_shape_of_the_kelvin_wave():
    waves = zonal_waves(1.0, lambda y: y, 8.0, points=320)
    i = np.flatnonzero((np.abs(waves.frequencies - 1.0) < 1e-6) & (waves.inside(4.0) > 0.99))
    assert i.size == 1
    eta, u, v = (a[i[0]] for a in (waves.elevation, waves.eastward, waves.northward))
    assert np.allclose(eta, u, atol=1e-10)
    assert np.max(np.abs(v)) < 1e-10
    profile = np.exp(-0.5 * waves.y**2)
    assert np.allclose(eta / np.linalg.norm(eta) * np.sign(eta.sum()), profile / np.linalg.norm(profile), atol=2e-3)
    assert waves.energy.sum(axis=1) == pytest.approx(np.ones(len(waves.frequencies)))


def _wavy(y):
    return np.tanh(y) * (1.0 + 0.6 * np.cos(5.0 * y) * np.exp(-(y**2) / 4.0))


@pytest.mark.parametrize(
    ("coriolis", "frequency", "flow"),
    [
        (lambda y: y, 0.7, 2),
        (lambda y: y, 1.3, 2),
        (lambda y: np.tanh(3.0 * y), 0.6, 2),
        (np.sign, 0.5, 2),  # the sharp interface of [TauberDelplaceVenaille2019] figure 3
        (_wavy, 0.7, 2),
        (lambda y: 0.8 * np.sign(y) + 0.3, 0.45, 2),  # f = 1.1 and -0.5
        (lambda y: -np.tanh(y), 0.6, -2),  # a planet that rotates the other way
        (lambda y: 1.0 + 0.3 * np.tanh(y), 0.5, 0),  # no equator
    ],
)
def test_two_waves_run_eastwards_along_every_equator(coriolis, frequency, flow):
    """The charge 2 of the bands is the number of branches in the gap; the walls carry the opposite number."""
    found = waves_at_frequency(frequency, coriolis, 10.0)
    assert found.equatorial_flow == flow
    assert found.wall_flow == -flow
    if flow > 0:
        near = found.k[(found.inside > 0.5) & (found.group_speed > 0.0)]
        assert np.min(np.abs(near - frequency)) < 1e-6  # the Kelvin wave has omega = c k for every profile


def test_wavenumbers_at_given_frequency():
    for omega in (0.7, 1.4):
        found = waves_at_frequency(omega, lambda y: y, 9.0, points=400)
        near = np.sort(found.k[found.inside > 0.5])
        assert np.allclose(near, np.sort([omega, omega - 1.0 / omega]), atol=2e-3)
    # d omega / dk of the Yanai wave: 1 / (1 + 1 / omega^2)
    slow = found.group_speed[np.argmin(np.abs(found.k - (1.4 - 1.0 / 1.4)))]
    assert slow == pytest.approx(1.0 / (1.0 + 1.0 / 1.4**2), rel=2e-3)


def test_wrong_input():
    with pytest.raises(ValueError):
        zonal_waves(1.0, np.sign, -1.0)
    with pytest.raises(ValueError):
        waves_at_frequency(0.0, np.sign, 1.0)
