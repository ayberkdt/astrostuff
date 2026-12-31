"""Errors of the third lot of ``verification/planted.py`` that nobody had noticed.

The lot is a sample of 450 errors, drawn after the tests for the second one had been written; what the tests of that time found
is on ``verification/README.md``. The errors that they missed are caught here.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from kozmos.astrometry.wcs import _angular_separation_arcsec
from kozmos.black_holes import hawking_mass_loss_rate_kg_s
from kozmos.cmb import lens_spectra
from kozmos.core._differentiation import NotAnalyticError
from kozmos.cosmology.power_spectrum import top_hat_window
from kozmos.inversion import linear_data, strict_range
from kozmos.mechanics import generalized_forces
from kozmos.nucleosynthesis import plasma
from kozmos.nucleosynthesis.light_elements import _Network, _weak_splines
from kozmos.photometry import background_map, estimate_background
from kozmos.relativity import light_ring_charge, light_ring_field, schwarzschild_metric
from kozmos.star_formation import free_fall_sfr_surface_density
from kozmos.topology import find_zeros, winding_number


def test_angles_between_directions_far_from_the_equator():
    """The angle from the cross and the scalar product of two unit vectors, a hundredth of a second to half a circle apart."""
    rng = np.random.default_rng(12)
    ra, dec = rng.uniform(0.0, 360.0, 200), np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 200)))
    step = 10.0 ** rng.uniform(-5.5, 2.0, 200)
    other_ra, other_dec = (
        ra + step * rng.uniform(-1.0, 1.0, 200),
        np.clip(dec + step * rng.uniform(-1.0, 1.0, 200), -90, 90),
    )

    def direction(a, d):
        a, d = np.radians(a), np.radians(d)
        return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=1)

    one, two = direction(ra, dec), direction(other_ra, other_dec)
    expected = np.degrees(np.arctan2(np.linalg.norm(np.cross(one, two), axis=1), np.sum(one * two, axis=1))) * 3600.0
    assert _angular_separation_arcsec(ra, dec, other_ra, other_dec) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_every_species_that_a_black_hole_emits_adds_to_its_loss():
    """The three printed coefficients 8.1830, 3.3638 and 0.3836, seen as ratios to the loss by one kind of graviton."""
    one = hawking_mass_loss_rate_kg_s(1e12, spin_half=0.0, spin_one=0.0, spin_two=1.0)
    for count in (0.5, 1.0, 2.0, 3.0):
        light = hawking_mass_loss_rate_kg_s(1e12, spin_half=0.0, spin_one=count, spin_two=0.0)
        matter = hawking_mass_loss_rate_kg_s(1e12, spin_half=count, spin_one=0.0, spin_two=0.0)
        assert light / one == pytest.approx(3.3638 * count / 0.3836, rel=1e-13, abs=0.0)
        assert matter / one == pytest.approx(8.1830 * count / 0.3836, rel=1e-13, abs=0.0)


def test_a_single_number_is_no_spectrum():
    ell = np.arange(40.0)
    good = 1.0 / (1.0 + ell) ** 2
    with pytest.raises(ValueError, match="array of finite numbers"):
        lens_spectra(1.0, good, good, good, 20)


def test_the_window_of_a_sphere_close_to_zero():
    """3 (sin x - x cos x) / x^3 as a series in exact numbers, up to a term of 1e-25."""
    for x in (0.001, 0.01, 0.0499):
        square, term, total = Fraction(x) ** 2, Fraction(1), Fraction(1)
        for n in range(1, 9):
            term = -term * square / (2 * n * (2 * n + 3))
            total += term
        assert top_hat_window(x) == pytest.approx(float(total), rel=3e-16, abs=0.0)


def test_forces_know_the_time():
    def lagrangian(q, v, t):
        return 0.5 * v[0] ** 2 - 0.5 * (1.0 + t) * q[0] ** 2

    assert generalized_forces(lagrangian, [0.4], [7.0], 2.0) == pytest.approx([-1.2], rel=1e-12, abs=0.0)
    assert generalized_forces(lagrangian, [0.4], [7.0]) == pytest.approx([-0.4], rel=1e-12, abs=0.0)


def test_a_limit_of_zero_is_zero_in_any_unit():
    """Data that allow the function to vanish at a place, and a weight that is a million or a millionth."""
    x = np.linspace(0.0, 1.0, 40)
    kernels = np.exp(-0.5 * ((x - np.linspace(0.0, 1.0, 6)[:, None]) / 0.12) ** 2) / 40.0
    noise = np.array([0.2, -0.9, 0.4, 0.7, -0.3, -0.1])
    data = linear_data(x, kernels, kernels @ (1.0 + np.sin(5.0 * x) ** 2) + 0.02 * noise, np.full(6, 0.02))
    place = np.zeros(40)
    place[17] = 1.0
    top = strict_range(data, place, 12.0)[1].value
    for unit in (1e-6, 1.0, 1e6):
        low, high = strict_range(data, unit * place, 12.0)
        assert low.value == 0.0 and low.extreme[17] == 0.0
        assert high.value == pytest.approx(unit * top, rel=1e-3, abs=0.0)


def test_the_derivatives_for_the_implicit_steps_are_those_of_the_rates():
    """The steps would still end at the right abundances with a wrong matrix, only later or not at all."""
    network = _Network(0.0224, 3.044, _weak_splines(879.4, True), {}, None)

    def compare(t9, y, columns, rows, small):
        x = float(np.log(t9 * 1e9))
        matrix = network.jacobian(x, y)
        for j in columns:
            step = 0.3 * np.eye(y.size)[j]  # the rates are quadratic, so the difference is exact for any step
            slope = (network.rate(x, y + step) - network.rate(x, y - step)) / 0.6
            assert matrix[rows, j] == pytest.approx(slope[rows], rel=1e-9, abs=small * np.max(np.abs(matrix)))

    everything = slice(None)
    for t9 in (0.3, 1.0, 5.0):
        compare(t9, np.array([0.15, 0.85, 1e-3, 1e-5, 2e-5, 0.02, 1e-9, 1e-10]), range(8), everything, 1e-12)
    # neutrons and protons alone, while they still turn into each other: no large rate hides the weak ones
    for t9 in (5.0, 20.0):
        compare(t9, np.array([0.4, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (0, 1), slice(0, 2), 0.0)


def test_an_image_smaller_than_a_cell_has_one_background():
    rng = np.random.default_rng(3)
    image = np.vstack([rng.normal(10.0, 1.0, (20, 40)), rng.normal(20.0, 1.0, (20, 40))])
    level, noise = background_map(image, cell=64)
    expected = estimate_background(image)
    assert level == pytest.approx(np.full(image.shape, expected[0]), rel=1e-12)
    assert noise == pytest.approx(np.full(image.shape, expected[1]), rel=1e-12)
    halves, _ = background_map(image, cell=20, filter_size=1)
    assert halves[0, 0] == pytest.approx(10.0, abs=0.5) and halves[-1, 0] == pytest.approx(20.0, abs=0.5)


def test_the_derivative_of_the_potential_for_light_rings_is_checked_on_demand():
    def real_only(x):
        return schwarzschild_metric(np.real(x), 1.0)

    assert light_ring_field(real_only, 5.0, 1.2, check=False).tolist() == [0.0, 0.0]
    with pytest.raises(NotAnalyticError):
        light_ring_field(real_only, 5.0, 1.2)


@pytest.mark.parametrize("margin", [0.0, 1.6, 3.0, float("nan")])
def test_the_margin_at_the_axis_leaves_something(margin):
    with pytest.raises(ValueError, match="axis_margin"):
        light_ring_charge(lambda x: schwarzschild_metric(x, 1.0), (2.1, 60.0), axis_margin=margin)


def test_zeros_are_looked_for_from_the_middle_of_every_cell():
    """Four zeros, two by two cells and no refinement: the corners alone lead to one of them."""
    places = np.array([[2.32, 1.61], [2.83, 1.3], [4.83, 0.98], [5.29, 2.44]])

    def field(p):
        real, imaginary = 1.0, 0.0
        for a, b in places:
            u, v = p[0] - a, p[1] - b
            real, imaginary = real * u - imaginary * v, real * v + imaginary * u
        return np.array([real, imaginary])

    census = find_zeros(field, (2.0, 6.0), (0.0, 3.0), cells=2, refinements=0)
    assert census.zeros == pytest.approx(places, abs=1e-9)
    assert census.indices == (1, 1, 1, 1) and census.balanced


def test_a_closed_line_between_two_points_is_no_contour():
    with pytest.raises(ValueError, match="at least three"):
        winding_number(lambda p: np.array([p[0], p[1]]), [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])


def test_shares_above_one_are_refused():
    assert free_fall_sfr_surface_density(100.0, 1e7, 1.0, 1.0) == pytest.approx(10.0, rel=1e-13)
    for efficiency, fraction in ((1.01, 0.5), (0.01, 1.01), (-0.01, 0.5), (0.01, 0.0)):
        with pytest.raises(ValueError, match="must be in the range"):
            free_fall_sfr_surface_density(100.0, 1e7, efficiency, fraction)


def test_the_quadrature_of_the_electron_plasma_is_exact_for_polynomials():
    """Eighty nodes integrate every power up to 159; the first and the last of them, and some between."""
    for power in (0, 1, 2, 10, 40, 80, 120, 158):
        exact = 2.0 / (power + 1) if power % 2 == 0 else 0.0
        assert plasma._WEIGHTS @ plasma._NODES**power == pytest.approx(exact, abs=1e-14)
