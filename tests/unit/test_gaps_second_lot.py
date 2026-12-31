"""More errors that nobody had noticed: tests written after the second lot of ``verification/planted.py``.

The second lot was drawn after the tests of ``test_gaps_first_lot.py`` had been written, so its share of errors that were found
is an honest measure of the tests of that time. The errors that it showed to be invisible are caught here.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import lsq_linear, minimize

from kozmos.astrometry.wcs import _invert_sip
from kozmos.black_holes.thermodynamic_topology import kerr_newman_ads_mass
from kozmos.core import _differentiation
from kozmos.core.finite_field import ExactNumber, RationalAngle, modular_variables, residue
from kozmos.core.units import Quantity
from kozmos.cosmology.cmb_likelihood import windowed_bandpowers, windowed_residuals
from kozmos.cosmology.distance_likelihood import BaoData, supernova_data
from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.cosmology.particle_mesh import evolve, lagrangian_growth, lagrangian_start
from kozmos.galaxies.halo import isothermal_disc_scale_length_kpc
from kozmos.galaxies.potentials import spheroidal_coordinates
from kozmos.galaxies.spherical_halo import SphericalHalo, halo_spin
from kozmos.geometry import DifferentialForm, codifferential
from kozmos.inversion import linear_data, smallest_chi_square, strict_range, tikhonov
from kozmos.io.fits import _parse_value
from kozmos.limits import DistanceFit, supernova_nodes
from kozmos.limits.information_limits import smallest_expected_length
from kozmos.mechanics import (
    action,
    euler_lagrange_accelerations,
    generalized_momenta,
    inertia_matrix,
    variational_path,
)
from kozmos.mechanics import lagrangian as lagrangian_module
from kozmos.mechanics.hamiltonian import LegendreHamiltonian
from kozmos.nucleosynthesis import weak_rates
from kozmos.photometry.aperture import aperture_photometry
from kozmos.photometry.psf import _pixels_near
from kozmos.reduction.calibration import gain_and_read_noise
from kozmos.reduction.cosmic_rays import detect_cosmic_rays
from kozmos.relativity import killing
from kozmos.relativity.geodesics import normalize_tangent
from kozmos.relativity.killing_exact import killing_tensor_bound
from kozmos.relativity.metrics import kerr_metric
from kozmos.spectroscopy.lines import voigt_profile
from kozmos.spectroscopy.velocity import CrossCorrelation, half_amplitude_wavenumber
from kozmos.statistics.mcmc import sample_until_converged
from kozmos.topology import find_zeros, persistence_diagram, winding_number
from kozmos.topology.berry import BandTouchingError, quantum_geometric_tensor, spectral_flow
from kozmos.waves.shallow_water import zonal_waves
from kozmos.waves.stellar import polytropic_wave_profile

F = Fraction


# ---------------------------------------------------------------------------------------------------------- exact numbers


def test_a_large_power_of_two_is_exact():
    """2^60 has a single binary digit; only the digits after the last one count against a float."""
    assert residue(2.0**60, 1009) == pow(2, 60, 1009)
    with pytest.raises(ValueError, match="not exact enough"):
        residue(0.1, 1009)


def test_an_angle_stays_an_angle_when_nothing_is_added():
    theta, phi = modular_variables([RationalAngle(F(1, 2)), 3], 3, 1009)
    for f in (np.sin, np.cos):
        same, plain = f(theta + 0), f(theta)
        assert np.array_equal(same.coefficients, plain.coefficients)
    assert (np.cos(theta + 0) ** 2 + np.sin(theta + 0) ** 2 - 1).coefficients.any() == np.False_
    assert np.array_equal((phi * np.array(2)).coefficients, (phi * 2).coefficients)


# ------------------------------------------------------------------------------------------------------------------ units


def test_the_unit_that_is_left_without_the_angle():
    left = Quantity(2.0, "rad s^-1").drop_angle()
    assert str(left.unit) == "s^-1" and left.to_value("s^-1") == 2.0
    assert "s^-1" in repr(left)


def test_two_quantities_that_are_nearly_equal():
    """The relative tolerance is no absolute one: a picometre is not zero."""
    a, b = Quantity(1e-12, "m"), Quantity(2e-12, "m")
    assert not a.isclose(b)
    assert a.isclose(b, atol=1e-11)
    assert Quantity(1.0, "km").isclose(Quantity(1000.0 + 5e-7, "m"))
    assert not Quantity(1.0, "km").isclose(Quantity(1000.0 + 5e-6, "m"))


# ------------------------------------------------------------------------------------------------------------ derivatives


def test_the_error_of_a_matrix_of_second_derivatives():
    """The estimate belongs to the mean of the matrix and its transpose; it covers the error and is not much larger."""

    def f(x):
        return np.sin(x[0] * x[1]) + np.exp(0.3 * x[0]) * x[1] ** 2

    x = np.array([0.7, -1.3])
    value, error = _differentiation.hessian_with_error(f, x)
    gradient, each = _differentiation.jacobian_with_error(
        lambda y: _differentiation.jacobian(lambda u: np.array([f(u)]), y)[0], x, "finite"
    )
    assert value == pytest.approx(0.5 * (gradient + gradient.T), rel=1e-10)
    assert np.all(error < 30.0 * 0.5 * (each + each.T))


def test_inner_steps_are_chosen_once():
    """The steps of a difference inside a difference stay the same at all points of the outer one."""
    x, inside = np.array([0.4]), []

    def f(y):
        inside.append(float(y[0]))
        return np.array([np.sin(3.0 * y[0])])

    used = []

    def slope(y):
        inside.clear()
        result = _differentiation._finite_jacobian(f, y)[0][0]
        used.append((float(y[0]), sorted({float(f"{abs(p - y[0]):.3g}") for p in inside} - {0.0})))
        return result

    second = _differentiation._finite_jacobian(slope, x)[0]
    assert second[0, 0] == pytest.approx(-9.0 * np.sin(1.2), rel=1e-6)
    away = [steps for place, steps in used if place != x[0]]
    assert away and all(len(steps) == 3 and steps == away[0] for steps in away)


def test_the_estimate_knows_the_rounding_of_a_large_coordinate():
    """At 1e6 a coordinate is known to 1e-10: that limits the derivative, and the planned steps must say so."""

    def f(y):
        return np.array([np.sin(y[0]) + y[1]])

    x, plan = np.array([1.0e6, 0.5]), {}
    _differentiation._finite_jacobian(f, x, plan)
    near = x + np.array([0.3, 0.0])
    value, error = _differentiation._planned(f, near, plan)
    assert abs(value[0, 0] - np.cos(near[0])) <= error[0, 0]
    assert 3e-8 < error[0, 0] < 3e-7


# -------------------------------------------------------------------------------------------------------------- mechanics


def test_no_step_takes_no_iteration():
    def free(q, v, t):
        return 0.5 * v[0] ** 2

    assert variational_path(free, [0.0], [1.0], 0.1, 0).iterations == 0
    assert variational_path(free, [0.0], [1.0], 0.1, 3).iterations >= 3


def test_a_mass_that_grows_with_time():
    """L = e^t v^2 / 2 - e^(2 t) q^2 / 2: the momentum, the inertia and the acceleration know the time."""

    def lagrangian(q, v, t):
        return 0.5 * np.exp(t) * v[0] ** 2 - 0.5 * np.exp(2.0 * t) * q[0] ** 2

    t = 0.8
    assert generalized_momenta(lagrangian, [0.3], [0.7], t)[0] == pytest.approx(0.7 * np.exp(t), rel=1e-12)
    assert inertia_matrix(lagrangian, [0.3], [0.7], t)[0, 0] == pytest.approx(np.exp(t), rel=1e-9)
    acceleration = euler_lagrange_accelerations(lagrangian, [0.3], [0.7], t)[0]
    assert acceleration == pytest.approx(-0.7 - np.exp(t) * 0.3, rel=1e-9)


def test_lists_become_arrays_before_the_lagrangian_sees_them():
    def lagrangian(q, v, t):
        return 0.5 * v @ v - 0.5 * q @ q

    assert euler_lagrange_accelerations(lagrangian, [1.0, 0.0], [0.0, 1.0]) == pytest.approx([-1.0, 0.0], abs=1e-9)


def test_the_times_of_a_path_increase_everywhere():
    path = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError, match="strictly increasing"):
        action(lambda q, v, t: 0.5 * v[0] ** 2, [0.0, 1.0, 1.0, 2.0, 3.0], path)


def test_the_domain_of_a_lagrangian_depends_on_the_place():
    """A particle falling into a black hole: L = -sqrt(f - v^2 / f) with f = 1 - 2 / r, so that p = v / (f^2 sqrt(...))."""

    def lagrangian(q, v, t):
        f = 1.0 - 2.0 / q[0]
        return -np.sqrt(f - v[0] ** 2 / f)

    system, r, f = LegendreHamiltonian(lagrangian), 6.0, 1.0 - 2.0 / 6.0
    for p in (0.2, -1.5, 30.0):
        energy = np.sqrt(f * (1.0 + f * p**2))  # g^{ab} p_a p_b = -1
        assert system.velocity([r], [p])[0] == pytest.approx(f**2 * p / energy, rel=1e-9)


# ------------------------------------------------------------------------------------------------------------- relativity


def test_a_tangent_on_the_horizon():
    """In the coordinates of Painleve and Gullstrand g_tt vanishes at r = 2 and nothing else happens there."""

    def metric(x):
        shift = np.sqrt(2.0 / x[1])
        g = np.zeros((4, 4), dtype=np.result_type(x, float))
        g[0, 0], g[0, 1], g[1, 0], g[1, 1] = shift**2 - 1.0, shift, shift, 1.0
        g[2, 2], g[3, 3] = x[1] ** 2, (x[1] * np.sin(x[2])) ** 2
        return g

    x = np.array([0.0, 2.0, np.pi / 2.0, 0.0])
    assert metric(x)[0, 0] == 0.0
    for kind, norm in (("timelike", -1.0), ("null", 0.0)):
        u = normalize_tangent(metric, x, [-0.5, 0.0, 0.2], kind)
        assert u @ metric(x) @ u == pytest.approx(norm, abs=1e-14)
        assert u[0] > 0.0


def test_every_class_of_parity_has_its_own_known_products():
    """No class can hold more known products than quantities; together they are E, L_z and the metric, squared and mixed."""
    result = killing_tensor_bound(
        lambda x: kerr_metric(x, 1, ExactNumber("3/5")), [0, 4, RationalAngle(F(1, 2)), 0], 2, ignorable=(0, 3)
    )
    assert all(sequence[-1] >= known for _, sequence, known in result.classes)
    assert sum(known for *_, known in result.classes) == result.known == 4


def test_a_coordinate_that_is_only_nearly_cyclic():
    """The metric changes with the second power of the coordinate that was called cyclic: it is refused."""

    def metric(x):
        return [[1 + 0 * x[0], 0 * x[0]], [0 * x[0], 1 + x[0] ** 2 + (x[1] - 3) ** 2]]

    with pytest.raises(ValueError, match="cyclic|ignorable|depend"):
        killing_tensor_bound(metric, [2, 3], 1, ignorable=(1,))


def test_mass_of_a_rotating_black_hole_in_anti_de_sitter_space():
    """M, J and S of the metric with the parameters r_+, a and l, [Caldarelli1999] Eq. (24)-(33), for J other than one."""
    for r, a, length in ((1.0, 0.3, 2.0), (2.0, 0.9, 5.0), (0.5, 0.2, 1.0)):
        k = 1.0 / length**2
        xi = 1.0 - a**2 * k
        m = (r**2 + a**2) * (1.0 + r**2 * k) / (2.0 * r)
        entropy, spin = np.pi * (r**2 + a**2) / xi, a * m / xi**2
        assert kerr_newman_ads_mass(entropy, spin, 0.0, k) == pytest.approx(m / xi**2, rel=1e-13, abs=0.0)


# --------------------------------------------------------------------------------------------------------------- geometry


def test_the_codifferential_is_a_divergence_in_every_dimension():
    """(delta A)_{m...} = -d^k A_{k m...} in flat space, also for forms of even degree in a space of even dimension."""
    rng = np.random.default_rng(3)
    for signs, degree in (((-1.0, 1.0, 1.0, 1.0), 2), ((1.0, 1.0, 1.0, 1.0), 2), ((1.0, 1.0), 2), ((1.0, 1.0, 1.0), 2)):
        n = len(signs)
        slopes = rng.normal(size=(n * (n - 1) // 2, n))
        form = DifferentialForm(n, degree, lambda x, slopes=slopes: slopes @ np.asarray(x))
        metric = np.diag(signs)
        x = rng.normal(size=n)
        found = codifferential(form, lambda x, metric=metric: metric)(x)
        expected = np.zeros(n)
        for (i, j), slope in zip(form.indices, slopes, strict=True):  # A_ij = slope . x, A_ji = -A_ij
            expected[j] -= signs[i] * slope[i]
            expected[i] += signs[j] * slope[j]
        assert found == pytest.approx(expected, rel=1e-12, abs=1e-14)


# --------------------------------------------------------------------------------------------------------------- topology


def test_one_bad_corner_spoils_a_contour():
    square = [(0.0, 0.0), (1.0, 0.0), (np.nan, 1.0), (0.0, 1.0)]
    with pytest.raises(ValueError, match="finite vertices"):
        winding_number(lambda x: x, square)


def test_zeros_that_are_close_to_each_other():
    """z^2 (z - 0.02) in a square of size 0.05: a double zero needs a circle that does not reach its neighbour."""

    def field(x):
        z = complex(x[0], x[1])
        w = 1e6 * z**2 * (z - 0.02)
        return np.array([w.real, w.imag])

    found = find_zeros(field, (-0.025, 0.025), (-0.025, 0.025), method="finite", cells=8)
    assert found.zeros[:, 0] == pytest.approx([0.0, 0.02], abs=1e-6)
    assert found.indices == (2, 1) and found.balanced


def test_features_of_a_nested_list():
    field = [[0.0, 1.0, 0.0, 0.5], [1.0, 5.0, 1.0, 3.0], [0.0, 1.0, 0.0, 0.5]]
    one, other = persistence_diagram(field), persistence_diagram(np.array(field))
    assert np.array_equal(one.birth, other.birth) and np.array_equal(one.death, other.death)


def test_large_energies_may_touch_too():
    """Two energies of 1e6 that differ by rounding are equal; the limit grows with the size of the matrix."""
    turn = expm(np.array([[0.0, 0.3, -0.7], [-0.3, 0.0, 0.2], [0.7, -0.2, 0.0]]))
    base = turn @ np.diag([1e6, 1e6, 3e6]) @ turn.T
    base = 0.5 * (base + base.T)
    spread = np.diff(np.linalg.eigvalsh(base))[0]
    assert spread < 1e-7
    base = base + 3e-8 * turn[:, :1] @ turn[:, :1].T  # certainly not equal to the last bit
    with pytest.raises(BandTouchingError):
        quantum_geometric_tensor(lambda p: base + p[0] * np.eye(3), [0.0])
    with pytest.raises(ValueError, match="lies on the level"):
        spectral_flow(lambda x: np.array([5e-7, 1e6]) + x, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------------------------ waves


def test_waves_at_an_equator_are_even_or_odd():
    """The Coriolis parameter is odd, so the elevation of every wave is even or odd in y, to rounding."""
    waves = zonal_waves(1.0, lambda y: y, 8.0, points=80)
    gaps = np.minimum(np.diff(waves.frequencies)[1:], np.diff(waves.frequencies)[:-1])
    alone = np.flatnonzero(gaps > 1e-3) + 1
    assert alone.size > 100
    for i in alone:
        eta = waves.elevation[i]
        assert np.minimum(np.max(np.abs(eta - eta[::-1])), np.max(np.abs(eta + eta[::-1]))) < 1e-9


def test_eight_points_are_enough_for_a_star():
    assert polytropic_wave_profile(3.0, 5.0 / 3.0, points=8).radius_centres.size == 8


# -------------------------------------------------------------------------------------------------------------- cosmology


def test_one_bad_value_of_the_expansion():
    def expansion(z):
        e = np.sqrt(0.3 * (1.0 + np.asarray(z)) ** 3 + 0.7)
        return np.where((np.asarray(z) > 0.5) & (np.asarray(z) < 0.52), np.nan, e)

    with pytest.raises(ValueError, match="finite and positive"):
        comoving_distance_hubble_units(1.0, expansion)


def _lcdm(z):
    return np.sqrt(0.3 * (1.0 + np.asarray(z, dtype=float)) ** 3 + 0.7)


def test_momenta_of_the_growth_with_dark_energy():
    """p = a^3 E dD/da for both orders; D_1 is one today, whatever the dark energy has done."""
    a, h = 0.7, 1e-3
    low, here, high = (lagrangian_growth(x, _lcdm, 0.3) for x in (a - h, a, a + h))
    rate = a**3 * float(_lcdm(1.0 / a - 1.0))
    d1, d2, p1, p2 = (
        [getattr(s, name) for s in (low, here, high)]
        for name in ("first", "second", "first_momentum", "second_momentum")
    )
    assert p1[1] == pytest.approx(rate * (d1[2] - d1[0]) / (2.0 * h), rel=1e-5)
    assert p2[1] == pytest.approx(rate * (d2[2] - d2[0]) / (2.0 * h), rel=1e-5)
    assert lagrangian_growth(1.0, _lcdm, 0.3).first == 1.0


def test_scale_factors_that_do_not_increase():
    particles = lagrangian_start(np.zeros((4, 4, 4)), 10.0, 0.1, _lcdm, 0.3)
    with pytest.raises(ValueError, match="must increase"):
        evolve(particles, [0.2, 0.2, 0.3], _lcdm, 0.3, 4, 10.0)


def _windows(scale):
    window = np.zeros((2, 60))
    window[0, 20:30], window[1, 40:50] = 0.1 * scale, 0.1 * scale
    return window


def test_every_window_needs_weight():
    window = _windows(1.0)
    window[1] = 0.0
    with pytest.raises(ValueError, match="positive sum"):
        windowed_bandpowers(("TT", "TT"), window, np.ones(2), np.eye(2))


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_a_spectrum_that_ends_inside_a_window(scale):
    """More than 1 % of the weight beyond the end is refused, in any normalization of the windows."""
    data = windowed_bandpowers(("TT", "TT"), _windows(scale), np.ones(2), np.eye(2))
    assert windowed_residuals(data, np.ones(50)) == pytest.approx(1.0 - scale * np.ones(2), rel=1e-9, abs=1e-12)
    with pytest.raises(ValueError, match="inside a window"):
        windowed_residuals(data, np.ones(49))


def _exact_distances(**options):
    """Exact distances of a flat universe with a cosmological constant, 1 % errors, and the classes of histories."""
    z = np.array([0.5, 0.5, 0.9, 0.9, 1.5, 1.5, 2.3, 2.3])
    ratio = np.array([13.3, 22.3, 21.7, 17.5, 30.7, 12.6, 39.1, 8.6])
    data = BaoData(z, ("DM", "DH") * 4, ratio, np.diag((0.01 * ratio) ** 2))
    cmb = (np.array([0.01041, 0.02223, 0.14143]), CMB_PRIOR_COVARIANCE)
    return DistanceFit(**{"bao": data, "cmb": cmb, **options})


def test_a_condition_that_the_first_guess_does_not_meet():
    """An expansion at z = 0.9 that is 3 % slower than measured: the search starts from a history that meets the condition."""
    fit = _exact_distances()
    place = int(np.argmin(np.abs(fit.redshift - 0.9)))

    def slower(setting):
        row = np.zeros((1, setting.region.size))
        row[0, place] = 1.0
        return row, np.array([1.03 * 17.5])

    setting = fit.setting((0.0, 0.0))
    matrix, limit = slower(setting)
    assert np.all(matrix @ setting.region.inside(0.33 * setting.unit) < limit)
    assert np.all(matrix @ fit._start(setting, (matrix, limit)) > limit)
    best = fit.best(rows=slower)
    assert best.point[place] == pytest.approx(1.03 * 17.5, rel=1e-6)


def test_magnitudes_of_a_history():
    """Five times the decimal logarithm of a distance in units of that of the reference."""
    z = np.linspace(0.05, 1.4, 40)
    nodes = supernova_nodes(supernova_data(z, 40.0 + 5.0 * np.log10(z), covariance=0.01 * np.eye(40)), 8)
    fit = _exact_distances(supernovae=nodes)
    setting = fit.setting((0.0, 0.0))
    point = setting.region.inside(0.33 * setting.unit)
    seen = fit.predicted(setting, point, (0.0, 0.0)).supernovae
    distance = np.interp(nodes.redshift, fit.redshift, setting.region.comoving_distances(point))
    assert np.ptp(seen) > 1e-3
    assert seen == pytest.approx(5.0 * np.log10(distance / nodes.reference), rel=1e-9)


# --------------------------------------------------------------------------------------------------------------- galaxies


def test_a_disc_that_kept_half_of_its_angular_momentum():
    whole = isothermal_disc_scale_length_kpc(0.05, 200.0)
    assert whole == pytest.approx(0.05 * 200.0 / np.sqrt(2.0), rel=1e-14, abs=0.0)
    assert isothermal_disc_scale_length_kpc(0.05, 200.0, 0.5) == pytest.approx(0.5 * whole, rel=1e-14, abs=0.0)


def test_spheroidal_coordinates_solve_their_equation():
    """R^2 / (l - a^2) + z^2 / (l - c^2) = 1 for both roots."""
    a, c = 3.0, 0.7
    for radius, height in ((1.2, 0.4), (5.0, 2.0), (0.3, 8.0)):
        for root in spheroidal_coordinates(radius, height, a, c):
            assert radius**2 / (root - a**2) + height**2 / (root - c**2) == pytest.approx(1.0, rel=1e-10)


def test_what_is_bound_depends_on_the_expansion():
    """A ball at rest in physical coordinates is bound although its comoving momenta point inwards."""
    rng = np.random.default_rng(1)
    n = 400
    direction = rng.normal(size=(3, n))
    d = direction / np.linalg.norm(direction, axis=0) * np.sort(rng.random(n)) ** (1.0 / 3.0)
    a, hubble, strength = 0.5, 3.0, 0.02
    halo = SphericalHalo(np.zeros(3), 1.0, np.arange(n))
    measure = {"a": a, "hubble_ratio": hubble, "mass_strength": strength, "softening_length": 0.05}
    assert halo_spin(d, -(a**2) * hubble * d, halo, 100.0, **measure).bound_share == 1.0
    assert halo_spin(d, 6.0 * a**2 * hubble * d, halo, 100.0, **measure, bound=False).bound_share < 0.6


# -------------------------------------------------------------------------------------------------------------- inversion


def _uneven(kernel_width=0.6):
    t = np.cumsum(np.array([0.0, 0.1, 0.3, 0.2, 0.7, 0.4, 0.15, 0.55, 0.3, 0.9]))
    centres = np.linspace(0.3, 3.3, 6)
    kernel = np.exp(-0.5 * ((t - centres[:, None]) / kernel_width) ** 2)
    return t, linear_data(t, kernel, np.array([1.0, 2.0, 2.5, 2.2, 1.4, 0.7]), np.full(6, 0.1))


@pytest.mark.parametrize("order", [1, 2])
def test_the_roughness_on_an_uneven_grid(order):
    """The penalty is the integral of the squared derivative; its minimum solves these normal equations."""
    t, data = _uneven()
    strength = 0.3
    rough = np.zeros((t.size - order, t.size))
    for i in range(t.size - order):
        if order == 1:
            step = t[i + 1] - t[i]
            rough[i, i : i + 2] = np.array([-1.0, 1.0]) / np.sqrt(step)
        else:
            first, second = t[i + 1] - t[i], t[i + 2] - t[i + 1]
            total = first + second
            weights = 2.0 * np.array([1.0 / (first * total), -1.0 / (first * second), 1.0 / (second * total)])
            rough[i, i : i + 3] = weights * np.sqrt(total / 2.0)
    a, y = data.kernel / 0.1, data.values / 0.1
    expected = np.linalg.solve(a.T @ a + strength**2 * rough.T @ rough, a.T @ y)
    assert tikhonov(data, order, strength).values == pytest.approx(expected, rel=1e-7)


def test_one_bad_number_in_a_kernel():
    t, data = _uneven()
    kernel = data.kernel.copy()
    kernel[2, 3] = np.nan
    with pytest.raises(ValueError, match="finite row"):
        linear_data(t, kernel, data.values, np.full(6, 0.1))


def _with_one_maximum(values, mode):
    """Smallest sum of squared differences from a positive function that rises to ``mode`` and falls after it.

    Such a function is a mixture of blocks that contain the maximum; here all of them are used, by another solver.
    """
    n = values.size
    blocks = [[float(a <= i <= b) for i in range(n)] for a in range(mode + 1) for b in range(mode, n)]
    return 2.0 * lsq_linear(np.array(blocks).T, values, bounds=(0.0, np.inf), tol=1e-14, method="bvls").cost


def test_the_best_function_with_one_maximum():
    """A function with one maximum fits itself; otherwise the best place of the maximum has the smallest chi-square."""
    hill = np.array([1.0, 2.0, 4.0, 5.0, 3.0, 2.0, 1.0])
    for values in (hill, np.minimum(hill, 3.0), np.ones(7), np.arange(7.0)):
        chi2, f = smallest_chi_square(linear_data(np.arange(7.0), np.eye(7), values, np.ones(7)), "unimodal")
        assert chi2 < 1e-20 and f == pytest.approx(values, abs=1e-10)
    rng = np.random.default_rng(2)
    for size in (0.3, 1.0, 3.0):
        for _ in range(8):
            values = hill + size * rng.normal(size=7)
            chi2, f = smallest_chi_square(linear_data(np.arange(7.0), np.eye(7), values, np.ones(7)), "unimodal")
            assert chi2 == pytest.approx(min(_with_one_maximum(values, mode) for mode in range(7)), rel=1e-7, abs=1e-12)
            step = np.sign(np.round(np.diff(f), 9))
            assert np.all(np.diff(step[step != 0.0]) <= 0.0) and f.min() >= 0.0


def test_limits_for_functions_with_one_maximum():
    """Every such function that fits lies inside; the ends are those of a general program for convex problems."""
    n, rng = 9, np.random.default_rng(12)
    t = np.arange(float(n))
    truth = np.array([0.5, 1.0, 2.0, 3.0, 3.0, 2.5, 1.0, 0.5, 0.2])
    kernel = np.exp(-0.5 * (t - np.array([[1.0], [3.0], [4.0], [6.0], [7.0]])) ** 2)
    data = linear_data(t, kernel, kernel @ truth, np.full(5, 0.2))
    weight, level = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 4.0
    low, high = strict_range(data, weight, level, "unimodal")
    best = {1: -np.inf, -1: -np.inf}
    for mode in range(n):
        slopes = np.diff(np.eye(n), axis=0) * np.where(np.arange(n - 1) < mode, 1.0, -1.0)[:, None]
        for sign in best:
            found = minimize(
                lambda f, sign=sign: -sign * (weight @ f), truth, method="SLSQP", jac=lambda f, sign=sign: -sign * weight,
                bounds=[(0.0, None)] * n, options={"maxiter": 500, "ftol": 1e-12},
                constraints=[{"type": "ineq", "fun": lambda f, s=slopes: s @ f, "jac": lambda f, s=slopes: s},
                             {"type": "ineq", "fun": lambda f: level - data.chi_square(f)}],
            )  # fmt: skip
            if found.success:
                best[sign] = max(best[sign], -found.fun)
    assert high.value == pytest.approx(best[1], rel=1e-5) and low.value == pytest.approx(-best[-1], rel=1e-5)
    inside = 0
    for _ in range(2000):  # any mixture of two functions with the same place of the maximum has one maximum too
        mode = rng.choice([3, 4])
        rise, fall = rng.exponential(size=mode + 1), rng.exponential(size=n - mode - 1)
        f = np.append(np.cumsum(rise), np.cumsum(fall)[::-1])
        f[mode] = f.max()
        share = rng.uniform(0.0, 0.3)
        f = (1.0 - share) * truth + share * f * truth.sum() / f.sum()
        if data.chi_square(f) <= level:
            inside += 1
            assert low.value - 1e-9 <= weight @ f <= high.value + 1e-9
    assert inside > 100


def test_the_tail_of_the_expected_length():
    """Beyond the last distance the width stays the same: naming more distances with that width changes nothing."""
    delta = np.linspace(0.1, 2.8, 28)
    width = np.minimum(delta, 2.0)
    longer = np.append(delta, [3.0, 5.0, 8.0, 12.0])
    short = smallest_expected_length(delta, width)
    assert short == pytest.approx(smallest_expected_length(longer, np.minimum(longer, 2.0)), rel=2e-3)


# ------------------------------------------------------------------------------------------------ observing and data


def test_distortion_is_inverted_in_a_few_steps():
    a, b = np.zeros((3, 3)), np.zeros((3, 3))
    a[2, 0], b[1, 1] = 2e-5, -3e-5  # some pixels at the edge of a large detector
    u, v = np.array([800.0, -900.0, 3.0]), np.array([-700.0, 1000.0, 0.0])
    found_u, found_v, count, converged = _invert_sip(a, b, u + 2e-5 * u**2, v - 3e-5 * u * v)
    assert converged.all() and 2 <= count <= 6
    assert found_u == pytest.approx(u, abs=1e-8) and found_v == pytest.approx(v, abs=1e-8)


def test_a_text_that_ends_with_a_quotation_mark():
    assert _parse_value("'it''s'   / comment") == "it's"
    assert _parse_value("'a'''") == "a'"
    assert _parse_value("''''''") == "''"


def test_an_aperture_loses_nothing_on_any_side():
    """The same star in the mirrored and in the turned image has the same flux, to rounding."""
    rng = np.random.default_rng(4)
    image = 10.0 + rng.random((40, 52))
    x, y, radius, ring = 25.3, 18.8, 5.7, (7.2, 11.6)
    flux, area = aperture_photometry(image, [x], [y], radius, annulus=ring)
    for turned, place in (
        (image[:, ::-1], (51.0 - x, y)),
        (image[::-1], (x, 39.0 - y)),
        (image.T, (y, x)),
    ):
        again, same = aperture_photometry(turned, [place[0]], [place[1]], radius, annulus=ring)
        assert again == pytest.approx(flux, rel=1e-10) and same == pytest.approx(area, rel=1e-12)
    inside = np.hypot(*np.meshgrid(np.arange(52) - x, np.arange(40) - y)) < radius - 1.0
    assert area[0] > inside.sum()


def test_pixels_in_the_corner_of_an_image():
    y, x = _pixels_near(np.ones((5, 6), dtype=bool), np.array([[0.0, 0.0]]), 1.0)
    assert sorted(zip(y.tolist(), x.tolist(), strict=True)) == [(0, 0), (0, 1), (1, 0)]


def test_gain_from_a_few_pixels():
    """Four pixels, by hand: sample variances with N - 1."""
    b1, b2 = np.array([[100.0, 102.0], [101.0, 99.0]]), np.array([[101.0, 100.0], [100.0, 101.0]])
    f1, f2 = np.array([[1100.0, 1130.0], [1090.0, 1080.0]]), np.array([[1080.0, 1100.0], [1120.0, 1100.0]])
    noise = np.sum((b1 - b2 - np.mean(b1 - b2)) ** 2) / 3.0
    both = np.sum((f1 - f2 - np.mean(f1 - f2)) ** 2) / 3.0
    gain, read = gain_and_read_noise(f1, f2, b1, b2)
    assert gain == pytest.approx((f1.mean() + f2.mean() - b1.mean() - b2.mean()) / (both - noise), rel=1e-13, abs=0.0)
    assert read == pytest.approx(gain * np.sqrt(noise / 2.0), rel=1e-13, abs=0.0)


def test_noise_is_no_cosmic_ray():
    """Nothing but noise: hardly a pixel is flagged, because the noise of the surroundings is subtracted."""
    rng = np.random.default_rng(11)
    image = rng.poisson(400.0, (256, 256)) + rng.normal(0.0, 5.0, (256, 256))
    mask = detect_cosmic_rays(image, gain_e_adu=1.0, read_noise_e=5.0, sigma_lim=4.0)[1]
    assert mask.sum() <= 3


def test_a_line_without_damping_needs_no_division():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert voigt_profile(0.0, 2.0, 0.0) == pytest.approx(1.0 / (2.0 * np.sqrt(2.0 * np.pi)), rel=1e-14, abs=0.0)


def test_the_half_of_an_amplitude():
    """The first wavenumber above the maximum where the running mean of nine has fallen to half, counted by hand."""
    rng = np.random.default_rng(6)
    for _ in range(40):
        amplitude = rng.random(65) * np.exp(-0.5 * ((np.arange(65) - 12.0) / 6.0) ** 2) + 1e-3 * rng.random(65)
        lags = np.fft.irfft(amplitude, 128)
        correlation = CrossCorrelation(np.arange(-64, 64), np.fft.fftshift(lags))
        smooth = [sum(amplitude[max(0, k - 4) : k + 5]) / 9.0 for k in range(65)]
        top = max(range(1, 65), key=lambda k: smooth[k])
        expected = next(k for k in range(top, 65) if smooth[k] < 0.5 * smooth[top])
        assert half_amplitude_wavenumber(correlation) == expected


# -------------------------------------------------------------------------------------------------------------- statistics


def test_the_length_of_a_chain_is_a_condition():
    """A chain that has to be a million correlation times long is never finished."""
    rng = np.random.default_rng(9)

    def log_probability(x):
        return -0.5 * float(np.sum(np.asarray(x) ** 2))

    start = rng.normal(size=(8, 1))
    chain, _, converged = sample_until_converged(
        log_probability, start, rng, block_steps=200, max_steps=600, min_tau_multiple=1e6, rhat_limit=10.0
    )
    assert not converged and len(chain.samples) == 600
    *_, easy = sample_until_converged(
        log_probability, start, rng, block_steps=200, max_steps=600, min_tau_multiple=1.0, rhat_limit=10.0
    )
    assert easy


# ---- error estimates, which no result shows as long as they are small enough -------------------------------------------------


def _noisy_terms(**errors):
    """Terms of a Lagrangian with one coordinate, all of size one, with the given errors."""
    one, none = np.array([[1.0]]), np.zeros((1, 1))
    return lambda *args, **kwargs: (
        (np.array([1.0]), np.array([errors.get("force", 0.0)])),
        (one, none + errors.get("inertia", 0.0)),
        (one, none + errors.get("cross", 0.0)),
        (np.array([1.0]), np.array([errors.get("explicit", 0.0)])),
    )


@pytest.mark.parametrize("which", ["force", "inertia", "cross", "explicit"])
def test_every_term_of_a_residual_must_be_known_to_1e_minus_6(monkeypatch, which):
    # four terms of size one: an error of 4e-6 is allowed in their sum
    def residual():
        return lagrangian_module.euler_lagrange_residual(lambda q, v, t: 0.0, [0.0], [1.0], [1.0], 0.0, "finite")

    monkeypatch.setattr(lagrangian_module, "_terms", _noisy_terms(**{which: 3.9e-6}))
    assert residual()[0] == 2.0
    monkeypatch.setattr(lagrangian_module, "_terms", _noisy_terms(**{which: 4.1e-6}))
    with pytest.raises(lagrangian_module.DerivativePrecisionError, match="residual"):
        residual()


def test_at_an_equilibrium_the_coordinate_with_the_largest_rounding_error_decides(monkeypatch):
    # The Lagrangian is 1, so its derivatives are known to 1e-10 for the first coordinate and to 1e-16 for the second,
    # which is a million. A force of 1e-9 +- 5e-11 on the first is an equilibrium within a thousand times its rounding error.
    def terms(error):
        nothing = np.zeros((2, 2))
        return lambda *args, **kwargs: (
            (np.array([1e-9, 0.0]), np.array([error, 0.0])),
            (np.eye(2), nothing),
            (nothing, nothing),
            (np.zeros(2), np.zeros(2)),
        )

    def accelerations():
        return euler_lagrange_accelerations(lambda q, v, t: 1.0, [0.0, 1e6], [0.0, 0.0], 0.0, "complex")

    monkeypatch.setattr(lagrangian_module, "_terms", terms(5e-11))
    assert accelerations().tolist() == [1e-9, 0.0]
    monkeypatch.setattr(lagrangian_module, "_terms", terms(2e-10))
    with pytest.raises(lagrangian_module.DerivativePrecisionError, match="coordinate 0"):
        accelerations()


def test_the_error_of_the_inertia_matrix_is_as_symmetric_as_the_matrix():
    # the two halves come from different differences, and each of them has its own noise
    def lagrangian(q, v, t):
        return (
            0.5 * v[0] ** 2 * (1.0 + q[1] ** 2)
            + 300.0 * np.cos(v[0] * v[1] / 40.0)
            + 0.5 * v[1] ** 2 * np.exp(0.3 * q[0])
        )

    _, (inertia, error), *_ = lagrangian_module._terms(
        lagrangian, np.array([0.3, 0.7]), np.array([1.1, 23.0]), 0.0, "finite", False
    )
    assert np.array_equal(inertia, inertia.T) and np.array_equal(error, error.T)
    assert error[0, 1] > 0.0


def test_more_orders_of_a_metric_are_the_same_expansion_with_the_larger_error():
    # a metric whose length changes when higher orders are seen: the first ones say that it is flat over 10, the sixth over 1
    def metric(x):
        a = 1.0 + (x[0] / 10.0) ** 2 + x[0] ** 6
        return np.array([[a, 0.0 * x[0]], [0.0 * x[0], 1.0 + 0.0 * x[0]]])

    local = killing._local_metric(metric, np.array([0.0, 0.0]), (1,), 4)
    more = killing._extend(metric, local, (1,), 6)
    fresh = killing._local_metric(metric, np.array([0.0, 0.0]), (1,), 6)
    assert np.linalg.norm(fresh.frame) < 0.5 * np.linalg.norm(local.frame)
    assert np.array_equal(more.frame, local.frame)
    for (powers, values), (same_powers, same_values) in zip(local.terms, more.terms[:5], strict=True):
        assert np.array_equal(powers, same_powers) and same_values == pytest.approx(values, rel=1e-12, abs=1e-15)
    assert killing._extend(metric, replace(local, error=1e-3), (1,), 6).error == 1e-3
    assert killing._extend(metric, replace(local, error=0.0), (1,), 6).error == fresh.error > 0.0


def test_the_size_of_a_product_of_symmetries_does_not_decide_whether_it_counts():
    rng = np.random.default_rng(4)
    space = np.linalg.qr(rng.normal(size=(9, 5)))[0].T
    products = np.diag([1.0, 1e-7, 1e6]) @ rng.normal(size=(3, 5)) @ space
    rank, defect, basis = killing._reducible_part(products, space, 1e-13)
    assert rank == 3 and defect < 1e-12
    assert np.allclose(basis.T @ basis, np.eye(5), atol=1e-13)


def test_the_quadrature_of_the_weak_rates_is_exact_for_polynomials():
    # twelve nodes integrate every power up to 23
    for power in range(24):
        exact = 2.0 / (power + 1) if power % 2 == 0 else 0.0
        assert weak_rates._WEIGHTS @ weak_rates._NODES**power == pytest.approx(exact, abs=1e-14)
