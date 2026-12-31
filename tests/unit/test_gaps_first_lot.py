"""Errors that nobody had noticed: tests written after ``verification/planted.py`` had shown where they were missing.

Every test catches at least one error that was planted by lot and survived all other tests. They are kept together here
because what they have in common is the way in which they were found; each one names what it checks.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import norm

from kozmos.astrometry import Wcs, cross_match, find_shift, pixel_to_sky, wcs_from_header
from kozmos.cmb.lensing import lens_spectra
from kozmos.coordinates import horizontal_to_hour_angle, hour_angle_to_horizontal
from kozmos.core import SPEED_OF_LIGHT_KM_S, _differentiation, all_constants, constants
from kozmos.core.finite_field import FIELD_PRIMES, modular_variables
from kozmos.core.taylor import taylor_variables
from kozmos.core.units import Quantity
from kozmos.cosmology.cmb_likelihood import bandpowers, lensing_bandpowers, windowed_bandpowers
from kozmos.cosmology.dark_energy import e_function
from kozmos.cosmology.distance_ladder import LadderFit
from kozmos.cosmology.distance_likelihood import BaoData, supernova_data
from kozmos.cosmology.distances import Cosmology
from kozmos.cosmology.early_universe import (
    CMB_PRIOR_COVARIANCE,
    drag_redshift,
    neutrino_density_h2,
    photon_density_h2,
    sound_horizon_mpc,
)
from kozmos.cosmology.growth import growth_factor
from kozmos.cosmology.growth_likelihood import GrowthData, growth_residuals
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.cosmology.random_field import displacement_field
from kozmos.cosmology.scalar_field import _classify
from kozmos.galaxies import SphericalHalo, halo, halo_spin
from kozmos.galaxies.abundance import halo_multiplicity_function, match_abundance, stellar_mass_of_halo
from kozmos.galaxies.angular_momentum import turnaround_spin_parameter
from kozmos.geometry import DifferentialForm, connection_forms, pullback
from kozmos.inversion import (
    confidence_limit,
    linear_data,
    smallest_chi_square,
    strict_range,
    tikhonov,
    uncovered,
)
from kozmos.io import read_fits, write_fits
from kozmos.limits import DenseConditions, DistanceFit, ExpansionSet, largest_power, later_hubble_distances
from kozmos.limits.convex_minimum import _WithRows, minimize_convex
from kozmos.limits.distance_limits import _radiation
from kozmos.mechanics import (
    discrete_noether_charge,
    forest_ruth_step,
    leapfrog_dkd_step,
    leapfrog_kdk_step,
    polynomial_integral_bound,
    polynomial_integrals,
    variational_path,
)
from kozmos.mechanics.hamiltonian import LegendreHamiltonian, canonical_symmetry_variation
from kozmos.mechanics.lagrangian import _inertia_scale
from kozmos.mechanics.symmetry import _null_space, _reduced, _relative_defect
from kozmos.nucleosynthesis.light_elements import _Network, _weak_splines
from kozmos.nucleosynthesis.weak_rates import NEUTRON_LIFETIME_S, _fermi_function, neutron_proton_rates
from kozmos.photometry import estimate_background
from kozmos.reduction import detect_cosmic_rays, subtract_static_sky
from kozmos.relativity import (
    add_velocities_m_s,
    conformal_killing_tensor_bound,
    integrate_geodesic,
    invariant_mass_kg,
    killing_flux_form,
    killing_tensors,
    light_deflection_angle_rad,
    minkowski_inner_product,
    reissner_nordstrom_metric,
    schwarzschild_metric,
)
from kozmos.relativity.killing import KillingResolutionError, _cut
from kozmos.spectroscopy.extraction import _clipped_fit, box_extract
from kozmos.spectroscopy.lines import _pixel_weights
from kozmos.spectroscopy.velocity import CrossCorrelation, fit_correlation_peak, radial_velocity_cross_correlation
from kozmos.star_formation import kennicutt_schmidt_sfr_surface_density
from kozmos.stars import kroupa_dn_dm
from kozmos.statistics import autocorrelation_time, fit_line, split_rhat
from kozmos.topology import (
    BandTouchingError,
    betti_curves,
    chern_numbers,
    jacobian_index,
    lattice_field_strength,
    persistence_diagram,
    quantum_geometric_tensor,
    spectral_flow,
    winding_number,
)
from kozmos.topology.minkowski import gaussian_wavenumber
from kozmos.waves import ZonalWaves, polytropic_wave_profile, topological_mode

# ---- positions on the sky ---------------------------------------------------------------------------------------------------


def test_angles_without_a_meaning_are_zero():
    """The zenith has no azimuth and the pole no hour angle; for an observer on the equator this happens exactly."""
    for hour_angle, dec, latitude in ((0.0, 0.7, 0.7), (0.0, 0.0, 0.0)):
        azimuth, altitude = hour_angle_to_horizontal(hour_angle, dec, latitude)
        assert float(azimuth) == 0.0 and float(altitude) == pytest.approx(np.pi / 2.0)
    for azimuth, altitude, latitude in ((0.0, np.pi / 2.0, np.pi / 2.0), (0.0, 0.0, 0.0)):
        hour_angle, dec = horizontal_to_hour_angle(azimuth, altitude, latitude)
        assert float(hour_angle) == 0.0 and float(dec) == pytest.approx(np.pi / 2.0)


def test_opposite_points_of_the_sky():
    """The chord between them can be longer than the diameter by a rounding error; the angle must still be a number."""
    rng = np.random.default_rng(3)
    for ra, dec in zip(rng.uniform(0.0, 360.0, 3000), rng.uniform(-85.0, 85.0, 3000), strict=True):
        separation = cross_match([ra], [dec], [ra + 180.0], [-dec], 1.0).separation_arcsec
        assert separation == pytest.approx([648000.0], abs=0.01)


def test_the_highest_order_of_a_distortion():
    header = {
        "CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP", "CRPIX1": 50.0, "CRPIX2": 50.0, "CRVAL1": 10.0, "CRVAL2": 20.0,
        "CD1_1": -1e-4, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 1e-4, "A_ORDER": 9, "B_ORDER": 2, "A_9_0": 1e-20,
    }  # fmt: skip
    assert wcs_from_header(header).sip_a[9, 0] == 1e-20
    with pytest.raises(ValueError, match="from 2 to 9|from 0 to 9|from 1 to 9"):
        wcs_from_header({**header, "A_ORDER": 10})


def test_a_shift_between_two_bins_keeps_all_its_votes():
    """All pairs differ by a shift that lies on the border of two bins on both axes; none is lost or counted twice."""
    truth = Wcs(
        crpix=np.array([500.0, 500.0]), crval=np.array([10.0, 20.0]), cd=np.array([[-1.0, 0.0], [0.0, 1.0]]) / 3600.0
    )
    column, row = np.meshgrid(np.arange(100.0, 900.0, 200.0), np.arange(100.0, 900.0, 200.0))
    x, y = column.ravel(), row.ravel()
    ra, dec = pixel_to_sky(truth, x, y)
    left, down = 0.2 * (np.arange(16) % 2 == 0) - 0.1, 0.2 * (np.arange(16) // 2 % 2 == 0) - 0.1
    corrected, votes = find_shift(truth, x + 8.0 + left, y - 6.0 + down, ra, dec, max_shift_pix=20.0, bin_pix=2.0)
    assert votes == 16
    assert corrected.crpix - truth.crpix == pytest.approx([8.0, -6.0], abs=1e-6)
    # half of the pairs at one end of the window, half at the other: these are no neighbours
    apart = np.where(np.arange(16) % 2 == 0, 19.0, -19.0)
    assert find_shift(truth, x + apart, y, ra, dec, max_shift_pix=20.0, bin_pix=2.0)[1] == 8


# ---- cosmology ----------------------------------------------------------------------------------------------------------------


def test_one_bad_redshift_in_a_list_is_refused():
    for bad in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="redshift"):
            comoving_distance_hubble_units([0.5, bad, 1.0], np.ones_like)
    with pytest.raises(ValueError, match="4 cells"):
        displacement_field(np.zeros((3, 3, 3)), 1.0)


def test_expansion_with_two_kinds_of_matter_and_curvature():
    # the density of matter must count wherever it is added up, also today
    c = Cosmology(h0=70.0, omega_m=0.25, omega_lambda=0.6, omega_r=0.05)
    for z in (0.0, 1.0, 3.0):
        x = 1.0 + z
        assert float(e_function(z, c)) ** 2 == pytest.approx(
            0.05 * x**4 + 0.25 * x**3 + 0.1 * x**2 + 0.6, rel=1e-13, abs=0.0
        )


def test_radiation_can_keep_a_closed_universe_expanding():
    """Without the radiation E^2 would be negative at z = 1; with it the growth of structure has a solution."""
    closed = Cosmology(h0=70.0, omega_m=0.1, omega_lambda=1.1, omega_r=0.5)
    assert float(e_function(1.0, closed)) ** 2 == pytest.approx(
        0.5 * 16.0 + 0.1 * 8.0 - 0.7 * 4.0 + 1.1, rel=1e-13, abs=0.0
    )
    assert 0.0 < float(growth_factor(1.0, closed)) < 1.0
    with pytest.raises(ValueError, match="bounces"):
        growth_factor(1.0, Cosmology(h0=70.0, omega_m=0.1, omega_lambda=1.6))


def test_names_of_the_fixed_points():
    scales = (1.0, 1.0)
    assert _classify((1.0 + 2.0j, 1.0 - 2.0j), scales) == "unstable spiral"
    assert _classify((-1.0 + 2.0j, -1.0 - 2.0j), scales) == "stable spiral"
    assert _classify((1.0 + 0.0j, 2.0 + 0.0j), scales) == "unstable node"
    assert _classify((-1.0 + 0.0j, -2.0 + 0.0j), scales) == "stable node"
    assert _classify((-1.0 + 0.0j, 2.0 + 0.0j), scales) == "saddle point"
    assert _classify((1e-20 + 0.0j, 2.0 + 0.0j), scales) == "non-hyperbolic"


def test_multipoles_of_the_bandpowers_and_bad_windows():
    window = np.zeros((2, 60))
    window[0, 10:21], window[1, 30:51] = 0.2, 0.7  # rectangles whose heights must not matter
    data = windowed_bandpowers(("TT", "TT"), window, [1.0, 1.0], np.eye(2))
    assert data.multipole == pytest.approx([15.0, 40.0], rel=1e-12)
    assert lensing_bandpowers(window, [1.0, 1.0], np.eye(2)).multipole == pytest.approx([15.0, 40.0], rel=1e-12)
    with pytest.raises(ValueError, match="."):
        bandpowers(("TT", "TT"), [30, 60], [40, 50], [1.0, 1.0], np.eye(2))  # the second bin ends before it begins


def test_a_crooked_covariance_of_supernovae():
    matrix = np.eye(3)
    matrix[0, 1] = 1e-3
    with pytest.raises(ValueError, match="symmetric"):
        supernova_data([0.1, 0.2, 0.3], [1.0, 2.0, 3.0], covariance=1e-4 * matrix)


def test_matter_of_the_massive_neutrinos():
    expected = float(neutrino_density_h2(0.0, (0.06, 0.06, 0.06))) / 3.0
    assert _radiation((0.0, 0.0, 0.06))[1] == pytest.approx(expected, rel=1e-6)
    assert _radiation((0.0, 0.0, 0.0))[1] == pytest.approx(0.0, abs=1e-12)


# ---- galaxies -------------------------------------------------------------------------------------------------------------------


def test_mass_of_a_halo_in_numbers():
    # M = V^2 r / G with r = 200 / (10 * 70) Mpc and G = 4.30091e-6 kpc (km/s)^2 per solar mass
    assert halo.virial_mass_msun(200.0, 70.0) == pytest.approx(200.0**2 * 285.7142857 / 4.30091e-6, rel=1e-5)
    assert halo.virial_mass_msun(400.0, 70.0) == pytest.approx(8.0 * halo.virial_mass_msun(200.0, 70.0), rel=1e-12)


@pytest.mark.parametrize("y", [1e-6, 3e-4, 9.99e-4, 1.001e-3])
def test_mass_of_a_halo_close_to_its_centre(y):
    series = sum((-1) ** k * (k - 1) / k * y**k for k in range(2, 12))  # ln(1 + y) - y / (1 + y)
    assert float(halo._mu(np.array(y))) == pytest.approx(series, rel=1e-13 if y < 1e-3 else 1e-9, abs=0)


def test_haloes_may_be_less_concentrated_than_one():
    c = 0.4
    expected = (np.log(1.2) - 0.2 / 1.2) / (np.log(1.4) - 0.4 / 1.4)
    assert halo.nfw_mass_fraction(0.5, c) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_pairs_of_two_power_laws():
    """Haloes with M^-0.9 and galaxies with m^-0.5 per logarithm of the mass: the relation has a closed form."""
    m = np.array([1e11, 1e12, 1e13])
    found = match_abundance(m, lambda M: 1e9 * M**-0.9, lambda s: 1e4 * s**-0.5, (2.0, 12.0))
    above = 1e9 / 0.9 * (m**-0.9 - 1e17**-0.9)  # haloes per volume above a mass
    assert found == pytest.approx((above * 0.5 / 1e4 + 1e12**-0.5) ** -2.0, rel=6e-5)


def test_haloes_and_galaxies_at_high_redshift():
    # [Tinker2008] Eq. (5)-(8) for Delta = 200, and [Moster2013] table 1, typed from the sources
    sigma, z = 0.8, 1.0
    alpha = 10.0 ** -((0.75 / np.log10(200.0 / 75.0)) ** 1.2)
    a0, a, b = 0.186 * 2.0**-0.14, 1.47 * 2.0**-0.06, 2.57 * 2.0**-alpha
    expected = a0 * ((sigma / b) ** -a + 1.0) * np.exp(-1.19 / sigma**2)
    assert halo_multiplicity_function(sigma, redshift=z) == pytest.approx(expected, rel=1e-12, abs=0.0)
    scale = 10.0 ** (11.590 + 1.195 * 0.5)
    share, beta, gamma = 0.0351 - 0.0247 * 0.5, 1.376 - 0.826 * 0.5, 0.608 + 0.329 * 0.5
    for x in (0.1, 1.0, 10.0):
        expected = 2.0 * share * x * scale / (x**-beta + x**gamma)
        assert stellar_mass_of_halo(x * scale, 1.0) == pytest.approx(expected, rel=1e-12)


def test_spin_at_turnaround_falls_with_the_square_of_the_size():
    moments, tide = np.diag([3.0, 2.0, 1.0]), np.array([[0.1, 0.2, 0.0], [0.2, -0.1, 0.3], [0.0, 0.3, 0.0]])
    small, large = (turnaround_spin_parameter(moments, tide, 0.5, r) for r in (0.5, 2.0))
    assert small == pytest.approx(16.0 * large, rel=1e-12)


def test_the_spin_of_a_halo_does_not_depend_on_its_place():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(3, 2000))
    x *= rng.random(2000) ** (1.0 / 3.0) / np.linalg.norm(x, axis=0)
    x = x[:, np.argsort(np.linalg.norm(x, axis=0))]
    p = 1.2 * rng.normal(size=(3, 2000)) + 0.5 * np.array([-x[1], x[0], 0.0 * x[0]])
    keys = {"a": 1.0, "hubble_ratio": 0.0, "mass_strength": 2e-3, "softening_length": 0.01}
    found = []
    for place in ([5.0, 5.0, 5.0], [9.9, 0.2, 3.0]):  # the second lies across two borders of the box
        centre = np.array(place)
        cloud = SphericalHalo(centre, 1.0, np.arange(2000))
        found.append(halo_spin(np.mod(x + centre[:, None], 10.0), p, cloud, 10.0, **keys))
    assert found[0].spin == pytest.approx(found[1].spin, rel=1e-9) and 0.0 < found[0].bound_share < 1.0
    assert found[0].bound_share == found[1].bound_share and found[0].offset == pytest.approx(found[1].offset, rel=1e-6)


# ---- forms ------------------------------------------------------------------------------------------------------------------------


def test_slopes_of_a_form_that_is_pulled_back():
    # the exterior derivative sees only half of them, the other half cancels there
    a = DifferentialForm(3, 1, lambda x: [x[1] * x[2], np.sin(x[0]), x[2] ** 2])
    back = pullback(a, lambda y: [y[0] ** 2 * y[1], np.cos(y[1]) + y[0], y[0] * y[1] ** 3], 2)
    y, h = np.array([0.7, -0.4]), 1e-5
    slopes = np.stack([(back(y + h * e) - back(y - h * e)) / (2.0 * h) for e in np.eye(2)], axis=1)
    assert back._jet(y, 1)[:, 1:] == pytest.approx(slopes, abs=1e-8)


def test_forms_refuse_a_degree_below_zero_and_signs_other_than_one():
    with pytest.raises(ValueError, match="degree"):
        DifferentialForm(3, -1, lambda x: [])
    with pytest.raises(ValueError, match="signs"):
        connection_forms(lambda x: np.eye(3) * (0.0 * x[0] + 1.0), 3, (1, 0.5, 1))


# ---- inverse problems ---------------------------------------------------------------------------------------------------------------

T = np.linspace(0.0, 10.0, 61)
WEIGHT = np.where(np.abs(T - 4.0) < 1.01, 1.0 / 13.0, 0.0)


def _kernel(t):
    return np.exp(-0.5 * ((np.asarray(t) - np.linspace(0.5, 9.5, 12)[:, None]) / 0.9) ** 2)


def _function(t):
    return 3.0 * np.exp(-0.5 * ((t - 4.0) / 1.2) ** 2) + 0.2


def test_the_confidence_limit_that_is_returned_covers():
    clean = linear_data(T, _kernel, np.zeros(12), np.full(12, 0.1)).kernel @ _function(T)
    rng, wanted = np.random.default_rng(12), float(WEIGHT @ _function(T))
    above = below = 0
    for _ in range(200):
        data = linear_data(T, _kernel, clean + 0.1 * rng.standard_normal(12), np.full(12, 0.1))
        above += confidence_limit(data, WEIGHT, _function(T)).value >= wanted
        below += confidence_limit(data, WEIGHT, _function(T), side="lower").value <= wanted
    assert 180 <= above and 180 <= below  # 190 expected, or more, with a standard deviation of 3
    plan = confidence_limit(linear_data(T, _kernel, clean, np.full(12, 0.1)), WEIGHT, _function(T))
    margin = norm.ppf(0.95) * 0.1 * np.linalg.norm(plan.coefficients)
    assert plan.value == pytest.approx(float(plan.coefficients @ clean) + margin, rel=1e-12)


def test_without_a_datum_both_ends_are_infinite():
    blind = linear_data([0.0, 1.0, 2.0], np.array([[1.0, 0.0, 0.0]]), [1.0], [0.1])
    low, high = strict_range(blind, [0.0, 1.0, -1.0], 4.0)
    assert low.value == low.attained == -np.inf and high.value == high.attained == np.inf


def test_one_bad_value_is_enough_to_refuse_a_weight_or_a_function():
    data = linear_data(T, _kernel, np.ones(12), np.full(12, 0.1))
    weight, function = WEIGHT.copy(), _function(T)
    weight[3], function[3] = np.nan, -1.0
    with pytest.raises(ValueError, match="finite"):
        strict_range(data, weight, 30.0)
    with pytest.raises(ValueError, match="negative"):
        confidence_limit(data, WEIGHT, function)


def test_the_strength_of_the_penalty_has_the_documented_unit():
    # the solution of (K^T K + s^2 L) f = K^T y, with the widths of the cells on the diagonal of L
    k = np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 2.0]])
    y, strength = np.array([1.0, 3.0]), 0.3
    found = tikhonov(linear_data([0.0, 1.0, 2.0], k, y, [0.5, 0.5]), 0, strength=strength)
    a, b = k / 0.5, y / 0.5
    penalty = np.diag([0.5, 1.0, 0.5])
    normal = a.T @ a + strength**2 * penalty
    assert found.values == pytest.approx(np.linalg.solve(normal, a.T @ b), rel=1e-10)


def test_the_best_function_with_one_hill():
    y = np.array([0.0, 1.0, 3.0, 2.0, 0.5])
    value, function = smallest_chi_square(linear_data(np.arange(5.0), np.eye(5), y, np.ones(5)), "unimodal")
    assert value == pytest.approx(0.0, abs=1e-20) and function == pytest.approx(y, abs=1e-10)
    valley = np.array([2.0, 0.0, 2.0])
    value, _ = smallest_chi_square(linear_data(np.arange(3.0), np.eye(3), valley, np.ones(3)), "unimodal")
    assert value == pytest.approx(2.0, rel=1e-9)  # the first two or the last two become their mean


def test_largest_violation_between_the_grid_points():
    data = linear_data(T, _kernel, _kernel(T) @ _function(T) * (T[1] - T[0]), np.full(12, 0.1))
    high = strict_range(data, WEIGHT, 30.0)[1]
    points = np.linspace(0.0, 10.0, 501)
    weight = lambda t: np.where(np.abs(t - 4.0) < 1.0, 0.1, 0.0)  # noqa: E731
    expected = float(np.max(weight(points) - high.coefficients @ _kernel(points)))
    assert uncovered(high, _kernel, weight, points) == pytest.approx(expected, rel=1e-12, abs=0.0)
    below = float(np.max(high.coefficients @ _kernel(points) - weight(points)))  # for a limit from below
    assert uncovered(high, _kernel, weight, points, side="lower") == pytest.approx(below, rel=1e-12, abs=0.0)


def test_linear_conditions_have_no_curvature():
    flat = DenseConditions(np.ones(3), np.ones((3, 2)))
    assert flat.curvature(np.ones(3)).tolist() == [[0.0, 0.0], [0.0, 0.0]]


# ---- limits without a formula for the expansion ----------------------------------------------------------------------------


CMB = (np.array([0.01041, 0.02223, 0.14143]), CMB_PRIOR_COVARIANCE)


def _distances(**options):
    """Exact distances of a flat universe with a cosmological constant, 1 % errors, and the classes of histories."""
    z = np.array([0.5, 0.5, 0.9, 0.9, 1.5, 1.5, 2.3, 2.3])
    ratio = np.array([13.3, 22.3, 21.7, 17.5, 30.7, 12.6, 39.1, 8.6])
    data = BaoData(z, ("DM", "DH") * 4, ratio, np.diag((0.01 * ratio) ** 2))
    return DistanceFit(**{"bao": data, "cmb": CMB, **options})


def test_light_and_neutrinos_of_the_fits():
    masses = (0.0, 0.0, 0.06)
    for z in (0.0, 0.7, 30.0, 1100.0):
        expected = float(photon_density_h2()) * (1.0 + z) ** 4 + float(neutrino_density_h2(z, masses))
        assert float(_radiation(masses)[0](z)) == pytest.approx(expected, rel=1e-9, abs=0.0)


def test_an_open_universe_makes_distances_longer():
    fit = _distances()
    d, q = np.array([0.0, 0.3, 1.7]), 1.3
    for sign, function in ((1.0, np.sinh), (-1.0, np.sin)):  # Omega_k above and below zero
        assert fit._bent(d, sign * q * q)[0] == pytest.approx(function(q * d) / q, rel=1e-14, abs=0.0)
    flat, opened, closed = (
        _distances(curvature_h2=k).predicted(setting, point, (0.0, 0.0)).bao[-2]
        for k in (0.0, 0.004, -0.004)
        for setting in [fit.setting((0.0, 0.0))]
        for point in [setting.region.inside(0.33 * setting.unit)]
    )
    assert closed < flat < opened


def test_densities_that_belong_to_the_best_history():
    """The densities, the sound horizon and the derivative that led there, for a condition that changes with them."""
    fit = _distances()

    def faster(setting, rate=69.0):  # H0 of at least 69 km/s/Mpc, while the data want 67
        row = np.zeros((1, setting.region.size))
        row[0, 0] = -1.0
        return row, np.array([-SPEED_OF_LIGHT_KM_S / (rate * setting.sound_horizon)])

    best = fit.best(rows=faster)
    far = fit.best(rows=faster, start=(60.0, 0.0))  # the search begins where no history exists
    assert far.chi2 == pytest.approx(best.chi2, abs=1e-5)
    y = best.standardized
    assert SPEED_OF_LIGHT_KM_S / (best.sound_horizon_mpc * best.point[0]) == pytest.approx(69.0, rel=1e-6)
    assert np.abs(y).max() > 0.2  # the densities did move
    root = np.linalg.cholesky(CMB_PRIOR_COVARIANCE[1:, 1:])
    omega_b, omega_bc = CMB[0][1:] + root @ y
    assert best.densities == pytest.approx([omega_b, omega_bc], rel=1e-12, abs=0.0)
    matter = (
        omega_bc
        + float(neutrino_density_h2(0.0, fit.masses_ev))
        - 2.0 / 3.0 * float(neutrino_density_h2(0.0, (0.0,) * 3))
    )
    horizon = float(sound_horizon_mpc(drag_redshift(omega_b, matter), omega_b, omega_bc))
    assert best.sound_horizon_mpc == pytest.approx(horizon, rel=1e-6)

    def lowest(y):
        setting = fit.setting(y)
        rows = faster(setting)
        found = minimize_convex(fit.objective(setting), setting.region, fit._start(setting, rows), rows=rows, gap=1e-9)
        return found, setting

    y = np.array([0.3, -0.4])
    found, _ = lowest(y)
    slope = fit._derivative(
        y,
        lambda s: (
            fit.objective(s)(found.point, False)[0] - float(found.multipliers @ fit._held(s, found.point, faster))
        ),
    )
    step = 1e-3 * np.eye(2)
    numerical = [(lowest(y + e)[0].value - lowest(y - e)[0].value) / 2e-3 for e in step]
    assert slope == pytest.approx(numerical, rel=1e-4) and np.abs(slope).min() > 0.05


def test_the_longest_distances_are_those_without_dark_energy():
    z = np.array([0.0, 0.4, 1.1, 2.0])
    region = ExpansionSet(z, lambda t: 0.3 * (1.0 + t) ** 3)
    assert region.reach[:4] == pytest.approx(0.3**-0.5 * (1.0 + z) ** -1.5, rel=1e-12, abs=0.0)
    path = 2.0 * 0.3**-0.5 * (1.0 - (1.0 + z) ** -0.5)  # Einstein-de Sitter
    assert region.reach[4:] == pytest.approx(np.diff(path), rel=1e-10)
    outside = np.zeros(region.size)  # no Hubble distance is zero: the conditions have no value there
    assert region.values(outside) is None
    assert _WithRows(region, (np.ones((1, region.size)), np.zeros(1)), None).values(outside) is None


def test_limits_of_the_input_of_two_bounds():
    with pytest.raises(ValueError, match="rising order"):
        later_hubble_distances(1.0, (-1.0, 0.5), (0.3, 1.0), -1.0, 1.0)
    assert float(largest_power(0.0, 0.3)) == pytest.approx(0.3, rel=1e-12, abs=0.0)
    assert neutron_proton_rates(1.0e6, 1.0e6, corrections=False)[0] > 0.0
    with pytest.raises(ValueError, match="above 1e6 K"):
        neutron_proton_rates(0.99e6, 2.0e6)


# ---- distances, growth and lensing -------------------------------------------------------------------------------------------


def test_the_error_of_a_parameter_of_the_ladder():
    fit = LadderFit(("a", "b"), np.array([1.0, 2.0]), np.array([[0.25, 0.1], [0.1, 0.16]]), 3.0, 4, 70.0, 1.0)
    assert fit.value("a") == (1.0, 0.5) and fit.value("b") == (2.0, pytest.approx(0.4, rel=1e-15, abs=0.0))


def test_residuals_are_what_is_measured_minus_what_is_expected():
    data = GrowthData(np.array([0.1, 0.5]), np.array([0.5, 0.4]), np.diag([0.01, 0.04]))
    assert growth_residuals(data, [0.4, 0.5]) == pytest.approx([1.0, -0.5], rel=1e-12, abs=0.0)


def test_one_bad_multipole_is_enough_to_refuse_a_spectrum():
    good = np.ones(40)
    bad = np.where(np.arange(40) == 20, np.nan, 1.0)
    for position in range(4):
        spectra = [bad if k == position else good for k in range(4)]
        with pytest.raises(ValueError, match="finite numbers"):
            lens_spectra(*spectra, 10)


# ---- mechanics ----------------------------------------------------------------------------------------------------------------


def test_velocity_for_a_mass_that_grows_with_time():
    """L = exp(t) |v|^2 / 2 in the plane, so p = exp(t) v and H = exp(-t) |p|^2 / 2."""
    hamiltonian = LegendreHamiltonian(lambda q, v, t: 0.5 * np.exp(t) * (v @ v))
    p = np.array([0.4, -1.1])
    assert hamiltonian.velocity([0.0, 0.0], p, 0.8) == pytest.approx(np.exp(-0.8) * p, rel=1e-12, abs=0.0)
    assert float(hamiltonian([0.0, 0.0], p, 0.8)) == pytest.approx(0.5 * np.exp(-0.8) * (p @ p), rel=1e-12, abs=0.0)


def test_a_charge_that_depends_on_time_generates_its_symmetry():
    # Q = p q / 2 - t p^2 / (2 m): delta q = dQ/dp, delta p = -dQ/dq
    q, p, t, m = 1.3, -0.6, 0.7, 2.0
    dq, dp = canonical_symmetry_variation(lambda q, p, t: 0.5 * q[0] * p[0] - t * p[0] ** 2 / (2.0 * m), [q], [p], t)
    assert dq == pytest.approx([0.5 * q - t * p / m], rel=1e-12, abs=0.0) and dp == pytest.approx(
        [-0.5 * p], rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize("step", [leapfrog_kdk_step, leapfrog_dkd_step, forest_ruth_step])
def test_a_step_that_does_not_begin_at_time_zero(step):
    """The force grows linearly with the time, so every scheme gives the velocity without an error."""
    t, dt = 2.0, 0.3
    _, v = step([0.0], [1.0], t, dt, lambda q, t: np.array([t]))
    assert v == pytest.approx([1.0 + 0.5 * ((t + dt) ** 2 - t**2)], rel=1e-13, abs=0.0)


def test_potentials_with_an_awkward_value_at_the_place_of_the_search():
    """The zero of a potential is free, but the lifted metric is singular where potential and offset cancel."""

    def oscillator(lowest):
        return lambda q: (q[0] * q[0] + q[1] * q[1]) / 2 + lowest

    # at (1, 2) the first potential is -1, where the usual offset of 1 cannot be used
    awkward, usual = (polynomial_integral_bound(oscillator(v), [1, 2], 2) for v in (Fraction(-7, 2), Fraction(1, 2)))
    assert (awkward.bound, awkward.known) == (usual.bound, usual.known)
    # a constant potential: a number, two momenta and the angular momentum of a free particle in the plane
    assert polynomial_integrals(lambda q: 0.0 * q[0] + 3.0, [0.3, 0.7], 1).dimension == 4
    # a uniform field: of these only the number and the momentum across the field remain
    assert polynomial_integrals(lambda q: 2.0 * q[0], [0.3, 0.7], 1).dimension == 2


def test_scales_of_coordinates_of_different_units():
    """sqrt(W_ii), or for a zero on the diagonal the largest |W_ij| / s_j, or the root of the row if nothing has a scale."""
    assert _inertia_scale(np.array([[0.0, 6.0], [6.0, 4.0]])) == pytest.approx([3.0, 2.0], rel=1e-15, abs=0.0)
    assert _inertia_scale(np.array([[0.0, 9.0], [9.0, 0.0]])) == pytest.approx([3.0, 3.0], rel=1e-15, abs=0.0)


def test_one_time_without_a_value_is_enough_to_refuse_a_charge():
    path = variational_path(lambda q, v, t: 0.5 * v[0] ** 2, [0.0], [1.0], 0.1, 4)
    assert discrete_noether_charge(path, lambda q, v, t: np.array([2.0])) == pytest.approx(
        np.full(5, 2.0), rel=1e-14, abs=0.0
    )
    with pytest.raises(ValueError, match="depends on the velocity"):
        discrete_noether_charge(path, lambda q, v, t: v if t > 0.35 else np.array([2.0]))


def test_linear_algebra_of_the_search_for_symmetries():
    # one equation for three unknowns has two solutions
    null, columns, singular, _ = _null_space(np.array([[1.0, 2.0, 2.0]]), 1e-8)
    assert null.shape == (2, 3) and singular.tolist() == [1.0, 0.0, 0.0]
    assert np.abs(null / columns @ [1.0, 2.0, 2.0]).max() < 1e-15
    # what remains of rounding is measured against the largest number of its row
    assert _reduced(np.array([[1.0, 100.0, 3e-8]]), np.ones(3), [0, 2, 1]).tolist() == [[1.0, 100.0, 0.0]]
    rows = _reduced(np.array([[1.0, 100.0, 3e-6]]), np.ones(3), [0, 2, 1])
    assert rows[0, 2] == 3e-6
    # the worst equation counts, not the best
    defect = _relative_defect(np.array([[1.0, 0.0], [3.0, 4.0]]), np.array([[0.0, 1.0]]), np.ones(2))
    assert defect == pytest.approx(0.8, rel=1e-14, abs=0.0)


# ---- nuclei -------------------------------------------------------------------------------------------------------------------------


def test_derivatives_of_the_reactions_in_the_first_minutes():
    """A wrong matrix only slows the solver down, so the abundances do not show it."""
    network = _Network(0.0224, 3.044, _weak_splines(NEUTRON_LIFETIME_S, False), {}, None)
    y = np.array([0.1, 0.7, 0.3, 0.2, 0.4, 0.5, 0.15, 0.25])
    for kelvin in (6e9, 9e8, 4e8):
        x = np.log(kelvin)
        matrix = network.jacobian(x, y)
        for i in range(8):  # quadratic in every abundance: the central difference has no error of its own
            step = 0.1 * np.eye(8)[i]
            slope = (network.rate(x, y + step) - network.rate(x, y - step)) / 0.2
            assert matrix[:, i] == pytest.approx(slope, rel=1e-6, abs=1e-12 * np.abs(matrix).max())


def test_attraction_of_the_electron_by_the_proton():
    """The function of Fermi written with gamma functions, and its limit for slow electrons (Sommerfeld)."""
    alpha, radius = 1.0 / 137.035999177, 0.841 / 386.15926744  # of the proton, in Compton wavelengths of the electron
    g = np.sqrt(1.0 - alpha**2) - 1.0
    for beta in (0.05, 0.6, 0.99):
        p, eta = beta / np.sqrt(1.0 - beta**2), alpha / beta
        size = np.abs(gamma(1.0 + g + 1j * eta)) ** 2 / gamma(3.0 + 2.0 * g) ** 2
        expected = 4.0 * (1.0 + 0.5 * g) * (2.0 * radius * p) ** (2.0 * g) * np.exp(np.pi * eta) * size
        assert float(_fermi_function(np.array(beta))) == pytest.approx(expected, rel=1e-9)
    slow = 2.0 * np.pi * alpha / 1e-3
    assert float(_fermi_function(np.array(1e-3))) == pytest.approx(slow / (1.0 - np.exp(-slow)), rel=1e-3)


# ---- images ----------------------------------------------------------------------------------------------------------------------


def test_level_of_the_sky_from_mean_and_median():
    slight = np.repeat([10.0, 11.0, 12.0, 13.0], [30, 40, 25, 10])  # a tail to the right, none of it cut off
    level, scatter = estimate_background(slight)
    assert level == pytest.approx(2.5 * 11.0 - 1.5 * slight.mean(), rel=1e-12) and scatter == pytest.approx(
        slight.std()
    )
    strong = np.repeat(
        [10.0, 11.0, 12.0, 13.0, 14.0], [40, 20, 20, 15, 10]
    )  # here the two differ by more than 0.3 sigma
    assert abs(2.5 * 11.0 - 1.5 * strong.mean() - 11.0) > 0.3 * strong.std()
    assert estimate_background(strong)[0] == 11.0


def test_a_cosmic_ray_is_replaced_by_the_median_of_its_surroundings():
    row, column = np.mgrid[0:40, 0:60]
    image = 1000.0 + 20.0 * column + 3.0 * row
    clean = image.copy()
    image[20, 30] += 5000.0
    cleaned, mask = detect_cosmic_rays(image, gain_e_adu=1.0, read_noise_e=5.0)
    assert np.argwhere(mask).tolist() == [[20, 30]]
    around = clean[18:23, 28:33][~mask[18:23, 28:33]]
    assert cleaned[20, 30] == np.median(around)


def test_the_highest_values_are_only_rejected_if_enough_remain():
    rng = np.random.default_rng(4)
    frames = 100.0 + rng.normal(size=(3, 5, 6))
    all_three = subtract_static_sky(frames, reject_highest=0)[1]
    assert subtract_static_sky(frames, reject_highest=2)[1] == pytest.approx(all_three, rel=1e-15, abs=0.0)
    assert np.all(subtract_static_sky(frames, reject_highest=1)[1] <= all_three)


# ---- relativity ------------------------------------------------------------------------------------------------------------------


def test_the_points_of_a_geodesic_must_go_one_way():
    flat = lambda x: np.diag([-1.0, 1.0])  # noqa: E731
    with pytest.raises(ValueError, match="strictly monotonic"):
        integrate_geodesic(flat, [0.0, 0.0], [1.0, 0.0], [0.0, 1.0, 0.5])
    places, _ = integrate_geodesic(flat, [0.0, 0.0], [1.0, 0.0], [0.0, -1.0, -2.0])
    assert places[-1] == pytest.approx([-2.0, 0.0], abs=1e-12)


def test_a_symmetry_may_be_given_as_a_function():
    metric = partial(schwarzschild_metric, mass_geometric_m=1.0)
    x = np.array([0.0, 6.0, 1.1, 0.2])
    fixed = killing_flux_form(metric, (1.0, 0.0, 0.0, 0.0))(x)
    assert killing_flux_form(metric, lambda x: np.array([1.0, 0.0, 0.0, 0.0]))(x) == pytest.approx(
        fixed, rel=1e-14, abs=0.0
    )


def test_directions_that_are_not_orthogonal_to_the_symmetry():
    """Flat space with the angle phi - r z: what commutes with the rotation is known, but the axes are oblique everywhere."""

    def metric(x):
        slope, flat = [x[1], x[0], 1.0], np.diag([1.0, 1.0, 0.0])  # d phi = d psi + z dr + r dz
        return np.array([[flat[i, j] + x[0] * x[0] * slope[i] * slope[j] for j in range(3)] for i in range(3)])

    # p_z and L_z; p_z^2, p_z L_z, L_z^2, H, L^2 and the z component of p x L
    for valence, number in ((1, 2), (2, 6)):
        assert killing_tensors(metric, [1.3, 0.4, 0.0], valence, ignorable=(2,)).dimension == number


def test_no_count_without_a_clear_difference_from_rounding():
    assert _cut(np.array([1.0, 1e-3, 1e-12]), 1e-13, 1.0, "test") == 2
    with pytest.raises(KillingResolutionError):  # between 30 and 1000 times the rounding
        _cut(np.array([1.0, 1e-3, 1e-11]), 1e-13, 1.0, "test")
    with pytest.raises(KillingResolutionError):  # all clear, but the rounding itself is too large
        _cut(np.array([1.0, 1e-3]), 1e-7, 1.0, "test")


def test_the_number_of_integrals_for_light_does_not_depend_on_the_coordinates():
    """Flat space with u = y - x^2 z in place of y: now p_u^2 appears in the brackets and has to be removed with H = 0.

    A mistake there makes the bound too small, which would be a wrong proof that nothing is conserved.
    """

    def straight(x):
        return np.diag([1, 1, -1, 3]).astype(object)

    def oblique(x):  # dy = du + 2 x z dx + x^2 dz
        slope = [2 * x[0] * x[1], x[0] * x[0], 0, 1]
        flat = np.diag([1, 1, -1, 0])
        return np.array([[flat[i, j] + 3 * slope[i] * slope[j] for j in range(4)] for i in range(4)], dtype=object)

    place = [Fraction(1, 3), Fraction(2, 5), Fraction(1, 7), 0]
    for valence, number in ((1, 7), (2, 26)):  # Killing tensors of the space x, z, t: 6 + 1 and 20 + 6
        for metric in (straight, oblique):
            assert conformal_killing_tensor_bound(metric, place, valence, ignorable=(3,)).bound == number


def test_one_impossible_sum_of_momenta_is_enough_to_refuse():
    light, impossible = [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]], [[1.0, 2.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    assert float(invariant_mass_kg(np.array(light))) == pytest.approx(np.sqrt(2.0) / 299792458.0, rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="spacelike"):
        invariant_mass_kg(np.array([light, impossible]))


def test_vectors_may_be_lists():
    event, moving = [2.0, 1.0, 0.0, 0.5], [1e8, 0.0, 0.0]
    for product in (minkowski_inner_product(event, event), minkowski_inner_product(np.array(event), np.array(event))):
        assert float(product) == pytest.approx(-(2.0**2) + 1.0 + 0.25, rel=1e-15, abs=0.0)
    assert np.array_equal(add_velocities_m_s(moving, moving), add_velocities_m_s(np.array(moving), np.array(moving)))
    with pytest.raises(ValueError, match="length 4"):
        minkowski_inner_product([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


def test_masses_and_lengths_below_one_are_allowed():
    heavy = float(light_deflection_angle_rad(2.0e30, 7.0e8))
    assert float(light_deflection_angle_rad(0.5, 0.25)) == pytest.approx(
        heavy * (0.5 / 2.0e30) * (7.0e8 / 0.25), rel=1e-12, abs=0.0
    )


def test_a_charged_black_hole_without_charge():
    x = np.array([0.0, 9.0, 1.1, 0.3])
    for mass in (1.0, 1.7):
        expected = schwarzschild_metric(x, mass)
        assert reissner_nordstrom_metric(x, mass, 0.0) == pytest.approx(expected, rel=1e-15, abs=0.0)


# ---- spectra -------------------------------------------------------------------------------------------------------------------------


def test_a_spectrum_uses_every_row_and_the_sky_of_its_own_pixel():
    data = np.arange(12.0).reshape(3, 4) + 10.0  # rows across, columns along the spectrum
    sky = np.arange(12.0).reshape(3, 4) / 7.0
    options = {"gain_e_per_adu": 1.0, "read_noise_e": 1.0}
    assert box_extract(data, **options).flux == pytest.approx(data.sum(axis=0), rel=1e-14, abs=0.0)
    expected = (data - sky).sum(axis=0)
    assert box_extract(data, sky=sky, **options).flux == pytest.approx(expected, rel=1e-14, abs=0.0)
    assert box_extract(data.T, sky=sky.T, spatial_axis=1, **options).flux == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_a_bad_pixel_does_not_enter_the_fit():
    t = np.linspace(-1.0, 1.0, 30)
    y = 1.0 + 0.5 * t + 0.01 * np.random.default_rng(5).normal(size=30)
    good = np.arange(30) != 11
    expected = _clipped_fit(t[good], y[good], np.ones(29), 1, 100.0)
    broken = np.where(good, y, np.nan)
    assert _clipped_fit(t, broken, np.ones(30), 1, 100.0)[good] == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_the_pixels_of_a_spectrum_leave_no_gap():
    wavelength = np.array([1.0, 2.0, 4.0, 5.0])  # edges at 0.5, 1.5, 3, 4.5 and 5.5
    assert _pixel_weights(wavelength, 0.0, 10.0).tolist() == [1.0, 1.5, 1.5, 1.0]
    assert _pixel_weights(wavelength, 1.0, 3.5).tolist() == [0.5, 1.5, 0.5, 0.0]


@pytest.mark.parametrize("points", [5, 9])
def test_number_of_points_of_a_correlation_peak(points):
    lags = np.arange(-20.0, 20.0)
    correlation = CrossCorrelation(lags, 1.0 - 0.01 * (lags - 0.3) ** 2)  # a parabola: the fit is exact
    peak = fit_correlation_peak(correlation, lag_window_bins=(-5.0, 5.0), n_points=points)
    assert (peak.centre_bins, peak.height) == (pytest.approx(0.3, abs=1e-12), pytest.approx(1.0, rel=1e-12))
    with pytest.raises(ValueError, match="odd"):
        fit_correlation_peak(correlation, lag_window_bins=(-5.0, 5.0), n_points=points + 1)


def test_the_scale_that_goes_with_a_radial_velocity():
    wavelength = np.linspace(4000.0, 6000.0, 4000)
    lines = 1.0 - sum(0.5 * np.exp(-0.5 * ((wavelength - c) / 2.0) ** 2) for c in (4300.0, 4800.0, 5150.0, 5600.0))
    found = radial_velocity_cross_correlation(wavelength, lines, wavelength, lines, n_bins=1024)
    assert found.velocity_km_s == pytest.approx(0.0, abs=1e-6)
    assert found.bins_per_ln_lambda == pytest.approx(1024 / np.log(6000.0 / 4000.0), rel=2e-3)


# ---- stars and statistics --------------------------------------------------------------------------------------------------------------


def test_the_numbers_of_stars_do_not_jump():
    """Kroupa's function changes its slope at 0.08, 0.5 and 1 solar mass, not its value."""
    for mass in (0.08, 0.5, 1.0):
        below, above = (float(kroupa_dn_dm(mass * f)) for f in (1.0 - 1e-9, 1.0 + 1e-9))
        assert above == pytest.approx(below, rel=1e-7, abs=0)


def test_a_law_without_stars_is_refused():
    with pytest.raises(ValueError, match="amplitude and index"):
        kennicutt_schmidt_sfr_surface_density(10.0, amplitude=0.0)
    with pytest.raises(ValueError, match="amplitude and index"):
        kennicutt_schmidt_sfr_surface_density(10.0, index=0.0)


def test_one_error_for_all_data():
    x, y = np.arange(5.0), np.array([1.0, 2.9, 5.2, 7.1, 8.8])
    same, one = fit_line(x, y, np.full(5, 0.2)), fit_line(x, y, 0.2)
    assert one.parameters == pytest.approx(same.parameters, rel=1e-13, abs=0.0)
    assert one.covariance == pytest.approx(same.covariance, rel=1e-13, abs=0.0)
    assert one.chi_square == pytest.approx(same.chi_square, rel=1e-12)


def test_independent_samples_have_a_correlation_time_of_one():
    noise = np.random.default_rng(6).normal(size=(20000, 4, 1))
    assert float(autocorrelation_time(noise)[0]) == pytest.approx(1.0, abs=0.05)


def test_the_measure_of_convergence_step_by_step():
    chain = np.random.default_rng(7).normal(size=(6, 2, 1)) + np.array([0.0, 1.0])[None, :, None]
    parts = [chain[a : a + 3, w, 0] for a in (0, 3) for w in (0, 1)]
    within = sum(sum((p - sum(p) / 3.0) ** 2) / 2.0 for p in parts) / 4.0
    means = [sum(p) / 3.0 for p in parts]
    between = 3.0 * sum((m - sum(means) / 4.0) ** 2 for m in means) / 3.0
    expected = np.sqrt((2.0 / 3.0 * within + between / 3.0) / within)
    assert float(split_rhat(chain)[0]) == pytest.approx(expected, rel=1e-13, abs=0.0)


# ---- topology ------------------------------------------------------------------------------------------------------------------------


def _three_bands(k):
    """Hofstadter's bands for one third of a flux quantum, with the numbers 1, -2 and 1."""
    h = np.diag(-2.0 * np.cos(k[1] - 2.0 * np.pi * np.arange(1, 4) / 3)).astype(complex)
    h[0, 1] = h[1, 0] = h[1, 2] = h[2, 1] = -1.0
    h[0, 2] += -np.exp(-3j * k[0])
    h[2, 0] += -np.exp(3j * k[0])
    return h


def test_a_group_of_bands_has_the_sum_of_their_numbers():
    periods, mesh = (2.0 * np.pi / 3.0, 2.0 * np.pi), (6, 18)
    assert chern_numbers(_three_bands, periods, shape=mesh).values == (1, -2, 1)
    assert chern_numbers(_three_bands, periods, groups=[(0, 1), (2,)], shape=mesh).values == (-1, 1)
    # another basis of the group at every point changes nothing
    k = np.stack(np.meshgrid(np.arange(6) * periods[0] / 6, np.arange(18) * periods[1] / 18, indexing="ij"), axis=-1)
    frames = np.linalg.eigh(np.stack([[_three_bands(x) for x in row] for row in k]))[1][..., :2]
    rng = np.random.default_rng(8)
    mix = np.linalg.qr(rng.normal(size=(6, 18, 2, 2)) + 1j * rng.normal(size=(6, 18, 2, 2)))[0]
    assert lattice_field_strength(frames @ mix) == pytest.approx(lattice_field_strength(frames), abs=1e-12)


def test_large_matrices_may_have_large_rounding_errors():
    """A Hamiltonian in joules or in units of its level spacing: what counts is the error relative to its size."""

    def large(k):
        rounded = 1e12 * _three_bands(k)
        rounded[0, 1] += 1e-4  # sixteen digits
        return rounded

    assert chern_numbers(large, (2.0 * np.pi / 3.0, 2.0 * np.pi), shape=(6, 18)).values == (1, -2, 1)
    apart = chern_numbers(lambda k: 1e12 * np.diag([np.cos(k[0]), 3.0 + np.cos(k[1])]))  # most elements are zero
    assert apart.values == (0, 0)
    with pytest.raises(BandTouchingError, match="coincide"):  # two equal energies that differ by rounding
        quantum_geometric_tensor(lambda p: np.diag([1e12, 1e12 + 1e-3, 2e12]) * (1.0 + 0.0 * p[0]), [0.3])


def test_neighbouring_states_that_are_orthogonal_in_one_direction():
    states = np.zeros((3, 4, 2), dtype=complex)
    states[..., 0] = 1.0
    states[1, 2] = [0.0, 1.0]  # orthogonal to its neighbours
    with pytest.raises(BandTouchingError, match="orthogonal"):
        lattice_field_strength(states, periodic=(False, False))
    states[:, :, 0], states[:, :, 1] = np.array([1.0, 1.0, 0.0])[:, None], np.array([0.0, 0.0, 1.0])[:, None]
    with pytest.raises(BandTouchingError, match="orthogonal"):  # at one place along the first axis only
        lattice_field_strength(states, periodic=(False, False))


def test_eigenvalues_at_a_level_that_is_not_zero():
    assert spectral_flow(lambda x: np.array([x, -1.0]), 0.0, 2.0, level=1.0) == 1  # -1 is not on the level 1
    with pytest.raises(ValueError, match="on the level"):
        spectral_flow(lambda x: np.array([x, 5.0]), 1.0, 2.0, level=1.0)


def test_shapes_and_fields_of_small_size():
    field = lambda x: x - np.array([0.3, 0.2])  # noqa: E731
    assert winding_number(field, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]).number == 1  # a triangle
    # the unit of a field does not decide whether its zero is degenerate
    assert jacobian_index(lambda x: np.array([1e-20 * x[0], x[1]]), [0.0, 0.0]) == 1
    with pytest.raises(ValueError, match="finite"):
        betti_curves(np.array([[1.0, np.nan], [0.0, 2.0]]), [0.5])


@pytest.mark.parametrize("shape", [(6, 5, 4), (6, 5, 7)])
def test_the_mean_wavenumber_counts_every_wave_once(shape):
    """The library adds up half of the waves; the shortest one along the last axis has no partner if the number is even."""
    field = np.random.default_rng(9).normal(size=shape)
    power = np.abs(np.fft.fftn(field - field.mean())) ** 2
    k2 = sum(k**2 for k in np.meshgrid(*(2.0 * np.pi * np.fft.fftfreq(n, 0.5) for n in shape), indexing="ij"))
    expected = np.sqrt(np.sum(power * k2) / np.sum(power) / (6.0 * np.pi))
    assert gaussian_wavenumber(field, 0.5) == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_order_in_which_a_region_begins_to_wind_around_the_box():
    field = np.random.default_rng(10).normal(size=(8, 8, 8))
    falling = persistence_diagram(field, periodic=True).winding_levels
    rising = persistence_diagram(field, periodic=True, falling=False).winding_levels
    assert falling.size == rising.size == 3
    assert np.all(np.diff(falling) <= 0.0) and np.all(np.diff(rising) >= 0.0) and rising[0] < rising[-1]


# ---- waves ---------------------------------------------------------------------------------------------------------------------------


def test_the_energy_of_a_wave_has_three_parts():
    parts = np.random.default_rng(11).normal(size=(3, 2, 5))
    waves = ZonalWaves(1.0, np.array([0.1, 0.2]), np.arange(5.0), *parts)
    expected = np.sum(parts**2, axis=0)
    assert waves.energy == pytest.approx(expected / expected.sum(axis=1)[:, None], rel=1e-14, abs=0.0)


def test_the_unit_of_length_does_not_matter_for_a_star():
    profile = polytropic_wave_profile(2.0, points=200)
    larger = replace(
        profile,
        radius_centres=7.0 * profile.radius_centres,
        radius_faces=7.0 * profile.radius_faces,
        c_centres=7.0 * profile.c_centres,
    )
    here, there = topological_mode(profile), topological_mode(larger)
    assert (there.flow, there.radius, there.degree) == (
        here.flow,
        pytest.approx(here.radius),
        pytest.approx(here.degree),
    )
    assert there.width == pytest.approx(here.width, rel=1e-12, abs=0.0) and 0.05 < here.width < 1.0


# ---- parts of the core ----------------------------------------------------------------------------------------------------------


def test_numbers_without_dimensions_beside_a_series():
    """A NumPy array without axes is a number; the powers of a unit have the right names."""
    series = taylor_variables(np.array([2.0, 1.0]), 2)[0]
    assert (series + np.array(3.0)).coefficients.tolist() == [5.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    exact = modular_variables([Fraction(1, 2), 2], 2, FIELD_PRIMES[0])[0]
    assert (exact * np.array(4)).coefficients.tolist() == [2, 4, 0, 0, 0, 0]
    assert str(Quantity(2.0, "km/s").unit ** 2) == "km^2 s^-2" and str(Quantity(2.0, "m").unit ** -1) == "m^-1"
    assert (Quantity(1.0, "m") != "text") is True


def test_a_series_without_all_its_derivatives_is_refused():
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="not analytic"):
        1.0 / taylor_variables(np.array([1e-200]), 3)[0]  # the value is a number, the derivatives are not


def test_the_list_of_constants_has_the_names_of_the_module():
    table = all_constants()
    assert table["SPEED_OF_LIGHT"] is constants.SPEED_OF_LIGHT and len(table) > 20
    assert all(getattr(constants, name) is value for name, value in table.items())


def test_a_small_element_is_compared_with_the_largest_one():
    def f(x):
        return np.array([2.0 + x[0], 1e-14 * (1.0 + x[0])])

    x = np.array([0.5])
    tiny, _, _, largest = _differentiation._stencil(f, x, 0, 1e-3, f(x), _differentiation._Trace())[4][:4]
    assert tiny.tolist() == [False, True]
    assert largest == pytest.approx(2.503 / 1e-3, rel=1e-12)


# ---- files ----------------------------------------------------------------------------------------------------------------------------


def test_an_image_that_fills_its_block_exactly(tmp_path):
    first, second = np.arange(360.0).reshape(18, 20), np.full((4, 5), 7.0)  # 360 numbers of 8 bytes are 2880 bytes
    path = tmp_path / "two.fits"
    write_fits(tmp_path / "a.fits", first)
    write_fits(tmp_path / "b.fits", second)
    extension = (tmp_path / "b.fits").read_bytes()
    card = b"XTENSION= 'IMAGE   '           / image extension".ljust(80)
    start = extension.index(b"SIMPLE")
    path.write_bytes((tmp_path / "a.fits").read_bytes() + card + extension[start + 80 :])
    assert np.array_equal(read_fits(path, 0)[0], first) and np.array_equal(read_fits(path, 1)[0], second)
