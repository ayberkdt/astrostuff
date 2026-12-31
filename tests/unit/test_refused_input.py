"""Input that is no number: refused at once, where before a function hung, ran out of stack or returned an ordinary number.

The cases were found by ``verification/careless.py``, which repeats the calls of all other tests with one number missing.
"""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.astrometry import build_triangles, cross_match, fit_wcs
from kozmos.cmb import Universe, mode_functions
from kozmos.cmb.recombination import ionization_history
from kozmos.cosmology.history import linear_growth
from kozmos.cosmology.nonlinear_power import nonlinear_power
from kozmos.cosmology.particle_mesh import lagrangian_growth
from kozmos.cosmology.scalar_field import integrate_exponential_quintessence
from kozmos.galaxies import bound_members, schechter_luminosity_density
from kozmos.geometry import DifferentialForm, integrate_form
from kozmos.inversion import linear_data
from kozmos.limits import ExpansionSet
from kozmos.mechanics import integrate_hamiltonian, integrate_lagrangian
from kozmos.photometry import aperture_photometry, detect_sources
from kozmos.reduction import combine, detect_cosmic_rays, subtract_dynamic_sky
from kozmos.relativity import integrate_geodesic, minkowski_metric
from kozmos.spectroscopy import rebin_log_wavelength
from kozmos.star_formation import (
    ionized_volume_fraction,
    madau_dickinson_rate,
    reionization_optical_depth,
    supernova_neutrino_background,
)
from kozmos.stars import salpeter_dn_dm
from kozmos.statistics import autocorrelation_time, biweight_location, biweight_scale
from kozmos.time import calendar_to_jd, calendar_to_mjd
from kozmos.topology import betti_curves

NAN = float("nan")
K = np.geomspace(1e-3, 10.0, 40)
SKY = np.random.default_rng(5).normal(size=(9, 9))


def _hubble(z):
    return 70.0 * np.sqrt(0.3 * (1.0 + np.asarray(z)) ** 3 + 0.7)


def _expansion(z):
    return _hubble(z) / 70.0


CASES = {
    "growth of second order": lambda: lagrangian_growth(1.0, _expansion, NAN),
    "linear growth": lambda: linear_growth(0.5, _expansion, 0.3, rtol=NAN),
    "scalar field": lambda: integrate_exponential_quintessence(0.1, 0.1, NAN, 0.0, (0.0, 1.0)),
    "scalar field, start": lambda: integrate_exponential_quintessence(NAN, 0.1, 1.0, 0.0, (0.0, 1.0)),
    "ionized gas": lambda: ionized_volume_fraction(7.0, madau_dickinson_rate, _hubble, first_redshift=NAN),
    "optical depth": lambda: reionization_optical_depth(np.ones_like, _hubble, first_redshift=NAN),
    "neutrinos": lambda: supernova_neutrino_background(10.0, madau_dickinson_rate, _hubble, first_redshift=NAN),
    "luminosity of galaxies": lambda: schechter_luminosity_density(1.0, 1.0, NAN),
    "power of small structures": lambda: nonlinear_power(np.where(K == K[20], NAN, K), K**-2.0, 0.3),
    "members of a halo": lambda: bound_members(
        np.array([[0.1, NAN], [0.1, 0.2], [0.1, 0.2]]), np.zeros((3, 2)), 1.0, a=1.0, hubble_ratio=1.0, mass_strength=1.0,
        softening_length=0.01,
    ),
    "integral of a form": lambda: integrate_form(
        DifferentialForm(1, 2, lambda x: np.array([1.0, 0.0])), lambda u: np.array([u[0], 0.0]), [(0.0, 1.0)], rtol=NAN
    ),
    "path in space-time": lambda: integrate_geodesic(minkowski_metric, np.zeros(4), np.eye(4)[0], [0.0, 1.0], rtol=NAN),
    "aperture": lambda: aperture_photometry(SKY, 4.0, 4.0, NAN),
    "aperture without size": lambda: aperture_photometry(SKY, 4.0, 4.0, 0.0),
    "ring around an aperture": lambda: aperture_photometry(SKY, 4.0, 4.0, 2.0, annulus=(4.0, 3.0)),
    "cosmic rays": lambda: detect_cosmic_rays(SKY, gain_e_adu=NAN, read_noise_e=1.0),
    "sky from neighbours": lambda: subtract_dynamic_sky(np.ones((5, 3, 3)), [0.0, 1.0, NAN, 3.0, 4.0], n_neighbors=3),
    "chain": lambda: autocorrelation_time(np.where(np.arange(24).reshape(6, 2, 2) == 7, NAN, 1.0)),
    "biweight": lambda: biweight_location([1.0, 2.0, 4.0], NAN),
    "biweight scale": lambda: biweight_scale([1.0, 2.0, 4.0], 0.0),
    "slope of the mass function": lambda: salpeter_dn_dm(1.0, alpha=NAN),
    "thresholds": lambda: betti_curves(SKY, [0.0, NAN]),
    "radius of a match": lambda: cross_match([1.0], [1.0], [1.0], [1.0], NAN),
    "triangles": lambda: build_triangles([0.0, 1.0, NAN], [0.0, 1.0, 2.0]),
    "limit for the fit of an image": lambda: fit_wcs([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], [1, 1, 2], [1, 2, 1], clip_sigma=NAN),
    "half a day": lambda: calendar_to_mjd(2026, 12, 30.5),
    "no month": lambda: calendar_to_jd(2026, NAN, 30),
    "times of a Hamiltonian motion": lambda: integrate_hamiltonian(
        lambda q, p, t: 0.5 * p @ p + 0.5 * q @ q, [1.0], [0.0], [0.0, 1.0, NAN, 3.0]
    ),
    "times of a Lagrangian motion": lambda: integrate_lagrangian(
        lambda q, v, t: 0.5 * v @ v - 0.5 * q @ q, [1.0], [0.0], [0.0, 1.0, NAN, 3.0]
    ),
    "wavelengths": lambda: rebin_log_wavelength([4000.0, 4001.0, NAN, 4003.0, 4004.0], np.ones(5), n_bins=8),
    "times of a scalar field": lambda: integrate_exponential_quintessence(
        0.1, 0.1, 1.0, 0.0, (0.0, 1.0), n_eval=[0.0, NAN, 1.0]
    ),
    "box of a group": lambda: bound_members(
        np.ones((3, 4)), np.zeros((3, 4)), NAN, a=1.0, hubble_ratio=1.0, mass_strength=1.0, softening_length=0.1
    ),
    "moment of a group": lambda: bound_members(
        np.ones((3, 4)), np.zeros((3, 4)), 1.0, a=NAN, hubble_ratio=1.0, mass_strength=1.0, softening_length=0.1
    ),
    "expansion around a group": lambda: bound_members(
        np.ones((3, 4)), np.zeros((3, 4)), 1.0, a=1.0, hubble_ratio=NAN, mass_strength=1.0, softening_length=0.1
    ),
    "mass of a group": lambda: bound_members(
        np.ones((3, 4)), np.zeros((3, 4)), 1.0, a=1.0, hubble_ratio=1.0, mass_strength=NAN, softening_length=0.1
    ),
    "wavenumbers of the waves": lambda: mode_functions(Universe(), [0.01, NAN, 0.02], [300.0]),
    "grid of the redshifts": lambda: ExpansionSet([0.0, 0.5, NAN, 2.0], lambda z: 0.3 * (1.0 + z) ** 3),
    "grid of a function": lambda: linear_data([0.0, 1.0, NAN, 3.0], np.ones((1, 4)), [1.0], [0.1]),
}  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_what_is_no_number_is_refused(name):
    with pytest.raises(ValueError, match="."):
        CASES[name]()


@pytest.mark.parametrize("wrong", [{"rtol": NAN}, {"rtol": 0.0}, {"atol": NAN}, {"atol": -1e-9}])
def test_a_tolerance_that_is_none_is_named(wrong):
    """The Hamiltonian motion never ended, and the Lagrangian one blamed the Lagrangian."""
    with pytest.raises(ValueError, match="rtol must be positive and atol must not be negative"):
        integrate_hamiltonian(lambda q, p, t: 0.5 * p @ p + 0.5 * q @ q, [1.0], [0.0], [0.0, 1.0], **wrong)
    with pytest.raises(ValueError, match="rtol must be positive and atol must not be negative"):
        integrate_lagrangian(lambda q, v, t: 0.5 * v @ v - 0.5 * q @ q, [1.0], [0.0], [0.0, 1.0], **wrong)


def test_the_tolerance_of_the_recombination_is_a_positive_number():
    for wrong in (NAN, 0.0):
        with pytest.raises(ValueError, match="rtol must be positive"):
            ionization_history(0.0224, lambda z: 70.0, rtol=wrong)


def test_days_may_be_given_as_floats():
    assert calendar_to_mjd(2026.0, 12.0, 30.0) == calendar_to_mjd(2026, 12, 30)


def test_a_dead_pixel_does_not_hide_the_stars_around_it():
    y, x = np.mgrid[:60, :60]
    image = 50.0 * np.exp(-0.5 * ((x - 30.0) ** 2 + (y - 30.0) ** 2) / 1.5**2)
    whole = detect_sources(image, 0.0, 1.0, smoothing_fwhm=3.0)
    image[30, 36] = np.nan  # before, smoothing made the whole neighbourhood unknown
    found = detect_sources(image, 0.0, 1.0, smoothing_fwhm=3.0)
    assert len(whole.x) == len(found.x) == 1
    assert found.x[0] == pytest.approx(whole.x[0], abs=1e-3) and found.flux[0] == pytest.approx(whole.flux[0], rel=1e-3)


def test_the_number_of_combined_frames_leaves_out_missing_pixels():
    frames = np.ones((4, 2, 2))
    frames[1, 0, 0] = np.nan
    for sigma in (None, 3.0):
        combined, used = combine(frames, sigma=sigma)
        assert np.all(combined == 1.0) and used.tolist() == [[3.0, 4.0], [4.0, 4.0]]
