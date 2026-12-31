"""The background of the microwave background."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import zeta

from kozmos.cmb import Universe, fermi_dirac_nodes
from kozmos.cosmology.early_universe import neutrino_density_h2, photon_density_h2, sound_horizon_mpc
from kozmos.cosmology.history import comoving_distance_hubble_units


@pytest.fixture(scope="module")
def planck():
    return Universe()


def test_fermi_dirac_moments():
    for n in (3, 4, 6):
        q, w = fermi_dirac_nodes(n)
        assert np.sum(w) == pytest.approx(1.5 * zeta(3), rel=1e-12)
        assert np.sum(w * q) == pytest.approx(7 * np.pi**4 / 120, rel=1e-12)
        assert np.sum(w * q**2) == pytest.approx(22.5 * zeta(5), rel=1e-12)
    with pytest.raises(ValueError, match="number of nodes"):
        fermi_dirac_nodes(0)


def test_expansion_is_that_of_the_other_modules(planck):
    z = np.array([0.0, 0.5, 3.0, 100.0, 1100.0, 1e5])
    dark = planck.h**2 - planck.omega_b - planck.omega_c - photon_density_h2(2.7255) - neutrino_density_h2(0.0)
    e2 = (planck.omega_b + planck.omega_c) * (1 + z) ** 3 + photon_density_h2(2.7255) * (1 + z) ** 4
    e2 = e2 + neutrino_density_h2(z) + dark
    assert planck.hubble_km_s_mpc(z) == pytest.approx(100 * np.sqrt(e2), rel=1e-4)
    assert planck.hubble_km_s_mpc(0.0) == pytest.approx(67.36, rel=1e-12)
    assert planck.omega_matter == pytest.approx(0.3153, abs=3e-4)  # Planck 2018, Table 2


def test_numbers_of_planck(planck):
    # Planck 2018 results VI, Table 2, last column but one: z_* = 1089.92, r_* = 144.43, 100 theta_* = 1.04110,
    # z_drag = 1059.94, r_drag = 147.09
    assert planck.decoupling_redshift == pytest.approx(1089.92, abs=0.3)
    assert planck.drag_redshift == pytest.approx(1059.94, abs=0.3)
    assert planck.sound_horizon(planck.decoupling_redshift) == pytest.approx(144.43, abs=0.1)
    assert planck.sound_horizon(planck.drag_redshift) == pytest.approx(147.09, abs=0.1)
    assert 100 * planck.acoustic_angle == pytest.approx(1.0411, abs=4e-4)
    z = 1060.0
    direct = sound_horizon_mpc(z, planck.omega_b, planck.omega_b + planck.omega_c)
    assert planck.sound_horizon(z) == pytest.approx(float(direct), rel=2e-4)


def test_visibility_is_a_probability(planck):
    eta, g = planck.conformal_time, planck.visibility
    assert np.trapezoid(g * eta, np.log(eta)) == pytest.approx(1.0, abs=2e-4)
    early = eta < 1000.0
    unscattered = np.exp(-np.interp(1000.0, eta, planck.optical_depth_to))  # reionization and the residual electrons
    assert unscattered == pytest.approx(np.exp(-0.0544), abs=1.5e-3)
    assert np.trapezoid((g * eta)[early], np.log(eta[early])) == pytest.approx(unscattered, abs=2e-4)
    peak = eta[np.argmax(np.where(early, g, 0.0))]
    assert planck.redshift_at(peak) == pytest.approx(1090.0, abs=10.0)


def test_optical_depth_and_its_redshift(planck):
    assert planck.reionization_redshift == pytest.approx(7.68, abs=0.05)  # Planck 2018, Table 2
    same = Universe(optical_depth=None, reionization_redshift=planck.reionization_redshift)
    assert same.optical_depth == pytest.approx(0.0544, abs=1e-5)
    never = Universe(optical_depth=None)
    assert never.reionization_redshift is None
    assert np.max(never.electrons[never.scale_factor > 0.01]) < 1e-3
    assert planck.electrons[-1] == pytest.approx(1 + 2 * planck.history.helium_per_hydrogen, abs=1e-3)


def test_time_and_redshift_are_inverse(planck):
    z = np.array([0.0, 1.0, 10.0, 1089.0, 1e5])
    assert planck.redshift_at(planck.time_at(z)) == pytest.approx(z, rel=1e-6, abs=1e-9)
    assert planck.time_at(0.0) == pytest.approx(planck.age_conformal, rel=1e-12)


def test_any_dark_energy():
    constant = Universe(dark_energy=lambda z: np.ones_like(z))
    assert constant.age_conformal == pytest.approx(Universe().age_conformal, rel=1e-12)
    more = Universe(dark_energy=lambda z: (1 + z) ** 0.6)
    assert more.age_conformal < constant.age_conformal
    assert more.decoupling_redshift == pytest.approx(constant.decoupling_redshift, abs=1e-3)
    with pytest.raises(ValueError, match="dark_energy"):
        Universe(dark_energy=lambda z: -np.ones_like(z))


def test_any_ionization_history():
    early = Universe(ionization=lambda z, x: np.where((z > 500) & (z < 1600), x**1.2, x))
    standard = Universe()
    assert early.decoupling_redshift > standard.decoupling_redshift
    assert early.sound_horizon(early.drag_redshift) < standard.sound_horizon(standard.drag_redshift)
    with pytest.raises(ValueError, match="ionization"):
        Universe(ionization=lambda z, x: 2.0 * x)


def test_guards():
    for bad in (
        {"h": 0.0},
        {"h": 0.3},  # more matter than a flat universe has room for
        {"optical_depth": 0.9},
        {"neutrino_masses_ev": (0.1, 0.1)},
        {"neutrino_masses_ev": (-0.1, 0.0, 0.0)},
    ):
        with pytest.raises(ValueError):
            Universe(**bad)


def test_distances_and_ages(planck):
    assert planck.age_gyr() == pytest.approx(13.797, abs=0.01)  # Planck 2018, Table 2
    assert planck.age_gyr(planck.decoupling_redshift) * 1e6 == pytest.approx(372.0, abs=4.0)  # thousands of years
    z = np.array([0.1, 1.0, 5.0])
    expansion = lambda t: np.asarray(planck.hubble_km_s_mpc(t)) / 67.36  # noqa: E731
    direct = np.asarray(comoving_distance_hubble_units(z, expansion)) * 299792.458 / 67.36
    assert planck.comoving_distance(z) == pytest.approx(direct, rel=2e-5)
    assert planck.luminosity_distance(z) / planck.angular_diameter_distance(z) == pytest.approx(
        (1.0 + z) ** 2, rel=1e-14, abs=0.0
    )
    assert planck.comoving_distance(0.0) == pytest.approx(0.0, abs=1e-6)
