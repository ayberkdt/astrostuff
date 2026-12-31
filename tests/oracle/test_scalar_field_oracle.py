"""A scalar field that matters before recombination: ``Universe(scalar_field=True)`` and ``with_scalar_field`` against CAMB.

In the first test CAMB gets the same history as a table of w(a) for a fluid with a sound speed of 1. In the second one both
programs get the same potential and solve for the motion of the field themselves; CAMB calls the model "early quintessence".
It is a different program with its own equations, so agreement tests the perturbations of the field and its share in the
metric.
"""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cmb import Universe, cmb_spectra, with_scalar_field
from kozmos.cmb._tools import HUBBLE_100

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy

H, OMEGA_B, OMEGA_C = 0.70, 0.0226, 0.126


def history(share, power, redshift=3500.0):
    """A constant and a part that has a given share of the energy at ``redshift`` and falls as a^-power afterwards."""
    ratio = 1.0 / (1.0 + redshift)
    others = (OMEGA_B + OMEGA_C) / ratio**3 + 4.18e-5 / ratio**4
    today = Universe(h=H, omega_b=OMEGA_B, omega_c=OMEGA_C)._dark

    def early(z):
        return (
            2.0 * share / (1.0 - share) * others / (1.0 + (1.0 / ((1.0 + np.asarray(z, dtype=float)) * ratio)) ** power)
        )

    return lambda z: 1.0 + (early(z) - float(early(0.0))) / today


@pytest.mark.parametrize(("share", "power"), [(0.10, 4.5), (0.08, 3.0)])
def test_spectra_with_a_field_before_recombination(share, power):
    # with power 3 the field stays: it dilutes like matter but does not clump, which halves the lensing
    universe = Universe(h=H, omega_b=OMEGA_B, omega_c=OMEGA_C, optical_depth=0.054, dark_energy=history(share, power),
                        scalar_field=True)  # fmt: skip
    mine = cmb_spectra(universe, np.log(21.0), 0.965)
    log_a = np.linspace(np.log(1e-7), 0.0, 4000)
    w = np.clip(universe.dark_energy_equation_of_state(log_a)[0], -1.0 + 1e-9, 1.0)
    p = camb.set_params(
        H0=100 * H, ombh2=OMEGA_B, omch2=OMEGA_C, mnu=0.06, omk=0, tau=0.054, As=2.1e-9, ns=0.965, YHe=0.2454
    )
    p.DarkEnergy = camb.dark_energy.DarkEnergyFluid()
    p.DarkEnergy.set_w_a_table(np.exp(log_a), w)
    p.set_for_lmax(3800, lens_potential_accuracy=3, k_eta_fac=3)
    p.NonLinear = camb.model.NonLinear_none
    p.set_accuracy(AccuracyBoost=1.5, lSampleBoost=2)
    results = camb.get_results(p)
    derived = results.get_derived_params()
    assert universe.sound_horizon(universe.drag_redshift) == pytest.approx(derived["rdrag"], rel=3e-5)
    assert derived["rdrag"] < 143.0  # a shorter ruler than the 147 Mpc of the standard universe
    assert 100 * universe.acoustic_angle == pytest.approx(derived["thetastar"], rel=5e-5)
    theirs = results.get_cmb_power_spectra(CMB_unit="muK", spectra=("lensed_scalar", "lens_potential"))
    lensed, potential = theirs["lensed_scalar"], theirs["lens_potential"]
    ell = np.arange(30, 2501)
    assert mine.tt[ell] == pytest.approx(lensed[ell, 0], rel=4e-3)
    assert mine.ee[ell] == pytest.approx(lensed[ell, 1], rel=4e-3)
    assert np.max(np.abs(mine.te[ell] - lensed[ell, 3]) / np.sqrt(lensed[ell, 0] * lensed[ell, 1])) < 3e-3
    ell = np.arange(20, 2001)
    assert mine.lensing[ell] == pytest.approx(potential[ell, 0], rel=5e-3, abs=0.0)


def test_spectra_with_an_oscillating_field():
    """V = m^2 f^2 (1 - cos(phi / f))^3 with a tenth of the energy at z = 3700."""
    height, scale, angle = 4.56e8, 0.153, 2.8  # m^2 f^2 as Omega h^2, f in reduced Planck masses, phi / f at the start
    plain = Universe(h=0.72, omega_b=OMEGA_B, omega_c=0.130, optical_depth=0.054)
    universe = with_scalar_field(plain, lambda phi: height * (1.0 - np.cos(phi / scale)) ** 3, angle * scale)
    mine = cmb_spectra(universe, np.log(21.0), 0.965)
    c = camb.constants
    planck_time_s = np.sqrt(8.0 * np.pi * c.G * c.h_p / (2.0 * np.pi) / c.c**5)  # that of the reduced Planck mass
    mass = np.sqrt(3.0 * height) * HUBBLE_100 / scale * planck_time_s / (c.Mpc / c.c)
    p = camb.set_params(
        H0=72.0, ombh2=OMEGA_B, omch2=0.130, mnu=0.06, omk=0, tau=0.054, As=2.1e-9, ns=0.965, YHe=0.2454,
        dark_energy_model="EarlyQuintessence", m=mass, f=scale, theta_i=angle, n=3, use_zc=False,
    )  # fmt: skip
    p.set_for_lmax(3800, lens_potential_accuracy=3, k_eta_fac=3)
    p.NonLinear = camb.model.NonLinear_none
    p.set_accuracy(AccuracyBoost=1.5, lSampleBoost=2)
    results = camb.get_results(p)
    derived = results.get_derived_params()
    assert universe.sound_horizon(universe.drag_redshift) == pytest.approx(derived["rdrag"], rel=1e-5)
    assert 100 * universe.acoustic_angle == pytest.approx(derived["thetastar"], rel=3e-5)
    theirs = results.get_cmb_power_spectra(CMB_unit="muK", spectra=("lensed_scalar", "lens_potential"))
    lensed, potential = theirs["lensed_scalar"], theirs["lens_potential"]
    ell = np.arange(30, 2501)
    assert mine.tt[ell] == pytest.approx(lensed[ell, 0], rel=2.5e-3)
    assert mine.ee[ell] == pytest.approx(lensed[ell, 1], rel=2.5e-3)
    assert np.max(np.abs(mine.te[ell] - lensed[ell, 3]) / np.sqrt(lensed[ell, 0] * lensed[ell, 1])) < 2e-3
    ell = np.arange(20, 2001)
    assert mine.lensing[ell] == pytest.approx(potential[ell, 0], rel=3e-3)
