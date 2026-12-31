"""A scalar field in a potential: background and perturbations, against exact limits and two other formulations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from kozmos.cmb import FieldMotion, Universe, mode_functions, with_scalar_field
from kozmos.cmb._tools import HUBBLE_100
from kozmos.cmb.scalar_field import _derivatives
from kozmos.cosmology.scalar_field import thawing_history

SCALE = 0.153  # M_P


def hill(phi):
    """The potential of an axion-like field that holds a tenth of the energy near z = 3700."""
    return 4.56e8 * (1.0 - np.cos(phi / SCALE)) ** 3


@pytest.fixture(scope="module")
def swinging():
    return with_scalar_field(Universe(h=0.72, omega_b=0.0226, omega_c=0.130), hill, 2.8 * SCALE)


@pytest.mark.parametrize("height", [0.1, 0.5])
def test_a_flat_potential_is_a_cosmological_constant(height):
    # the constant that is added is negative if the potential alone is more than the dark energy of today
    plain = Universe()
    field = with_scalar_field(plain, lambda phi: height + 0.0 * phi, 1.0)
    motion = field.dark_energy
    assert isinstance(motion, FieldMotion)
    assert motion.constant == pytest.approx(plain._dark - height, rel=1e-12, abs=0.0)
    assert np.all(motion.value == 1.0)
    assert np.all(motion.equation_of_state == -1.0)
    assert field.expansion == pytest.approx(plain.expansion, rel=1e-13, abs=0.0)
    assert field.optical_depth == pytest.approx(plain.optical_depth, rel=1e-8)
    k, times = np.array([0.001, 0.02]), np.array([200.0, 285.0, 5000.0])
    a, b = mode_functions(plain, k, times), mode_functions(field, k, times)
    for name in ("phi", "psi", "temperature_monopole", "matter"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=2e-3, abs=2e-4), name


def test_the_field_keeps_its_energy_until_it_moves(swinging):
    motion, a = swinging.dark_energy, swinging.scale_factor
    share = motion.energy / (swinging.expansion / a / HUBBLE_100) ** 2
    early = a < 0.01
    peak = int(np.argmax(np.where(early, share, 0.0)))
    assert share[peak] == pytest.approx(0.100, abs=0.001)
    assert 1.0 / a[peak] - 1.0 == pytest.approx(3700.0, rel=0.01)
    # it stands still at first, turns round several times, and ends in the minimum
    assert np.all(motion.value[a < 1e-7] == pytest.approx(2.8 * SCALE, rel=1e-6))
    assert np.sum(np.diff(np.sign(motion.rate[a > 1e-5])) != 0) >= 4
    assert abs(motion.value[-1]) < 0.02 * SCALE
    # d rho = -3 (rho + p) d ln a, and what the universe sees is what was integrated
    slope = CubicSpline(motion.log_a, np.log(motion.energy))(motion.log_a, 1)
    assert np.max(np.abs(slope + 3.0 * (1.0 + motion.equation_of_state))) < 2e-6
    assert motion.expansion == pytest.approx(swinging.expansion, rel=1e-12, abs=0.0)
    assert motion.energy[-1] == pytest.approx(swinging._dark, rel=1e-9)
    assert float(motion(3000.0)) * swinging._dark == pytest.approx(
        np.interp(-np.log1p(3000.0), motion.log_a, motion.energy), rel=1e-4
    )
    # averaged over its swings it falls as in a potential phi^6, w = 1/2
    late = (a > 0.01) & (a < 0.1)
    early_field = motion.energy - motion.constant
    fall = np.polyfit(np.log(a[late]), np.log(early_field[late]), 1)[0]
    assert fall == pytest.approx(-4.5, abs=0.1)


def test_a_field_with_hardly_any_energy_comes_to_rest():
    # swings around a minimum that is not at zero; what is left of the potential there counts as dark energy
    plain = Universe()
    universe = with_scalar_field(plain, lambda phi: 0.1 + 3e8 * (phi - 0.2) ** 2, 0.2 + 1e-5)
    motion = universe.dark_energy
    assert motion.value[-1] == pytest.approx(0.2, abs=1e-6)
    assert motion.rate[-1] == motion.force[-1] == motion.stiffness[-1] == 0.0
    assert np.max(np.abs(motion.rate)) > 0.0
    assert motion.constant == pytest.approx(plain._dark - 0.1, rel=1e-3)
    assert universe.expansion == pytest.approx(plain.expansion, rel=1e-4)


def test_the_exponential_potential_against_another_program():
    # all dark energy in the field: the factor in front of the potential is found from h
    massless = Universe(neutrino_masses_ev=(0.0, 0.0, 0.0))
    universe = with_scalar_field(massless, lambda phi: np.exp(-phi), 0.0, fill="factor")
    total = massless.h**2
    other = thawing_history(
        lambda phi: np.exp(-phi), (massless.omega_b + massless.omega_c) / total, omega_r=massless._radiation / total
    )
    z = np.array([0.0, 0.3, 1.0, 3.0, 30.0])
    assert universe.hubble_km_s_mpc(z) / (100.0 * universe.h) == pytest.approx(other.e_function(z), rel=1e-6)
    assert universe.dark_energy.factor == pytest.approx(other.amplitude * total, rel=1e-6)
    assert universe.dark_energy.constant == 0.0
    w = np.interp(-np.log1p(z), universe.dark_energy.log_a, universe.dark_energy.equation_of_state)
    assert w == pytest.approx(other.eos(z), abs=1e-5)


def test_perturbations_against_the_fluid_with_the_same_history():
    # a field that never turns round can also be followed as a fluid with a sound speed of 1: other variables, other equations
    universe = with_scalar_field(Universe(), lambda phi: np.exp(-1.2 * phi), 0.0, fill="factor")
    fluid = replace(universe, dark_energy=lambda z: universe.dark_energy(z), reionization_redshift=None)
    k, times = np.array([0.0002, 0.001, 0.01]), np.array([285.0, 6000.0, 11000.0, 13900.0])
    a, b = mode_functions(universe, k, times), mode_functions(fluid, k, times)
    for name in ("phi", "psi", "matter", "temperature_monopole"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=2e-3, abs=2e-4), name
    assert a.phi_rate[1:] == pytest.approx(b.phi_rate[1:], abs=2e-7)
    plain = mode_functions(Universe(), k, times)
    assert np.max(np.abs(a.phi[-1] / plain.phi[-1] - 1.0)) > 0.02  # the field does change the potentials


def test_the_field_obeys_the_equations_that_are_not_used(swinging):
    # the rate of the potential follows from its value only if the energy and the momentum of the field fit together
    k, centre = np.array([0.01, 0.05, 0.12]), np.array([80.0, 130.0, 200.0])
    step = 0.05
    times = np.sort(np.concatenate([centre - step, centre, centre + step]))
    m = mode_functions(swinging, k, times, tolerance=1e-5)
    slope = (m.phi[2::3] - m.phi[0::3]) / (2.0 * step)
    size = np.max(np.abs(m.phi_rate), axis=0)
    assert np.max(np.abs(slope - m.phi_rate[1::3]) / size) < 2e-3


@pytest.mark.parametrize("scale", [1.0, 0.03, 1e-3, 1e-4])
def test_the_derivatives_find_the_scale_of_the_potential(scale):
    """V'' decides whether the field swings or runs away, also close to the minimum, where it is much smaller than elsewhere."""
    x = np.concatenate([np.geomspace(1e-6, 0.1, 40), np.linspace(0.1, 3.0, 60)])
    _, slope, bend = _derivatives(lambda phi: (1.0 - np.cos(phi / scale)) ** 3, x * scale)
    fall, sine = 2.0 * np.sin(0.5 * x) ** 2, np.sin(x)
    assert slope * scale == pytest.approx(3.0 * fall**2 * sine, abs=1e-14)
    exact = 6.0 * fall * sine**2 + 3.0 * fall**2 * np.cos(x)
    assert bend * scale**2 == pytest.approx(exact, abs=1e-9)
    assert np.max(np.abs(bend[x < 0.01])) * scale**2 < 1e-6  # not a force away from the minimum


def test_a_field_with_hardly_any_energy_changes_nothing():
    """The potential of the axion-like field with a millionth of its energy and the same mass: every mode as without it."""
    plain = Universe(h=0.72, omega_b=0.0226, omega_c=0.130)
    scale = 1e-3 * SCALE
    field = with_scalar_field(plain, lambda phi: 4.56e2 * (1.0 - np.cos(phi / scale)) ** 3, 2.8 * scale)
    k, times = np.array([5e-6, 1e-3, 0.004]), np.array([280.0, 3000.0, 13000.0])
    with_it, without = (
        mode_functions(u, k, times, tolerance=1e-5) for u in (field, replace(plain, reionization_redshift=None))
    )
    assert np.max(np.abs(with_it.phi / without.phi - 1.0)) < 1e-4
    assert np.max(np.abs(with_it.temperature_monopole - without.temperature_monopole)) < 1e-3


def test_what_is_refused(swinging):
    plain = Universe()
    with pytest.raises(ValueError, match="analytic"):
        with_scalar_field(plain, lambda phi: 0.1 * np.abs(phi), 1.0)
    with pytest.raises(ValueError, match="stay positive"):
        with_scalar_field(plain, lambda phi: -1.0 + 1e9 * phi, 0.0)
    with pytest.raises(ValueError, match="cosmological constant"):
        with_scalar_field(swinging, hill, 1.0)
    with pytest.raises(ValueError, match="fill"):
        with_scalar_field(plain, hill, 0.1, fill="both")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="too fast"):  # an axion that is a part of the dark matter
        with_scalar_field(plain, lambda phi: 1e13 * phi**2, 0.05)
    with pytest.raises(ValueError, match="another universe"):
        mode_functions(replace(swinging, omega_c=0.125), np.array([0.01]), np.array([300.0]))
