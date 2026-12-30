"""Perturbations: exact limits, conservation, convergence."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cmb import Universe, mode_functions
from kozmos.cmb.perturbations import _AE, _AI, _B, _C, _ERROR
from kozmos.cmb.universe import HUBBLE_100


@pytest.fixture(scope="module")
def universe():
    return Universe()


@pytest.fixture(scope="module")
def light():
    """No massive neutrinos: faster, and the potentials outside the horizon are known exactly."""
    return Universe(neutrino_masses_ev=(0.0, 0.0, 0.0))


def test_order_conditions_of_the_integrator():
    b, b3 = _B, _B - _ERROR
    for a in (_AE, _AI):
        assert np.allclose(a.sum(axis=1), _C, atol=1e-14)
    for w, order in ((b, 4), (b3, 3)):
        assert w.sum() == pytest.approx(1.0, abs=1e-14)
        assert w @ _C == pytest.approx(1 / 2, abs=1e-14)
        assert w @ _C**2 == pytest.approx(1 / 3, abs=1e-14)
        for a in (_AE, _AI):
            assert w @ a @ _C == pytest.approx(1 / 6, abs=1e-14)
        if order == 4:
            assert w @ _C**3 == pytest.approx(1 / 4, abs=1e-14)
            for a in (_AE, _AI):
                assert w @ (_C * (a @ _C)) == pytest.approx(1 / 8, abs=1e-14)
                assert w @ a @ _C**2 == pytest.approx(1 / 12, abs=1e-14)
                for c in (_AE, _AI):  # the coupling conditions between the two methods
                    assert w @ a @ c @ _C == pytest.approx(1 / 24, abs=1e-14)


def test_potentials_outside_the_horizon(light):
    k = np.array([1e-5])
    m = mode_functions(light, k, np.array([1.0, 2.0, 2000.0, 3000.0]))
    share = 3 * light._one_neutrino / (3 * light._one_neutrino + light._photons)
    radiation = 10.0 / (15.0 + 4.0 * share)  # [MaBertschinger1995] Eq. (98) for a curvature perturbation of 1
    assert m.psi[0, 0] == pytest.approx(radiation, rel=5e-3)
    assert m.phi[0, 0] / m.psi[0, 0] == pytest.approx(1.0 + 0.4 * share, rel=5e-3)
    # matter era: both are 3/5; the photons are colder there by two thirds of the potential (Sachs and Wolfe)
    assert m.psi[2, 0] == pytest.approx(0.6, rel=0.01)
    assert m.phi[2, 0] == pytest.approx(m.psi[2, 0], rel=0.02)  # the shear of the neutrinos is dying out
    assert m.temperature_monopole[3, 0] == pytest.approx(-2.0 / 3.0 * m.psi[3, 0], rel=0.02)


def test_poisson_equation_inside_the_horizon(universe):
    # k^2 phi = -4 pi G a^2 rho_m delta_m, an equation that the solver does not use
    k = np.array([0.02, 0.1])
    times = np.array([3000.0, 8000.0, universe.age_conformal])
    m = mode_functions(universe, k, times)
    a = 1.0 / (1.0 + universe.redshift_at(times))[:, None]
    source = 1.5 * HUBBLE_100**2 * universe.h**2 * universe.omega_matter / a * m.matter
    assert -(k**2) * m.phi == pytest.approx(source, rel=0.02)
    assert m.phi == pytest.approx(m.psi, rel=0.01)


def test_growth_agrees_with_the_growth_equation(light):
    from kozmos.cosmology.distances import Cosmology
    from kozmos.cosmology.growth import growth_factor

    z = np.array([3.0, 1.0, 0.0])
    times = np.append(light.time_at(z[:2]), light.age_conformal)
    m = mode_functions(light, np.array([0.05]), times).matter[:, 0]
    om = light.omega_matter
    d = growth_factor(z, Cosmology(h0=67.36, omega_m=om, omega_lambda=1 - om))
    assert m / m[-1] == pytest.approx(d / d[-1], rel=2e-3)


def test_convergence(universe):
    k = np.array([0.005, 0.06, 0.25])
    times = np.linspace(230.0, 330.0, 18)  # the epoch of last scattering
    rough = mode_functions(universe, k, times)
    fine = mode_functions(universe, k, times, multipoles=(24, 20, 28, 20), tolerance=2e-6)
    for name in ("temperature_monopole", "baryon_velocity", "polarization_source", "phi", "psi"):
        a, b = getattr(rough, name), getattr(fine, name)
        assert np.max(np.abs(a - b)) < 2e-3 * np.max(np.abs(b)), name


def test_cosmological_constant_as_a_function_changes_nothing(universe):
    # the prescription for perturbed dark energy is switched on by the function and must do nothing for w = -1
    k, times = np.array([0.0005, 0.01]), np.array([3000.0, universe.age_conformal])
    other = Universe(dark_energy=lambda z: np.ones_like(z))
    a, b = mode_functions(universe, k, times), mode_functions(other, k, times)
    assert a.phi == pytest.approx(b.phi, rel=1e-5)
    assert a.matter == pytest.approx(b.matter, rel=1e-5)


def test_dark_energy_that_crosses_minus_one_is_harmless():
    crossing = Universe(dark_energy=lambda z: (1 + z) ** (3 * (1 - 0.7 - 1.2)) * np.exp(3 * 1.2 * z / (1 + z)))
    m = mode_functions(crossing, np.array([2e-4, 0.01]), np.array([5000.0, crossing.age_conformal]))
    assert np.all(np.isfinite(m.phi)) and np.all(np.abs(m.phi) < 1.0)


def test_guards(universe):
    good = np.array([0.01, 0.02])
    for k, t in (
        (good[::-1], np.array([300.0])),
        (-good, np.array([300.0])),
        (good, np.array([300.0, 200.0])),
        (good, np.array([1e6])),
        (good, np.array([])),
    ):
        with pytest.raises(ValueError):
            mode_functions(universe, k, t)
    with pytest.raises(ValueError, match="multipoles"):
        mode_functions(universe, good, np.array([300.0]), multipoles=(3, 8, 8, 8))
    with pytest.raises(ValueError, match="tolerance"):
        mode_functions(universe, good, np.array([300.0]), tolerance=0.0)


def test_a_scalar_field_that_never_moves_is_a_constant():
    k, times = np.array([1e-3, 0.05]), np.array([300.0, 3000.0])
    plain = mode_functions(Universe(), k, times)
    field = mode_functions(Universe(dark_energy=lambda z: np.ones_like(z), scalar_field=True), k, times)
    assert field.psi == pytest.approx(plain.psi, rel=1e-6)
    assert field.temperature_monopole == pytest.approx(plain.temperature_monopole, rel=1e-5)


def test_a_scalar_field_does_not_disturb_the_largest_waves():
    # outside the horizon the potentials of the matter era are 3/5 whatever the universe contained before
    def early(z):
        return 1.0 + 5e9 / (1.0 + (3500.0 / (1.0 + z)) ** 5)

    universe = Universe(dark_energy=early, scalar_field=True, neutrino_masses_ev=(0.0, 0.0, 0.0))
    everything = float(3501.0 * universe.hubble_conformal(1 / 3501.0) / HUBBLE_100) ** 2
    assert 0.03 < float(universe.dark_energy_density(1 / 3501.0)) * universe._dark / everything < 0.3
    m = mode_functions(universe, np.array([1e-5]), np.array([3000.0]))
    assert m.psi[0, 0] == pytest.approx(0.6, rel=0.01)
    assert m.phi[0, 0] == pytest.approx(m.psi[0, 0], rel=0.02)


def test_a_scalar_field_has_limits():
    with pytest.raises(ValueError, match="scalar field"):
        Universe(dark_energy=lambda z: (1 + z) ** -0.3, scalar_field=True)
    with pytest.raises(ValueError, match="scalar field"):
        Universe(dark_energy=lambda z: 1 + 1e-15 * (1 + z) ** 6.5, scalar_field=True)
