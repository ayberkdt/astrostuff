"""Evidence for the claims about the early universe and dark matter haloes (``claims/``)."""

import numpy as np
import pytest
from ykn_case import observe_scenario

from kozmos.cosmology import drag_redshift, sound_horizon_mpc
from kozmos.cosmology.power_spectrum import linear_power, top_hat_sigma
from kozmos.galaxies import SphericalHalo, friends_of_friends, halo_multiplicity, halo_spin
from kozmos.statistics import intrinsic_scatter


@pytest.mark.ykn_claim("cosmology.early_universe.sound_horizon_mpc#scaling")
@pytest.mark.parametrize("omega_bc_h2", [0.136, 0.1432, 0.15])
@pytest.mark.parametrize("omega_b_h2", [0.0215, 0.02236, 0.0232])
def test_sound_horizon(omega_b_h2, omega_bc_h2):
    """[DESI2025DR2] Eq. (2): r_d = 147.05 Mpc (omega_b h^2 / 0.02236)^-0.13 (omega_bc h^2 / 0.1432)^-0.23."""
    observe_scenario(omega_b_h2=omega_b_h2, omega_bc_h2=omega_bc_h2)
    published = 147.05 * (omega_b_h2 / 0.02236) ** -0.13 * (omega_bc_h2 / 0.1432) ** -0.23
    z = float(drag_redshift(omega_b_h2, omega_bc_h2 + 0.06 / 93.14))  # with neutrinos of 0.06 eV
    assert sound_horizon_mpc(z, omega_b_h2, omega_bc_h2) == pytest.approx(published, rel=5e-3)


@pytest.mark.ykn_claim("galaxies.halo_finder.friends_of_friends#chains")
@pytest.mark.parametrize(("spacing_over_link", "groups"), [(0.99, 1), (1.01, 40)])
def test_chains(spacing_over_link, groups):
    observe_scenario(spacing_over_link=spacing_over_link)
    link, box = 0.1, 20.0
    x = np.zeros((3, 40))
    x[0] = np.mod(18.5 + spacing_over_link * link * np.arange(40), box)  # crosses the border of the box
    x[1:] = 5.0
    found = friends_of_friends(x, link, box, minimum=1)
    assert len(found) == groups


@pytest.mark.ykn_claim("statistics.scatter.intrinsic_scatter#recovered")
@pytest.mark.parametrize("largest_error", [0.2, 0.5, 1])
def test_intrinsic_scatter(largest_error):
    observe_scenario(largest_error=largest_error)
    rng, found = np.random.default_rng(3), []
    for _ in range(200):
        errors = rng.uniform(0.1, float(largest_error), 300)
        found.append(intrinsic_scatter(0.5 * rng.normal(size=300) + errors * rng.normal(size=300), errors).scatter)
    assert np.mean(found) == pytest.approx(0.5, abs=0.01)


@pytest.mark.ykn_claim("galaxies.spherical_halo.halo_spin#error")
@pytest.mark.parametrize("particles", [300, 1000, 3000])
def test_error_of_a_spin(particles):
    observe_scenario(particles=particles)
    rng, found = np.random.default_rng(4), []
    for _ in range(300):
        x = rng.normal(size=(3, particles))
        x *= rng.random(particles) ** (1.0 / 3.0) / np.linalg.norm(x, axis=0)
        x = x[:, np.argsort(np.linalg.norm(x, axis=0))]
        p = 0.9 * rng.normal(size=(3, particles)) + 0.6 * np.array([-x[1], x[0], np.zeros(particles)])
        halo = SphericalHalo(np.full(3, 5.0), 1.0, np.arange(particles))
        found.append(
            halo_spin(x + 5.0, p, halo, 10.0, a=1.0, hubble_ratio=0.0, mass_strength=5.0 / particles,
                      softening_length=0.01, bound=False)
        )  # fmt: skip
    assert np.std([f.spin for f in found]) == pytest.approx(np.mean([f.error for f in found]), rel=0.15)


@pytest.mark.ykn_claim("galaxies.halo_finder.halo_multiplicity#two_fits")
@pytest.mark.parametrize(
    ("mass", "difference", "error"), [(1e10, -0.23, 0.02), (3e11, 0.11, 0.01), (1e13, 0.0, 0.04), (1e14, 0.0, 0.04)]
)
def test_two_fits_of_the_number_of_haloes(mass, difference, error):
    observe_scenario(mass=mass)
    radius = (3.0 * mass / (4.0 * np.pi * 0.3 * 2.7754e11)) ** (1.0 / 3.0) / 0.7  # Mpc
    sigma = top_hat_sigma(radius, linear_power(0.3, 0.7, 0.04 * 0.7**2, 1.0, 0.9))
    ratio = halo_multiplicity(sigma) / halo_multiplicity(sigma, fit="warren")
    assert ratio - 1.0 == pytest.approx(difference, abs=error)
