"""Dark energy with the potential that a Noether symmetry selects."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from kozmos.cosmology import noether_dark_energy as nde
from kozmos.cosmology.distances import Cosmology
from kozmos.cosmology.growth import growth_suppression
from kozmos.cosmology.history import linear_growth
from kozmos.cosmology.scalar_field import integrate_quintessence
from kozmos.mechanics.symmetry import point_symmetries

FRACTIONS = [0.0, 0.3, 0.7, 1.0]


# ------------------------------------------------------------------ the Lagrangian


def _potential(phi):
    return 0.7 + 0.2 * np.exp(-1.1 * phi) + 0.05 * phi**2


def test_the_two_lagrangians_are_the_same_function():
    rng = np.random.default_rng(3)
    curved, flat = nde.minisuperspace_lagrangian(_potential), nde.flat_minisuperspace_lagrangian(_potential)
    h = 1e-6
    for _ in range(20):
        a, phi, da, dphi = rng.uniform(0.3, 1.5), *rng.uniform(-1.0, 1.0, 3)
        q = np.array(nde.minisuperspace_coordinates(a, phi))
        ahead = np.array(nde.minisuperspace_coordinates(a + h * da, phi + h * dphi))
        behind = np.array(nde.minisuperspace_coordinates(a - h * da, phi - h * dphi))
        v = (ahead - behind) / (2.0 * h)
        assert flat(q, v, 0.0) == pytest.approx(curved(np.array([a, phi]), np.array([da, dphi]), 0.0), rel=1e-7)
        assert (3.0 * (q[0] ** 2 - q[1] ** 2) / 8.0) ** (1.0 / 3.0) == pytest.approx(a, rel=1e-13, abs=0.0)  # Eq. (119)


def test_the_friedmann_equation_is_the_value_of_the_energy_function():
    """h = p v - L is constant along a solution with dust and equals -rho_m0 (units H0 = 1, V = 3 v)."""
    omega_m = 0.3
    vl, v1 = nde.thawing_potential_amplitudes(omega_m, 0.6)
    n = np.linspace(-6.0, 0.0, 30)
    sol = integrate_quintessence(
        lambda p: nde.symmetric_potential(p, vl, v1),
        0.0,
        0.0,
        (n[0], 0.0),
        omega_matter_today=omega_m,
        n_eval=n,
        rtol=1e-11,
    )
    a = np.exp(n)
    da, dphi = a * sol.e, sol.e * sol.dphi_dn
    energy = -3.0 * a * da**2 + a**3 * (0.5 * dphi**2 + 3.0 * nde.symmetric_potential(sol.phi, vl, v1))
    assert np.allclose(energy, -3.0 * omega_m, rtol=1e-9)


@pytest.mark.parametrize(("slope", "expected"), [(nde.SLOPE, 6), (0.8 * nde.SLOPE, 2), (1.3 * nde.SLOPE, 2)])
def test_the_slope_is_the_one_with_the_most_symmetries(slope, expected):
    lagrangian = nde.flat_minisuperspace_lagrangian(lambda phi: np.exp(-slope * phi))
    found = point_symmetries(lagrangian, 2, order=3, q_range=[(1.0, 2.0), (-0.6, 0.6)], rng=np.random.default_rng(5))
    assert len(found.symmetries) == expected


# ------------------------------------------------------------------ the solution


def test_without_the_exponential_it_is_the_cosmological_constant():
    z = np.array([-0.5, 0.0, 0.3, 2.0, 1100.0])
    assert np.allclose(nde.thawing_e_function(z, 0.3, 0.0), np.sqrt(0.3 * (1 + z) ** 3 + 0.7), rtol=1e-13)
    assert np.allclose(nde.thawing_eos(z, 0.3, 0.0), -1.0, atol=1e-15)


@pytest.mark.parametrize("omega_m", [0.1, 0.3, 0.6])
def test_closed_form_of_the_source(omega_m):
    """[RubanoScudellaro2002] Eq. (31), (33), (34), (45), (47)."""
    z = np.array([0.0, 0.2, 1.0, 5.0, 100.0])
    tau0_squared = (1 - 4 * omega_m + np.sqrt(1 + 8 * omega_m)) / (8 * omega_m)
    c = tau0_squared * (1 + tau0_squared) / (1 + z) ** 3
    x = 2.0 * c / (1.0 + np.sqrt(1 + 4 * c))  # tau^2

    def h_ts(tau_squared):
        tau = np.sqrt(tau_squared)
        return 2 * (1 + 2 * tau_squared) / (3 * tau * (1 + tau_squared))

    assert np.allclose(nde.thawing_e_function(z, omega_m), h_ts(x) / h_ts(tau0_squared), rtol=1e-12)
    assert np.allclose(nde.thawing_eos(z, omega_m), -(3 + 2 * x) / (3 + 4 * x), rtol=1e-12)
    w_today = (1 + 8 * omega_m - 3 * np.sqrt(1 + 8 * omega_m)) / (4 * (1 - omega_m))
    assert nde.thawing_eos(0.0, omega_m) == pytest.approx(w_today, rel=1e-12, abs=0.0)


def test_printed_numbers_of_the_source():
    assert nde.thawing_eos(0.0, 0.3) == pytest.approx(-0.76, abs=0.005)
    assert nde.thawing_eos(0.0, 0.2) == pytest.approx(-0.699, abs=0.0005)
    assert nde.thawing_eos(0.0, 0.4) == pytest.approx(-0.811, abs=0.001)  # -0.8117, cut off, not rounded
    assert nde.thawing_age_gyr(0.0, 70.0, 0.3) == pytest.approx(13.0, abs=0.5)  # "t_0 = 13e9 years"


def test_a_slip_in_the_source():
    """Eq. (39) of the source, d ln rho / d ln a, is not -3 (1 + w); -6 tau^2 / (3 + 4 tau^2) is."""
    tau_squared = 0.7
    w = -(3 + 2 * tau_squared) / (3 + 4 * tau_squared)
    printed = -3 * tau_squared * (5 + tau_squared) / ((3 + tau_squared) * (1 + 2 * tau_squared))
    assert -6 * tau_squared / (3 + 4 * tau_squared) == pytest.approx(-3 * (1 + w), rel=1e-14, abs=0.0)
    assert abs(printed + 3 * (1 + w)) > 0.1


@pytest.mark.parametrize("fraction", FRACTIONS)
def test_against_the_numerical_integration(fraction):
    """The integrator knows nothing about the closed form; it starts at z = 1e4 with the field at rest."""
    omega_m = 0.27
    vl, v1 = nde.thawing_potential_amplitudes(omega_m, fraction)
    n = np.linspace(np.log(1e-4), 0.0, 120)
    sol = integrate_quintessence(
        lambda p: nde.symmetric_potential(p, vl, v1),
        0.0,
        0.0,
        (n[0], 0.0),
        omega_matter_today=omega_m,
        n_eval=n,
        rtol=1e-12,
    )
    z = np.exp(-n) - 1.0
    assert sol.e[-1] == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(nde.thawing_e_function(z, omega_m, fraction), sol.e, rtol=1e-10)
    late = z < 20.0
    assert np.allclose(nde.thawing_eos(z[late], omega_m, fraction), sol.w_phi[late], atol=1e-10)


@pytest.mark.parametrize("fraction", FRACTIONS)
def test_age_is_the_integral_over_the_history(fraction):
    hubble_time_gyr = 977.7922216807891 / 70.0  # Mpc / (km/s) in 1e9 Julian years
    integral, _ = quad(lambda a: 1.0 / (a * nde.thawing_e_function(1.0 / a - 1.0, 0.3, fraction)), 0.0, 1.0)
    assert nde.thawing_age_gyr(0.0, 70.0, 0.3, fraction) == pytest.approx(integral * hubble_time_gyr, rel=1e-8)


def test_the_symmetry_gives_conserved_charges():
    """The field equations are linear in (u, w); the Wronskian with any other solution is constant.

    For f = 1 the variable w = a^(3/2) exp(-sqrt(3/8) phi) is proportional to time: w'' = 0, the charge of the
    translation of u.
    """
    omega_m = 0.3
    vl, v1 = nde.thawing_potential_amplitudes(omega_m)
    n = np.linspace(-7.0, 0.0, 60)
    sol = integrate_quintessence(
        lambda p: nde.symmetric_potential(p, vl, v1),
        0.0,
        0.0,
        (n[0], 0.0),
        omega_matter_today=omega_m,
        n_eval=n,
        rtol=1e-12,
    )
    w = np.exp(1.5 * n - np.sqrt(0.375) * sol.phi)
    w_dot = w * sol.e * (1.5 - np.sqrt(0.375) * sol.dphi_dn)
    assert np.allclose(w_dot, w_dot[-1], rtol=1e-9)
    # with another slope the same quantity drifts
    other = integrate_quintessence(
        lambda p: v1 * np.exp(-0.8 * nde.SLOPE * p),
        0.0,
        0.0,
        (n[0], 0.0),
        omega_matter_today=omega_m,
        n_eval=n,
        rtol=1e-12,
    )
    w = np.exp(1.5 * n - np.sqrt(0.375) * other.phi)
    w_dot = w * other.e * (1.5 - np.sqrt(0.375) * other.dphi_dn)
    assert np.ptp(w_dot) / w_dot[0] > 1e-3


def test_limits_and_monotonic_dependence():
    z = np.linspace(0.0, 3.0, 7)
    w = np.array([nde.thawing_eos(z, 0.3, f) for f in np.linspace(0.0, 1.0, 6)])
    assert np.all(np.diff(w, axis=0) > 0.0) and np.all(
        np.diff(w[1:], axis=1) < 0.0
    )  # larger f, smaller z: further from -1
    assert np.all((w >= -1.0) & (w < -0.5))
    assert nde.thawing_eos(-1.0 + 1e-6, 0.3) == pytest.approx(-0.5, abs=1e-3)  # far future of the pure exponential
    # continuous where the series takes over from the hyperbolic functions
    assert nde.thawing_e_function(0.7, 0.3, 1.0 - 1e-9) == pytest.approx(
        nde.thawing_e_function(0.7, 0.3, 1.0), rel=1e-8
    )


def test_bad_parameters_are_rejected():
    for omega_m, fraction in ((0.0, 1.0), (1.0, 1.0), (0.3, -0.1), (0.3, 1.1)):
        with pytest.raises(ValueError, match="must lie between"):
            nde.thawing_e_function(0.0, omega_m, fraction)
    with pytest.raises(ValueError, match="larger than -1"):
        nde.thawing_e_function(-1.0, 0.3)
    with pytest.raises(ValueError, match="h0"):
        nde.thawing_age_gyr(0.0, 0.0, 0.3)


# ------------------------------------------------------------------ growth of structure


@pytest.mark.parametrize("omega_m", [0.1, 0.3, 0.6])
def test_the_closed_form_of_the_growth_solves_the_growth_equation(omega_m):
    z = np.array([0.0, 0.15, 0.7, 1.48, 10.0, 200.0])
    exact = nde.symmetric_growth(z, omega_m)
    numerical = linear_growth(z, lambda x: nde.thawing_e_function(x, omega_m), omega_m)
    assert np.allclose(exact.factor, numerical.factor, rtol=2e-9)
    assert np.allclose(exact.rate, numerical.rate, rtol=1e-9)
    assert exact.since_matter_era == pytest.approx(numerical.since_matter_era, rel=2e-8)  # starts at z = 1000


def test_the_exponent_of_the_growth_rate_that_the_source_quotes():
    """[Demianski2004] page 7: f = Omega_m(z)^alpha with alpha about 0.57, for H0 t0 = 0.97 (Omega_m = 0.257)."""
    h0_t0 = 0.97
    omega_m = 2.0 * (4.0 - 3.0 * h0_t0) / (9.0 * h0_t0**2)  # Eq. (11)
    z = np.linspace(0.0, 1.0, 11)
    rate = nde.symmetric_growth(z, omega_m).rate
    omega_z = omega_m * (1.0 + z) ** 3 / nde.thawing_e_function(z, omega_m) ** 2
    slope = np.polyfit(np.log(omega_z), np.log(rate), 1)[0]
    assert slope == pytest.approx(0.57, abs=0.005)


def test_the_symmetric_potential_slows_the_growth_of_structure():
    """With the same matter density the exponential dominates earlier than a constant: less growth since the matter era."""
    amounts = [
        linear_growth(0.0, lambda z, f=f: nde.thawing_e_function(z, 0.31, f), 0.31).since_matter_era for f in FRACTIONS
    ]
    assert np.all(np.diff(amounts) < 0.0)
    assert amounts[0] == pytest.approx(growth_suppression(0.0, Cosmology.flat(70.0, 0.31)), rel=1e-8)
