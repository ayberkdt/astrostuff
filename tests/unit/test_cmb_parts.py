"""Parts of the solver for the microwave background one by one, where an exact answer is known.

The complete spectra take seconds each and hide a small error among many effects; these tests take milliseconds.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.special import spherical_jn

from kozmos.cmb import Universe, mode_functions
from kozmos.cmb.perturbations import _Block, _coupling
from kozmos.cmb.recombination import _escape, _helium_rate
from kozmos.cmb.spectra import _gauss_panel, _time_grid, _wavenumber_grid

CUT = (12, 10, 12, 9)  # highest multipoles of the photons, their polarization, the massless and the massive neutrinos


@pytest.fixture(scope="module")
def heavy():
    """A universe with neutrinos that are heavy enough to matter."""
    return Universe(neutrino_masses_ev=(0.0, 0.1, 0.2))


def test_light_that_streams_freely():
    """Without scattering the multipoles are spherical Bessel functions: j_l' = (l j_(l-1) - (l + 1) j_(l+1)) / (2 l + 1)."""
    k, eta = np.array([0.02, 0.3]), 40.0
    low, high = _coupling(k, 2, 7)
    ell = np.arange(1, 8)[:, None]
    j = spherical_jn(ell, k * eta)
    slope = k * spherical_jn(ell[1:-1], k * eta, derivative=True)
    assert low * j[:-2] - high * j[2:] == pytest.approx(slope, rel=1e-12, abs=0.0)


def test_neutrinos_that_stream_freely(heavy):
    """The same for the hierarchy of the neutrinos with its cut at the end, which is exact for Bessel functions."""
    block = _Block(heavy, np.array([0.05, 0.2]), CUT, 1e-4)
    k, eta, q = block.k, 60.0, heavy._nodes[:, None]
    speed = q / np.sqrt(q * q + 4.0) * k  # neutrinos whose mass is twice their typical momentum
    ell = np.arange(10)[:, None, None]
    psi = spherical_jn(ell, speed * eta)[None]
    out = np.empty_like(psi)
    block.neutrino_rates(psi, [speed], np.zeros(2), np.zeros(2), eta, out)
    slope = speed * spherical_jn(ell, speed * eta, derivative=True)
    assert out[0, :9] == pytest.approx(slope[:9], rel=1e-10, abs=1e-15)
    # the last one: j_n' = v j_(n-1) - (n + 1) j_n / eta
    assert out[0, 9] == pytest.approx(slope[9], rel=1e-10, abs=1e-15)


def test_share_of_the_neutrinos_in_the_matter(heavy):
    """If only the neutrinos are denser than the mean, by one unit, the matter is denser by their share."""
    block = _Block(heavy, np.array([0.05]), CUT, 1e-4)
    today = block.background(float(heavy.conformal_time[-1]))
    psi = np.zeros((2, 10, heavy._nodes.size, 1))
    psi[:, 0] = 1.0
    found = float(block.matter_contrast(np.zeros((block.rows, 1)), psi, today)[0])
    assert found == pytest.approx(heavy.omega_neutrino / (heavy.omega_matter * heavy.h**2), rel=1e-4)
    everything = np.zeros((block.rows, 1))
    everything[1:3] = 1.0  # cold dark matter and baryons
    assert float(block.matter_contrast(everything, psi, today)[0]) == pytest.approx(1.0, rel=1e-12)


def test_grids_of_the_integrals():
    x, w = _gauss_panel(2.0, 5.0, 6)
    assert np.all(np.diff(x) > 0.0) and x[0] > 2.0 and x[-1] < 5.0
    assert float(w @ x**11) == pytest.approx((5.0**12 - 2.0**12) / 12.0, rel=1e-13)
    universe = Universe()
    eta, weight, recombination, peak = _time_grid(universe, 1.0)
    assert np.all(np.diff(eta) >= 0.0) and eta[0] < peak < eta[recombination - 1] < 1500.0
    first = eta[0] - (eta[1] - eta[0]) / 2.0
    late = slice(recombination, None)
    assert float(weight[late].sum()) == pytest.approx(universe.age_conformal - 1500.0, rel=1e-12)
    assert float(weight.sum()) == pytest.approx(universe.age_conformal - first, rel=1e-3)
    between = slice(recombination - 30, recombination)  # from soon after the peak to 1500 Mpc, in the logarithm
    assert float(weight[between] @ eta[between] ** -2) == pytest.approx(
        1.0 / (peak + 220.0) - 1.0 / 1500.0, rel=1e-10, abs=0.0
    )
    # a dozen and a half points in every acoustic oscillation, whose period is pi over the sound horizon
    k = _wavenumber_grid(universe, 2500, peak, 1.0)
    horizon = float(universe.sound_horizon(universe.redshift_at(peak)))
    assert np.all(np.diff(k) > 0.0)
    assert 2.0 * np.pi / horizon / (k[-1] - k[-2]) == pytest.approx(12.5, rel=0.01)


def test_the_sound_horizon_is_the_integral_of_the_speed_of_sound(heavy):
    """From the very beginning, also from before the first point of the grid."""
    ratio = 3.0 * heavy.omega_b / (4.0 * heavy._photons)

    def path(log_a: float) -> float:
        a = np.exp(log_a)
        return float(1.0 / np.sqrt(3.0 * (1.0 + ratio * a)) / heavy.hubble_conformal(a))

    for z in (1090.0, 3000.0):
        expected = quad(path, -40.0, -np.log1p(z), epsabs=0.0, epsrel=1e-10, limit=400)[0]
        assert heavy.sound_horizon(z) == pytest.approx(expected, rel=2e-6)


def test_photons_that_escape():
    assert _escape(2.0) == pytest.approx((1.0 - np.exp(-2.0)) / 2.0, rel=1e-14, abs=0.0)
    assert _escape(1e-7) == pytest.approx(1.0 - 0.5e-7, rel=1e-14, abs=0.0)
    assert _escape(1.0000001e-6) == pytest.approx(_escape(0.9999999e-6), rel=1e-9)  # no step between the two


def test_the_correction_of_the_rate_of_helium():
    """The rational function of RECFAST in u = (z - 1968.1) / 774.0, evaluated by hand at u = 1.2; nothing outside of its range."""
    z = 1968.1134791219417 + 1.2 * 774.0312440582285
    above = 0.0780548060 + 1.0792424521 - 4.4120114901  # 0.899... u and 3.063... u^2
    below = 1.0 + 5.4036290693 + 37.5876470307  # 3.752... u^2 and 18.126... u^4
    assert _helium_rate(z) == pytest.approx(1.0 + above / below, rel=1e-9)
    assert _helium_rate(1400.0) == _helium_rate(3100.0) == 1.0


def test_every_mass_pulls():
    """(aH)^2 - (aH)' = 4 pi G a^2 (rho + p) of everything, in columns of the table that are computed separately."""
    universe = Universe(neutrino_masses_ev=(0.0, 0.1, 0.2), dark_energy=lambda z: (1.0 + z) ** 0.6)
    table = _Block(universe, np.array([0.05]), CUT, 1e-4).background
    for eta in (0.5, 30.0, 250.0, 3000.0, 13000.0):
        t = table(eta)
        assert t[1] ** 2 - t[8] == pytest.approx(t[9] + t[10], rel=2e-5, abs=0.0)
        assert t[8] / t[1] ** 2 == pytest.approx(
            (np.log(table(eta * 1.001)[1] / table(eta * 0.999)[1]) / 0.002 / eta) / t[1], rel=1e-4
        )


def test_light_far_inside_the_horizon():
    """The constraint of energy and that of momentum hold for the light that the simple solution puts in."""
    block = _Block(Universe(neutrino_masses_ev=(0.0, 0.0, 0.0)), np.array([0.004, 0.02]), CUT, 1e-4)
    k, k2, t = block.k, block.k2, block.background(400.0)
    y = np.random.default_rng(5).normal(size=(6, 2))
    rates = block.streaming(400.0, y, t)
    monopole, *_ = block.streaming(400.0, y, t, True)
    rate, baryons, cold, light = t[1], t[4], t[5], t[6] + t[7]
    dh, de = -2.0 * rates[1], rates[0]
    contrast = 4.0 * (monopole + rate * (dh + 6.0 * de) / (2.0 * k2))  # of the photons, in the synchronous gauge
    assert k2 * y[0] + baryons * y[2] + cold * y[1] + light * contrast == pytest.approx(
        0.5 * rate * dh, rel=1e-12, abs=0.0
    )
    assert np.all(np.abs(light * contrast) > 1e-3 * np.abs(rate * dh))  # the light matters here
    assert k2 * de == pytest.approx(baryons * k * y[3] - 2.0 / 3.0 * light * dh, rel=1e-12, abs=0.0)


def test_the_step_of_the_integration_knows_the_time():
    """y' = 3 y / eta: every stage has its own time."""
    block = _Block(Universe(), np.array([0.05]), CUT, 1e-6)
    stops = np.array([2.0, 5.0, 40.0])
    states, _ = block.advance(lambda eta, y, t: 3.0 * y / eta, True, 1.0, stops, np.array([[0.01]]), 0.1)
    assert [float(y[0, 0]) for y in states] == pytest.approx(list(0.01 * stops**3), rel=1e-4)


def test_no_step_where_the_simple_solution_takes_over(heavy):
    """Long waves change to it at k eta = 120, short ones once the universe is transparent."""
    for k in (0.1, 0.3):
        block = _Block(heavy, np.array([k]), CUT, 1e-4)
        switch = max(120.0 / k, 700.0) if k < 0.17 else block.transparent
        m = mode_functions(heavy, np.array([k]), switch * np.array([0.999, 0.9999, 1.0001, 1.001]))
        for name in ("baryon_velocity", "phi", "psi", "matter"):
            f = getattr(m, name)[:, 0]
            assert f[2] - f[1] == pytest.approx((f[3] - f[0]) / 10.0, abs=2e-4 * abs(f[0])), (k, name)
    eta, depth = heavy.conformal_time, heavy.opacity * heavy.conformal_time
    assert 300.0 < block.transparent < 700.0
    assert np.interp(block.transparent, eta, depth) == pytest.approx(0.05, rel=0.02)


def test_dark_energy_at_rest(heavy):
    """In its own rest frame its density is -k^2 Gamma / (4 pi G a^2), whatever moves."""
    universe = Universe(dark_energy=lambda z: (1.0 + z) ** 0.6)
    block = _Block(universe, np.array([0.001, 0.02]), CUT, 1e-4)
    y, t = np.random.default_rng(7).normal(size=(block.rows, 2)), block.background(13000.0)
    density, flow, _ = block.dark_energy(y, t, np.array([1e-9, 2e-9]), np.array([3e-9, -4e-9]))
    assert density + 3.0 * t[1] * flow / block.k2 == pytest.approx(-block.k2 * y[5], rel=1e-10, abs=0.0)


@pytest.mark.parametrize("width", [0.0, 0.003, 0.03])
def test_dark_energy_that_appears_suddenly(width):
    """It may vanish, and it may appear in no time. The growth of the matter then follows from the expansion alone."""

    def density(z):
        x = np.log(3.0) - np.log1p(np.asarray(z, dtype=float))  # zero at redshift 2
        return np.where(x > 0.0, 1.0, 0.0) if width == 0.0 else 0.5 * (1.0 + np.tanh(x / width))

    universe = Universe(dark_energy=density, neutrino_masses_ev=(0.0, 0.0, 0.0))
    matter, light, dark = universe.omega_b + universe.omega_c, universe._radiation, universe._dark

    def rhs(s: float, y: np.ndarray) -> list[float]:
        e = np.sqrt(matter / s**3 + light / s**4 + dark * float(density(1.0 / s - 1.0)))
        return [y[1] / (s**3 * e), 1.5 * matter * y[0] / (s**2 * e)]

    # D and a^2 dD/dt are continuous where the expansion rate jumps; long before that, D = 1 + 3 a / (2 a_eq) grows
    s = 1.0 / 6.0
    first = [1.0 + 1.5 * s * matter / light, 1.5 * matter / light * s**3 * np.sqrt(matter / s**3 + light / s**4)]
    growth = solve_ivp(rhs, (s, 1.0), first, rtol=1e-9, atol=0.0, method="DOP853", max_step=0.003)
    k, times = np.array([0.02, 0.05]), np.append(universe.time_at(5.0), universe.age_conformal)
    found = mode_functions(universe, k, times, tolerance=1e-5)
    assert found.matter[1] / found.matter[0] == pytest.approx(growth.y[0, -1] / first[0], rel=5e-4)
    usual = mode_functions(universe, k, times)
    assert usual.matter == pytest.approx(found.matter, rel=3e-3)
    assert np.all(np.abs(found.phi) < 0.4)
    assert (universe._sudden.size > 0) and np.all(np.abs(universe.redshift_at(universe._sudden) - 2.0) < 0.3)


def test_a_scalar_field_cannot_appear_suddenly():
    def appearing(z):
        return np.where(np.asarray(z) < 2.0, 1.0, 0.0)

    with pytest.raises(ValueError, match="-1 <= w <= 1"):
        Universe(dark_energy=appearing, scalar_field=True)
    universe = Universe(dark_energy=appearing)
    assert np.all(np.isfinite(universe.dark_energy_equation_of_state(universe._log_a)))


def test_smooth_dark_energy_needs_no_stops():
    assert Universe()._sudden.size == 0
    assert Universe(dark_energy=lambda z: (1.0 + z) ** 0.6)._sudden.size == 0
