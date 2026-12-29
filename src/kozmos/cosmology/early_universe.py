"""The sound horizon before recombination and the information of the microwave background on the expansion history.

Photons, baryons, cold dark matter and neutrinos fix the distance a sound wave has travelled when the plasma becomes
neutral. Acoustic oscillations in the galaxy distribution and in the microwave background are both measured in
units of this distance; with it the two can be compared in one universe.

Densities are given as omega_x = Omega_x h^2, where they do not depend on H0. "omega_bc" is baryons plus cold
dark matter, without neutrinos, as in [DESI2025DR2].
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.constants import (
    BOLTZMANN,
    ELEMENTARY_CHARGE,
    GRAVITATIONAL_CONSTANT,
    MEGAPARSEC,
    SPEED_OF_LIGHT,
    SPEED_OF_LIGHT_KM_S,
    STEFAN_BOLTZMANN,
)
from kozmos.cosmology.history import EFunction

Array = NDArray[np.float64]

CMB_TEMPERATURE = 2.7255  # K; the value that CAMB uses
N_EFF = 3.044
NEUTRINO_MASSES = (0.0, 0.0, 0.06)  # eV; one massive state, the choice of [DESI2025DR2]

_LAGUERRE_X, _LAGUERRE_W = np.polynomial.laguerre.laggauss(40)
_LEGENDRE_X, _LEGENDRE_W = np.polynomial.legendre.leggauss(80)

# [DESI2025DR2] Eq. (A1), (A2): theta_star, omega_b, omega_bc. The third mean is as printed. Table I of [Lemos2023],
# the same analysis, gives omega_b + omega_c = 0.02223 + 0.1192 = 0.1414; 0.14208 is that sum plus massive neutrinos
# (0.06 eV: 0.00064). Noticed by [Hauptmann2026]. See projects/cosmic_limits/common.py for fits with 0.14144.
CMB_PRIOR_MEAN = np.array([0.01041, 0.02223, 0.14208])
CMB_PRIOR_COVARIANCE = 1e-9 * np.array(
    [[0.006621, 0.12444, -1.1929], [0.12444, 21.344, -94.001], [-1.1929, -94.001, 1488.4]]
)


@source(
    "Komatsu2011",
    where="text after Eq. (27): Omega_gamma = 2.469e-5 h^-2 for T = 2.725 K (arXiv:1001.4538 page 16)",
    status="read",
    note="computed from the constants: rho = 4 sigma T^4 / c^3 over the critical density for H0 = 100 km/s/Mpc",
)
def photon_density_h2(temperature_k: ArrayLike = CMB_TEMPERATURE) -> Array:
    """Compute the photon density parameter today: omega_gamma = (4 sigma T^4 / c^3) / rho_crit(h = 1).

    Parameters
    ----------
    temperature_k : float or ndarray
        Temperature of the microwave background today [K].

    Returns
    -------
    float or ndarray
        Omega_gamma h^2.

    References
    ----------
    [Komatsu2011] text after Eq. (27).

    Validity
    --------
    Black-body spectrum.

    Verification
    ------------
    tests/unit/test_early_universe.py: the number of the source.
    """
    h100 = 1e5 / MEGAPARSEC.value  # s^-1
    critical = 3.0 * h100**2 / (8.0 * np.pi * GRAVITATIONAL_CONSTANT.value)
    t = np.asarray(temperature_k, dtype=float)
    return 4.0 * STEFAN_BOLTZMANN.value * t**4 / SPEED_OF_LIGHT.value**3 / critical


@source(
    "Komatsu2011",
    where="Eq. (25): f(y) = 120 / (7 pi^4) integral_0^inf dx x^2 sqrt(x^2 + y^2) / (e^x + 1) (arXiv:1001.4538 page 15)",
    status="read",
    note="the integral is evaluated by Gauss-Laguerre quadrature, not by the fit of Eq. (26)",
)
def neutrino_mass_factor(y: ArrayLike) -> Array:
    """Compute the energy density of a neutrino species relative to a massless one: f(y), y = m / (k T).

    Parameters
    ----------
    y : float or ndarray
        Rest energy over thermal energy, not negative.

    Returns
    -------
    float or ndarray
        1 for y = 0, 180 zeta(3) y / (7 pi^4) for large y.

    References
    ----------
    [Komatsu2011] Eq. (25).

    Validity
    --------
    Free particles with a Fermi-Dirac momentum distribution.

    Verification
    ------------
    tests/unit/test_early_universe.py: both limits, and adaptive quadrature.
    """
    arr = np.asarray(y, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("y must not be negative")
    x = _LAGUERRE_X
    weight = 120.0 / (7.0 * np.pi**4) * _LAGUERRE_W * x**2 / (1.0 + np.exp(-x))
    return (np.sqrt(x**2 + arr[..., None] ** 2) @ weight)[()]


@source(
    "Komatsu2011",
    where="Eq. (23)-(25) (arXiv:1001.4538 page 15)",
    status="read",
    note="the excess of N_eff over 3 is put into the temperature of the neutrinos, as CAMB does; the non-relativistic "
    "limit is then Omega_nu h^2 = sum(m) / 93.14 eV, [DESI2025DR2] Eq. (7)",
)
def neutrino_density_h2(
    z: ArrayLike,
    masses_ev: Sequence[float] = NEUTRINO_MASSES,
    n_eff: float = N_EFF,
    temperature_k: float = CMB_TEMPERATURE,
) -> Array:
    """Compute the density of three neutrino species at redshift z in units of the critical density today for h = 1.

    rho_nu = rho_gamma (7/8) (4/11)^(4/3) (N_eff / 3) sum_i f(m_i / T_nu(z)).

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    masses_ev : sequence of float
        Masses of the three states [eV].
    n_eff : float
        Effective number of neutrino species.
    temperature_k : float
        Temperature of the microwave background today [K].

    Returns
    -------
    float or ndarray
        omega_nu(z) = 8 pi G rho_nu(z) / (3 (100 km/s/Mpc)^2).

    References
    ----------
    [Komatsu2011] Eq. (23)-(25).

    Validity
    --------
    After electron-positron annihilation (z below 1e9).

    Verification
    ------------
    tests/unit/test_early_universe.py: [DESI2025DR2] Eq. (7) and Omega_nu h^2 of CAMB.
    """
    if len(masses_ev) != 3 or min(masses_ev) < 0.0:
        raise ValueError("give three neutrino masses that are not negative")
    return sum(np.asarray(_one_neutrino_h2(z, m, n_eff, temperature_k)) for m in masses_ev)[()]


def _one_neutrino_h2(z: ArrayLike, mass_ev: float, n_eff: float, temperature_k: float) -> Array:
    zp1 = 1.0 + np.asarray(z, dtype=float)
    massless = photon_density_h2(temperature_k) * 0.875 * (4.0 / 11.0) ** (4.0 / 3.0) * n_eff / 3.0 * zp1**4
    if mass_ev == 0.0:
        return massless
    t_nu = (4.0 / 11.0) ** (1.0 / 3.0) * (n_eff / 3.0) ** 0.25 * temperature_k
    return massless * neutrino_mass_factor(mass_ev * ELEMENTARY_CHARGE.value / (BOLTZMANN.value * t_nu * zp1))


@source(
    "Aizpuru2021",
    where="Eq. (A2): fit to CLASS with HyRec-2, accurate to 0.001 % (arXiv:2106.00428 page 6)",
    status="read",
)
def drag_redshift(omega_b_h2: ArrayLike, omega_m_h2: ArrayLike) -> Array:
    """Compute the redshift at which the baryons are released from the photons.

    z_d = (1 + 428.169 wb^0.256459 wm^0.616388 + 925.56 wm^0.751615) / wm^0.714129.

    Parameters
    ----------
    omega_b_h2, omega_m_h2 : float or ndarray
        Baryon density, and total matter density including neutrinos.

    Returns
    -------
    float or ndarray
        z_d.

    References
    ----------
    [Aizpuru2021] Eq. (A2).

    Validity
    --------
    0.13 <= omega_m <= 0.15 and 0.0214 <= omega_b <= 0.0234; standard recombination.

    Verification
    ------------
    tests/oracle/test_early_universe_oracle.py: within 0.1 of CAMB.
    """
    wb, wm = np.asarray(omega_b_h2, dtype=float), np.asarray(omega_m_h2, dtype=float)
    return (1.0 + 428.169 * wb**0.256459 * wm**0.616388 + 925.56 * wm**0.751615) / wm**0.714129


@source(
    "Aizpuru2021",
    where="Eq. (A4): fit to CLASS with HyRec-2, accurate to 0.0005 % (arXiv:2106.00428 page 7)",
    status="read",
    note="the fit gives the maximum of the visibility function. The analyses of the microwave background quote the "
    "redshift of optical depth 1, which is larger by about 1: the second branch adds this difference, fitted by this "
    "project to CAMB 2.0.5 as 1.05 (omega_b / 0.02237)^-5.25 (omega_m / 0.143)^2.78",
)
def decoupling_redshift(omega_b_h2: ArrayLike, omega_m_h2: ArrayLike, *, optical_depth_one: bool = True) -> Array:
    """Compute the redshift at which the photons are released.

    z = (391.672 wm^-0.372296 + 937.422 wb^-0.97966) / (wm^-0.0192951 wb^-0.93681) + wm^-0.731631 for the maximum of
    the visibility function; the redshift of optical depth 1 is about 1 higher.

    Parameters
    ----------
    omega_b_h2, omega_m_h2 : float or ndarray
        Baryon density, and total matter density including neutrinos.
    optical_depth_one : bool
        If true (default) the redshift where the optical depth is 1, else the maximum of the visibility function.

    Returns
    -------
    float or ndarray
        z_star.

    References
    ----------
    [Aizpuru2021] Eq. (A4).

    Validity
    --------
    0.13 <= omega_m <= 0.15 and 0.0214 <= omega_b <= 0.0234; standard recombination.

    Verification
    ------------
    tests/oracle/test_early_universe_oracle.py: within 0.05 of CAMB.
    """
    wb, wm = np.asarray(omega_b_h2, dtype=float), np.asarray(omega_m_h2, dtype=float)
    z = (391.672 * wm**-0.372296 + 937.422 * wb**-0.97966) / (wm**-0.0192951 * wb**-0.93681) + wm**-0.731631
    if optical_depth_one:
        z = z + 1.05 * (wb / 0.02237) ** -5.25 * (wm / 0.143) ** 2.78
    return z[()]


@source(
    "Komatsu2011",
    where="Eq. (15) with H(a) of Eq. (27) (arXiv:1001.4538 pages 13, 16)",
    status="read",
    note="same integral as [DESI2025DR2] Eq. (1); dark energy and curvature are left out",
)
def sound_horizon_mpc(
    z: float,
    omega_b_h2: float,
    omega_bc_h2: float,
    masses_ev: Sequence[float] = NEUTRINO_MASSES,
    n_eff: float = N_EFF,
    temperature_k: float = CMB_TEMPERATURE,
) -> float:
    """Compute the comoving sound horizon: r_s(z) = integral_z^inf c_s dz' / H, c_s = c / sqrt(3 (1 + R)).

    R = 3 rho_b / (4 rho_gamma) is the ratio of baryon to photon momentum density.

    Parameters
    ----------
    z : float
        Redshift, larger than about 100.
    omega_b_h2, omega_bc_h2 : float
        Density of the baryons, and of baryons plus cold dark matter.
    masses_ev, n_eff, temperature_k
        As in ``neutrino_density_h2``.

    Returns
    -------
    float
        r_s [Mpc] (not Mpc/h).

    Raises
    ------
    ValueError
        If the densities are not positive or omega_b exceeds omega_bc.

    References
    ----------
    [Komatsu2011] Eq. (15), (27).

    Validity
    --------
    Before recombination, where dark energy is negligible (1e-9 of the density at z = 1000 for a cosmological constant).

    Verification
    ------------
    tests/oracle/test_early_universe_oracle.py: against CAMB to 2e-4.
    """
    if not 0.0 < omega_b_h2 <= omega_bc_h2:
        raise ValueError("need 0 < omega_b_h2 <= omega_bc_h2")
    a_end = 1.0 / (1.0 + z)
    x = 0.5 * np.sqrt(a_end) * (_LEGENDRE_X + 1.0)  # a = x^2 removes the square root at the origin
    a = x**2
    photons = photon_density_h2(temperature_k)
    neutrinos = neutrino_density_h2(1.0 / a - 1.0, masses_ev, n_eff, temperature_k) * a**4
    a2h = 100.0 * np.sqrt(omega_bc_h2 * a + photons + neutrinos)  # a^2 H [km/s/Mpc]
    r = 0.75 * omega_b_h2 / photons * a
    integrand = 2.0 * x / (a2h * np.sqrt(1.0 + r))
    return float(SPEED_OF_LIGHT_KM_S / np.sqrt(3.0) * 0.5 * np.sqrt(a_end) * (_LEGENDRE_W @ integrand))


@source(
    "Komatsu2011",
    where="Eq. (27) (arXiv:1001.4538 page 16)",
    status="read",
    note="adds photons and neutrinos to a history without them; the approximation of the correction is described under "
    "Validity",
)
def with_radiation(
    e_function: EFunction,
    hubble_h: float,
    masses_ev: Sequence[float] = NEUTRINO_MASSES,
    n_eff: float = N_EFF,
    temperature_k: float = CMB_TEMPERATURE,
) -> EFunction:
    """Add photons and neutrinos to an expansion history of matter and dark energy.

    E^2 -> E^2 + D(z) - D(0), with D(z) = [omega_gamma (1+z)^4 + omega_nu(z) - omega_nu,massive(0) (1+z)^3] / h^2.

    Parameters
    ----------
    e_function : callable
        E(z) of a flat universe with matter (including the neutrinos that have a mass) and dark energy.
    hubble_h : float
        H0 / (100 km/s/Mpc).
    masses_ev, n_eff, temperature_k
        As in ``neutrino_density_h2``.

    Returns
    -------
    callable
        E(z) with radiation; E(0) = 1.

    References
    ----------
    [Komatsu2011] Eq. (27).

    Validity
    --------
    Flat universe. The small amount of radiation today, D(0) = 8e-5, is taken from the dark energy as if that part were
    constant in time; the effect of radiation on a scalar field is neglected (at z > 10 the thawing fields do not move).

    Verification
    ------------
    tests/oracle/test_early_universe_oracle.py: distance to recombination against CAMB to 1e-4.
    """
    if not hubble_h > 0.0:
        raise ValueError("hubble_h must be positive")
    photons = photon_density_h2(temperature_k)
    matter_today = sum(float(_one_neutrino_h2(0.0, m, n_eff, temperature_k)) for m in masses_ev if m > 0.0)

    def extra(z: Array) -> Array:
        zp1 = 1.0 + np.asarray(z, dtype=float)
        neutrinos = neutrino_density_h2(zp1 - 1.0, masses_ev, n_eff, temperature_k)
        return (photons * zp1**4 + neutrinos - matter_today * zp1**3) / hubble_h**2

    today = float(extra(np.array(0.0)))

    def e_with_radiation(z: Array) -> Array:
        return np.sqrt(np.asarray(e_function(z), dtype=float) ** 2 + extra(z) - today)

    return e_with_radiation


@source(
    "DESI2025DR2",
    where="Appendix A, Eq. (A1), (A2) (arXiv:2503.14738 page 40)",
    status="read",
    note="a compression of the Planck spectra that is independent of what happens after recombination",
)
def cmb_prior_chi2(theta_star_rad: float, omega_b_h2: float, omega_bc_h2: float) -> float:
    """Compute the chi-square of the microwave background, compressed to (theta_star, omega_b, omega_bc).

    Parameters
    ----------
    theta_star_rad : float
        Angular size of the sound horizon, r_s(z_star) / D_M(z_star) [rad]; z_star is the redshift of optical depth 1.
    omega_b_h2, omega_bc_h2 : float
        Density of the baryons, and of baryons plus cold dark matter.

    Returns
    -------
    float
        chi-square with 3 degrees of freedom.

    References
    ----------
    [DESI2025DR2] Eq. (A1), (A2).

    Validity
    --------
    Standard physics before recombination. The integrated Sachs-Wolfe effect and the lensing of the microwave
    background are not part of it. The mean of omega_bc as printed in the source seems to contain the neutrinos (table I
    of [Lemos2023]); 0.14144 without them changes the w0-wa fit from Delta chi^2 = -8.1 to -6.7.

    Verification
    ------------
    tests/unit/test_early_universe.py; projects/dark_energy/symmetric_analysis.py: the w0-wa fit of the source
    with this prior, Delta chi^2 = -8.0.
    """
    d = np.array([theta_star_rad, omega_b_h2, omega_bc_h2], dtype=float) - CMB_PRIOR_MEAN
    return float(d @ np.linalg.solve(CMB_PRIOR_COVARIANCE, d))
