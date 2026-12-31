"""How many haloes and galaxies there are: mass functions, bias, luminosity functions, stars in haloes.

Haloes form where the linear density field, smoothed on the scale of their mass, exceeds a threshold. Their number is an
almost universal function of the standard deviation sigma(M) of that field, which follows from the power spectrum
(``cmb.matter_power`` or ``cosmology.power_spectrum``). Galaxies are then placed in haloes by matching their numbers.

Conventions. Masses in solar masses, lengths in comoving megaparsec, without factors of h.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.special import exp1, gamma, gammaincc

from kozmos._sources import source
from kozmos.core.constants import GM_SUN, MEGAPARSEC
from kozmos.cosmology.power_spectrum import PowerSpectrum, top_hat_sigma

Array = NDArray[np.float64]

COLLAPSE_THRESHOLD = 1.68647  # linear overdensity of a sphere at collapse, [ShethTormen1999] page 3
_SHETH_TORMEN = (0.707, 0.3)
# [Tinker2008] Table 2: overdensity with respect to the mean, then A, a, b, c
_TINKER = np.array(
    [
        (200, 0.186, 1.47, 2.57, 1.19),
        (300, 0.200, 1.52, 2.25, 1.27),
        (400, 0.212, 1.56, 2.05, 1.34),
        (600, 0.218, 1.61, 1.87, 1.45),
        (800, 0.248, 1.87, 1.59, 1.58),
        (1200, 0.255, 2.13, 1.51, 1.80),
        (1600, 0.260, 2.30, 1.46, 1.97),
        (2400, 0.260, 2.53, 1.44, 2.24),
        (3200, 0.260, 2.66, 1.41, 2.44),
    ]
)


@source(
    "Tinker2008",
    where="text before Eq. (2): R = (3 M / 4 pi rho_mean)^(1/3) (arXiv:0803.2706 page 7)",
    status="read",
    note="the critical density is 3 H^2 / (8 pi G)",
)
def lagrangian_radius_mpc(mass_msun: ArrayLike, omega_m_h2: float) -> Array:
    """Compute the comoving radius of the sphere from which the mass of a halo was collected.

    Parameters
    ----------
    mass_msun : float or ndarray
        Mass [solar masses].
    omega_m_h2 : float
        Omega_m h^2.

    Returns
    -------
    float or ndarray
        Radius [Mpc].

    References
    ----------
    [Tinker2008] page 7.

    Validity
    --------
    Mean density today; comoving, so that the redshift does not enter.

    Verification
    ------------
    tests/unit/test_abundance.py: the mean density 2.775e11 omega_m_h2 solar masses per Mpc^3.
    """
    m = np.asarray(mass_msun, dtype=float)
    if np.any(m <= 0.0) or not omega_m_h2 > 0.0:
        raise ValueError("masses and the matter density must be positive")
    return np.cbrt(3.0 * m / (4.0 * np.pi * _mean_density(omega_m_h2)))[()]


def _mean_density(omega_m_h2: float) -> float:
    # 3 (100 km/s/Mpc)^2 / (8 pi G) in solar masses per Mpc^3
    return float(omega_m_h2 * 3.0 * 1e10 * MEGAPARSEC.value / (8.0 * np.pi * GM_SUN.value))


@source(
    "ShethTormen1999",
    where="Eq. (10): nu f(nu) = A (1 + 1/nu'^p) (nu'/2)^(1/2) exp(-nu'/2) / sqrt(pi), nu' = a nu, a = 0.707, p = 0.3; "
    "Press and Schechter: a = 1, p = 0, A = 1/2 (arXiv:astro-ph/9901122 page 3)",
    status="read",
    note="per unit of ln(1/sigma), which is twice the value per unit of ln nu",
)
@source(
    "Tinker2008",
    where="Eq. (3), Table 2; Eq. (5)-(8) for the redshift (arXiv:0803.2706 pages 7, 9, 12)",
    status="read",
    note="between the tabulated overdensities the parameters are interpolated in log(overdensity)",
)
def halo_multiplicity_function(
    sigma: ArrayLike,
    kind: Literal["tinker", "sheth_tormen", "press_schechter"] = "tinker",
    redshift: float = 0.0,
    overdensity: float = 200.0,
) -> Array:
    """Compute the fraction of mass in haloes per unit of ln(1 / sigma).

    Parameters
    ----------
    sigma : float or ndarray
        Standard deviation of the linear density contrast at that redshift in spheres that contain the mass.
    kind : str
        "tinker": spherical-overdensity haloes in simulations. "sheth_tormen": friends-of-friends haloes, normalized to
        contain all mass. "press_schechter": the original argument.
    redshift : float
        Only for "tinker", whose parameters change with redshift.
    overdensity : float
        Only for "tinker": mean density within the halo over the mean density of the universe, 200 to 3200.

    Returns
    -------
    float or ndarray
        f(sigma), dimensionless.

    References
    ----------
    [Tinker2008] Eq. (3), (5)-(8); [ShethTormen1999] Eq. (10).

    Validity
    --------
    "tinker" is accurate to 5 % for 10^11 to 10^15.5 solar masses per h and z < 2.5 in universes near LCDM.

    Verification
    ------------
    tests/unit/test_abundance.py: the integral over all sigma is 1 for the two analytic forms; Table 2 of the source;
    agreement within 25 % between the forms where they overlap.
    """
    s = np.asarray(sigma, dtype=float)
    if np.any(s <= 0.0):
        raise ValueError("sigma must be positive")
    if kind == "tinker":
        if not 200.0 <= overdensity <= 3200.0 or not 0.0 <= redshift:
            raise ValueError("the overdensity must lie between 200 and 3200 and the redshift must not be negative")
        x = np.log(overdensity)
        a0, a1, b, c = (float(np.interp(x, np.log(_TINKER[:, 0]), _TINKER[:, i])) for i in (1, 2, 3, 4))
        zp1 = 1.0 + min(redshift, 2.5)
        a0, a1 = a0 * zp1**-0.14, a1 * zp1**-0.06
        b *= zp1 ** -(10.0 ** (-((0.75 / np.log10(overdensity / 75.0)) ** 1.2)))
        return (a0 * ((s / b) ** -a1 + 1.0) * np.exp(-c / s**2))[()]
    if kind not in ("sheth_tormen", "press_schechter"):
        raise ValueError("kind must be 'tinker', 'sheth_tormen' or 'press_schechter'")
    a, p = _SHETH_TORMEN if kind == "sheth_tormen" else (1.0, 0.0)
    # the integral of f over nu is A [1 + Gamma(1/2 - p) / (2^p sqrt(pi))]; for p = 0 this is 2 A
    norm = 1.0 / (1.0 + gamma(0.5 - p) / (2.0**p * np.sqrt(np.pi)))
    nu = a * (COLLAPSE_THRESHOLD / s) ** 2
    return (2.0 * norm * (1.0 + nu**-p) * np.sqrt(nu / (2.0 * np.pi)) * np.exp(-0.5 * nu))[()]


@source(
    "Tinker2008",
    where="Eq. (2): dn/dM = f(sigma) rho_mean / M  d ln(1/sigma) / dM (arXiv:0803.2706 page 7)",
    status="read",
)
def halo_mass_function(
    mass_msun: ArrayLike,
    power: PowerSpectrum,
    omega_m_h2: float,
    kind: Literal["tinker", "sheth_tormen", "press_schechter"] = "tinker",
    redshift: float = 0.0,
    overdensity: float = 200.0,
) -> Array:
    """Compute the comoving number density of haloes per unit of ln(mass).

    Parameters
    ----------
    mass_msun : float or ndarray
        Mass [solar masses].
    power : callable
        Linear matter power spectrum P(k) [Mpc^3] for k [1/Mpc], at the same redshift: ``cmb.matter_power(...)`` or
        ``cosmology.power_spectrum.linear_power(...)``.
    omega_m_h2 : float
        Omega_m h^2 today.
    kind, redshift, overdensity
        See ``halo_multiplicity_function``.

    Returns
    -------
    float or ndarray
        dn / d ln M [1 / Mpc^3].

    References
    ----------
    [Tinker2008] Eq. (2).

    Validity
    --------
    That of the multiplicity function.

    Verification
    ------------
    tests/unit/test_abundance.py: the mass in haloes adds up to the mean density for "sheth_tormen"; clusters above
    10^15 solar masses are rarer than one in 10^6 Mpc^3; tests/oracle/test_cmb_oracle.py for sigma(M).
    """
    m = np.asarray(mass_msun, dtype=float)
    flat = np.atleast_1d(m).ravel()
    radius = lagrangian_radius_mpc(flat, omega_m_h2)
    grid = np.linspace(
        np.log(radius.min()) - 0.02, np.log(radius.max()) + 0.02, max(12, int(2 + 8 * np.ptp(np.log(radius))))
    )
    curve = CubicSpline(grid, np.log(np.asarray(top_hat_sigma(np.exp(grid), power))))
    sigma, slope = np.exp(curve(np.log(radius))), -curve(np.log(radius), 1) / 3.0
    f = halo_multiplicity_function(sigma, kind, redshift, overdensity)
    return (f * _mean_density(omega_m_h2) / flat * slope).reshape(m.shape)[()]


@source(
    "ShethTormen1999",
    where="Eq. (12): b = 1 + (a nu - 1)/delta_1 + (2 p / delta_1) / (1 + (a nu)^p) (arXiv:astro-ph/9901122 page 4)",
    status="read",
)
def halo_bias(sigma: ArrayLike, kind: Literal["sheth_tormen", "press_schechter"] = "sheth_tormen") -> Array:
    """Compute how much more strongly haloes cluster than matter on large scales.

    Parameters
    ----------
    sigma : float or ndarray
        Standard deviation of the linear density contrast for the mass of the halo, at its redshift.
    kind : str
        The mass function from which the bias follows by the peak-background split.

    Returns
    -------
    float or ndarray
        b, the ratio of the density contrast of the haloes to that of the matter.

    References
    ----------
    [ShethTormen1999] Eq. (12).

    Validity
    --------
    Scales where the density field is linear.

    Verification
    ------------
    tests/unit/test_abundance.py: weighted with the mass in haloes the mean bias is 1, because matter does not cluster
    more strongly than itself.
    """
    s = np.asarray(sigma, dtype=float)
    if np.any(s <= 0.0):
        raise ValueError("sigma must be positive")
    if kind not in ("sheth_tormen", "press_schechter"):
        raise ValueError("kind must be 'sheth_tormen' or 'press_schechter'")
    a, p = _SHETH_TORMEN if kind == "sheth_tormen" else (1.0, 0.0)
    nu = a * (COLLAPSE_THRESHOLD / s) ** 2
    return (1.0 + (nu - 1.0 + 2.0 * p / (1.0 + nu**p)) / COLLAPSE_THRESHOLD)[()]


def _upper_gamma(a: float, x: float) -> float:
    """Incomplete gamma function Gamma(a, x) for x > 0 and any real a, by recurrence from positive a."""
    if a > 0.0:
        return float(gammaincc(a, x) * gamma(a))
    if a == 0.0:
        return float(exp1(x))
    return (_upper_gamma(a + 1.0, x) - x**a * float(np.exp(-x))) / a


@source(
    "MadauDickinson2014",
    where="Eq. (14): rho = Gamma(2 + alpha, L_min/L*) phi* L* for a Schechter function (arXiv:1403.0007 page 46)",
    status="read",
)
def schechter_luminosity_density(density: float, characteristic: float, slope: float, lowest: float = 0.03) -> float:
    """Integrate the light (or the mass) of all galaxies whose numbers follow a Schechter function.

    phi(L) dL = phi* (L/L*)^alpha exp(-L/L*) dL/L*

    Parameters
    ----------
    density : float
        phi* [1 / Mpc^3].
    characteristic : float
        L* (or M*), in any unit.
    slope : float
        alpha, the slope at the faint end; -1 to -2 for galaxies.
    lowest : float
        Lower limit of the integral in units of L*; 0 is allowed for a slope above -2.

    Returns
    -------
    float
        integral L phi dL, in the unit of L* per Mpc^3.

    References
    ----------
    [MadauDickinson2014] Eq. (14).

    Validity
    --------
    For a slope below -2 the result is dominated by the faintest galaxies.

    Verification
    ------------
    tests/unit/test_abundance.py: numerical integration for slopes above and below -2.
    """
    if not density >= 0.0 or not characteristic > 0.0 or not lowest >= 0.0:
        raise ValueError("density and lower limit must not be negative and L* must be positive")
    if not np.isfinite(slope):
        raise ValueError("the slope must be finite")
    if lowest == 0.0:
        if slope <= -2.0:
            raise ValueError("the light diverges at the faint end for a slope of -2 or steeper; give a lower limit")
        return float(gamma(2.0 + slope) * density * characteristic)
    return _upper_gamma(2.0 + slope, lowest) * density * characteristic


@source(
    "Moster2013",
    where="Eq. (2): m/M = 2 N [(M/M_1)^-beta + (M/M_1)^gamma]^-1 (arXiv:1205.5807 page 4); Eq. (11)-(14), Table 1 (page 8)",
    status="read",
)
def stellar_mass_of_halo(halo_mass_msun: ArrayLike, redshift: float = 0.0) -> Array:
    """Compute the mean stellar mass of the central galaxy of a halo.

    Parameters
    ----------
    halo_mass_msun : float or ndarray
        Virial mass [solar masses].
    redshift : float
        Between 0 and 4.

    Returns
    -------
    float or ndarray
        Stellar mass [solar masses], for the initial mass function of Chabrier.

    References
    ----------
    [Moster2013] Eq. (2), (11)-(14).

    Validity
    --------
    Haloes of 10^10 to 10^15 solar masses; galaxies scatter around the mean by 0.15 dex.

    Verification
    ------------
    tests/unit/test_abundance.py: the largest share, 3.5 % at 10^12 solar masses, and Eq. (3) of the source for its place.
    """
    m = np.asarray(halo_mass_msun, dtype=float)
    if np.any(m <= 0.0) or not 0.0 <= redshift <= 8.0:
        raise ValueError("masses must be positive and the redshift between 0 and 8")
    s = redshift / (1.0 + redshift)
    x = m / 10.0 ** (11.590 + 1.195 * s)
    norm, beta, gam = 0.0351 - 0.0247 * s, 1.376 - 0.826 * s, 0.608 + 0.329 * s
    return (2.0 * norm * m / (x**-beta + x**gam))[()]


@source(
    "Moster2013",
    where="section 3.1: abundance matching, galaxies and haloes are paired in the order of their masses "
    "(arXiv:1205.5807 page 4)",
    status="read",
    note="here from two cumulative number densities, without scatter and without the haloes inside other haloes",
)
def match_abundance(
    halo_mass_msun: ArrayLike, halo_number: Callable[[Array], ArrayLike], galaxy_number: Callable[[Array], ArrayLike],
    log10_range: tuple[float, float] = (6.0, 13.0),
) -> Array:  # fmt: skip
    """Find the stellar mass above which there are as many galaxies as there are haloes above a given mass.

    Parameters
    ----------
    halo_mass_msun : float or ndarray
        Masses of haloes [Msun].
    halo_number, galaxy_number : callable
        dn / d ln M of haloes and dn / d ln m of galaxies [1 / Mpc^3].
    log10_range : (float, float)
        Range of stellar masses that is searched.

    Returns
    -------
    float or ndarray
        Stellar masses [solar masses].

    References
    ----------
    [Moster2013] section 3.1.

    Validity
    --------
    Every halo has one galaxy, and more massive haloes have more massive galaxies.

    Verification
    ------------
    tests/unit/test_abundance.py: identical functions give identical masses; a relation that was put in is found again.
    """
    m = np.asarray(halo_mass_msun, dtype=float)

    def cumulative(number: Callable[[Array], ArrayLike], low: float, high: float) -> tuple[Array, Array]:
        x = np.linspace(low, high, 1201)
        f = np.maximum(np.asarray(number(np.exp(x)), dtype=float), 0.0)
        steps = 0.5 * (f[1:] + f[:-1]) * np.diff(x)
        return x, np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]])

    x, haloes = cumulative(halo_number, np.log(m.min()) - 0.1, np.log(1e17))
    y, galaxies = cumulative(galaxy_number, *(np.log(10.0) * v for v in log10_range))
    wanted = np.exp(np.interp(np.log(m), x[:-1], np.log(np.maximum(haloes[:-1], 1e-300))))
    if np.any(wanted > galaxies[0]):
        raise ValueError("there are more haloes than galaxies in the given range of stellar masses")
    keep = galaxies > 0.0
    return np.exp(np.interp(-np.log(wanted), -np.log(galaxies[keep]), y[keep]))[()]
