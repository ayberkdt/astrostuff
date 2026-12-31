"""Haloes of dark matter and the discs that form in them.

The model is the one of [MoMaoWhite1998]: gas and dark matter have the same angular momentum per unit mass; the gas
keeps it while it sinks to the centre and settles in a disc with the surface density Sigma ~ exp(-R / R_d), whose size
therefore measures the spin of the halo. The halo has the profile of Navarro, Frenk and White [NFW1997] and contracts
under the weight of the disc.

Radii are in units of r_200, the radius inside which the mean density is 200 times the critical density, and
velocities in units of the circular velocity there, unless the name of a parameter says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import i0e, i1e, k0e, k1e

from kozmos._sources import source
from kozmos.galaxies.angular_momentum import G_KPC_KM2_S2_MSUN

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class HaloDisc:
    """A disc in a halo, from ``disc_in_nfw_halo``.

    Attributes
    ----------
    scale_length_ratio : float
        R_d / r_200.
    size_factor : float
        f_R of the source: the effect of the halo profile and of the weight of the disc on its size.
    velocity_factor : float
        f_V of the source: circular velocity at 3 R_d over the one at r_200.
    radius_ratio, velocity_ratio : ndarray
        Rotation curve of disc and halo together: r / r_200 and V / V_200.
    """

    scale_length_ratio: float
    size_factor: float
    velocity_factor: float
    radius_ratio: Array
    velocity_ratio: Array


def _mu(y: Array) -> Array:
    """ln(1 + y) - y / (1 + y), without cancellation for small y."""
    small = y < 1e-3
    safe = np.where(small, 1.0, y)
    series = y**2 * (0.5 - y * (2.0 / 3.0 - y * (0.75 - y * (0.8 - y * 5.0 / 6.0))))
    return np.where(small, series, np.log1p(safe) - safe / (1.0 + safe))


def _concentration(c: float) -> float:
    if not c > 0.0:
        raise ValueError("the concentration must be positive")
    return float(c)


@source(
    "MoMaoWhite1998",
    where="Eq. (2): r_200 = V_c / (10 H) (arXiv:astro-ph/9707093 page 5)",
    status="read",
)
def virial_radius_kpc(velocity_km_s: ArrayLike, hubble_km_s_mpc: ArrayLike) -> Array:
    """Compute the radius of a halo from its circular velocity: r_200 = V_200 / (10 H).

    Parameters
    ----------
    velocity_km_s : float or ndarray
        Circular velocity at r_200 [km/s].
    hubble_km_s_mpc : float or ndarray
        Hubble parameter at the time of the halo [km/s/Mpc].

    Returns
    -------
    float or ndarray
        r_200 [kpc].

    References
    ----------
    [MoMaoWhite1998] Eq. (2).

    Validity
    --------
    By definition of r_200.

    Verification
    ------------
    tests/unit/test_halo.py: mean density 200 times the critical one.
    """
    return 100.0 * np.asarray(velocity_km_s, dtype=float) / np.asarray(hubble_km_s_mpc, dtype=float)


@source(
    "MoMaoWhite1998",
    where="Eq. (2): M = V_c^3 / (10 G H) (arXiv:astro-ph/9707093 page 5)",
    status="read",
)
def virial_mass_msun(velocity_km_s: ArrayLike, hubble_km_s_mpc: ArrayLike) -> Array:
    """Compute the mass of a halo from its circular velocity: M_200 = V_200^3 / (10 G H).

    Parameters
    ----------
    velocity_km_s, hubble_km_s_mpc
        As in ``virial_radius_kpc``.

    Returns
    -------
    float or ndarray
        M_200 [Msun].

    References
    ----------
    [MoMaoWhite1998] Eq. (2).

    Validity
    --------
    By definition of r_200.

    Verification
    ------------
    tests/unit/test_halo.py
    """
    v = np.asarray(velocity_km_s, dtype=float)
    return v**2 * virial_radius_kpc(v, hubble_km_s_mpc) / G_KPC_KM2_S2_MSUN


@source(
    "MoMaoWhite1998",
    where="Eq. (18)-(21), the profile of [NFW1997] (arXiv:astro-ph/9707093 pages 9-10)",
    status="read",
)
def nfw_mass_fraction(radius_ratio: ArrayLike, concentration: float) -> Array:
    """Compute the mass of an NFW halo inside a radius: M(r) / M_200 = mu(c x) / mu(c), mu(y) = ln(1+y) - y/(1+y).

    Parameters
    ----------
    radius_ratio : float or ndarray
        x = r / r_200.
    concentration : float
        c = r_200 / r_s.

    Returns
    -------
    float or ndarray
        Enclosed mass in units of M_200.

    References
    ----------
    [MoMaoWhite1998] Eq. (19)-(21).

    Validity
    --------
    rho ~ 1 / [(r / r_s) (1 + r / r_s)^2]; the mass grows without limit beyond r_200.

    Verification
    ------------
    tests/unit/test_halo.py: integral of the density.
    """
    c = _concentration(concentration)
    x = np.asarray(radius_ratio, dtype=float)
    if np.any(x < 0.0):
        raise ValueError("the radius must not be negative")
    return _mu(c * x) / _mu(np.array(c))


@source(
    "MoMaoWhite1998",
    where="Eq. (22), (23): E = -(G M^2 / 2 r_200) f_c (arXiv:astro-ph/9707093 page 10)",
    status="read",
)
def nfw_energy_factor(concentration: float) -> float:
    """Compute the energy of an NFW halo relative to a singular isothermal one: f_c = -2 r_200 E / (G M^2).

    f_c = (c/2) [1 - 1/(1+c)^2 - 2 ln(1+c)/(1+c)] / [c/(1+c) - ln(1+c)]^2.

    Parameters
    ----------
    concentration : float
        c = r_200 / r_s.

    Returns
    -------
    float
        f_c, 1 for c about 10.

    References
    ----------
    [MoMaoWhite1998] Eq. (23).

    Validity
    --------
    Halo cut off at r_200, all matter on circular orbits, virial theorem.

    Verification
    ------------
    tests/unit/test_halo.py: the fit 2/3 + (c / 21.5)^0.7 of the source, accurate to 1 % for 5 < c < 30; numerical
    integral of the kinetic energy.
    """
    c = _concentration(concentration)
    return float(0.5 * c * (1.0 - (1.0 + c) ** -2 - 2.0 * np.log1p(c) / (1.0 + c)) / _mu(np.array(c)) ** 2)


@source(
    "MoMaoWhite1998",
    where="Eq. (30) and the text after Eq. (31): rotation curve of the disc alone (arXiv:astro-ph/9707093 page 11-12)",
    status="read",
    note="the source refers to a textbook for the formula; it is checked here against the direct sum of the forces of rings",
)
def exponential_disc_velocity(radius_over_scale_length: ArrayLike) -> Array:
    """Compute the circular velocity of a thin exponential disc: V^2 = (G M_d / R_d) 2 y^2 [I0(y) K0(y) - I1(y) K1(y)].

    Parameters
    ----------
    radius_over_scale_length : float or ndarray
        R / R_d; y is half of it.

    Returns
    -------
    float or ndarray
        V in units of sqrt(G M_d / R_d).

    References
    ----------
    [MoMaoWhite1998] Eq. (30).

    Validity
    --------
    Infinitely thin disc, surface density proportional to exp(-R / R_d).

    Verification
    ------------
    tests/unit/test_halo.py: forces of rings; Kepler's law far outside; maximum 0.6219 at R = 2.15 R_d.
    """
    y = 0.5 * np.asarray(radius_over_scale_length, dtype=float)
    if np.any(y < 0.0):
        raise ValueError("the radius must not be negative")
    safe = np.where(y == 0.0, 1.0, y)
    square = 2.0 * safe**2 * (i0e(safe) * k0e(safe) - i1e(safe) * k1e(safe))
    return np.where(y == 0.0, 0.0, np.sqrt(square))[()]


@source(
    "MoMaoWhite1998",
    where="Eq. (12): R_d = (1 / sqrt 2) (j_d / m_d) lambda r_200 (arXiv:astro-ph/9707093 page 6)",
    status="read",
)
def isothermal_disc_scale_length_kpc(
    spin: ArrayLike, virial_radius_kpc: ArrayLike, angular_momentum_retention: ArrayLike = 1.0
) -> Array:
    """Compute the size of a light disc in a singular isothermal halo: R_d = (j_d / m_d) lambda r_200 / sqrt 2.

    Parameters
    ----------
    spin : float or ndarray
        Spin parameter lambda of the halo.
    virial_radius_kpc : float or ndarray
        r_200 [kpc].
    angular_momentum_retention : float or ndarray
        j_d / m_d: angular momentum per unit mass of the disc over that of the halo.

    Returns
    -------
    float or ndarray
        Scale length R_d [kpc].

    References
    ----------
    [MoMaoWhite1998] Eq. (12).

    Validity
    --------
    Flat rotation curve of the halo, no gravity of the disc. ``disc_in_nfw_halo`` includes both effects.

    Verification
    ------------
    tests/unit/test_halo.py: 8.8 kpc / h for lambda = 0.05 and 250 km/s, the number of the source.
    """
    product = np.asarray(spin, dtype=float) * np.asarray(virial_radius_kpc, dtype=float)
    return np.asarray(angular_momentum_retention, dtype=float) * product / np.sqrt(2.0)


_U = np.concatenate([np.geomspace(1e-4, 0.05, 30, endpoint=False), np.linspace(0.05, 40.0, 1600)])  # R / R_d


def _contracted(r: Array, disc_mass: Array, c: float, m_d: float) -> Array:
    """Dark matter inside r after the contraction, from r M_f(r) = r_i M(r_i), Eq. (24)-(26)."""

    def excess(r_i: Array) -> Array:
        return nfw_mass_fraction(r_i, c) * (r_i - r * (1.0 - m_d)) - r * disc_mass

    low, high = r * (1.0 - m_d), 2.0 * r
    for _ in range(200):
        negative = excess(high) < 0.0
        if not np.any(negative):
            break
        high = np.where(negative, 2.0 * high, high)
    for _ in range(60):
        middle = 0.5 * (low + high)
        above = excess(middle) > 0.0
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    return nfw_mass_fraction(0.5 * (low + high), c) * (1.0 - m_d)


@source(
    "MoMaoWhite1998",
    where="Eq. (24)-(31) and the iteration described after Eq. (31) (arXiv:astro-ph/9707093 pages 10-12)",
    status="read",
)
def disc_in_nfw_halo(
    spin: float, concentration: float, disc_mass_fraction: float, angular_momentum_retention: float = 1.0
) -> HaloDisc:
    """Find the size and the rotation curve of a disc that has settled in an NFW halo.

    R_d = (j_d / m_d) lambda r_200 f_R / sqrt(2 f_c),  f_R = 2 / integral_0^inf e^-u u^2 V(u R_d) / V_200 du,
    where V contains the disc and the halo, which has contracted so that r M(r) is conserved for each shell.

    Parameters
    ----------
    spin : float
        Spin parameter lambda of the halo.
    concentration : float
        c = r_200 / r_s of the halo before the disc formed.
    disc_mass_fraction : float
        m_d: mass of the disc over M_200, less than 1.
    angular_momentum_retention : float
        j_d / m_d: angular momentum per unit mass of the disc over that of the halo.

    Returns
    -------
    HaloDisc

    Raises
    ------
    ValueError
        If a parameter is out of range or the iteration does not converge (heavy discs of small spin).

    References
    ----------
    [MoMaoWhite1998] Eq. (24)-(31).

    Validity
    --------
    Thin exponential disc, spherical contraction without crossing of shells.

    Verification
    ------------
    tests/unit/test_halo.py: the fits of the source, Eq. (32) and (34), "accurate to within 15 %"; the limit of a light
    disc; angular momentum of the result.
    """
    c, m_d = _concentration(concentration), float(disc_mass_fraction)
    if not (spin > 0.0 and angular_momentum_retention > 0.0 and 0.0 <= m_d < 1.0):
        raise ValueError("need spin > 0, angular_momentum_retention > 0 and 0 <= disc_mass_fraction < 1")
    base = angular_momentum_retention * spin / np.sqrt(2.0 * nfw_energy_factor(c))
    weight = np.exp(-_U) * _U**2
    enclosed = m_d * (1.0 - (1.0 + _U) * np.exp(-_U))
    disc_part = m_d * np.asarray(exponential_disc_velocity(_U)) ** 2

    def rotation(r_d: float) -> Array:
        r = _U * r_d
        return np.sqrt(disc_part / r_d + _contracted(r, enclosed, c, m_d) / r)

    factor = 1.0
    for _ in range(200):
        new = 2.0 / float(np.trapezoid(weight * rotation(base * factor), _U))
        if abs(new / factor - 1.0) < 1e-12:
            break
        factor = new
    else:
        raise ValueError("the iteration for the scale length does not converge")
    r_d = base * new
    velocity = rotation(r_d)
    return HaloDisc(r_d, new, float(np.interp(3.0, _U, velocity)), _U * r_d, velocity)
