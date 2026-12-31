"""The star formation history of the universe and what it leaves behind: stars, supernovae, neutrinos, ionized gas.

The rate at which a representative volume of the universe turns gas into stars rose for three billion years, was largest at
a redshift near 2 and has fallen by a factor of eight since. Every function here takes this history as an argument, a
callable psi(z) in solar masses per year and comoving cubic megaparsec, so that the published fit is one choice among
others. The project ``star_formation_history`` replaces it by all histories that fit the data.

Conventions. Densities are per comoving Mpc^3. ``hubble(z)`` is the expansion rate in km/s/Mpc. Rates and masses refer to the
initial mass function that was used to calibrate them, here that of Salpeter between 0.1 and 100 solar masses.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from kozmos._sources import source
from kozmos.core.constants import (
    ELEMENTARY_CHARGE,
    JULIAN_YEAR_SECONDS,
    MEGAPARSEC,
    SPEED_OF_LIGHT,
    THOMSON_CROSS_SECTION,
)

Array = NDArray[np.float64]
History = Callable[[Array], ArrayLike]

RETURN_FRACTION_SALPETER = 0.27  # [MadauDickinson2014] page 6
_X, _W = np.polynomial.legendre.leggauss(12)
_ERG_IN_MEV = 1e-7 / (1e6 * ELEMENTARY_CHARGE.value)


def _years_per_megaparsec_kms() -> float:
    # 1 / (km/s/Mpc) in years
    return MEGAPARSEC.value / 1e3 / JULIAN_YEAR_SECONDS.value


def _integral(f: Callable[[Array], Array], low: float, high: float) -> float:
    """Integral over redshift with 12 points in every step of 0.05 in ln(1 + z)."""
    if high <= low:
        return 0.0
    edges = np.linspace(np.log1p(low), np.log1p(high), int(np.ceil((np.log1p(high) - np.log1p(low)) / 0.05)) + 1)
    x = edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (_X + 1.0)
    z = np.expm1(x)
    values = np.asarray(f(z.ravel()), dtype=float).reshape(z.shape)
    return float(np.sum(np.diff(edges)[:, None] * 0.5 * _W * values * (1.0 + z)))


@source(
    "MadauDickinson2014",
    where="Eq. (15): psi = 0.015 (1+z)^2.7 / (1 + ((1+z)/2.9)^5.6) (arXiv:1403.0007 page 48)",
    status="read",
)
def madau_dickinson_rate(z: ArrayLike) -> Array:
    """Compute the cosmic star formation rate density of the fit by Madau and Dickinson.

    Parameters
    ----------
    z : float or ndarray
        Redshift.

    Returns
    -------
    float or ndarray
        psi [solar masses / yr / Mpc^3], for the initial mass function of Salpeter.

    References
    ----------
    [MadauDickinson2014] Eq. (15).

    Validity
    --------
    Data between z = 0 and 8, integrated down to 3 % of the characteristic luminosity.

    Verification
    ------------
    tests/unit/test_cosmic_history.py: the maximum near z = 1.9, a ninth of it today.
    """
    zp1 = 1.0 + np.asarray(z, dtype=float)
    if np.any(zp1 < 1.0):
        raise ValueError("redshifts must not be negative")
    return (0.015 * zp1**2.7 / (1.0 + (zp1 / 2.9) ** 5.6))[()]


@source(
    "MadauDickinson2014",
    where="Eq. (2): rho_*(z) = (1 - R) integral_z^inf psi dz' / (H(z') (1 + z')) (arXiv:1403.0007 page 5); R = 0.27 for "
    "Salpeter (pages 6, 7)",
    status="read",
)
def stellar_mass_density(
    z: ArrayLike,
    rate: History,
    hubble: History,
    return_fraction: float = RETURN_FRACTION_SALPETER,
    first_redshift: float = 30.0,
) -> Array:
    """Compute the mass density of long-lived stars and remnants that a star formation history has built up.

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    rate : callable
        psi(z) [solar masses / yr / Mpc^3].
    hubble : callable
        H(z) [km/s/Mpc].
    return_fraction : float
        R, the share of the mass that stars return to the gas at once: 0.27 for Salpeter, 0.41 for Chabrier.
    first_redshift : float
        Where star formation begins.

    Returns
    -------
    float or ndarray
        rho_* [solar masses / Mpc^3].

    References
    ----------
    [MadauDickinson2014] Eq. (2).

    Validity
    --------
    Instantaneous recycling: the mass is returned when the stars are born.

    Verification
    ------------
    tests/unit/test_cosmic_history.py: a constant rate, where the integral is the age of the universe; 5.8e8 today for
    the fit of the source.
    """
    if not 0.0 <= return_fraction < 1.0:
        raise ValueError("the return fraction must lie between 0 and 1")
    arr = np.asarray(z, dtype=float)
    unit = _years_per_megaparsec_kms()

    def integrand(x: Array) -> Array:
        return np.asarray(rate(x), dtype=float) / (np.asarray(hubble(x), dtype=float) * (1.0 + x))

    out = [(1.0 - return_fraction) * unit * _integral(integrand, float(v), first_redshift) for v in arr.ravel()]
    return np.array(out).reshape(arr.shape)[()]


@source(
    "MadauDickinson2014",
    where="Eq. (16): k_CC = integral phi dm / integral m phi dm = 0.0068 per solar mass for 8 to 40 solar masses "
    "(arXiv:1403.0007 page 49)",
    status="read",
)
def core_collapse_efficiency(
    lowest_mass_msun: float = 8.0,
    highest_mass_msun: float = 40.0,
    slope: float = 2.35,
    range_msun: tuple[float, float] = (0.1, 100.0),
) -> float:
    """Compute how many supernovae with core collapse follow from one solar mass of new stars.

    Parameters
    ----------
    lowest_mass_msun, highest_mass_msun : float
        Initial masses of the stars that explode [Msun].
    slope : float
        alpha of a power-law initial mass function dN/dm ~ m^-alpha.
    range_msun : (float, float)
        Lowest and highest mass of the stars that form.

    Returns
    -------
    float
        k_CC [1 / solar mass].

    References
    ----------
    [MadauDickinson2014] Eq. (16).

    Validity
    --------
    The rate follows star formation without delay, good to the lifetime of these stars, 40 million years at most.

    Verification
    ------------
    tests/unit/test_cosmic_history.py: 0.0068 as in the source, 0.0070 for 8 to 50 solar masses [Horiuchi2009].
    """
    a, b = range_msun
    if not 0.0 < a <= lowest_mass_msun < highest_mass_msun <= b:
        raise ValueError("the masses must be ordered: range, lowest and highest exploding mass, range")
    if slope in (1.0, 2.0):
        slope += 1e-9
    number = (lowest_mass_msun ** (1.0 - slope) - highest_mass_msun ** (1.0 - slope)) / (slope - 1.0)
    mass = (a ** (2.0 - slope) - b ** (2.0 - slope)) / (slope - 2.0)
    return float(number / mass)


@source(
    "Horiuchi2009",
    where="Eq. (7): d phi/dE = c integral R(z) dN/dE'(E (1+z)) (1+z) |dt/dz| dz; Eq. (8): thermal spectrum with a sixth of "
    "3e53 erg for one species (arXiv:0812.3157 page 7)",
    status="read",
)
def supernova_neutrino_background(
    energy_mev: ArrayLike,
    supernova_rate: History,
    hubble: History,
    temperature_mev: float = 5.0,
    energy_erg: float = 5e52,
    first_redshift: float = 6.0,
) -> Array:
    """Compute the flux of neutrinos of one species from all supernovae in the history of the universe.

    Parameters
    ----------
    energy_mev : float or ndarray
        Energy at the Earth [MeV].
    supernova_rate : callable
        Core collapses per year and comoving Mpc^3 as a function of redshift.
    hubble : callable
        H(z) [km/s/Mpc].
    temperature_mev : float
        Temperature of the Fermi-Dirac spectrum at the source [MeV].
    energy_erg : float
        Energy that one supernova emits in this species [erg].
    first_redshift : float
        Upper limit of the integral.

    Returns
    -------
    float or ndarray
        d phi / dE [1 / (cm^2 s MeV)].

    References
    ----------
    [Horiuchi2009] Eq. (7), (8).

    Validity
    --------
    One spectrum for all supernovae; collapses to black holes emit hotter neutrinos.

    Verification
    ------------
    tests/unit/test_cosmic_history.py: the total number from a closed form; 1 to 2 per cm^2 and s above 17.3 MeV for a
    temperature of 5 to 6 MeV, as in the source.
    """
    if not temperature_mev > 0.0 or not energy_erg > 0.0 or not 0.0 < first_redshift < np.inf:
        raise ValueError("temperature, energy and first redshift must be positive")
    e = np.asarray(energy_mev, dtype=float)
    if np.any(e <= 0.0):
        raise ValueError("energies must be positive")
    norm = energy_erg * _ERG_IN_MEV * 120.0 / (7.0 * np.pi**4 * temperature_mev**4)
    # rate / (yr Mpc^3), dt = dz / (H (1 + z)): c / H [Mpc] / (Mpc^3 yr) to 1 / (cm^2 s)
    unit = SPEED_OF_LIGHT.value / 1e3 / (MEGAPARSEC.value * 1e2) ** 2 / JULIAN_YEAR_SECONDS.value

    def at(one: float) -> float:
        def integrand(z: Array) -> Array:
            q = one * (1.0 + z)
            spectrum = norm * q**2 / (np.exp(np.minimum(q / temperature_mev, 700.0)) + 1.0)
            return np.asarray(supernova_rate(z), dtype=float) * spectrum / np.asarray(hubble(z), dtype=float)

        return unit * _integral(integrand, 0.0, first_redshift)

    return np.array([at(float(v)) for v in e.ravel()]).reshape(e.shape)[()]


@source(
    "Robertson2015",
    where="Eq. (1), (4), (5): dQ/dt = n_ion / n_H - Q / t_rec with n_ion = f_esc xi_ion psi, xi_ion = 10^53.14 photons per "
    "second and unit rate, a clumping factor of 3 and 20000 K (arXiv:1502.02024 pages 2, 3)",
    status="read",
    note="the recombination coefficient is that of [Seager1999], 1.6e-19 m^3/s at 20000 K",
)
def ionized_volume_fraction(
    z: ArrayLike,
    rate: History,
    hubble: History,
    hydrogen_density_m3: float = 0.19,
    helium_per_hydrogen: float = 0.082,
    escape_fraction: float = 0.2,
    log10_photons: float = 53.14,
    clumping: float = 3.0,
    recombination_m3_s: float = 1.594e-19,
    first_redshift: float = 30.0,
) -> Array:
    """Compute the share of the intergalactic hydrogen that the light of young stars keeps ionized.

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    rate, hubble : callable
        psi(z) [solar masses / yr / Mpc^3] and H(z) [km/s/Mpc].
    hydrogen_density_m3 : float
        Hydrogen nuclei per comoving cubic metre.
    helium_per_hydrogen : float
        Helium nuclei per hydrogen nucleus; each loses one electron.
    escape_fraction : float
        Share of the ionizing photons that leave the galaxies.
    log10_photons : float
        Ionizing photons per second for a rate of one solar mass per year.
    clumping : float
        Mean square density of the ionized gas over the square of its mean.
    recombination_m3_s : float
        Case-B coefficient of hydrogen.
    first_redshift : float
        Where star formation begins.

    Returns
    -------
    float or ndarray
        Q, between 0 and 1.

    References
    ----------
    [Robertson2015] Eq. (1), (4), (5).

    Validity
    --------
    A balance of numbers, without the patchy structure of the process. Q is held at 1 once it has reached it.

    Verification
    ------------
    tests/unit/test_cosmic_history.py: without recombination Q is the number of photons per atom; the end of
    reionization near z = 6 and an optical depth of 0.06 for the fit of [MadauDickinson2014].
    """
    if not 0.0 <= escape_fraction <= 1.0 or not clumping >= 0.0 or not hydrogen_density_m3 > 0.0:
        raise ValueError("need 0 <= escape_fraction <= 1, a clumping factor >= 0 and a positive density")
    if not 0.0 < first_redshift < np.inf:
        raise ValueError("the first redshift must be positive")
    arr = np.asarray(z, dtype=float)
    second = JULIAN_YEAR_SECONDS.value * _years_per_megaparsec_kms()  # 1 / (km/s/Mpc) in seconds
    photons = escape_fraction * 10.0**log10_photons / MEGAPARSEC.value**3 / hydrogen_density_m3

    def slope(x: float, q: Array) -> Array:
        # x = -ln(1 + z) grows with time: dt = dx / H
        zp1 = float(np.exp(-x))
        here = np.array([zp1 - 1.0])
        step = second / float(np.asarray(hubble(here))[0])
        sinks = clumping * recombination_m3_s * (1.0 + helium_per_hydrogen) * hydrogen_density_m3 * zp1**3
        source_term = photons * float(np.asarray(rate(here))[0])
        full = np.minimum(q, 1.0)
        growth = step * (source_term - full * sinks)
        return np.where((q >= 1.0) & (growth > 0.0), 0.0, growth)

    end = float(np.max(arr)) if arr.size else 0.0
    if end > first_redshift:
        raise ValueError("redshifts must be below the beginning of star formation")
    found = solve_ivp(
        slope,
        (-np.log1p(first_redshift), 0.0),
        [0.0],
        method="LSODA",
        rtol=1e-6,
        atol=1e-9,
        max_step=0.02,
        dense_output=True,
    )
    return np.clip(found.sol(-np.log1p(arr.ravel()))[0], 0.0, 1.0).reshape(arr.shape)[()]


@source(
    "Robertson2015",
    where="Eq. (3): tau = c n_H sigma_T integral f_e Q (1 + z)^2 / H dz (arXiv:1502.02024 page 2)",
    status="read",
)
def reionization_optical_depth(
    ionized: History,
    hubble: History,
    hydrogen_density_m3: float = 0.19,
    helium_per_hydrogen: float = 0.082,
    first_redshift: float = 30.0,
) -> float:
    """Compute the optical depth of the ionized gas to the microwave background by Thomson scattering.

    Parameters
    ----------
    ionized : callable
        Q(z), the ionized share of the hydrogen.
    hubble : callable
        H(z) [km/s/Mpc].
    hydrogen_density_m3 : float
        Hydrogen nuclei per comoving cubic metre.
    helium_per_hydrogen : float
        Helium loses one electron together with hydrogen and the second one below z = 4.
    first_redshift : float
        Upper limit of the integral.

    Returns
    -------
    float
        tau, dimensionless.

    References
    ----------
    [Robertson2015] Eq. (3).

    Validity
    --------
    Without the residual electrons of recombination, as in the definition used by [Lewis2008].

    Verification
    ------------
    tests/unit/test_cosmic_history.py: against ``kozmos.cmb.Universe`` with the same ionization.
    """
    if not hydrogen_density_m3 > 0.0 or not 0.0 < first_redshift < np.inf:
        raise ValueError("density and first redshift must be positive")
    unit = SPEED_OF_LIGHT.value / 1e3 * MEGAPARSEC.value * THOMSON_CROSS_SECTION.value * hydrogen_density_m3

    def integrand(z: Array) -> Array:
        electrons = 1.0 + helium_per_hydrogen * np.where(z < 4.0, 2.0, 1.0)
        return electrons * np.asarray(ionized(z), dtype=float) * (1.0 + z) ** 2 / np.asarray(hubble(z), dtype=float)

    return unit * (_integral(integrand, 0.0, min(4.0, first_redshift)) + _integral(integrand, 4.0, first_redshift))
