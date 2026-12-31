"""Photons, electrons and positrons in the first minutes, and the neutrinos that left them.

While electrons and positrons annihilate, their entropy goes to the photons, and the neutrinos, which no longer collide,
stay cooler. Everything here is a ratio to the photons, as a function of the temperature.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.constants import BOLTZMANN, ELECTRON_MASS, SPEED_OF_LIGHT

Array = NDArray[np.float64]

ELECTRON_KELVIN = ELECTRON_MASS.value * SPEED_OF_LIGHT.value**2 / BOLTZMANN.value  # m_e c^2 / k [K]
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(80)


@source(
    "Pitrou2018",
    where="Eq. (A1), (A3): energy density and pressure of a Fermi gas as integrals over the momentum; Eq. (24) entropy "
    "(arXiv:1801.08023 pages 9, 41)",
    status="read",
)
def pair_plasma(temperature_k: ArrayLike) -> tuple[Array, Array]:
    """Compute energy and entropy of the electrons and positrons relative to those of the photons.

        rho_e = (2 / pi^2) integral p^2 E / (e^(E / T) + 1) dp,    P_e = (2 / pi^2) integral p^4 / (3 E) / (e^(E / T) + 1) dp

    Parameters
    ----------
    temperature_k : array_like
        Temperature of the plasma [K].

    Returns
    -------
    energy, entropy : ndarray
        rho_e / rho_gamma and s_e / s_gamma. Both tend to 7/4 far above 6e9 K and to 0 far below.

    References
    ----------
    [Pitrou2018] Eq. (24), (A1), (A3).

    Validity
    --------
    Ideal gases without a chemical potential. Electromagnetic interactions of the plasma lower the energy by 0.3 % at most.

    Verification
    ------------
    tests/unit/test_nucleosynthesis.py: both limits; s T = rho + P with P from its own derivative.
    """
    t = np.asarray(temperature_k, dtype=float)
    if np.any(~(t > 0.0)):
        raise ValueError("the temperature must be positive")
    x = (ELECTRON_KELVIN / t)[..., None]
    y = 25.0 * (1.0 + _NODES)  # p / T from 0 to 50
    energy = np.sqrt(y * y + x * x)
    occupied = 25.0 * _WEIGHTS / (np.exp(np.minimum(energy, 700.0)) + 1.0)
    rho = 2.0 / np.pi**2 * np.sum(occupied * y**2 * energy, axis=-1)
    pressure = 2.0 / np.pi**2 * np.sum(occupied * y**4 / (3.0 * energy), axis=-1)
    photons = np.pi**2 / 15.0
    return (rho / photons)[()], ((rho + pressure) / (4.0 / 3.0 * photons))[()]


@source(
    "Pitrou2018",
    where="Eq. (29)-(33): a T is proportional to S^(-1/3) after the neutrinos have decoupled (arXiv:1801.08023 page 9)",
    status="read",
)
def neutrino_temperature_ratio(temperature_k: ArrayLike) -> Array:
    """Compute the temperature of decoupled neutrinos over that of the photons.

        T_nu / T = [S(T) / S(infinity)]^(1/3),    S = 1 + s_e / s_gamma

    Parameters
    ----------
    temperature_k : array_like
        Temperature of the photons [K].

    Returns
    -------
    ndarray
        1 before the annihilation of the pairs and (4/11)^(1/3) after it.

    References
    ----------
    [Pitrou2018] Eq. (29)-(33).

    Validity
    --------
    The neutrinos decouple at once, before the pairs annihilate. In reality they take a small share of the heat, which is
    counted as an effective number of 3.044 species.

    Verification
    ------------
    tests/unit/test_nucleosynthesis.py: both limits.
    """
    return ((1.0 + pair_plasma(temperature_k)[1]) / 2.75) ** (1.0 / 3.0)
