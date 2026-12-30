"""How fast neutrons and protons turn into each other in a bath of electrons, positrons and neutrinos.

Six reactions do it. Their rates decide how many neutrons are left when nuclei form, and nearly all of those end in
helium. The strength of the weak interaction is taken from the lifetime of the free neutron, so only ratios of integrals
have to be computed. To know the helium to one part in a thousand three corrections are needed: the attraction between the
electron and the proton, the radiation of photons, and the recoil of the nucleons with their magnetism.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import loggamma, spence

from kozmos._sources import source
from kozmos.nucleosynthesis.plasma import ELECTRON_KELVIN, neutrino_temperature_ratio

Array = NDArray[np.float64]

NEUTRON_LIFETIME_S = 878.4  # [PDG2024]
_ELECTRON_MEV, _PROTON_MEV, _NEUTRON_MEV = 0.51099895069, 938.27208943, 939.56542194  # [CODATA2022]
_GAP = (_NEUTRON_MEV - _PROTON_MEV) / _ELECTRON_MEV  # m_n - m_p in units of the electron mass, as all energies here
_NUCLEON = 0.5 * (_NEUTRON_MEV + _PROTON_MEV) / _ELECTRON_MEV
_ALPHA = 1.0 / 137.035999177  # [CODATA2022]
_AXIAL, _MAGNETISM = 1.2723, 1.853  # g_A and f_wm of [Pitrou2018] table X
_PROTON_RADIUS = 0.841 / 197.3269804 * _ELECTRON_MEV  # in units of the electron's Compton wavelength
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def _fermi_function(beta: Array) -> Array:
    """Attraction of the electron by the proton, [Pitrou2018] Eq. (100)."""
    g = np.sqrt(1.0 - _ALPHA**2) - 1.0
    momentum = beta / np.sqrt(1.0 - beta**2)
    size = 2.0 * np.real(loggamma(1.0 + g + 1j * _ALPHA / beta)) - 2.0 * np.real(loggamma(3.0 + 2.0 * g))
    return (4.0 * (1.0 + 0.5 * g) * (2.0 * _PROTON_RADIUS * momentum) ** (2.0 * g)
            * np.exp(np.pi * _ALPHA / beta + size))  # fmt: skip


def _radiation(energy: Array, beta: Array, photon: Array) -> Array:
    """Virtual and emitted photons, [Pitrou2018] Eq. (B32)-(B36); ``photon`` is the largest energy that one can carry."""
    photon = np.maximum(photon, 1e-12)
    slow = np.arctanh(beta) / beta
    sirlin = (
        3.0 * np.log(_PROTON_MEV / _ELECTRON_MEV) - 0.75
        - 4.0 / beta * spence(1.0 - 2.0 * beta / (1.0 + beta))
        + 4.0 * (slow - 1.0) * (photon / (3.0 * energy) - 1.5 + np.log(2.0 * photon))
        + slow * (2.0 * (1.0 + beta**2) + photon**2 / (6.0 * energy**2) - 4.0 * beta * slow)
    )  # fmt: skip
    long = 1.02094 + _ALPHA / np.pi * 0.891 - 0.00043
    short = 1.02248 + 1.0 / (134.0 * 2.0 * np.pi) * (np.log(_PROTON_MEV / 1200.0) - 0.34) - 1e-4
    return (
        (1.0 + _ALPHA / (2.0 * np.pi) * (sirlin - 3.0 * np.log(_PROTON_MEV / _ELECTRON_MEV / (2.0 * _GAP))))
        * long * short
    )  # fmt: skip


def _derivatives(e: Array, t: Array, power: int) -> tuple[Array, Array, Array]:
    """e^n g(e) for a Fermi distribution g of temperature t, and its first two derivatives."""
    g = 1.0 / (np.exp(np.clip(e / t, -700.0, 700.0)) + 1.0)
    d1, d2 = -g * (1.0 - g) / t, g * (1.0 - g) * (1.0 - 2.0 * g) / t**2
    n = power
    first = n * e ** (n - 1) * g + e**n * d1
    second = n * (n - 1) * e ** max(n - 2, 0) * g + 2.0 * n * e ** (n - 1) * d1 + e**n * d2
    return e**n * g, first, second


def _recoil(e: Array, p: Array, gap: float, axial: float, t: Array, t_nu: Array) -> Array:
    """First order in the inverse mass of the nucleon, [Pitrou2018] Eq. (B23) with (119). Negative e is a positron."""
    scale = 4.0 / (1.0 + 3.0 * axial**2)
    left = scale * (0.25 * (1.0 + axial) ** 2 + _MAGNETISM * axial)
    right = scale * (0.25 * (1.0 - axial) ** 2 - _MAGNETISM * axial)
    mixed = scale * 0.25 * (axial**2 - 1.0)
    whole = left + right + mixed
    nu = e - gap
    free = 1.0 / (np.exp(np.clip(-e / t, -700.0, 700.0)) + 1.0)
    g2, g3, g4 = (_derivatives(nu, t_nu, n) for n in (2, 3, 4))
    ratio = _NEUTRON_MEV / _PROTON_MEV if gap > 0.0 else _PROTON_MEV / _NEUTRON_MEV
    m, p2 = _NUCLEON, p * p
    return free * (
        left * p2 / (m * e) * g2[0]
        - right * nu / m * g2[0]
        + (left + right) * t / m * (g2[1] * p2 / e - g3[1])
        + whole * (t / (2.0 * m) * (g4[2] + g2[2] * p2) + 1.0 / (2.0 * m) * (g4[1] + g2[1] * p2))
        - whole * 1.5 * t * (1.0 - ratio) * g2[1]
        + mixed * (-3.0 * t / m * g2[0] + p2 / (3.0 * m * e) * g3[1] + p2 * t / (3.0 * m * e) * g3[2])
    )


def _integral(gap: float, t: Array, t_nu: Array, corrected: bool) -> Array:
    """Integral over the momentum of the electron for n -> p (gap > 0) or p -> n (gap < 0)."""
    edge = np.sqrt(_GAP**2 - 1.0)  # where the neutrino carries no energy
    top = np.sqrt((_GAP + 45.0 * np.maximum(t, t_nu)) ** 2 - 1.0)
    share = np.linspace(0.0, 1.0, 9)
    below = np.broadcast_to(edge * share, (t.size, 9))
    above = edge + (top[:, None] - edge) * np.linspace(0.0, 1.0, 25) ** 2
    total = np.zeros(t.size)
    axial = _AXIAL if gap > 0.0 else -_AXIAL
    for edges in (below, above):
        half = 0.5 * np.diff(edges, axis=1)[..., None]
        p = (0.5 * (edges[:, 1:] + edges[:, :-1]))[..., None] + half * _NODES
        e = np.sqrt(p * p + 1.0)
        beta = p / e
        plasma, neutrinos = t[:, None, None], t_nu[:, None, None]
        for sign in (1.0, -1.0):  # an electron on the side of the proton, or a positron on the other side
            nu = sign * e - gap
            value = _derivatives(nu, neutrinos, 2)[0] / (np.exp(np.clip(-sign * e / plasma, -700.0, 700.0)) + 1.0)
            if corrected:
                value = value + _recoil(sign * e, p, gap, axial, plasma, neutrinos)
                value = value * _radiation(e, beta, np.abs(nu))
                if sign * gap > 0.0:
                    value = value * _fermi_function(beta)
            total += np.sum(half * _WEIGHTS * p * p * value, axis=(1, 2))
    return total


def _decay(corrected: bool) -> float:
    """The same integral for a neutron alone in the cold."""
    cold = np.array([1e-4])
    return float(_integral(_GAP, cold, cold, corrected)[0])


@source(
    "Pitrou2018",
    where="Eq. (77)-(83), (89)-(91) rates and lifetime; (99)-(106) and (B32)-(B36) radiation; (115), (119), (B23)-(B25) "
    "recoil and weak magnetism (arXiv:1801.08023 pages 16, 19, 22, 23, 47, 48)",
    status="read",
    note="the corrections at finite temperature cancel to 1e-5 in the helium fraction (table V there) and are left out",
)
def neutron_proton_rates(
    temperature_k: ArrayLike,
    neutrino_temperature_k: ArrayLike | None = None,
    *,
    lifetime_s: float = NEUTRON_LIFETIME_S,
    corrections: bool = True,
) -> tuple[Array, Array]:
    """Compute the rates at which a neutron becomes a proton and a proton a neutron.

        Gamma = (1 / (tau_n lambda_0)) integral p^2 dp [chi(E) + chi(-E)],    chi(E) = (E - Delta)^2 g_nu(E - Delta) g(-E)

    with Delta = m_n - m_p for n -> p and the opposite sign for p -> n. Energies are in units of the electron mass, g are Fermi
    distributions, and lambda_0 is the same integral at zero temperature.

    Parameters
    ----------
    temperature_k : array_like
        Temperature of the plasma [K].
    neutrino_temperature_k : array_like or None
        Temperature of the neutrinos [K]; None for neutrinos that decoupled before the pairs annihilated.
    lifetime_s : float
        Mean lifetime of the free neutron [s].
    corrections : bool
        Include the Coulomb attraction, the radiation of photons, recoil and weak magnetism.

    Returns
    -------
    to_proton, to_neutron : ndarray
        Rates per particle [1/s].

    References
    ----------
    [Pitrou2018] Eq. (77)-(83), (89)-(106), (115), (B23)-(B36).

    Validity
    --------
    Temperatures above 1e7 K. Neutrinos without a chemical potential.

    Verification
    ------------
    tests/unit/test_nucleosynthesis.py: lambda_0 = 1.63609 and 1.75767 of the paper; a neutron in the cold lives for its
    lifetime; detailed balance if all temperatures are equal; the effect of each correction on the helium.
    """
    t_k = np.asarray(temperature_k, dtype=float)
    nu_k = t_k * neutrino_temperature_ratio(t_k) if neutrino_temperature_k is None else neutrino_temperature_k
    nu_k = np.broadcast_to(np.asarray(nu_k, dtype=float), t_k.shape)
    if np.any(~(t_k >= 1e6)) or np.any(~(nu_k >= 1e6)):
        raise ValueError("the temperatures must be above 1e6 K")
    if not lifetime_s > 0.0:
        raise ValueError("the lifetime must be positive")
    t, t_nu = np.atleast_1d(t_k) / ELECTRON_KELVIN, np.atleast_1d(nu_k) / ELECTRON_KELVIN
    strength = 1.0 / (lifetime_s * _decay(corrections))
    forward = strength * _integral(_GAP, t, t_nu, corrections)
    backward = strength * _integral(-_GAP, t, t_nu, corrections)
    return forward.reshape(t_k.shape)[()], backward.reshape(t_k.shape)[()]
