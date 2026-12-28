"""Linear power spectrum of matter: transfer function, normalization and the variance on a scale.

Wavenumbers are in 1 / Mpc and lengths in Mpc everywhere, without factors of h; the usual normalization scale of
8 Mpc / h therefore depends on h.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.cosmology.early_universe import CMB_TEMPERATURE

Array = NDArray[np.float64]
PowerSpectrum = Callable[[Array], ArrayLike]

_LOG_K = np.linspace(np.log(1e-6), np.log(1e4), 6001)  # 1 / Mpc


@source(
    "EisensteinHu1998",
    where="Eq. (26), (28)-(31): transfer function without acoustic oscillations (arXiv:astro-ph/9709112 pages 12-15)",
    status="read",
)
def no_wiggle_transfer(
    k: ArrayLike, omega_m_h2: float, omega_b_h2: float, temperature_k: float = CMB_TEMPERATURE
) -> Array:
    """Compute the transfer function of cold dark matter and baryons without the acoustic oscillations.

    T = L / (L + C q^2),  L = ln(2 e + 1.8 q),  C = 14.2 + 731 / (1 + 62.5 q),  q = k theta^2 / Gamma(k),
    Gamma = omega_m [alpha + (1 - alpha) / (1 + (0.43 k s)^4)],  theta = T_cmb / 2.7 K.

    Parameters
    ----------
    k : float or ndarray
        Wavenumber [1/Mpc].
    omega_m_h2, omega_b_h2 : float
        Density of all matter and of the baryons, Omega h^2.
    temperature_k : float
        Temperature of the microwave background today [K].

    Returns
    -------
    float or ndarray
        T(k), 1 for k -> 0.

    References
    ----------
    [EisensteinHu1998] Eq. (26), (28)-(31).

    Validity
    --------
    No massive neutrinos. The source gives the shape to a few per cent; the oscillations (up to about 10 % in P(k)) are
    left out on purpose.

    Verification
    ------------
    tests/unit/test_power_spectrum.py: limits. tests/oracle/test_power_spectrum_oracle.py: CAMB.
    """
    k = np.asarray(k, dtype=float)
    if not 0.0 < omega_b_h2 < omega_m_h2:
        raise ValueError("need 0 < omega_b_h2 < omega_m_h2")
    ratio = omega_b_h2 / omega_m_h2
    s = 44.5 * np.log(9.83 / omega_m_h2) / np.sqrt(1.0 + 10.0 * omega_b_h2**0.75)
    alpha = 1.0 - 0.328 * np.log(431.0 * omega_m_h2) * ratio + 0.38 * np.log(22.3 * omega_m_h2) * ratio**2
    gamma = omega_m_h2 * (alpha + (1.0 - alpha) / (1.0 + (0.43 * k * s) ** 4))
    q = k * (temperature_k / 2.7) ** 2 / gamma
    logarithm = np.log(2.0 * np.e + 1.8 * q)
    return (logarithm / (logarithm + (14.2 + 731.0 / (1.0 + 62.5 * q)) * q**2))[()]


@source(
    "Schaefer2009",
    where="text after Eq. (9): W(x) = 3 j_1(x) / x (arXiv:0808.0203 page 2)",
    status="read",
    note="the series is used for small x",
)
def top_hat_window(x: ArrayLike) -> Array:
    """Compute the Fourier transform of a sphere: W(x) = 3 (sin x - x cos x) / x^3, x = k R.

    Parameters
    ----------
    x : float or ndarray
        Wavenumber times radius.

    Returns
    -------
    float or ndarray
        W, 1 for x = 0.

    References
    ----------
    [Schaefer2009] text after Eq. (9).

    Validity
    --------
    Any x.

    Verification
    ------------
    tests/unit/test_power_spectrum.py
    """
    arr = np.asarray(x, dtype=float)
    small = np.abs(arr) < 0.05
    safe = np.where(small, 1.0, arr)
    closed = 3.0 * (np.sin(safe) - safe * np.cos(safe)) / safe**3
    return np.where(small, 1.0 - arr**2 / 10.0 + arr**4 / 280.0 - arr**6 / 15120.0, closed)[()]


@source(
    "Schaefer2009",
    where="Eq. (9): sigma_R^2 = (1 / 2 pi^2) integral dk k^2 P(k) W^2(k R) (arXiv:0808.0203 page 2)",
    status="read",
)
def top_hat_sigma(radius_mpc: ArrayLike, power: PowerSpectrum) -> Array:
    """Compute the standard deviation of the density averaged over a sphere.

    sigma_R^2 = (1 / 2 pi^2) integral dk k^2 P(k) W^2(k R).

    Parameters
    ----------
    radius_mpc : float or ndarray
        Radius of the sphere [Mpc].
    power : callable
        ``power(k) -> P(k)`` with k in 1/Mpc and P in Mpc^3.

    Returns
    -------
    float or ndarray
        sigma_R, dimensionless.

    References
    ----------
    [Schaefer2009] Eq. (9).

    Validity
    --------
    P(k) must fall faster than k^1 for large k. Integrated over 1e-6 < k < 1e4 1/Mpc.

    Verification
    ------------
    tests/unit/test_power_spectrum.py: a power law with a known integral.
    """
    r = np.asarray(radius_mpc, dtype=float)
    k = np.exp(_LOG_K)
    weight = k**3 * np.asarray(power(k), dtype=float) / (2.0 * np.pi**2)
    values = [np.sqrt(np.trapezoid(weight * top_hat_window(k * x) ** 2, _LOG_K)) for x in r.ravel()]
    return np.array(values).reshape(r.shape)[()]


@source(
    "Schaefer2009",
    where="Eq. (7) and the text before Eq. (9): P(k) ~ k^n T^2(k), normalized to sigma_8 (arXiv:0808.0203 page 2)",
    status="read",
    note="with the transfer function of [EisensteinHu1998] in place of the one of the source",
)
def linear_power(
    omega_m: float, hubble_h: float, omega_b_h2: float, spectral_index: float, sigma8: float
) -> PowerSpectrum:
    """Build the linear power spectrum today: P(k) = A k^n T^2(k), with A from the variance in 8 Mpc / h spheres.

    Parameters
    ----------
    omega_m : float
        Matter density parameter.
    hubble_h : float
        H0 / (100 km/s/Mpc).
    omega_b_h2 : float
        Baryon density Omega_b h^2.
    spectral_index : float
        n; 1 is scale invariant.
    sigma8 : float
        Standard deviation of the density in spheres of 8 Mpc / h.

    Returns
    -------
    callable
        ``power(k)`` with k in 1/Mpc and P in Mpc^3.

    References
    ----------
    [Schaefer2009] Eq. (7), (9). [EisensteinHu1998] Eq. (26)-(31).

    Validity
    --------
    Linear theory, no acoustic oscillations, no massive neutrinos.

    Verification
    ------------
    tests/oracle/test_power_spectrum_oracle.py: CAMB.
    """
    omega_m_h2 = omega_m * hubble_h**2

    def shape(k: Array) -> Array:
        return np.asarray(k, dtype=float) ** spectral_index * no_wiggle_transfer(k, omega_m_h2, omega_b_h2) ** 2

    amplitude = (sigma8 / float(top_hat_sigma(8.0 / hubble_h, shape))) ** 2
    return lambda k: amplitude * shape(k)
