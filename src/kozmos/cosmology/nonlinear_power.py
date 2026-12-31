"""Power spectrum of matter where gravity has made it lumpy: the fitting formula "halofit".

Linear theory fails for structures smaller than about 60 Mpc today. Halofit adds two effects that were measured in N-body
simulations: the linear spectrum saturates, and haloes add a term of their own. Its only inputs are the linear spectrum
and the share of matter at the same time, so it works for any universe whose structure grew from Gaussian fluctuations.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source

Array = NDArray[np.float64]


def _smoothed(dimensionless: Array, ln_k: Array, ln_r: Array) -> tuple[Array, Array, Array]:
    """Integrals of Delta^2 y^(2n) exp(-y^2) over ln k with y = k R, for n = 0, 1, 2 and one R for every row."""
    y2 = np.exp(2.0 * (ln_k + ln_r[..., None]))
    weight = dimensionless * np.exp(-np.minimum(y2, 700.0))
    first, second, third = (np.trapezoid(weight * y2**n, ln_k, axis=-1) for n in range(3))
    return first, second, third


@source(
    "Takahashi2012",
    where="appendix, Eq. (A1)-(A14) (arXiv:1208.2701 page 10)",
    status="read",
    note="the derivatives in Eq. (A5) are written as integrals: d sigma^2 / d ln R = -2 int Delta^2 y^2 exp(-y^2) dln k",
)
def nonlinear_power(
    wavenumber: ArrayLike, linear_power: ArrayLike, omega_matter: ArrayLike, dark_energy_term: ArrayLike = 0.0
) -> Array:
    """Turn a linear power spectrum of matter into the nonlinear one with the halofit formula of Takahashi et al.

    Parameters
    ----------
    wavenumber : ndarray (n,)
        k [1/Mpc], increasing; it should reach some ten times the wavenumber where matter becomes lumpy (0.2 / Mpc today,
        3 / Mpc at redshift 3).
    linear_power : ndarray (..., n)
        P(k) [Mpc^3]; one row for every time.
    omega_matter : float or ndarray (...)
        Share of matter in the energy at that time.
    dark_energy_term : float or ndarray (...)
        (1 + w) times the share of the dark energy at that time; 0 for a cosmological constant.

    Returns
    -------
    ndarray (..., n)
        Nonlinear P(k) [Mpc^3].

    References
    ----------
    [Takahashi2012] Eq. (A1)-(A14).

    Validity
    --------
    The source gives 5 % for k < 1.5 / Mpc and 10 % for k < 45 / Mpc between redshifts 0 and 10, for the matter alone:
    gas that is blown out of galaxies is not in the simulations. Where the grid does not resolve the scale of the
    nonlinearity, which at high redshift lies at very small scales, the linear spectrum is returned.

    Verification
    ------------
    tests/oracle/test_nonlinear_power_oracle.py: against the same formula in CAMB. tests/unit/test_nonlinear_power.py:
    long waves stay linear; power laws have the slope and curvature that Eq. (A5) defines.
    """
    k, linear = np.asarray(wavenumber, dtype=float), np.asarray(linear_power, dtype=float)
    if k.ndim != 1 or k.size < 16 or not (np.all(k > 0.0) and np.all(np.diff(k) > 0.0)) or linear.shape[-1:] != k.shape:
        raise ValueError(
            "the wavenumbers must be positive and increasing, and the last axis of the spectrum must match them"
        )
    if np.any(~(linear > 0.0)):
        raise ValueError("the power must be positive")
    shape = linear.shape[:-1]
    share, dark = (
        np.broadcast_to(np.asarray(v, dtype=float), shape)[..., None] for v in (omega_matter, dark_energy_term)
    )
    if np.any(~(share > 0.0)):
        raise ValueError("omega_matter must be positive")
    ln_k, delta = np.log(k), linear * k**3 / (2.0 * np.pi**2)
    low, high = np.full(shape, np.log(2.0 / k[-1])), np.full(shape, np.log(1.0 / k[0]))
    lumpy = _smoothed(delta, ln_k, low)[0] > 1.0
    for _ in range(45):
        middle = 0.5 * (low + high)
        above = _smoothed(delta, ln_k, middle)[0] > 1.0
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    variance, first, second = (v[..., None] for v in _smoothed(delta, ln_k, low))
    n = 2.0 * first / variance - 3.0
    c = 4.0 * ((first - second) / variance + (first / variance) ** 2)
    y = k * np.exp(low)[..., None]
    a = 10.0 ** (1.5222 + 2.8553 * n + 2.3706 * n**2 + 0.9903 * n**3 + 0.2250 * n**4 - 0.6038 * c + 0.1749 * dark)
    b = 10.0 ** (-0.5642 + 0.5864 * n + 0.5716 * n**2 - 1.5474 * c + 0.2279 * dark)
    core = 10.0 ** (0.3698 + 2.0404 * n + 0.8161 * n**2 + 0.5869 * c)
    gamma = 0.1971 - 0.0843 * n + 0.8460 * c
    alpha = np.abs(6.0835 + 1.3373 * n - 0.1959 * n**2 - 5.5274 * c)
    beta = 2.0379 - 0.7354 * n + 0.3157 * n**2 + 1.2490 * n**3 + 0.3980 * n**4 - 0.1682 * c
    nu = 10.0 ** (5.2105 + 3.6902 * n)
    f1, f2, f3 = share**-0.0307, share**-0.0585, share**0.0743
    pairs = delta * (1.0 + delta) ** beta / (1.0 + alpha * delta) * np.exp(-0.25 * y - 0.125 * y * y)
    halo = a * y ** (3.0 * f1) / (1.0 + b * y**f2 + (core * f3 * y) ** (3.0 - gamma)) / (1.0 + nu / (y * y))
    return np.asarray(np.where(lumpy[..., None], (pairs + halo) / delta * linear, linear))
