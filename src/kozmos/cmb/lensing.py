"""Gravitational lensing of the microwave background by the matter in front of it.

The photons are deflected by two or three arcminutes, coherently over degrees. This smooths the acoustic peaks, moves power
to small scales and turns part of the E-mode polarization into B modes. The deflection is the gradient of a potential
whose power spectrum follows from the gravitational potentials along the line of sight; the lensed spectra are then
computed from the correlation functions on the sphere, without an expansion in the deflection angle.

Conventions. Power spectra enter and leave as plain C_l, arrays whose index is the multipole.
"""

from __future__ import annotations

from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.cmb._tools import gauss_legendre

Array = NDArray[np.float64]


class _Wigner:
    """d^l_{m m'}(x) for increasing l, by the three-term recurrence in l."""

    def __init__(self, m: int, n: int, x: Array) -> None:
        self.m, self.n, self.x = m, n, x
        self.degree = max(abs(m), abs(n))
        flips = 1  # exchanging the orders or changing both signs multiplies d by (-1)^(m - n)
        if abs(m) < abs(n):
            m, n, flips = n, m, flips + 1
        if m < 0:
            m, n, flips = -m, -n, flips + 1
        self.before = np.zeros_like(x)
        cos2, sin2 = 0.5 * (1.0 + x), 0.5 * (1.0 - x)
        sign = (-1.0) ** (flips * (m - n))
        self.now = sign * np.sqrt(comb(2 * m, m + n)) * cos2 ** (0.5 * (m + n)) * sin2 ** (0.5 * (m - n))

    def step(self) -> None:
        ell, m, n = self.degree, self.m, self.n
        if ell == 0:
            self.before, self.now = self.now, self.x * self.now
        else:
            norm = np.sqrt(float(((ell + 1) ** 2 - m * m) * ((ell + 1) ** 2 - n * n)))
            a = (ell + 1) * (2 * ell + 1) / norm
            b = (ell + 1) / ell * np.sqrt(float((ell * ell - m * m) * (ell * ell - n * n))) / norm
            self.before, self.now = self.now, a * (self.x - m * n / (ell * (ell + 1))) * self.now - b * self.before
        self.degree += 1


@source(
    "PrezeauReinecke2010",
    where="Eq. (8), the recursion in l, and Eq. (27) for l = m (arXiv:1002.1050 pages 1, 3)",
    status="read",
)
def reduced_wigner_d(l_max: int, m: int, n: int, x: ArrayLike) -> Array:
    """Compute the reduced Wigner functions d^l_{m n}(beta) with x = cos(beta), for l = 0 to l_max.

    They are the functions in which correlations of spin-weighted fields on the sphere are expanded; d^l_{00} is the
    Legendre polynomial P_l(x).

    Parameters
    ----------
    l_max : int
        Highest degree.
    m, n : int
        Orders, of either sign.
    x : float or ndarray
        cos(beta), between -1 and 1.

    Returns
    -------
    ndarray (l_max + 1, ...)
        d^l_{m n}; zero for l < max(|m|, |n|).

    References
    ----------
    [PrezeauReinecke2010] Eq. (8), (27).

    Validity
    --------
    Orders of a few units: for large orders the start underflows, which the source treats with rescaled numbers.

    Verification
    ------------
    tests/unit/test_cmb_lensing.py: closed forms for l <= 2, orthogonality, the sum over n of the squares.
    """
    arr = np.asarray(x, dtype=float)
    if np.any(np.abs(arr) > 1.0):
        raise ValueError("x must lie between -1 and 1")
    if l_max < 0:
        raise ValueError("l_max must not be negative")
    out = np.zeros((l_max + 1, *arr.shape))
    w = _Wigner(m, n, arr)
    while w.degree <= l_max:
        out[w.degree] = w.now
        w.step()
    return out


def _spectrum(values: ArrayLike, name: str) -> Array:
    arr = np.asarray(values, dtype=float)
    if arr.ndim < 1 or arr.shape[-1] < 5 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be an array of finite numbers whose last index is the multipole")
    return arr


@source(
    "ChallinorLewis2005",
    where="Eq. (35), (38)-(40) temperature, (54)-(60) polarization (arXiv:astro-ph/0502425 sections III.B, III.B.1)",
    status="read",
    note="only the difference to the unlensed correlation functions is transformed back, as in CAMB",
)
def lens_spectra(
    tt: ArrayLike,
    te: ArrayLike,
    ee: ArrayLike,
    potential: ArrayLike,
    l_max: int,
    nodes: int | None = None,
    *,
    largest_angle_rad: float = np.pi / 8.0,
) -> tuple[Array, Array, Array, Array]:
    """Compute the lensed power spectra of temperature and polarization.

    Parameters
    ----------
    tt, te, ee : ndarray (..., L)
        Unlensed C_l, of equal shape. They should reach a few hundred multipoles beyond ``l_max``. Several sets behind the
        same lenses cost little more than one: the lensed spectra are linear in the unlensed ones.
    potential : ndarray
        C_l of the lensing potential. The deflection needs it up to l of 3000 or more.
    l_max : int
        Highest multipole of the result.
    nodes : int or None
        Number of angles between 0 and pi in the quadrature. The default resolves the highest multipole of the input.
    largest_angle_rad : float
        Lensing changes the correlations of close directions. Pairs that are further apart than this angle [rad] are left
        out, with a smooth edge. The default changes TT, TE and EE by less than 2e-5 and BB by less than 3e-4 above
        multipole 30; pi keeps every pair and takes four times as long.

    Returns
    -------
    tt, te, ee, bb : ndarray (..., l_max + 1)
        Lensed C_l for l = 0 to l_max; the first two entries are zero.

    References
    ----------
    [ChallinorLewis2005] Eq. (35)-(60).

    Validity
    --------
    Gaussian lensing potential that is not correlated with the temperature, no unlensed B modes. Second order in the
    correlated part of the deflection, all orders in its variance; accurate to 0.1 % below l = 2500. BB below multipole 30
    is off by up to 2 % with the default angle.

    Verification
    ------------
    tests/unit/test_cmb_lensing.py: no deflection, conservation of the variance, the default angle against all pairs.
    tests/oracle/test_cmb_oracle.py: against CAMB with the same unlensed spectra, 3e-4.
    """
    t, c, e, p = _spectrum(tt, "tt"), _spectrum(te, "te"), _spectrum(ee, "ee"), _spectrum(potential, "potential")
    if not t.shape == c.shape == e.shape:
        raise ValueError("tt, te and ee must have the same shape")
    if p.ndim != 1:
        raise ValueError("there is one lensing potential for all spectra")
    if not 2 <= l_max < t.shape[-1]:
        raise ValueError("l_max must be at least 2 and lie inside the unlensed spectra")
    if not 0.0 < largest_angle_rad <= np.pi:
        raise ValueError("the largest angle must lie between 0 and pi")
    top = t.shape[-1] - 1
    x, w = gauss_legendre(nodes if nodes is not None else 2 * int(0.75 * (top + 600)))
    if largest_angle_rad < np.pi:
        close = x > np.cos(largest_angle_rad)
        edge = np.clip(np.arccos(x[close]) / largest_angle_rad, 0.9, 1.0) - 0.9
        x, w = x[close], w[close] * 0.5 * (1.0 + np.cos(10.0 * np.pi * edge))
    count = x.size
    same, cross = _Wigner(1, 1, x), _Wigner(1, -1, x)
    total, first, second = 0.0, np.zeros(count), np.zeros(count)
    for ell in range(1, p.size):
        f = (2 * ell + 1) / (4.0 * np.pi) * ell * (ell + 1) * p[ell]
        total += f
        first += f * same.now
        second += f * cross.now
        same.step()
        cross.step()
    variance, square = total - first, second * second

    pairs = ((0, 0), (1, -1), (2, -2), (2, 2), (3, 1), (4, 0), (3, -3), (4, -4), (2, 0), (1, 1), (3, -1), (4, -2))
    d = {pair: _Wigner(*pair, x) for pair in pairs}
    for pair in pairs[:2] + (pairs[9],):  # these start below l = 2
        while d[pair].degree < 2:
            d[pair].step()
    nothing = np.zeros(count)
    correlation = np.zeros((4, *t.shape[:-1], count))
    lift, lift_1, lift_2, lift_3 = (np.exp(q * variance) for q in (1.0, 2.0 / 3.0, 5.0 / 3.0, 2.5))
    half = np.sqrt(lift)
    for ell in range(2, top + 1):
        v = {pair: (d[pair].now if d[pair].degree == ell else nothing) for pair in pairs}
        s = ell * (ell + 1.0)
        g = (2 * ell + 1) / (4.0 * np.pi)
        x000 = np.exp(-0.25 * s * variance)
        x022 = x000 * lift
        dx000, dx022 = -0.25 * s * x000, -0.25 * (s - 4.0) * x022
        x220 = 0.25 * np.sqrt((ell + 2.0) * (ell - 1.0) * s) * x000 * half
        x121 = -0.5 * np.sqrt((ell + 2.0) * (ell - 1.0)) * x000 * lift_1
        x132 = -0.5 * np.sqrt((ell + 3.0) * (ell - 2.0)) * x000 * lift_2
        x242 = 0.25 * np.sqrt((ell + 4.0) * (ell + 3.0) * (ell - 2.0) * max(ell - 3.0, 0.0)) * x000 * lift_3
        correlation[0] += (g * t[..., ell, None]) * (
            (x000**2 - 1.0) * v[0, 0]
            + 8.0 / s * second * dx000**2 * v[1, -1]
            + square * (dx000**2 * v[0, 0] + x220**2 * v[2, -2])
        )
        correlation[1] += (g * e[..., ell, None]) * (
            (x022**2 - 1.0) * v[2, 2]
            + 2.0 * second * x132 * x121 * v[3, 1]
            + square * (dx022**2 * v[2, 2] + x242 * x220 * v[4, 0])
        )
        correlation[2] += (g * e[..., ell, None]) * (
            (x022**2 - 1.0) * v[2, -2]
            + second * (x121**2 * v[1, -1] + x132**2 * v[3, -3])
            + 0.5 * square * (2.0 * dx022**2 * v[2, -2] + x220**2 * v[0, 0] + x242**2 * v[4, -4])
        )
        correlation[3] += (g * c[..., ell, None]) * (
            (x022 * x000 - 1.0) * v[2, 0]
            + second * 2.0 * dx000 / np.sqrt(s) * (x121 * v[1, 1] + x132 * v[3, -1])
            + 0.5 * square * ((2.0 * dx022 * dx000 + x220**2) * v[2, 0] + x220 * x242 * v[4, -2])
        )
        for pair in pairs:
            if d[pair].degree == ell:
                d[pair].step()
    correlation *= 2.0 * np.pi * w
    out = np.zeros((4, *t.shape[:-1], l_max + 1))
    back = [_Wigner(0, 0, x), _Wigner(2, 2, x), _Wigner(2, -2, x), _Wigner(2, 0, x)]
    back[0].step()
    back[0].step()
    for ell in range(2, l_max + 1):
        a, plus, minus, b = (y @ q.now for q, y in zip(back, correlation, strict=True))
        out[0, ..., ell], out[1, ..., ell] = t[..., ell] + a, c[..., ell] + b
        out[2, ..., ell], out[3, ..., ell] = e[..., ell] + 0.5 * (plus + minus), 0.5 * (plus - minus)
        for q in back:
            q.step()
    return out[0], out[1], out[2], out[3]
