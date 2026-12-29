"""The two classical ways to turn indirect measurements into one picture of an unknown function.

``tikhonov`` returns the smoothest function that is compatible with the data. ``backus_gilbert`` returns averages of the
true function over windows that are as narrow as the kernels and the noise allow, and says what the windows are. Both are
linear in the data. Neither says how different another function may be that fits as well; that is the task of
``strict_range`` in ``kozmos.inversion.strict_limits``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from kozmos._sources import source
from kozmos.inversion.strict_limits import LinearData

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SmoothSolution:
    """A linear estimate of a function from indirect data.

    Attributes
    ----------
    values : ndarray (P,)
        The estimates.
    covariance : ndarray (P, P)
        Their covariance matrix from the noise alone; it does not contain the bias by smoothing.
    windows : ndarray (P, M)
        ``values`` is, apart from noise, ``windows @ f`` for the true function f on the grid.
    strength : float
        The regularization parameter that was used.
    chi2 : float
        Chi-square of the solution (nan for Backus-Gilbert, which makes no function that could be compared with data).
    """

    values: Array
    covariance: Array
    windows: Array
    strength: float
    chi2: float


@source(
    "Hansen2008",
    where="Eq. (2.6): x = argmin |A x - b|^2 + lambda^2 |L x|^2 (page 12 of the manual); Eq. (2.41): the smallest |L x| "
    "with |A x - b| <= delta (page 25)",
    status="read",
    note="data and kernel are whitened first; L is the difference of the given order divided by the spacing",
)
def tikhonov(data: LinearData, order: int = 2, strength: float | None = None) -> SmoothSolution:
    """Estimate a function by least squares with a penalty on its roughness.

    f = argmin chi2(f) + strength^2 integral (d^order f / dt^order)^2 dt

    Parameters
    ----------
    data : LinearData
        From ``linear_data``.
    order : int
        0 penalizes the function itself, 1 its slope, 2 its curvature.
    strength : float or None
        The regularization parameter. None chooses it such that chi-square equals the number of data, the discrepancy
        principle: the smoothest function that is still a good fit.

    Returns
    -------
    SmoothSolution
        ``windows`` is the resolution matrix.

    References
    ----------
    [Hansen2008] Eq. (2.6), (2.41).

    Validity
    --------
    The errors are those of the noise; where the data say little the solution is the penalty's choice.

    Verification
    ------------
    tests/unit/test_inversion.py: a smooth function from noiseless data, the normal equations, the target of chi-square.
    """
    m = data.grid.size
    if order not in (0, 1, 2) or m <= order + 1:
        raise ValueError("the order must be 0, 1 or 2 and the grid longer than that")
    edges = np.concatenate([[data.grid[0]], 0.5 * (data.grid[1:] + data.grid[:-1]), [data.grid[-1]]])
    rough = np.eye(m) * np.sqrt(np.diff(edges))[:, None]
    if order:
        rough = np.zeros((m - order, m))
        for i in range(m - order):
            t = data.grid[i : i + order + 1] - data.grid[i]
            # coefficients of the derivative of the polynomial through order + 1 points
            c = np.linalg.solve(np.vander(t, increasing=True).T, np.eye(order + 1)[order]) * (
                1.0 if order == 1 else 2.0
            )
            rough[i, i : i + order + 1] = c * np.sqrt((data.grid[i + order] - data.grid[i]) / order)
    a, y = data.whitened(data.kernel), data.whitened(data.values)
    normal, penalty = a.T @ a, rough.T @ rough
    scale = float(np.trace(normal) / max(np.trace(penalty), 1e-300))

    def solve(log_s2: float) -> tuple[Array, float]:
        inverse = np.linalg.pinv(normal + scale * np.exp(log_s2) * penalty, rcond=1e-15, hermitian=True) @ a.T
        rest = a @ (inverse @ y) - y
        return inverse, float(rest @ rest)

    if strength is None:
        low, high = -34.0, 34.0
        if solve(low)[1] >= y.size:
            log_s2 = low  # not even an unpenalized function fits to chi2 = N
        elif solve(high)[1] <= y.size:
            log_s2 = high  # a function without any roughness fits
        else:
            log_s2 = brentq(lambda s: solve(s)[1] - y.size, low, high, xtol=1e-8)
    else:
        if not strength > 0.0:
            raise ValueError("the strength must be positive")
        log_s2 = float(np.log(strength**2 / scale))
    inverse, chi2 = solve(log_s2)
    return SmoothSolution(inverse @ y, inverse @ inverse.T, inverse @ a, float(np.sqrt(scale * np.exp(log_s2))), chi2)


@source(
    "HansenLupo2019",
    where="Eq. (11)-(17), (19), (21)-(23): the method of Backus and Gilbert, g = W^-1 R / (R^T W^-1 R) with "
    "W = (1 - lambda) A + lambda Cov (arXiv:1903.06476 pages 3, 4)",
    status="read",
    note="here W = A + strength^2 Cov (R^T Cov^-1 R), so that both terms are free of units",
)
def backus_gilbert(data: LinearData, points: ArrayLike, strength: float = 0.05) -> SmoothSolution:
    """Estimate local averages of a function, with the narrowest windows that the data allow.

    The estimate at t0 is g . y, the average of f with the window A(t) = sum_i g_i K_i(t). For a window of unit area the
    numbers g minimize the spread, integral (t - t0)^2 A(t)^2 dt over the length of the grid, plus strength^2 times the
    variance of the estimate over the smallest variance that any window has.

    Parameters
    ----------
    data : LinearData
        From ``linear_data``.
    points : float or ndarray (P,)
        The places t0.
    strength : float
        Weight of the noise against the resolution, usually between 0.01 and 1: larger values give wider windows and
        smaller errors.

    Returns
    -------
    SmoothSolution
        ``windows[p, j]`` is the average weight of cell j; every row sums to 1.

    References
    ----------
    [HansenLupo2019] Eq. (11)-(23).

    Validity
    --------
    Windows can have negative parts. Look at them before you read a value as "the function at t0".

    Verification
    ------------
    tests/unit/test_inversion.py: unit area, centred windows, exact averages of noiseless data, the variance.
    """
    where = np.atleast_1d(np.asarray(points, dtype=float))
    if not strength > 0.0:
        raise ValueError("the strength must be positive")
    edges = np.concatenate([[data.grid[0]], 0.5 * (data.grid[1:] + data.grid[:-1]), [data.grid[-1]]])
    width = np.diff(edges)
    area = data.kernel.sum(axis=1)
    white = data.whitened(area)
    noise = data.factor @ data.factor.T * strength**2 * float(white @ white)
    weights = np.empty((where.size, data.values.size))
    span = float(data.grid[-1] - data.grid[0])
    for i, t0 in enumerate(where):
        spread = (data.kernel * ((data.grid - t0) ** 2 / width / span)) @ data.kernel.T
        g = np.linalg.solve(spread + noise, area)
        weights[i] = g / (area @ g)
    left = weights @ data.factor
    return SmoothSolution(weights @ data.values, left @ left.T, weights @ data.kernel, float(strength), float("nan"))
