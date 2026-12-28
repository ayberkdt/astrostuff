"""Scatter of a quantity from object to object, apart from the errors with which it was measured."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from kozmos._sources import source


@dataclass(frozen=True, slots=True)
class IntrinsicScatter:
    """Mean and scatter of a population.

    Attributes
    ----------
    mean, error_of_mean : float
        Weighted mean and its standard error.
    scatter, error_of_scatter : float
        Standard deviation from object to object. It is zero if the errors alone explain all differences; its error is then
        infinite, because only an upper limit exists.
    """

    mean: float
    scatter: float
    error_of_mean: float
    error_of_scatter: float


@source(
    "Maccio2007",
    where="Eq. (6), (7): weights 1 / (sigma_int^2 + sigma_i^2), iterated together with the scatter (arXiv:astro-ph/0608157 page 5)",
    status="read",
    note="the standard errors are those of a normal distribution (inverse Fisher information), an addition of this project",
)
def intrinsic_scatter(values: ArrayLike, errors: ArrayLike) -> IntrinsicScatter:
    """Estimate how much a quantity varies from object to object when every value has its own error.

    s^2 = sum w_i ((y_i - m)^2 - e_i^2) / sum w_i with m = sum w_i y_i / sum w_i and w_i = 1 / (s^2 + e_i^2)

    Parameters
    ----------
    values : array_like, shape (n,)
        Measured values, at least two. For a quantity with a lognormal distribution pass the logarithms.
    errors : array_like, shape (n,)
        Standard errors of the values, in the same unit.

    Returns
    -------
    IntrinsicScatter

    Raises
    ------
    ValueError
        If the arrays do not fit together, or an error is negative or not finite.

    References
    ----------
    [Maccio2007] Eq. (6), (7).

    Validity
    --------
    Independent errors with a normal distribution that do not depend on the true value. The plain standard deviation of the
    values is larger than the intrinsic scatter, by the errors added in quadrature.

    Verification
    ------------
    tests/unit/test_scatter.py: random samples with a known scatter.
    """
    y, e = np.asarray(values, dtype=float), np.asarray(errors, dtype=float)
    if y.ndim != 1 or y.shape != e.shape or y.size < 2:
        raise ValueError("values and errors must be one-dimensional, of the same length and at least two")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(e)) and np.all(e >= 0.0)):
        raise ValueError("values must be finite, and errors finite and not negative")
    variance, mean = float(np.var(y)), float(np.mean(y))
    for _ in range(10_000):
        total = variance + e**2
        if not np.all(total > 0.0):
            break  # equal values without errors
        w = 1.0 / total
        mean = float(np.sum(w * y) / np.sum(w))
        new = max(0.0, float(np.sum(w * ((y - mean) ** 2 - e**2)) / np.sum(w)))
        if abs(new - variance) <= 1e-14 * (new + variance):
            variance = new
            break
        variance = new
    total = variance + e**2
    if not np.all(total > 0.0):
        return IntrinsicScatter(mean, float(np.sqrt(variance)), 0.0, float("inf"))
    information = np.sum(1.0 / total**2)
    scatter = float(np.sqrt(variance))
    error = 1.0 / (scatter * np.sqrt(2.0 * information)) if scatter > 0.0 else np.inf
    return IntrinsicScatter(mean, scatter, float(np.sqrt(1.0 / np.sum(1.0 / total))), float(error))
