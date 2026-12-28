"""Measurements of the growth of structure as a test of any expansion history.

Galaxy surveys measure the product f sigma_8 from the distortion of the clustering by peculiar velocities. In linear theory
f(z) sigma_8(z) = sigma_8 f(z) D(z): for a given expansion history it is linear in the amplitude sigma_8 today, which can
be fitted in closed form like the acoustic scale and the supernova magnitude in ``distance_likelihood``. The data are read by
``kozmos.archives.growth_data``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cholesky, solve_triangular

from kozmos._sources import source
from kozmos.cosmology.distance_likelihood import LinearFit, _linear_fit
from kozmos.cosmology.history import EFunction, linear_growth

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GrowthData:
    """Measurements of f(z) sigma_8(z).

    Attributes
    ----------
    z : ndarray
        Effective redshifts.
    f_sigma8 : ndarray
        Measured products.
    covariance : ndarray (N, N)
    """

    z: Array
    f_sigma8: Array
    covariance: Array

    def __post_init__(self) -> None:
        n = self.z.size
        if self.z.shape != (n,) or self.f_sigma8.shape != (n,) or self.covariance.shape != (n, n):
            raise ValueError("z, f_sigma8 and covariance do not have matching lengths")

    def __len__(self) -> int:
        return int(self.z.size)


@source(
    "Alam2021",
    where="Table III, rows f sigma_8 (arXiv:2007.08991 page 13)",
    status="read",
    note="the correlation of f sigma_8 with the distances measured from the same galaxies is dropped",
)
def growth_residuals(data: GrowthData, f_sigma8: ArrayLike) -> Array:
    """Compute the whitened differences between measured and predicted f sigma_8.

    Parameters
    ----------
    data : GrowthData
        Measurements.
    f_sigma8 : ndarray
        Prediction at ``data.z``.

    Returns
    -------
    ndarray
        Vector whose squared length is the chi-square, dimensionless.

    References
    ----------
    [Alam2021] Table III.

    Validity
    --------
    Gaussian errors. The measurements assume a fiducial cosmology for the distances; the comparison is meant for models whose
    distances are close to it.

    Verification
    ------------
    tests/unit/test_growth_likelihood.py
    """
    prediction = np.asarray(f_sigma8, dtype=float)
    if prediction.shape != data.z.shape:
        raise ValueError("one prediction for every redshift is needed")
    return solve_triangular(cholesky(data.covariance, lower=True), data.f_sigma8 - prediction, lower=True)


@source(
    "Alam2021",
    where="Section V.B.1: sigma_8 from the growth measurements alone in a flat LCDM model (arXiv:2007.08991 page 24)",
    status="read",
    note="the best amplitude in closed form is a weighted linear regression (this project)",
)
def growth_fit(data: GrowthData, e_function: EFunction, omega_m: float) -> LinearFit:
    """Fit sigma_8 today and compute the chi-square: f sigma_8(z) = sigma_8 f(z) D(z).

    Parameters
    ----------
    data : GrowthData
        Measurements.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.
    omega_m : float
        Matter density parameter today.

    Returns
    -------
    LinearFit
        chi-square, sigma_8 and its standard deviation for this expansion history.

    References
    ----------
    [Alam2021] Section V.B.1.

    Validity
    --------
    As ``history.linear_growth`` and ``growth_residuals``.

    Verification
    ------------
    tests/unit/test_growth_likelihood.py: recovery from synthetic data; with the measurements of the source and a flat prior
    on Omega_m, sigma_8 = 0.85 (+0.08, -0.06), where the source finds 0.836 (+0.053, -0.062) with other priors.
    """
    lower = cholesky(data.covariance, lower=True)
    growth = linear_growth(data.z, e_function, omega_m)
    template = solve_triangular(lower, growth.factor * growth.rate, lower=True)
    return _linear_fit(solve_triangular(lower, data.f_sigma8, lower=True), template, np.zeros(len(data)))
