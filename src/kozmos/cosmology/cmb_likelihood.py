"""Likelihood of binned power spectra of the cosmic microwave background, with Gaussian errors.

Above multipole 30 the likelihood of the Planck spectra is Gaussian in the binned C_l, and the foregrounds and the
instrument can be marginalized once and for all: what remains are 613 numbers with their covariance matrix ("plik-lite")
and one calibration. This module holds the arithmetic; ``kozmos.archives.planck_lite`` reads the data. The theoretical
spectra are an input: this library has no solver for them, and the distance prior of
``early_universe.cmb_prior_chi2`` is what it offers without one.

Conventions. Spectra enter as D_l = l (l + 1) C_l / (2 pi) in microkelvin squared, as arrays whose index is the
multipole (the first two entries, l = 0 and 1, are not used). The bandpowers are averages of C_l.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cholesky, solve_triangular

from kozmos._sources import source

Array = NDArray[np.float64]

SPECTRA = ("TT", "TE", "EE")


@dataclass(frozen=True, slots=True)
class Bandpowers:
    """Measured averages of C_l over bins in l.

    Attributes
    ----------
    spectrum : tuple of str
        "TT", "TE" or "EE" for every bin.
    first, last : ndarray of int
        Lowest and highest multipole of every bin, both included.
    value : ndarray
        Mean C_l in microkelvin squared.
    whitening : ndarray (N, N)
        W with W^T W = C^-1, so that W (value - theory) has unit covariance.
    """

    spectrum: tuple[str, ...]
    first: NDArray[np.int64]
    last: NDArray[np.int64]
    value: Array
    whitening: Array

    def __len__(self) -> int:
        return len(self.spectrum)


@source(
    "PrinceDunkley2019",
    where="Eq. (1): -2 ln L = (C_th - C_data)^T Q^-1 (C_th - C_data) for the binned spectra (arXiv:1909.05869 page 2)",
    status="read",
    note="the factorization of the covariance matrix is linear algebra",
)
def bandpowers(
    spectrum: tuple[str, ...], first: ArrayLike, last: ArrayLike, value: ArrayLike, covariance: ArrayLike
) -> Bandpowers:
    """Prepare binned spectra for a likelihood: check the bins and factorize the covariance matrix.

    Parameters
    ----------
    spectrum : tuple of str
        "TT", "TE" or "EE" for every bin.
    first, last : array_like of int
        Lowest and highest multipole of every bin, both included.
    value : array_like
        Mean C_l of every bin, in microkelvin squared.
    covariance : ndarray (N, N)
        Covariance matrix of ``value``.

    Returns
    -------
    Bandpowers

    Raises
    ------
    ValueError
        If the lengths do not match, a bin is empty, or the matrix is not symmetric with positive variances.
    numpy.linalg.LinAlgError
        If the matrix is not positive definite.

    References
    ----------
    [PrinceDunkley2019] Eq. (1).

    Validity
    --------
    Gaussian errors: multipoles from about 30, or wide bins below.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py
    """
    low, high = np.asarray(first, dtype=np.int64), np.asarray(last, dtype=np.int64)
    values, matrix = np.asarray(value, dtype=float), np.asarray(covariance, dtype=float)
    n = len(spectrum)
    if low.shape != (n,) or high.shape != (n,) or values.shape != (n,) or matrix.shape != (n, n):
        raise ValueError("spectrum, first, last, value and covariance do not have matching lengths")
    if not set(spectrum) <= set(SPECTRA):
        raise ValueError(f"spectrum must name one of {SPECTRA} for every bin")
    if np.any(low < 2) or np.any(high < low):
        raise ValueError("every bin must satisfy 2 <= first <= last")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=0.0):
        raise ValueError("the covariance matrix is not symmetric")
    # the variances span many orders of magnitude: factorize the correlation matrix
    if np.any(np.diag(matrix) <= 0.0):
        raise ValueError("the variances must be positive")
    sigma = np.sqrt(np.diag(matrix))
    lower = cholesky(matrix / np.outer(sigma, sigma), lower=True)
    return Bandpowers(tuple(spectrum), low, high, values, solve_triangular(lower, np.diag(1.0 / sigma), lower=True))


@source(
    "PrinceDunkley2019",
    where="Eq. (4), Eq. (5): C_b = sum_l w_l C_l with w_l = l (l + 1) / sum_l l (l + 1) (arXiv:1909.05869 page 3)",
    status="read",
    note="with D_l = l (l + 1) C_l / (2 pi) this is 2 pi sum_l D_l / sum_l l (l + 1)",
)
def bin_spectrum(d_l: ArrayLike, first: ArrayLike, last: ArrayLike) -> Array:
    """Average a spectrum over bins: C_b = 2 pi sum_l D_l / sum_l l (l + 1), with l from ``first`` to ``last``.

    Parameters
    ----------
    d_l : ndarray
        D_l = l (l + 1) C_l / (2 pi); the index is the multipole, starting at 0.
    first, last : array_like of int
        Lowest and highest multipole of every bin, both included.

    Returns
    -------
    ndarray
        Mean C_l of every bin, in the unit of ``d_l``.

    Raises
    ------
    ValueError
        If the spectrum ends below the last bin.

    References
    ----------
    [PrinceDunkley2019] Eq. (4), (5).

    Validity
    --------
    Exact; D_l is averaged with equal weights, which suits spectra on which D_l varies slowly inside a bin.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: the weights distributed with the Planck data (with the network).
    """
    values = np.asarray(d_l, dtype=float)
    low, high = np.asarray(first, dtype=np.int64), np.asarray(last, dtype=np.int64)
    if values.ndim != 1 or (high.size and int(high.max()) >= values.size):
        raise ValueError(f"the spectrum must reach multipole {int(high.max()) if high.size else 0}")
    total = np.concatenate([[0.0], np.cumsum(values)])
    # sum of l (l + 1) up to L is L (L + 1) (L + 2) / 3
    norm = (high * (high + 1.0) * (high + 2.0) - (low - 1.0) * low * (low + 1.0)) / 3.0
    return 2.0 * np.pi * (total[high + 1] - total[low]) / norm


@source(
    "PrinceDunkley2019",
    where="Eq. (1) (arXiv:1909.05869 page 2); the code of the paper (planck_lite_py.py, commit 2c0d0f6) divides the theory by "
    "the square of the calibration",
    status="read",
)
def bandpower_residuals(
    data: Bandpowers, tt: ArrayLike, te: ArrayLike | None = None, ee: ArrayLike | None = None, calibration: float = 1.0
) -> Array:
    """Compute W (data - theory / A^2), a vector whose squared length is the chi-square.

    As a vector it can be handed to a least-squares routine together with other data.

    Parameters
    ----------
    data : Bandpowers
        Measured bandpowers.
    tt, te, ee : ndarray
        Theoretical D_l = l (l + 1) C_l / (2 pi) in microkelvin squared, lensed; the index is the multipole, starting at
        0. ``te`` and ``ee`` may be omitted if the data do not contain them.
    calibration : float, optional
        Calibration A of the map; the Planck collaboration uses the prior 1 +- 0.0025.

    Returns
    -------
    ndarray
        Whitened residuals, dimensionless.

    Raises
    ------
    ValueError
        If a spectrum that the data contain is missing or too short.

    References
    ----------
    [PrinceDunkley2019] Eq. (1).

    Validity
    --------
    As ``bandpowers``.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: synthetic data; with the network, the log-likelihoods that the source's code quotes for
    the likelihood code of Planck, -291.33481235418 (all spectra) and -101.58123068723 (temperature).
    """
    if not calibration > 0.0:
        raise ValueError("calibration must be positive")
    theory = np.empty(len(data))
    names = np.array(data.spectrum)
    for name, given in zip(SPECTRA, (tt, te, ee), strict=True):
        chosen = names == name
        if not np.any(chosen):
            continue
        if given is None:
            raise ValueError(f"the data contain {name} bandpowers but no {name} spectrum was given")
        theory[chosen] = bin_spectrum(given, data.first[chosen], data.last[chosen])
    return data.whitening @ (data.value - theory / calibration**2)
