"""Likelihood of binned power spectra of the cosmic microwave background, with Gaussian errors.

Above multipole 30 the likelihood of the Planck spectra is Gaussian in the binned C_l, and the foregrounds and the
instrument can be marginalized once and for all: what remains are 613 numbers with their covariance matrix ("plik-lite")
and one calibration. The telescopes on the ground publish the same kind of table, with a window function for every
bandpower and a second calibration for the polarization. The map of the lenses gives a few more numbers, the bandpowers of
the lensing convergence. This module holds the arithmetic; ``kozmos.archives.planck_lite`` and
``kozmos.archives.ground_cmb`` read the data. The theoretical spectra are an input: ``kozmos.cmb.cmb_spectra`` computes
them, and any other solver will do.

Conventions. Spectra enter as D_l = l (l + 1) C_l / (2 pi) in microkelvin squared, as arrays whose index is the
multipole (the first two entries, l = 0 and 1, are not used). The bandpowers of Planck are averages of C_l, those with
windows are averages of D_l.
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
    return Bandpowers(tuple(spectrum), low, high, values, _whitening(matrix))


def _whitening(matrix: Array) -> Array:
    """W with W^T W = C^-1; the variances span many orders of magnitude, so the correlation matrix is factorized."""
    if np.any(np.diag(matrix) <= 0.0):
        raise ValueError("the variances must be positive")
    sigma = np.sqrt(np.diag(matrix))
    lower = cholesky(matrix / np.outer(sigma, sigma), lower=True)
    return np.asarray(solve_triangular(lower, np.diag(1.0 / sigma), lower=True))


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


@dataclass(frozen=True, slots=True)
class WindowedBandpowers:
    """Measured averages of D_l = l (l + 1) C_l / (2 pi), each with its window function.

    Attributes
    ----------
    spectrum : tuple of str
        "TT", "TE" or "EE" for every bandpower.
    window : ndarray (N, L + 1)
        Weight of D_l in every bandpower; the column is the multipole.
    value : ndarray (N,)
        Bandpowers in microkelvin squared.
    covariance : ndarray (N, N)
        Their covariance matrix.
    whitening : ndarray (N, N)
        W with W^T W = C^-1.
    aberration : float
        beta <cos theta>: our velocity in units of that of light times the mean cosine of the angle between it and the field.
    calibration_error : float
        Standard deviation of the prior on the calibration, whose mean is 1.
    """

    spectrum: tuple[str, ...]
    window: Array
    value: Array
    covariance: Array
    whitening: Array
    aberration: float = 0.0
    calibration_error: float = float("inf")

    def __len__(self) -> int:
        return len(self.spectrum)

    @property
    def multipole(self) -> Array:
        """Mean multipole of every window."""
        return np.asarray(self.window @ np.arange(self.window.shape[1]) / self.window.sum(axis=1))

    def select(self, **limits: tuple[float, float]) -> WindowedBandpowers:
        """Keep the bandpowers whose mean multipole lies between limits, for example ``select(TT=(600, 3000))``.

        A spectrum that is not named is left out. The errors of the rest are those that hold for any value of what was
        left out.
        """
        if not limits or not set(limits) <= set(SPECTRA):
            raise ValueError(f"name limits for some of {SPECTRA}")
        keep = np.zeros(len(self), dtype=bool)
        middle, names = self.multipole, np.array(self.spectrum)
        for name, (low, high) in limits.items():
            keep |= (names == name) & (middle >= low) & (middle <= high)
        if not np.any(keep):
            raise ValueError("no bandpower lies between these limits")
        return windowed_bandpowers(
            tuple(str(x) for x in names[keep]),
            self.window[keep],
            self.value[keep],
            self.covariance[np.ix_(keep, keep)],
            self.aberration,
            self.calibration_error,
        )


@source(
    "Louis2025",
    where="section 6.2, Eq. (33): -2 ln L = (D_th - D_data) Sigma^-1 (D_th - D_data) for the bandpowers of the microwave "
    "background without foregrounds (arXiv:2503.14452 page 26)",
    status="read",
    note="the factorization of the covariance matrix is linear algebra",
)
def windowed_bandpowers(
    spectrum: tuple[str, ...],
    window: ArrayLike,
    value: ArrayLike,
    covariance: ArrayLike,
    aberration: float = 0.0,
    calibration_error: float = float("inf"),
) -> WindowedBandpowers:
    """Prepare bandpowers with window functions for a likelihood.

    Parameters
    ----------
    spectrum : tuple of str
        "TT", "TE" or "EE" for every bandpower.
    window : ndarray (N, L + 1)
        Weight of D_l in every bandpower; the column is the multipole, starting at 0.
    value : array_like (N,)
        Bandpowers in microkelvin squared.
    covariance : ndarray (N, N)
        Covariance matrix of ``value``.
    aberration : float, optional
        beta <cos theta> of the field if the bandpowers have not been corrected for our motion.
    calibration_error : float, optional
        Standard deviation of the prior on the calibration, for the user; ``windowed_residuals`` does not add it.

    Returns
    -------
    WindowedBandpowers

    Raises
    ------
    ValueError
        If the lengths do not match, a window is empty, or the matrix is not symmetric with positive variances.
    numpy.linalg.LinAlgError
        If the matrix is not positive definite.

    References
    ----------
    [Louis2025] section 6.2, Eq. (33).

    Validity
    --------
    Gaussian errors: multipoles from about 30.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py
    """
    weights, values, matrix = (np.asarray(x, dtype=float) for x in (window, value, covariance))
    n = len(spectrum)
    if weights.ndim != 2 or weights.shape[0] != n or values.shape != (n,) or matrix.shape != (n, n):
        raise ValueError("spectrum, window, value and covariance do not have matching lengths")
    if not set(spectrum) <= set(SPECTRA):
        raise ValueError(f"spectrum must name one of {SPECTRA} for every bandpower")
    if np.any(weights.sum(axis=1) <= 0.0) or np.any(weights[:, :2] != 0.0):
        raise ValueError("every window needs a positive sum and no weight at the multipoles 0 and 1")
    size = np.sqrt(np.outer(np.diag(matrix), np.diag(matrix)))
    if np.any(np.abs(matrix - matrix.T) > 1e-8 * size):
        raise ValueError("the covariance matrix is not symmetric")
    matrix = 0.5 * (matrix + matrix.T)
    return WindowedBandpowers(
        tuple(spectrum), weights, values, matrix, _whitening(matrix), float(aberration), float(calibration_error)
    )


@source(
    "Louis2025",
    where="section 6.2, the sentence after Eq. (33): a single overall calibration and a single polarization efficiency "
    "(arXiv:2503.14452 page 26)",
    status="read",
    note="that they divide the theory, A^2 for every spectrum and P for every factor of E, is taken from the published code of the "
    "likelihood (act_dr6_cmbonly.py, commit 627aeaf)",
)
@source(
    "Camphuis2025",
    where="Eq. (42): C_l - beta l dC_l/dl for the aberration, and section V.D: the same two calibrations "
    "(arXiv:2506.20707 pages 26, 28)",
    status="read",
)
def windowed_residuals(
    data: WindowedBandpowers,
    tt: ArrayLike,
    te: ArrayLike | None = None,
    ee: ArrayLike | None = None,
    calibration: float = 1.0,
    polarization: float = 1.0,
) -> Array:
    """Compute W (data - theory), a vector whose squared length is the chi-square.

    The theory of a bandpower is the sum of window times D_l, divided by A^2 for TT, A^2 P for TE and A^2 P^2 for EE.

    Parameters
    ----------
    data : WindowedBandpowers
        Measured bandpowers.
    tt, te, ee : ndarray
        Theoretical D_l = l (l + 1) C_l / (2 pi) in microkelvin squared, lensed; the index is the multipole, starting at
        0. ``te`` and ``ee`` may be omitted if the data do not contain them.
    calibration, polarization : float, optional
        A and P.

    Returns
    -------
    ndarray
        Whitened residuals, dimensionless.

    Raises
    ------
    ValueError
        If a spectrum that the data contain is missing, or ends where a window still has more than 1 % of its weight.

    References
    ----------
    [Louis2025] section 6.2.
    [Camphuis2025] Eq. (42), section V.D.

    Validity
    --------
    As ``windowed_bandpowers``. The aberration is that of first order in the velocity.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: synthetic data; with the network, the chi-square of the test spectra that are published
    with the two data sets, 695.5870410399649 (ACT) and the logarithm of the likelihood -83.20924274 (SPT-3G).
    """
    if not calibration > 0.0 or not polarization > 0.0:
        raise ValueError("the calibrations must be positive")
    theory = np.empty(len(data))
    names = np.array(data.spectrum)
    for power, (name, given) in enumerate(zip(SPECTRA, (tt, te, ee), strict=True)):
        chosen = names == name
        if not np.any(chosen):
            continue
        if given is None:
            raise ValueError(f"the data contain {name} bandpowers but no {name} spectrum was given")
        d_l = np.array(given, dtype=float)
        window = data.window[chosen]
        size = min(d_l.size, window.shape[1])
        if np.any(np.abs(window[:, size:]).sum(axis=1) > 0.01 * window.sum(axis=1)):
            raise ValueError(f"the {name} spectrum ends at multipole {d_l.size - 1}, inside a window")
        if data.aberration != 0.0:
            ell = np.arange(2.0, d_l.size)
            factor = ell * (ell + 1.0)
            d_l[2:] -= data.aberration * ell * factor * np.gradient(d_l[2:] / factor)
        theory[chosen] = window[:, :size] @ d_l[:size] / (calibration**2 * polarization**power)
    return data.whitening @ (data.value - theory)


@dataclass(frozen=True, slots=True)
class LensingBandpowers:
    """Measured averages of the spectrum of the lensing convergence, C_L^kappa = [L (L + 1)]^2 C_L^phi / 4.

    Attributes
    ----------
    window : ndarray (N, L + 1)
        Weight of C_L^kappa in every bandpower; the column is the multipole.
    value : ndarray (N,)
        Bandpowers, dimensionless.
    covariance : ndarray (N, N)
        Their covariance matrix, as published.
    whitening : ndarray (N, N)
        W with W^T W = f C^-1; f corrects the inverse of a matrix that was estimated from a finite number of simulations.
    """

    window: Array
    value: Array
    covariance: Array
    whitening: Array

    def __len__(self) -> int:
        return self.value.size

    @property
    def multipole(self) -> Array:
        """Mean multipole of every window."""
        return np.asarray(self.window @ np.arange(self.window.shape[1]) / self.window.sum(axis=1))


@source(
    "Qu2024",
    where="Eq. (48): a Gaussian likelihood for the bandpowers of the lensing spectrum (arXiv:2304.05202 page 37)",
    status="read",
    note="the factor (n - N - 2) / (n - 1) of the inverse covariance is the one that the published code of the likelihood applies "
    "(act_dr6_lenslike.py, commit 5d54308)",
)
def lensing_bandpowers(
    window: ArrayLike, value: ArrayLike, covariance: ArrayLike, simulations: int | None = None
) -> LensingBandpowers:
    """Prepare measured bandpowers of the lensing convergence for a likelihood.

    Parameters
    ----------
    window : ndarray (N, L + 1)
        Weight of C_L^kappa in every bandpower; the column is the multipole, starting at 0.
    value : array_like (N,)
        Bandpowers of C_L^kappa.
    covariance : ndarray (N, N)
        Covariance matrix of ``value``.
    simulations : int, optional
        Number n of simulations that the matrix was estimated from. Its inverse is then multiplied with
        (n - N - 2) / (n - 1), without which it would be too large on average.

    Returns
    -------
    LensingBandpowers

    Raises
    ------
    ValueError
        If the lengths do not match, a window is empty, there are too few simulations, or the matrix is not symmetric with
        positive variances.
    numpy.linalg.LinAlgError
        If the matrix is not positive definite.

    References
    ----------
    [Qu2024] Eq. (48).

    Validity
    --------
    Gaussian errors, which the source verified for its bandpowers.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py
    """
    weights, values, matrix = (np.asarray(x, dtype=float) for x in (window, value, covariance))
    n = values.size
    if values.ndim != 1 or weights.ndim != 2 or weights.shape[0] != n or matrix.shape != (n, n):
        raise ValueError("window, value and covariance do not have matching lengths")
    if np.any(weights.sum(axis=1) <= 0.0) or np.any(weights[:, 0] != 0.0):
        raise ValueError("every window needs a positive sum and no weight at the multipole 0")
    if np.any(np.abs(matrix - matrix.T) > 1e-8 * np.sqrt(np.outer(np.diag(matrix), np.diag(matrix)))):
        raise ValueError("the covariance matrix is not symmetric")
    if simulations is not None and simulations < n + 3:
        raise ValueError("a covariance matrix needs more simulations than bandpowers")
    factor = 1.0 if simulations is None else (simulations - n - 2.0) / (simulations - 1.0)
    matrix = 0.5 * (matrix + matrix.T)
    return LensingBandpowers(weights, values, matrix, np.sqrt(factor) * _whitening(matrix))


@source(
    "Qu2024",
    where="Eq. (48) for the likelihood and table 4 for C^kappa = [L (L + 1)]^2 C^phi / 4 (arXiv:2304.05202 pages 36, 37)",
    status="read",
)
def lensing_residuals(data: LensingBandpowers, potential: ArrayLike) -> Array:
    """Compute W (data - theory) for bandpowers of the lensing convergence; the squared length is the chi-square.

    Parameters
    ----------
    data : LensingBandpowers
        Measured bandpowers.
    potential : ndarray
        C_L of the lensing potential, for example from ``kozmos.cmb.lensing_potential``; the index is the multipole,
        starting at 0.

    Returns
    -------
    ndarray
        Whitened residuals, dimensionless.

    Raises
    ------
    ValueError
        If the spectrum ends below a multipole that a window uses.

    References
    ----------
    [Qu2024] Eq. (48), table 4.

    Validity
    --------
    The bandpowers were calibrated with an assumed spectrum of the microwave background. For a universe whose spectrum differs
    from the measured one by more than its errors they would have to be corrected.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: synthetic data; with the network, the lensing amplitude 1.013 +- 0.023 of [Qu2024]
    Eq. (46) from the bandpowers of ACT DR6 and our own spectrum of the Planck cosmology.
    """
    spectrum = np.asarray(potential, dtype=float)
    used = int(np.flatnonzero(np.any(data.window != 0.0, axis=0))[-1]) + 1
    if spectrum.ndim != 1 or spectrum.size < used:
        raise ValueError(f"the spectrum of the lensing potential must reach multipole {used - 1}")
    multipole = np.arange(used, dtype=float)
    convergence = 0.25 * (multipole * (multipole + 1.0)) ** 2 * spectrum[:used]
    return data.whitening @ (data.value - data.window[:, :used] @ convergence)
