"""Baryon acoustic oscillations and supernovae as tests of any expansion history E(z) = H(z) / H0.

Both data sets are linear in one unknown constant: the acoustic scale enters as c / (H0 r_d), the supernovae as an
additive magnitude. For a given E(z) both constants follow in closed form, and what is left is a chi-square that
depends on the shape of E(z) alone. Neither the sound horizon r_d, H0 nor the absolute magnitude of the supernovae
has to be known.

The treatment follows the DESI DR2 cosmology paper [DESI2025DR2]; the data are read by
``kozmos.archives.distance_data``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cholesky, solve_triangular

from kozmos._sources import source
from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.history import EFunction, comoving_distance_hubble_units, distance_modulus_shape

Array = NDArray[np.float64]

BAO_QUANTITIES = ("DM", "DH", "DV")


class LinearFit(NamedTuple):
    """Best value of the constant that enters linearly, its standard deviation, and the chi-square at that value."""

    chi2: float
    amplitude: float
    amplitude_sigma: float


@dataclass(frozen=True, slots=True)
class BaoData:
    """Distances in units of the sound horizon r_d.

    Attributes
    ----------
    z : ndarray
        Effective redshift of every measurement.
    quantity : tuple of str
        "DM" (transverse comoving distance), "DH" (c / H) or "DV" (their average) for every measurement.
    ratio : ndarray
        Measured D / r_d.
    covariance : ndarray (N, N)
    """

    z: Array
    quantity: tuple[str, ...]
    ratio: Array
    covariance: Array

    def __post_init__(self) -> None:
        n = len(self.quantity)
        if self.z.shape != (n,) or self.ratio.shape != (n,) or self.covariance.shape != (n, n):
            raise ValueError("z, quantity, ratio and covariance do not have matching lengths")
        unknown = set(self.quantity) - set(BAO_QUANTITIES)
        if unknown:
            raise ValueError(f"unknown quantity {sorted(unknown)}; expected {BAO_QUANTITIES}")

    def __len__(self) -> int:
        return len(self.quantity)


@dataclass(frozen=True, slots=True)
class SupernovaData:
    """Standardized supernova magnitudes (or distance moduli; the constant is free either way).

    Attributes
    ----------
    z : ndarray
        Redshift in the CMB frame, corrected for peculiar velocities.
    z_heliocentric : ndarray
        Heliocentric redshift.
    magnitude : ndarray
        Magnitude or distance modulus.
    whitening : ndarray (N, N)
        W with W^T W = C^-1, so that W r has unit covariance.
    """

    z: Array
    z_heliocentric: Array
    magnitude: Array
    whitening: Array

    def __len__(self) -> int:
        return int(self.z.shape[0])


@source(
    "DESI2025DR2",
    where="Section IV.C: supernova magnitudes with their full covariance matrix (arXiv:2503.14738 page 18)",
    status="read",
    note="the factorization is linear algebra",
)
def supernova_data(
    z: ArrayLike,
    magnitude: ArrayLike,
    *,
    z_heliocentric: ArrayLike | None = None,
    covariance: ArrayLike | None = None,
    inverse_covariance: ArrayLike | None = None,
) -> SupernovaData:
    """Prepare a supernova sample: factorize the covariance, or its inverse, C^-1 = W^T W.

    Parameters
    ----------
    z, magnitude : ndarray
        Redshift (CMB frame) and magnitude or distance modulus.
    z_heliocentric : ndarray, optional
        Heliocentric redshift; default ``z``.
    covariance, inverse_covariance : ndarray (N, N)
        Exactly one of them [mag^2] or [mag^-2].

    Returns
    -------
    SupernovaData

    Raises
    ------
    ValueError
        If the shapes do not match, not exactly one matrix is given, or it is not symmetric.

    References
    ----------
    [DESI2025DR2] Section IV.C.

    Validity
    --------
    Gaussian errors.

    Verification
    ------------
    tests/unit/test_distance_likelihood.py: both ways give the same chi-square.
    """
    if (covariance is None) == (inverse_covariance is None):
        raise ValueError("give exactly one of covariance and inverse_covariance")
    z_arr, mag = np.asarray(z, dtype=float), np.asarray(magnitude, dtype=float)
    z_hel = z_arr if z_heliocentric is None else np.asarray(z_heliocentric, dtype=float)
    matrix = np.asarray(covariance if covariance is not None else inverse_covariance, dtype=float)
    n = z_arr.size
    if z_arr.shape != (n,) or mag.shape != (n,) or z_hel.shape != (n,) or matrix.shape != (n, n):
        raise ValueError("the columns and the matrix do not have matching lengths")
    if not np.allclose(matrix, matrix.T, rtol=1e-6, atol=1e-6 * float(np.abs(matrix).max())):
        raise ValueError("the matrix is not symmetric")
    matrix = 0.5 * (matrix + matrix.T)
    if covariance is not None:
        whitening = solve_triangular(cholesky(matrix, lower=True), np.eye(n), lower=True)
    else:
        whitening = cholesky(matrix, lower=False)
    return SupernovaData(z_arr, z_hel, mag, whitening)


def _linear_fit(data: Array, template: Array, offset: Array) -> LinearFit:
    """Minimize |data - offset - amplitude * template|^2 for whitened vectors."""
    rest = data - offset
    norm = float(template @ template)
    amplitude = float(template @ rest) / norm
    remainder = rest - amplitude * template
    return LinearFit(float(remainder @ remainder), amplitude, norm**-0.5)


@source(
    "DESI2025DR2",
    where="Eq. (3)-(5) for D_M and D_H; text after Eq. (12): D_V = (z D_M^2 D_H)^(1/3) (arXiv:2503.14738 pages 4, 11)",
    status="read",
)
def bao_distance_hubble_units(z: ArrayLike, quantity: tuple[str, ...], e_function: EFunction) -> Array:
    """Compute the distances that acoustic oscillations measure, in units of c / H0.

    DM(z) = integral_0^z dz' / E(z'),  DH(z) = 1 / E(z),  DV(z) = (z DM^2 DH)^(1/3).

    Parameters
    ----------
    z : ndarray
        Redshifts.
    quantity : tuple of str
        "DM", "DH" or "DV" for every redshift.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.

    Returns
    -------
    ndarray
        Dimensionless distances.

    References
    ----------
    [DESI2025DR2] Eq. (3)-(5) and text after Eq. (12).

    Validity
    --------
    Flat universe.

    Verification
    ------------
    tests/unit/test_distance_likelihood.py: against ``distances`` for flat LCDM.
    """
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    if len(quantity) != z_arr.size or not set(quantity) <= set(BAO_QUANTITIES):
        raise ValueError(f"quantity must name one of {BAO_QUANTITIES} for every redshift")
    dm = np.atleast_1d(comoving_distance_hubble_units(z_arr, e_function))
    dh = 1.0 / np.asarray(e_function(z_arr), dtype=float)
    table = {"DM": dm, "DH": dh, "DV": np.cbrt(z_arr * dm**2 * dh)}
    return np.array([table[q][i] for i, q in enumerate(quantity)])


@source(
    "DESI2025DR2",
    where="Section II.A and Eq. (17): BAO alone constrain Omega_m and h r_d (arXiv:2503.14738 pages 4, 19)",
    status="read",
    note="the best amplitude in closed form is a derivation of this project (weighted linear regression)",
)
def bao_fit(data: BaoData, e_function: EFunction) -> LinearFit:
    """Fit the acoustic scale and compute the chi-square: D / r_d = A d(z), with A = c / (H0 r_d) free.

    Parameters
    ----------
    data : BaoData
        Measured ratios and their covariance.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.

    Returns
    -------
    LinearFit
        chi-square, A and its standard deviation. ``acoustic_scale_h_mpc`` converts A to h r_d.

    References
    ----------
    [DESI2025DR2] Section II.A, Eq. (17).

    Validity
    --------
    Flat universe, Gaussian errors. A is a constant of the universe, the same for all redshifts.

    Verification
    ------------
    tests/unit/test_distance_likelihood.py: recovery from synthetic data. projects/dark_energy/symmetric_analysis.py:
    Eq. (17) of the source, Omega_m = 0.2975 and h r_d = 101.54 Mpc, from the published table.
    """
    lower = cholesky(data.covariance, lower=True)
    template = solve_triangular(lower, bao_distance_hubble_units(data.z, data.quantity, e_function), lower=True)
    return _linear_fit(solve_triangular(lower, data.ratio, lower=True), template, np.zeros(len(data)))


@source(
    "DESI2025DR2",
    where="Eq. (17): h r_d in Mpc, with h = H0 / (100 km/s/Mpc) (arXiv:2503.14738 page 19)",
    status="read",
)
def acoustic_scale_h_mpc(amplitude: ArrayLike) -> Array:
    """Convert the fitted amplitude to the sound horizon: h r_d = c / (100 km/s/Mpc) / A.

    Parameters
    ----------
    amplitude : float or ndarray
        A = c / (H0 r_d), from ``bao_fit``.

    Returns
    -------
    float or ndarray
        h r_d [Mpc].

    References
    ----------
    [DESI2025DR2] Eq. (17).

    Validity
    --------
    Any positive amplitude.

    Verification
    ------------
    tests/unit/test_distance_likelihood.py
    """
    return SPEED_OF_LIGHT_KM_S / 100.0 / np.asarray(amplitude, dtype=float)[()]


@source(
    "DESI2025DR2",
    where="Section IV.C: the absolute magnitude is marginalized over (arXiv:2503.14738 page 18)",
    status="read",
    note="for a flat prior the marginal likelihood is the one at the best value times a constant that does not depend on "
    "the cosmology",
)
def supernova_fit(data: SupernovaData, e_function: EFunction) -> LinearFit:
    """Fit the magnitude offset and compute the chi-square: m = 5 log10[(1 + z_hel) d(z)] + offset.

    Parameters
    ----------
    data : SupernovaData
        Sample from ``supernova_data``.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.

    Returns
    -------
    LinearFit
        chi-square, offset [mag] and its standard deviation [mag].

    References
    ----------
    [DESI2025DR2] Section IV.C.

    Validity
    --------
    Flat universe; no Cepheid calibration (the offset absorbs H0).

    Verification
    ------------
    tests/unit/test_distance_likelihood.py: against ``hubble_diagram.best_absolute_magnitude``.
    """
    shape = distance_modulus_shape(data.z, e_function, data.z_heliocentric)
    return _linear_fit(data.whitening @ data.magnitude, data.whitening.sum(axis=1), data.whitening @ shape)
