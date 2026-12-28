"""Minkowski functionals of a region in space: volume, surface, mean curvature and Euler characteristic.

These four numbers contain everything about a body that is additive and does not depend on its position and
orientation. For the regions above a threshold of a Gaussian random field their mean is known exactly, which makes them
a test of whether the density of the universe is still the Gaussian field it started from. The normalization is the one
of [SchmalzingBuchert1997], per unit volume:

    v_0 = volume,  v_1 = surface / 6,  v_2 = integrated mean curvature / (3 pi),  v_3 = Euler characteristic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erfc

from kozmos._sources import source
from kozmos.topology.cubical import cell_counts

Array = NDArray[np.float64]


@source(
    "SchmalzingBuchert1997",
    where="Eq. (10), Crofton's formula on a cubic lattice (arXiv:astro-ph/9702130 page 4)",
    status="read",
)
def minkowski_functionals(mask: ArrayLike, spacing: float = 1.0, *, periodic: bool = False) -> Array:
    """Compute the four Minkowski functionals per unit volume from the numbers of cells of a region.

    v_0 = N_3 / L,  v_1 = (2/9 N_2 - 2/3 N_3) / (a L),  v_2 = (2/9 N_1 - 4/9 N_2 + 2/3 N_3) / (a^2 L),
    v_3 = (N_0 - N_1 + N_2 - N_3) / (a^3 L), with L cubes of side a in the volume.

    Parameters
    ----------
    mask : ndarray of bool, three dimensions
        Cubes that belong to the region.
    spacing : float
        Side a of a cube, in the length unit of the result.
    periodic : bool
        If true, opposite sides of the grid are identified; if false, the region ends at the sides of the grid.

    Returns
    -------
    ndarray (4,)
        v_0 ... v_3 in units of length^0 ... length^-3.

    References
    ----------
    [SchmalzingBuchert1997] Eq. (10).

    Validity
    --------
    v_1 and v_2 are averages over the three lattice directions: they are right for regions without a preferred
    direction whose structures are larger than a cube, not for a single box.

    Verification
    ------------
    tests/unit/test_minkowski.py: spheres; Gaussian random fields against ``gaussian_minkowski_functionals``.
    """
    m = np.asarray(mask)
    if m.ndim != 3:
        raise ValueError("the region must have three dimensions")
    if not spacing > 0.0:
        raise ValueError("spacing must be positive")
    n0, n1, n2, n3 = cell_counts(m, periodic=periodic)
    raw = np.array(
        [n3, (2.0 * n2 - 6.0 * n3) / 9.0, (2.0 * n1 - 4.0 * n2 + 6.0 * n3) / 9.0, n0 - n1 + n2 - n3], dtype=float
    )
    return raw / (m.size * spacing ** np.arange(4))


@source(
    "SchmalzingBuchert1997",
    where="Eq. (14) (arXiv:astro-ph/9702130 page 5)",
    status="read",
    note="the same result as the genus formula of Gaussian fields: v_3 = lambda^3 (nu^2 - 1) exp(-nu^2 / 2) / sqrt(2 pi)",
)
def gaussian_minkowski_functionals(nu: ArrayLike, wavenumber: float) -> Array:
    """Compute the mean Minkowski functionals per unit volume of a Gaussian random field above a threshold.

    v_0 = erfc(nu / sqrt 2) / 2,  v_1 = (2/3) l g(nu),  v_2 = (2/3) l^2 nu g(nu),  v_3 = l^3 (nu^2 - 1) g(nu),
    g(nu) = exp(-nu^2 / 2) / sqrt(2 pi).

    Parameters
    ----------
    nu : float or ndarray
        Threshold in units of the standard deviation of the field.
    wavenumber : float
        l = sqrt(|xi''(0)| / (2 pi xi(0))) from ``gaussian_wavenumber``, in 1 / length.

    Returns
    -------
    ndarray (..., 4)
        v_0 ... v_3.

    References
    ----------
    [SchmalzingBuchert1997] Eq. (11), (14).

    Validity
    --------
    Homogeneous, isotropic Gaussian field with zero mean and a smooth correlation function.

    Verification
    ------------
    tests/unit/test_minkowski.py
    """
    x = np.asarray(nu, dtype=float)
    g = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
    return np.stack(
        [
            0.5 * erfc(x / np.sqrt(2.0)),
            2.0 / 3.0 * wavenumber * g,
            2.0 / 3.0 * wavenumber**2 * x * g,
            wavenumber**3 * (x**2 - 1.0) * g,
        ],
        axis=-1,
    )


@source(
    "SchmalzingBuchert1997",
    where="Eq. (11): lambda = sqrt(|xi''(0)| / (2 pi xi(0))) (arXiv:astro-ph/9702130 page 5)",
    status="read",
    note="|xi''(0)| = <|grad f|^2> / 3 for an isotropic field; the gradient is taken with the Fourier transform",
)
def gaussian_wavenumber(field: ArrayLike, spacing: float = 1.0) -> float:
    """Measure the wavenumber that sets the Minkowski functionals of a Gaussian field: sqrt(<|grad f|^2> / (6 pi <f^2>)).

    Parameters
    ----------
    field : ndarray, three dimensions
        Field on a periodic grid; its mean is subtracted.
    spacing : float
        Side of a cell.

    Returns
    -------
    float
        lambda in 1 / length.

    References
    ----------
    [SchmalzingBuchert1997] Eq. (11).

    Validity
    --------
    Periodic grid; structures larger than a cell.

    Verification
    ------------
    tests/unit/test_minkowski.py: plane waves.
    """
    f = np.asarray(field, dtype=float)
    if f.ndim != 3:
        raise ValueError("the field must have three dimensions")
    power = np.abs(np.fft.rfftn(f)) ** 2
    power[0, 0, 0] = 0.0
    half = 2.0 * np.ones(power.shape[-1])  # modes that rfftn leaves out
    half[0] = 1.0
    if f.shape[-1] % 2 == 0:
        half[-1] = 1.0
    kx, ky = (2.0 * np.pi * np.fft.fftfreq(n, spacing) for n in f.shape[:2])
    kz = 2.0 * np.pi * np.fft.rfftfreq(f.shape[2], spacing)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    total = float(np.sum(power * half))
    if total == 0.0:
        raise ValueError("the field is constant")
    return float(np.sqrt(np.sum(power * half * k2) / total / (6.0 * np.pi)))
