"""Gaussian density fields on a periodic grid, their displacements and tides, and the Zel'dovich approximation.

A field is an array (n, n, n) of the density contrast delta at the centres of the cells of a box of side
``box_size``; lengths are in one unit of the caller's choice (Mpc if the power spectrum is in Mpc^3). The displacement
potential Psi solves Laplace Psi = delta; matter that starts at q is found at

    x(q) = q - D grad Psi(q)

when the linear density has grown by the factor D ([Schaefer2009] Eq. (17)-(24)).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source

Array = NDArray[np.float64]


def _cube(delta: ArrayLike) -> Array:
    d = np.asarray(delta, dtype=float)
    if d.ndim != 3 or len(set(d.shape)) != 1 or d.shape[0] < 4:
        raise ValueError("the field must be a cube of at least 4 cells per side")
    return d


def _wavevectors(n: int, box_size: float) -> tuple[Array, Array, Array]:
    full, half = 2.0 * np.pi * np.fft.fftfreq(n, box_size / n), 2.0 * np.pi * np.fft.rfftfreq(n, box_size / n)
    return full[:, None, None], full[None, :, None], half[None, None, :]


def _odd(k: Array, n: int) -> Array:
    """The wavenumber for one derivative: the Nyquist mode of an even grid has none."""
    if n % 2:
        return k
    out = k.copy()
    out[np.isclose(np.abs(k), np.abs(k).max())] = 0.0
    return out


@source(
    "Schaefer2009",
    where="Eq. (6): <delta(k) delta(k')> = (2 pi)^3 delta_D(k + k') P(k) (arXiv:0808.0203 page 2)",
    status="read",
    note="on a grid of N cells in the volume V: white noise times sqrt(P N / V)",
)
def gaussian_random_field(
    power: Callable[[Array], ArrayLike], n: int, box_size: float, *, rng: np.random.Generator
) -> Array:
    """Draw a Gaussian density field with a given power spectrum in a periodic box.

    Parameters
    ----------
    power : callable
        ``power(k) -> P(k)`` in length^3 for k in 1/length.
    n : int
        Cells per side.
    box_size : float
        Side of the box.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    ndarray (n, n, n)
        delta with zero mean.

    References
    ----------
    [Schaefer2009] Eq. (6).

    Validity
    --------
    Waves longer than the box and shorter than two cells are missing.

    Verification
    ------------
    tests/unit/test_random_field.py: power spectrum and variance of many draws.
    """
    if n < 4 or not box_size > 0.0:
        raise ValueError("need at least 4 cells per side and a positive box size")
    kx, ky, kz = _wavevectors(n, box_size)
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    nonzero = k > 0.0
    amplitude = np.zeros_like(k)
    amplitude[nonzero] = np.sqrt(np.asarray(power(k[nonzero]), dtype=float) * n**3 / box_size**3)
    return np.fft.irfftn(np.fft.rfftn(rng.normal(size=(n, n, n))) * amplitude, s=(n, n, n), axes=(0, 1, 2))


@source(
    "Schaefer2009",
    where="Eq. (24) with Laplace Psi = delta (arXiv:0808.0203 page 4)",
    status="read",
)
def displacement_field(delta: ArrayLike, box_size: float) -> Array:
    """Compute the linear displacement of matter: s = -grad Psi, with Laplace Psi = delta.

    Parameters
    ----------
    delta : ndarray (n, n, n)
        Density contrast; its mean is ignored.
    box_size : float
        Side of the periodic box.

    Returns
    -------
    ndarray (3, n, n, n)
        Displacement in the unit of ``box_size``, for D = 1.

    References
    ----------
    [Schaefer2009] Eq. (24).

    Validity
    --------
    First order in delta.

    Verification
    ------------
    tests/unit/test_random_field.py: a plane wave; divergence = -delta.
    """
    d = _cube(delta)
    n = d.shape[0]
    k = _wavevectors(n, box_size)
    k2 = sum(x**2 for x in k)
    k2[0, 0, 0] = 1.0
    potential = -np.fft.rfftn(d) / k2
    potential[0, 0, 0] = 0.0
    return np.stack([np.fft.irfftn(-1j * _odd(x, n) * potential, s=d.shape, axes=(0, 1, 2)) for x in k])


@source(
    "Schaefer2009",
    where="Eq. (27): Psi_ij = d_i d_j Psi (arXiv:0808.0203 page 4)",
    status="read",
)
def tidal_tensor(delta: ArrayLike, box_size: float) -> Array:
    """Compute the tidal tensor of the displacement potential: Psi_ij = d_i d_j Psi, with trace delta.

    Parameters
    ----------
    delta : ndarray (n, n, n)
        Density contrast; its mean is ignored.
    box_size : float
        Side of the periodic box.

    Returns
    -------
    ndarray (3, 3, n, n, n)
        Psi_ij, dimensionless, for D = 1.

    References
    ----------
    [Schaefer2009] Eq. (27).

    Validity
    --------
    First order in delta.

    Verification
    ------------
    tests/unit/test_random_field.py: a plane wave; the trace; the derivative of ``displacement_field``.
    """
    d = _cube(delta)
    n = d.shape[0]
    k = _wavevectors(n, box_size)
    k2 = sum(x**2 for x in k)
    k2[0, 0, 0] = 1.0
    modes = np.fft.rfftn(d) / k2
    modes[0, 0, 0] = 0.0
    out = np.empty((3, 3, *d.shape))
    for i in range(3):
        for j in range(i, 3):
            product = k[i] ** 2 if i == j else _odd(k[i], n) * _odd(k[j], n)
            out[i, j] = out[j, i] = np.fft.irfftn(product * modes, s=d.shape, axes=(0, 1, 2))
    return out


@source(
    "Sefusatti2016",
    where="Eq. (7), (13), (16): cloud-in-cell weights 1 - |s| (arXiv:1512.07295 page 3)",
    status="read",
    note="the source prints the range |s| < 1/2 in Eq. (16); the weights add up to 1 only for |s| < 1, which is used",
)
def cloud_in_cell(positions: ArrayLike, n: int, box_size: float) -> Array:
    """Assign particles of equal mass to a periodic grid and return the density contrast.

    Each particle is shared between the 8 nearest cell centres with the weights prod_i (1 - |x_i - x_cell,i| / H).

    Parameters
    ----------
    positions : ndarray (3, ...)
        Coordinates; the box is periodic.
    n : int
        Cells per side; the centre of cell i is at i H, H = box_size / n.
    box_size : float
        Side of the box.

    Returns
    -------
    ndarray (n, n, n)
        delta = density / mean density - 1.

    References
    ----------
    [Sefusatti2016] Eq. (13), (16).

    Validity
    --------
    Structures smaller than about two cells are smoothed away or folded back.

    Verification
    ------------
    tests/unit/test_random_field.py: mass, first moment, particles on the grid.
    """
    x = np.asarray(positions, dtype=float)
    if x.shape[0] != 3 or x.size == 0:
        raise ValueError("positions must have the shape (3, ...)")
    x = x.reshape(3, -1) * (n / box_size)
    lower = np.floor(x).astype(np.int64)
    upper_weight = x - lower
    grid = np.zeros(n**3)
    for corner in range(8):
        bits = np.array([(corner >> 2) & 1, (corner >> 1) & 1, corner & 1])[:, None]
        weight = np.prod(np.where(bits, upper_weight, 1.0 - upper_weight), axis=0)
        i, j, k = (lower + bits) % n
        grid += np.bincount((i * n + j) * n + k, weights=weight, minlength=n**3)
    return grid.reshape(n, n, n) * (n**3 / x.shape[1]) - 1.0


@source(
    "Schaefer2009",
    where="Eq. (17), (18), (24): x = q - D grad Psi (arXiv:0808.0203 pages 3-4)",
    status="read",
    note="Eq. (21) of the source prints the inverse determinant of 1 + d_i d_j Psi for the Jacobian dx/dq; from Eq. (18) it "
    "is det(1 - d_i d_j Psi). It is not used here: the density comes from counting the displaced cells",
)
def zeldovich_density(delta: ArrayLike, box_size: float, growth: float) -> Array:
    """Compute the density after the matter has moved along straight lines: the Zel'dovich approximation.

    Parameters
    ----------
    delta : ndarray (n, n, n)
        Linear density contrast for D = 1.
    box_size : float
        Side of the periodic box.
    growth : float
        Growth factor D of the time wanted.

    Returns
    -------
    ndarray (n, n, n)
        Density contrast of the displaced matter; the mean is 0.

    References
    ----------
    [Schaefer2009] Eq. (18), (24).

    Validity
    --------
    Until the matter flows cross; afterwards structures become too diffuse because nothing holds them together.

    Verification
    ------------
    tests/unit/test_random_field.py: the exact density of a plane wave, 1 / (1 - D delta).
    """
    d = _cube(delta)
    n = d.shape[0]
    q = np.indices(d.shape) * (box_size / n)
    return cloud_in_cell(q + growth * displacement_field(d, box_size), n, box_size)
