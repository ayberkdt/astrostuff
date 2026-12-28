"""Berry curvature and Chern numbers: the topology hidden in the eigenvectors of a family of matrices.

Waves in a uniform medium are the eigenvectors of a Hermitian matrix H(p) that depends on the wave vector and on parameters
of the medium. An eigenvector is defined up to a phase. Following it around a loop in the space of the parameters turns this
phase by the flux of the Berry curvature through the loop,

    F_ij = -i (d_i <u|d_j u> - d_j <u|d_i u>) = 2 Im <d_i u|d_j u>,

and over a closed surface (a torus of wave vectors, a sphere around a point where two bands touch) the flux is 2 pi times an
integer, the Chern number C. It cannot change unless bands touch. This has a consequence that can be observed: where a
parameter of the medium varies in space and C differs between two regions, waves exist at the border that connect the bands,
and their number is the difference of C, whatever the profile looks like in detail (``spectral_flow`` counts them). Applications in
this library: waves trapped at the equator of a planet (``kozmos.waves.shallow_water``) and in stars (``kozmos.waves.stellar``).

Numerically C is never the sum of a curvature that is only nearly an integer. The method of [Fukui2005] forms the phases of
the overlaps along the four sides of every cell of a mesh; the sum over all cells is an integer by construction, independent
of the phases that the eigenvalue routine happens to return. The mesh is fine enough when no cell carries a flux near pi, which
is checked here by refining it.

Sign. The convention is the one of [Fukui2005] and [Delplace2017]. Texts that define the connection as i <u|d u> have the
opposite sign of the curvature and of C.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.taylor import taylor_coefficients

Array = NDArray[np.float64]
MatrixFamily = Callable[[NDArray], ArrayLike]

_LARGEST_FLUX = 0.5 * np.pi  # of one cell; beyond it the mesh is refined
_FINEST = 768


class BandTouchingError(ValueError):
    """Two bands that are treated separately touch, or are so close that the mesh cannot be refined enough."""


@dataclass(frozen=True)
class ChernNumbers:
    """Chern numbers of the bands of a family of Hermitian matrices over a closed surface.

    Attributes
    ----------
    values : tuple of int
        One for every group of bands, from the lowest band to the highest.
    groups : tuple of tuple of int
        Indices of the bands in every group.
    shape : tuple of int
        Mesh on which the numbers were found.
    largest_flux : float
        Largest flux through one cell [rad]; the numbers are certain if it is well below pi.
    smallest_gap : float
        Smallest distance between two groups on the mesh.
    """

    values: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    shape: tuple[int, int]
    largest_flux: float
    smallest_gap: float


def _hermitian(h: NDArray) -> NDArray:
    matrix = np.asarray(h)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("the family must return square matrices")
    if not np.allclose(matrix, matrix.conj().T, rtol=0.0, atol=1e-10 * max(1.0, float(np.max(np.abs(matrix))))):
        raise ValueError("the matrices must be Hermitian")
    return matrix


@source(
    "Cheng2010",
    where="Eq. (5), (6), (11): the tensor as a sum over the other states (arXiv:1012.1337 pages 4, 5)",
    status="read",
)
def quantum_geometric_tensor(family: MatrixFamily, point: ArrayLike) -> NDArray[np.complex128]:
    """Compute the quantum geometric tensor of every eigenvector of a family of Hermitian matrices.

    Q_ij = <d_i u|(1 - |u><u|)|d_j u> = sum_{m != n} <n|d_i H|m> <m|d_j H|n> / (E_n - E_m)^2

    Parameters
    ----------
    family : callable
        ``family(p)`` with p of shape (k,), returning a Hermitian matrix of size N, written with operations that
        ``kozmos.core.taylor`` supports.
    point : array_like, shape (k,)
        Parameters p at which the eigenvalues are all different.

    Returns
    -------
    ndarray of complex, shape (N, k, k)
        Entry n belongs to the n-th eigenvalue in ascending order. The real part is the metric that measures how fast the
        state changes, |<u(p)|u(p + dp)>|^2 = 1 - g_ij dp_i dp_j; the imaginary part is half the Berry curvature of
        this module.

    Raises
    ------
    BandTouchingError
        If two eigenvalues coincide.

    References
    ----------
    [Cheng2010] Eq. (5), (6), (11).

    Validity
    --------
    Isolated eigenvalues. The accuracy falls with the square of the smallest gap.

    Verification
    ------------
    tests/unit/test_berry.py: spin 1/2 in a field, metric and curvature of a sphere of radius 1/2; overlap of neighbouring
    states.
    """
    p = np.asarray(point, dtype=float)
    exponents, c = taylor_coefficients(family, p, 1)
    h = _hermitian(c[..., 0])
    slopes = np.stack([c[..., int(np.flatnonzero(exponents[:, i] == 1)[0])] for i in range(p.size)])
    energies, states = np.linalg.eigh(h)
    gaps = energies[:, None] - energies[None, :]
    np.fill_diagonal(gaps, np.inf)
    if np.min(np.abs(gaps)) <= 1e-12 * max(1.0, float(np.max(np.abs(energies)))):
        raise BandTouchingError("two eigenvalues coincide at this point")
    elements = np.einsum("an,iab,bm->inm", states.conj(), slopes, states)
    return np.einsum("inm,jmn,nm->nij", elements, elements, 1.0 / gaps**2)


@source(
    "Delplace2017",
    where="caption of figure 3: B_n = -i curl (Psi_n^dagger grad Psi_n) (arXiv:1702.07583 page 6)",
    status="read",
)
def berry_curvature(family: MatrixFamily, point: ArrayLike) -> Array:
    """Compute the Berry curvature of every eigenvector of a family of Hermitian matrices.

    F_ij = -i (d_i <u|d_j u> - d_j <u|d_i u>) = 2 Im Q_ij

    Parameters
    ----------
    family, point
        As in ``quantum_geometric_tensor``.

    Returns
    -------
    ndarray, shape (N, k, k)
        Antisymmetric in the last two axes; entry n belongs to the n-th eigenvalue in ascending order.

    References
    ----------
    [Delplace2017] figure 3; [Fukui2005] Eq. (1), (2).

    Validity
    --------
    As ``quantum_geometric_tensor``. The curvatures of all bands add up to zero.

    Verification
    ------------
    tests/unit/test_berry.py: spin in a field; the closed form for shallow water; the flux through a small loop equals
    ``berry_phase``.
    """
    return 2.0 * np.imag(quantum_geometric_tensor(family, point))


def _link(a: NDArray, b: NDArray) -> NDArray[np.complex128]:
    """Overlap determinants of two arrays of orthonormal frames (..., N, M)."""
    overlap = np.einsum("...am,...an->...mn", a.conj(), b)
    return np.linalg.det(overlap) if overlap.shape[-1] > 1 else overlap[..., 0, 0]


@source("Fukui2005", where="Eq. (7), (8), (16): product of the link variables along a closed path", status="read")
def berry_phase(states: ArrayLike) -> float:
    """Compute the Berry phase of a closed sequence of states.

    phi = Im ln prod_l <u_l|u_{l+1}>,  u_L = u_0

    Parameters
    ----------
    states : array_like, shape (L, N) or (L, N, M)
        L >= 3 normalized states along the path, without the repeated last one; or frames of M orthonormal states of a
        group of bands.

    Returns
    -------
    float
        Phase [rad] between -pi and pi. It does not depend on the phases of the individual states.

    References
    ----------
    [Fukui2005] Eq. (7), (8), (16).

    Validity
    --------
    Neighbouring states must overlap. For a fine sequence the result is the flux of ``berry_curvature`` through the loop.

    Verification
    ------------
    tests/unit/test_berry.py: half the solid angle for a spin 1/2 led around a cone; invariance under random phases.
    """
    u = np.asarray(states, dtype=complex)
    if u.ndim == 2:
        u = u[..., None]
    if u.ndim != 3 or len(u) < 3:
        raise ValueError("at least three states are needed, in an array of shape (L, N) or (L, N, M)")
    links = _link(u, np.roll(u, -1, axis=0))
    if np.min(np.abs(links)) < 1e-9:
        raise ValueError("two neighbouring states are orthogonal: the phase is not defined")
    return float(np.angle(np.prod(links / np.abs(links))))


@source(
    "Fukui2005",
    where="Eq. (7)-(9), (12), (16): lattice field strength and Chern number (arXiv:cond-mat/0503172 pages 2, 3)",
    status="read",
)
def lattice_field_strength(states: ArrayLike, *, periodic: tuple[bool, bool] = (True, True)) -> Array:
    """Compute the flux of the Berry curvature through every cell of a mesh.

    F = Im ln [U_1(k) U_2(k + e_1) U_1(k + e_2)^* U_2(k)^*],  U_i(k) = <u(k)|u(k + e_i)>

    Parameters
    ----------
    states : array_like, shape (n1, n2, N) or (n1, n2, N, M)
        Normalized states, or frames of a group of M bands, at the points of the mesh.
    periodic : tuple of bool, optional
        Whether the last point of an axis is followed by the first one, default both.

    Returns
    -------
    ndarray, shape (n1, n2), one less along an axis that is not periodic
        Fluxes [rad] between -pi and pi. On a closed surface the sum is 2 pi times an integer.

    References
    ----------
    [Fukui2005] Eq. (7), (8), (16).

    Validity
    --------
    The integer is the Chern number if no flux is near pi, that is on a mesh that is fine enough.

    Verification
    ------------
    tests/unit/test_berry.py: the sum is an integer to rounding for random states; -2 on a mesh of 3 x 9 points for the
    middle band of figure 1.
    """
    u = np.asarray(states, dtype=complex)
    if u.ndim == 3:
        u = u[..., None]
    if u.ndim != 4:
        raise ValueError("states must have shape (n1, n2, N) or (n1, n2, N, M)")
    if periodic[0]:
        u = np.concatenate([u, u[:1]], axis=0)
    if periodic[1]:
        u = np.concatenate([u, u[:, :1]], axis=1)
    first, second = _link(u[:-1], u[1:]), _link(u[:, :-1], u[:, 1:])
    if min(np.min(np.abs(first)), np.min(np.abs(second))) < 1e-9:
        raise BandTouchingError("neighbouring states are orthogonal: the mesh is too coarse, or bands touch")
    return np.angle(first[:, :-1] * second[1:] * np.conj(first[:, 1:]) * np.conj(second[:-1]))


def _count(
    states: Callable[[int, int], tuple[Array, NDArray]],
    shape: tuple[int, int],
    groups: Sequence[Sequence[int]] | None,
    periodic: tuple[bool, bool],
) -> ChernNumbers:
    """Refine the mesh until every flux is small, and once more to see the same numbers."""
    before: tuple[int, ...] | None = None
    n1, n2 = shape
    while True:
        energies, vectors = states(n1, n2)
        size = energies.shape[-1]
        chosen = tuple((n,) for n in range(size)) if groups is None else tuple(tuple(g) for g in groups)
        flat = [n for g in chosen for n in g]
        if flat != list(range(flat[0], flat[0] + len(flat))) or flat[0] < 0 or flat[-1] >= size:
            raise ValueError("groups must name neighbouring bands in ascending order")
        edges = [g[-1] for g in chosen if g[-1] + 1 < size] + ([flat[0] - 1] if flat[0] else [])
        gap = min((float(np.min(energies[..., e + 1] - energies[..., e])) for e in edges), default=np.inf)
        if gap <= 1e-9 * max(float(np.ptp(energies)), 1e-300):
            raise BandTouchingError(
                f"two groups of bands touch on the mesh of {n1} x {n2} points; treat them as one group"
            )
        problem, numbers, largest = None, [], 0.0
        for g in chosen:
            try:
                flux = lattice_field_strength(vectors[..., list(g)], periodic=periodic)
            except BandTouchingError as error:
                problem = error
                break
            numbers.append(round(float(np.sum(flux)) / (2.0 * np.pi)))
            largest = max(largest, float(np.max(np.abs(flux))))
        settled = problem is None and largest < _LARGEST_FLUX
        if settled and before == tuple(numbers):
            return ChernNumbers(tuple(numbers), chosen, (n1, n2), largest, gap)
        before = tuple(numbers) if settled else None
        if 2 * max(n1, n2) > _FINEST:
            raise BandTouchingError(
                f"a flux of {largest:.2f} rad remains in one cell of a mesh of {n1} x {n2} points, and the smallest gap there is "
                f"{gap:.2e}: bands touch, or nearly; treat them as one group"
            )
        n1, n2 = 2 * n1, 2 * n2


def _diagonalize(family: MatrixFamily, points: Array) -> tuple[Array, NDArray]:
    flat = points.reshape(-1, points.shape[-1])
    matrices = np.stack([_hermitian(np.asarray(family(p))) for p in flat])
    energies, vectors = np.linalg.eigh(matrices)
    return energies.reshape(*points.shape[:-1], -1), vectors.reshape(*points.shape[:-1], *vectors.shape[-2:])


@source(
    "Fukui2005",
    where="Eq. (6)-(9), (13)-(16) (arXiv:cond-mat/0503172 pages 2, 3)",
    status="read",
    note="the mesh is doubled until the flux of every cell is below pi / 2 and the numbers do not change",
)
def chern_numbers(
    family: MatrixFamily,
    periods: tuple[float, float] = (2.0 * np.pi, 2.0 * np.pi),
    *,
    groups: Sequence[Sequence[int]] | None = None,
    shape: tuple[int, int] = (12, 12),
) -> ChernNumbers:
    """Compute the Chern numbers of the bands of a periodic family of Hermitian matrices.

    C_n = (1 / 2 pi) sum over cells of F_n  =  (1 / 2 pi) int F_12 dk_1 dk_2

    Parameters
    ----------
    family : callable
        ``family(k)`` with k of shape (2,), returning a Hermitian matrix; H(k + period) must equal H(k), not only up to a
        change of basis (checked).
    periods : tuple of float, optional
        Periods of k_1 and k_2, default 2 pi.
    groups : sequence of sequences of int, optional
        Bands that are treated together because they touch each other, such as ``[(0,), (1, 2)]``; default every band by
        itself.
    shape : tuple of int, optional
        First mesh, default (12, 12).

    Returns
    -------
    ChernNumbers

    Raises
    ------
    BandTouchingError
        If the bands of two groups touch, or nearly.
    ValueError
        If the family is not Hermitian or not periodic.

    References
    ----------
    [Fukui2005].

    Validity
    --------
    Gapped bands. A gap g needs cells smaller than about g in the units of the velocity.

    Verification
    ------------
    tests/unit/test_berry.py: Hofstadter's bands against the equation of [OsadchyAvron2001] for nine fluxes; a two-band model
    whose number changes at known parameters; the integral of ``berry_curvature``.
    """
    t1, t2 = periods
    probe = np.array([0.37 * t1, 0.21 * t2])
    here = np.asarray(family(probe))
    for shift in ((t1, 0.0), (0.0, t2)):
        if not np.allclose(
            np.asarray(family(probe + np.array(shift))), here, atol=1e-9 * max(1.0, float(np.max(np.abs(here))))
        ):
            raise ValueError("the matrices do not repeat after the periods given")

    def states(n1: int, n2: int) -> tuple[Array, NDArray]:
        k = np.stack(np.meshgrid(np.arange(n1) * t1 / n1, np.arange(n2) * t2 / n2, indexing="ij"), axis=-1)
        return _diagonalize(family, k)

    return _count(states, shape, groups, (True, True))


@source(
    "Delplace2017",
    where="figures 2, 3 and the text on Berry monopoles: flux through a closed surface around a band crossing "
    "(arXiv:1702.07583 pages 5, 6)",
    status="read",
)
@source("Fukui2005", where="Eq. (7)-(9), used here on a mesh of a sphere", status="read")
def monopole_charges(
    family: MatrixFamily,
    centre: ArrayLike,
    radius: float | ArrayLike,
    *,
    groups: Sequence[Sequence[int]] | None = None,
    shape: tuple[int, int] = (12, 24),
) -> ChernNumbers:
    """Compute the Chern numbers of the bands over a sphere in a space of three parameters.

    C_n = (1 / 2 pi) oint F_n . dS,  dS outward,  F = (F_23, F_31, F_12)

    Parameters
    ----------
    family : callable
        ``family(p)`` with p of shape (3,), returning a Hermitian matrix.
    centre : array_like, shape (3,)
        Centre of the sphere, for example a point where bands touch.
    radius : float or array_like, shape (3,)
        Radius, or the three semi-axes of an ellipsoid.
    groups : sequence of sequences of int, optional
        As in ``chern_numbers``.
    shape : tuple of int, optional
        First mesh in polar and azimuthal angle, default (12, 24).

    Returns
    -------
    ChernNumbers
        The charge of the points of degeneracy inside, for every group of bands. The charges add up to zero.

    References
    ----------
    [Delplace2017]; [Fukui2005].

    Validity
    --------
    The groups must not touch on the sphere itself. The order of the parameters sets the orientation, and exchanging two of
    them changes all signs.

    Verification
    ------------
    tests/unit/test_berry.py: 2 m for a spin in a field; (-2, 0, 2) for shallow water ([Delplace2017] figure 3).
    """
    middle = np.asarray(centre, dtype=float)
    axes = np.broadcast_to(np.asarray(radius, dtype=float), (3,))
    if middle.shape != (3,) or np.any(axes <= 0.0):
        raise ValueError("a centre with three components and positive radii are needed")

    def states(n1: int, n2: int) -> tuple[Array, NDArray]:
        theta = np.linspace(0.0, np.pi, n1 + 1)[:, None]
        phi = np.arange(n2)[None, :] * 2.0 * np.pi / n2
        sine = np.sin(theta)
        sine[[0, -1]] = 0.0  # one state for all azimuths at the poles
        direction = np.stack(
            [sine * np.cos(phi), sine * np.sin(phi), np.broadcast_to(np.cos(theta), (n1 + 1, n2))], axis=-1
        )
        return _diagonalize(family, middle + axes * direction)

    return _count(states, shape, groups, (False, True))


@source(
    "Faure2023",
    where="section 2.2 and theorem 2.7: the number of eigenvalues that move upwards through a gap equals the Chern index "
    "(arXiv:1901.10592 pages 7, 8)",
    status="read",
)
def spectral_flow(
    spectrum: Callable[[float], ArrayLike], start: float, end: float, level: float | Callable[[float], float] = 0.0
) -> int:
    """Count the eigenvalues that cross a level upwards, less those that cross it downwards.

    N = n_below(start) - n_below(end)

    Parameters
    ----------
    spectrum : callable
        ``spectrum(x)`` returns all eigenvalues of a Hermitian matrix that depends continuously on x and keeps its size.
    start, end : float
        The interval of x.
    level : float or callable, optional
        The level, constant or a continuous function of x, default 0. In a gap of the bulk the result depends neither on the
        level nor on details of the medium.

    Returns
    -------
    int

    References
    ----------
    [Faure2023] theorem 2.7.

    Validity
    --------
    Eigenvalues are continuous, so that the difference of the counts is the net number of crossings, however many there
    are on the way. No eigenvalue may lie on the level at the two ends (``ValueError``).

    Verification
    ------------
    tests/unit/test_berry.py: the normal form of section 3 of the source, whose flow is the charge of its band crossing.
    """
    at = level if callable(level) else (lambda x: float(level))
    counts, sizes = [], []
    for x in (start, end):
        values, line = np.asarray(spectrum(x), dtype=float), float(at(x))
        if np.any(np.abs(values - line) <= 1e-12 * max(1.0, float(np.max(np.abs(values))))):
            raise ValueError(f"an eigenvalue lies on the level at {x}")
        counts.append(int(np.sum(values < line)))
        sizes.append(values.size)
    if sizes[0] != sizes[1]:
        raise ValueError("the number of eigenvalues must stay the same")
    return counts[0] - counts[1]
