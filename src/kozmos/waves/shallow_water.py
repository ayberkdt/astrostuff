"""Waves in a thin layer of fluid on a rotating planet, and why two of them cannot be removed from the equator.

A layer of depth H carries surface waves of speed c = sqrt(g H). Rotation adds the Coriolis parameter f = 2 Omega sin(latitude).
With the elevation eta scaled by H and the velocities (u eastwards, v northwards) by c, the linear equations for waves
exp(i (k x + l y - omega t)) are omega (eta, u, v) = M (eta, u, v) with the Hermitian matrix of ``shallow_water_matrix``.
For constant f there are three bands: Poincare waves omega = +- sqrt(f^2 + c^2 (k^2 + l^2)) and motions in geostrophic
balance with omega = 0, separated by gaps of width |f|.

f changes its sign at the equator. The bands touch at k = l = f = 0, and the three bands carry the charges (-2, 0, 2) of this
point ([Delplace2017]; ``kozmos.topology.berry.monopole_charges``). By the index theorem of [Faure2023] two branches of waves
that live near the equator cross each gap as k grows. They are the Kelvin wave, omega = c k, and the Yanai wave (mixed
Rossby-gravity wave), and they travel eastwards. For f = beta y [Faure2023] gives all frequencies in closed form; for any
other profile ``zonal_waves`` computes them. The two branches survive every change of the profile as long as f has one sign
on one side and the other sign on the other.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source

Array = NDArray[np.float64]


@source(
    "Faure2023",
    where="Eq. (4.4): the symbol of Matsuno's model on (eta, u, v) (arXiv:1901.10592 page 26)",
    status="read",
    note="mu = c k, xi = c l, x = f. [Delplace2017] and [TauberDelplaceVenaille2019] Eq. (3.1) use exp(i (omega t - k x - l y)), which gives "
    "the complex conjugate and the opposite sign of all charges for the same order of the parameters",
)
def shallow_water_matrix(k: float, f: float, m: float, c: float = 1.0) -> NDArray:
    """Return the matrix of the linear waves in a rotating shallow layer.

    M = [[0, c k, c m], [c k, 0, i f], [c m, -i f, 0]]  acting on (eta, u, v)

    Parameters
    ----------
    k : float
        Eastward wavenumber.
    f : float
        Coriolis parameter.
    m : float
        Northward wavenumber.
    c : float, optional
        Speed of the waves without rotation, sqrt(g H), default 1.

    Returns
    -------
    ndarray, shape (3, 3)
        Hermitian; its eigenvalues are 0 and +- sqrt(f^2 + c^2 (k^2 + m^2)).

    References
    ----------
    [Faure2023] Eq. (4.4); [Delplace2017] Eq. (1), (2).

    Validity
    --------
    Waves of small amplitude, long compared with the depth.

    Verification
    ------------
    tests/unit/test_shallow_water.py: the eigenvalues; Berry curvature c^2 f / (f^2 + c^2 k^2)^(3/2) and charges (-2, 0, 2)
    of [Delplace2017] figure 3.
    """
    zero = 0.0 * (k + f + m)
    return np.array([[zero, c * k, c * m], [c * k, zero, 1j * f], [c * m, -1j * f, zero]])


@source(
    "Faure2023",
    where="Proposition 4.2, Eq. (4.6) and the Kelvin and Yanai modes (arXiv:1901.10592 page 27)",
    status="read",
)
def equatorial_wave_frequencies(k: ArrayLike, n: int) -> Array:
    """Compute the frequencies of the waves trapped at the equator for f = beta y.

    n >= 1:  omega^3 - (k^2 + 2 n + 1) omega - k = 0
    n = 0:   omega^2 - k omega - 1 = 0  (Yanai)
    n = -1:  omega = k  (Kelvin)

    Parameters
    ----------
    k : float or ndarray
        Eastward wavenumber in units of sqrt(beta / c).
    n : int
        Number of the mode, at least -1.

    Returns
    -------
    ndarray, shape (3, ...), (2, ...) or (1, ...)
        Frequencies in units of sqrt(beta c), ascending: for n >= 1 the westward Poincare wave (negative), the Rossby wave
        and the eastward Poincare wave. A pair (k, omega) and (-k, -omega) is the same wave.

    References
    ----------
    [Faure2023] proposition 4.2, after T. Matsuno (1966).

    Validity
    --------
    Near the equator, where f is linear: for waves narrower than the planet.

    Verification
    ------------
    tests/unit/test_shallow_water.py: against ``zonal_waves`` for f = y; the roots satisfy the cubic equation.
    """
    x = np.asarray(k, dtype=float)
    if n < -1:
        raise ValueError("n must be at least -1")
    if n == -1:
        return x[None, ...].copy()
    if n == 0:
        root = np.sqrt(x**2 + 4.0)
        # the smaller root from the product of the roots, -1, to avoid cancellation
        large = 0.5 * (x + np.where(x >= 0.0, root, -root))
        return np.sort(np.stack([large, -1.0 / large]), axis=0)
    a = x**2 + 2.0 * n + 1.0  # three real roots: omega = 2 sqrt(a / 3) cos(angle)
    angle = np.arccos(np.clip(1.5 * x / a * np.sqrt(3.0 / a), -1.0, 1.0)) / 3.0
    roots = np.stack([2.0 * np.sqrt(a / 3.0) * np.cos(angle - 2.0 * np.pi * j / 3.0) for j in range(3)])
    roots = np.sort(roots, axis=0)
    roots[1] = -x / (roots[0] * roots[2]) * -1.0  # product of the roots is k; no cancellation for the Rossby wave
    return roots


@dataclass(frozen=True)
class ZonalWaves:
    """Waves exp(i (k x - omega t)) on a rotating layer whose Coriolis parameter depends on y.

    Attributes
    ----------
    k : float
    frequencies : ndarray, shape (N,)
        In ascending order.
    y : ndarray, shape (M,)
        Points at which eta and u are given.
    elevation, eastward, northward : ndarray, shape (N, M)
        eta, u and i v of every mode, normalized to a total energy sum (eta^2 + u^2 + v^2) = 1; v is averaged to
        the points y.
    """

    k: float
    frequencies: Array
    y: Array
    elevation: Array
    eastward: Array
    northward: Array

    @property
    def energy(self) -> Array:
        """Share of the energy at every point, shape (N, M)."""
        density = self.elevation**2 + self.eastward**2 + self.northward**2
        return density / density.sum(axis=1, keepdims=True)

    def inside(self, limit: float) -> Array:
        """Share of the energy of every mode at |y| < limit."""
        return self.energy[:, np.abs(self.y) < limit].sum(axis=1)


@source(
    "Faure2023",
    where="Eq. (4.3): the operator with x = f and xi = -i d/dy (arXiv:1901.10592 page 26)",
    status="read",
    note="for any f(y); discretized with v half-way between the points of eta and u, so that the matrix stays symmetric and all "
    "frequencies are real",
)
def zonal_waves(
    k: float, coriolis: Callable[[Array], ArrayLike], half_width: float, *, points: int = 300, c: float = 1.0
) -> ZonalWaves:
    """Compute all waves of a given eastward wavenumber in a channel |y| < half_width with walls.

    omega eta = c k u - c dv'/dy,  omega u = c k eta + f v',  omega v' = c d eta/dy + f u,   v' = i v

    Parameters
    ----------
    k : float
        Eastward wavenumber.
    coriolis : callable
        f(y), for an array of y.
    half_width : float
        The walls, v = 0, are at y = +- half_width.
    points : int, optional
        Number of points of eta and u, default 300.
    c : float, optional
        Speed of the waves without rotation, default 1.

    Returns
    -------
    ZonalWaves

    References
    ----------
    [Faure2023] Eq. (4.3); [Delplace2017] Eq. (1), (2).

    Validity
    --------
    The error of the frequencies falls with the square of the distance of the points. The walls carry Kelvin waves of their
    own, one along each wall, which close the balance of the spectral flow; ``ZonalWaves.inside`` tells them from the waves at
    the equator.

    Verification
    ------------
    tests/unit/test_shallow_water.py: Matsuno's frequencies for f = y, second-order convergence, two branches through the
    gap for profiles of different shapes.
    """
    if half_width <= 0.0 or points < 8:
        raise ValueError("half_width must be positive and at least 8 points are needed")
    h = 2.0 * half_width / points
    y = -half_width + h * (np.arange(points) + 0.5)
    faces = y[:-1] + 0.5 * h
    f = np.broadcast_to(np.asarray(coriolis(faces), dtype=float), faces.shape)
    j = np.arange(points - 1)
    slope, mean = np.zeros((points - 1, points)), np.zeros((points - 1, points))
    slope[j, j], slope[j, j + 1] = -c / h, c / h
    mean[j, j] = mean[j, j + 1] = 0.5 * f
    size = 3 * points - 1
    matrix = np.zeros((size, size))
    eta, u, v = slice(0, points), slice(points, 2 * points), slice(2 * points, size)
    matrix[eta, u] = matrix[u, eta] = c * k * np.eye(points)
    matrix[v, eta], matrix[eta, v] = slope, slope.T
    matrix[v, u], matrix[u, v] = mean, mean.T
    frequencies, modes = np.linalg.eigh(matrix)
    north = np.pad(modes[v].T, ((0, 0), (1, 1)))
    return ZonalWaves(float(k), frequencies, y, modes[eta].T, modes[u].T, 0.5 * (north[:, 1:] + north[:, :-1]))


@dataclass(frozen=True)
class TrappedWaves:
    """All waves of one frequency that travel along the channel without decay.

    Attributes
    ----------
    frequency : float
    k : ndarray, shape (N,)
        Their eastward wavenumbers, ascending.
    group_speed : ndarray, shape (N,)
        d omega / dk: positive for waves that carry energy eastwards.
    centre : ndarray, shape (N,)
        Mean y, weighted with the energy.
    inside : ndarray, shape (N,)
        Share of the energy in the middle half of the channel.
    """

    frequency: float
    k: Array
    group_speed: Array
    centre: Array
    inside: Array

    @property
    def equatorial_flow(self) -> int:
        """Waves in the middle of the channel that travel eastwards, less those that travel westwards."""
        return int(np.sum(np.sign(self.group_speed[self.inside > 0.5])))

    @property
    def wall_flow(self) -> int:
        """The same for the waves along the walls."""
        return int(np.sum(np.sign(self.group_speed[self.inside <= 0.5])))


@source(
    "Faure2023",
    where="Eq. (4.3) and theorem 2.7: the net number of branches through a gap (arXiv:1901.10592 pages 8, 26)",
    status="read",
    note="solved for k at a given frequency, so that no branch has to be followed; the direction is d omega / dk = <dH/dk> "
    "(Hellmann-Feynman)",
)
def waves_at_frequency(
    frequency: float, coriolis: Callable[[Array], ArrayLike], half_width: float, *, points: int = 300, c: float = 1.0
) -> TrappedWaves:
    """Find all waves of a given frequency that run along a channel |y| < half_width, and their direction.

    k (eta, u) = A(omega) (eta, u),  from the equations of ``zonal_waves`` without v

    Parameters
    ----------
    frequency : float
        omega, not zero.
    coriolis, half_width, points, c
        As in ``zonal_waves``.

    Returns
    -------
    TrappedWaves
        If the frequency lies in the gaps of the regions on both sides of the equator, ``equatorial_flow`` is 2 for f
        that goes from negative to positive values, -2 for the reverse, 0 if f has the same sign on both sides, whatever the
        profile in between.

    References
    ----------
    [Faure2023] theorem 2.7; [Delplace2017].

    Validity
    --------
    The count refers to waves whose energy is mostly in the middle half of the channel; the channel must be wide enough
    that these do not feel the walls.

    Verification
    ------------
    tests/unit/test_shallow_water.py: k = omega and k = omega - 1 / omega for f = y; four profiles; the flows at the equator
    and along the walls add up to zero.
    """
    if frequency == 0.0 or half_width <= 0.0 or points < 8:
        raise ValueError("a frequency other than zero, a positive half_width and at least 8 points are needed")
    h = 2.0 * half_width / points
    y = -half_width + h * (np.arange(points) + 0.5)
    faces = y[:-1] + 0.5 * h
    f = np.broadcast_to(np.asarray(coriolis(faces), dtype=float), faces.shape)
    j = np.arange(points - 1)
    slope, mean = np.zeros((points - 1, points)), np.zeros((points - 1, points))
    slope[j, j], slope[j, j + 1] = -c / h, c / h
    mean[j, j] = mean[j, j + 1] = 0.5 * f
    unit = np.eye(points)
    # v' = (slope eta + mean u) / omega inserted into the other two equations
    block = np.block(
        [
            [-mean.T @ slope / frequency, frequency * unit - mean.T @ mean / frequency],
            [frequency * unit - slope.T @ slope / frequency, -slope.T @ mean / frequency],
        ]
    )
    values, vectors = np.linalg.eig(block / c)
    travelling = np.abs(values.imag) < 1e-7 * max(1.0, float(np.max(np.abs(values))) * 1e-2)
    k, modes = values.real[travelling], vectors.real[:, travelling]
    order = np.argsort(k)
    k, modes = k[order], modes[:, order]
    eta, u = modes[:points], modes[points:]
    v = (slope @ eta + mean @ u) / frequency
    north = np.pad(v, ((1, 1), (0, 0)))
    energy = eta**2 + u**2 + 0.5 * (north[1:] ** 2 + north[:-1] ** 2)
    total = energy.sum(axis=0)
    speed = 2.0 * c * np.sum(eta * u, axis=0) / (np.sum(eta**2 + u**2, axis=0) + np.sum(v**2, axis=0))
    middle = np.abs(y) < 0.5 * half_width
    return TrappedWaves(float(frequency), k, speed, y @ energy / total, energy[middle].sum(axis=0) / total)
