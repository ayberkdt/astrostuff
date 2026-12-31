"""Gravitational N-body simulations of structure formation with the particle-mesh method.

Matter is a set of particles of equal mass in a periodic, expanding box. With comoving positions x and momenta
p = a^2 dx/dt, times in units of 1 / H0, their equations of motion are ([KlypinHoltzman1997] Eq. (1)-(3))

    dx/dt = p / a^2,    dp/dt = -(3/2) Omega_m0 / a grad phi,    Laplace phi = delta.

At every step the density contrast delta is computed on a grid (cloud-in-cell), the Poisson equation is solved with a
Fourier transform and the force is interpolated back with the same weights, so that no particle acts on itself. The scheme
is fast, and its force is too weak below two cells: haloes much larger than a cell form at the right places with the right
masses and angular momenta, but their inner parts are not resolved.

The start is the second-order solution of Lagrangian perturbation theory ([Crocce2006] Appendix A), with growth
functions integrated for the given expansion history.

Any flat expansion history can be used in which only matter clusters: the cosmological constant, w0-wa, or the scalar
fields of ``noether_dark_energy``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import fft
from scipy.integrate import solve_ivp

from kozmos._sources import source
from kozmos.cosmology.history import EFunction
from kozmos.cosmology.random_field import displacement_field, tidal_tensor

Array = NDArray[np.float64]

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


@dataclass(frozen=True, slots=True)
class LagrangianGrowth:
    """Growth functions of the first two orders of Lagrangian perturbation theory at one time.

    Attributes
    ----------
    first, second : float
        D_1 (1 today) and D_2 (-3/7 D_1^2 in a universe without dark energy).
    first_momentum, second_momentum : float
        a^2 dD/dt in units of H0.
    """

    first: float
    second: float
    first_momentum: float
    second_momentum: float


@dataclass(frozen=True, slots=True)
class Particles:
    """Particles of equal mass in a periodic box.

    Attributes
    ----------
    a : float
        Scale factor.
    positions : ndarray (3, N)
        Comoving positions, between 0 and the side of the box.
    momenta : ndarray (3, N)
        a^2 dx/dt / H0, in the unit of the positions. The peculiar velocity is H0 momenta / a.
    """

    a: float
    positions: Array
    momenta: Array


@source(
    "Crocce2006",
    where="Eq. (A3), (A5)-(A6): the equation for the displacement and its solution -3/7 a^2 for Omega_m = 1 "
    "(arXiv:astro-ph/0606505 page 13)",
    status="read",
    note="for other expansion histories the second-order equation d/dt(a^2 dD_2/dt) = (3/2) Omega_m0 (D_2 - D_1^2) / a, which "
    "follows from Eq. (A3), is integrated",
)
def lagrangian_growth(a: float, e_function: EFunction, omega_m: float) -> LagrangianGrowth:
    """Compute the growth functions of first and second order for any flat expansion history.

    Parameters
    ----------
    a : float
        Scale factor, between 0.001 and 1.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.
    omega_m : float
        Matter density parameter today.

    Returns
    -------
    LagrangianGrowth

    References
    ----------
    [Crocce2006] Appendix A.

    Validity
    --------
    As ``history.linear_growth``; matter must dominate at z = 1000, where the integration starts.

    Verification
    ------------
    tests/unit/test_particle_mesh.py: D_2 = -3/7 a^2 without dark energy; D_1 from ``history.linear_growth``.
    """
    if not 1e-3 < a <= 1.0:
        raise ValueError("the scale factor must be between 0.001 and 1")
    if not 0.0 < omega_m < np.inf:
        raise ValueError("omega_m must be positive")

    def rhs(n: float, y: Array) -> list[float]:
        s = np.exp(min(n, 0.0))
        e = float(np.asarray(e_function(np.expm1(-min(n, 0.0)))))
        source_term = 1.5 * omega_m / (s * e)
        return [y[1] / (s * s * e), source_term * y[0], y[3] / (s * s * e), source_term * (y[2] - y[0] ** 2)]

    start = 1e-3
    e = float(np.asarray(e_function(1.0 / start - 1.0)))
    initial = [start, start**3 * e, -3.0 / 7.0 * start**2, -6.0 / 7.0 * start**4 * e]
    solution = solve_ivp(
        rhs,
        (np.log(start), 0.0),
        initial,
        method="DOP853",
        rtol=1e-10,
        atol=1e-30,
        t_eval=[np.log(a), 0.0] if a < 1 else [0.0],
    )
    if not solution.success:
        raise RuntimeError(f"the growth equations could not be integrated: {solution.message}")
    d1, p1, d2, p2 = solution.y[:, 0]
    today = solution.y[0, -1]
    return LagrangianGrowth(float(d1 / today), float(d2 / today**2), float(p1 / today), float(p2 / today**2))


@source(
    "Crocce2006",
    where="Eq. (A5)-(A8): x = q - D_1 grad phi_1 + D_2 grad phi_2 and the velocities (arXiv:astro-ph/0606505 page 13)",
    status="read",
)
def lagrangian_start(
    delta: ArrayLike, box_size: float, a: float, e_function: EFunction, omega_m: float, *, order: int = 2
) -> Particles:
    """Place one particle per cell according to Lagrangian perturbation theory.

    Parameters
    ----------
    delta : ndarray (n, n, n)
        Linear density contrast today (growth factor 1), for example from ``random_field.gaussian_random_field``.
    box_size : float
        Side of the periodic box.
    a : float
        Scale factor of the start.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.
    omega_m : float
        Matter density parameter today.
    order : int, optional
        1 for the Zel'dovich approximation, 2 (default) for the second order.

    Returns
    -------
    Particles
        n^3 particles, in the order of the cells of ``delta``.

    References
    ----------
    [Crocce2006] Eq. (A5)-(A8).

    Validity
    --------
    Early enough that the density contrast on the scale of the cells is small. The second order removes the transients
    that decay as 1 / a after a start with the first order.

    Verification
    ------------
    tests/unit/test_particle_mesh.py: a plane wave, for which the first order is exact; the evolution of crossed waves
    follows the second order.
    """
    if order not in (1, 2):
        raise ValueError("the order must be 1 or 2")
    growth = lagrangian_growth(a, e_function, omega_m)
    first = displacement_field(delta, box_size)
    n = first.shape[1]
    positions = growth.first * first
    momenta = growth.first_momentum * first
    if order == 2:
        t = tidal_tensor(delta, box_size)
        pairs = t[0, 0] * t[1, 1] + t[0, 0] * t[2, 2] + t[1, 1] * t[2, 2] - t[0, 1] ** 2 - t[0, 2] ** 2 - t[1, 2] ** 2
        second = displacement_field(pairs, box_size)  # -grad phi_2
        positions -= growth.second * second
        momenta -= growth.second_momentum * second
    grid = np.arange(n) * (box_size / n)
    positions += np.stack(np.meshgrid(grid, grid, grid, indexing="ij"))
    return Particles(float(a), np.mod(positions.reshape(3, -1), box_size), momenta.reshape(3, -1))


@source(
    "KlypinHoltzman1997",
    where="Eq. (9) and (15): the Laplacian as a sum over the six neighbours, solved exactly with a Fourier transform "
    "(arXiv:astro-ph/9712217 page 3)",
    status="read",
)
def mesh_potential(delta: ArrayLike, box_size: float) -> Array:
    """Solve the Poisson equation Laplace phi = delta on a periodic grid.

    (sum of the 6 neighbours of phi - 6 phi) / h^2 = delta

    Parameters
    ----------
    delta : ndarray (n, n, n)
        Density contrast; its mean is ignored. The precision (float32 or float64) is kept.
    box_size : float
        Side of the box.

    Returns
    -------
    ndarray (n, n, n)
        Potential with mean 0, in the square of the unit of ``box_size``.

    References
    ----------
    [KlypinHoltzman1997] Eq. (9), (15).

    Validity
    --------
    Periodic boundary conditions.

    Verification
    ------------
    tests/unit/test_particle_mesh.py: the difference equation itself; a single Fourier mode.
    """
    d = np.asarray(delta)
    if d.ndim != 3 or len(set(d.shape)) != 1:
        raise ValueError("the density must be given on a cube")
    n = d.shape[0]
    real = np.float32 if d.dtype == np.float32 else np.float64
    modes = fft.rfftn(d, workers=-1)
    full = (2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(real)
    half = full[: n // 2 + 1]
    for i in range(n):  # plane by plane, to need no second array of this size
        denominator = full[i] + full[:, None] + half[None, :]
        if i == 0:
            denominator[0, 0] = 1.0
        modes[i] *= -((box_size / n) ** 2) / denominator
    modes[0, 0, 0] = 0.0
    return fft.irfftn(modes, s=d.shape, workers=-1, overwrite_x=True)


def _corners(positions: Array, n: int, box_size: float) -> Iterator[tuple[tuple[NDArray, NDArray, NDArray], Array]]:
    """The 8 cells that share each particle, and the cloud-in-cell weights.

    The centres of the cells lie at (i + 1/2) h. Particles of a regular start with a whole number of cells per particle are
    then half-way between centres. On a centre the weights have a kink, and small displacements would grow by up to 38 % too
    much (waves of 6 particles, 2 cells per particle; 0.2 % with the centres as they are here).
    """
    x = positions * (n / box_size) - 0.5
    lower = np.floor(x).astype(np.int64)
    upper_weight = x - lower
    lower_weight = 1.0 - upper_weight
    low = lower % n
    high = (lower + 1) % n
    for corner in range(8):
        bits = (corner >> 2) & 1, (corner >> 1) & 1, corner & 1
        index = tuple(high[i] if bits[i] else low[i] for i in range(3))
        weight = np.ones(x.shape[1])
        for i in range(3):
            weight *= upper_weight[i] if bits[i] else lower_weight[i]
        yield index, weight


@source(
    "KlypinHoltzman1997",
    where="Section 3: density with cloud-in-cell weights, Eq. (16) for the acceleration on the grid, the same weights for the "
    "interpolation (arXiv:astro-ph/9712217 pages 3-4)",
    status="read",
)
def mesh_force(positions: ArrayLike, cells: int, box_size: float, *, single_precision: bool = False) -> Array:
    """Compute g = -grad phi at the positions of the particles, with Laplace phi = density contrast.

    Parameters
    ----------
    positions : ndarray (3, N)
        Comoving positions of particles of equal mass.
    cells : int
        Cells of the grid per side. Twice the number of particles per side gives the most accurate linear growth, three times
        a better resolution of haloes.
    box_size : float
        Side of the box.
    single_precision : bool, optional
        Use half the memory for the grid; relative errors of 1e-6. Default False.

    Returns
    -------
    ndarray (3, N)
        In the unit of ``box_size``. The gravitational acceleration is (3/2) Omega_m0 H0^2 / a^3 times this, in proper units
        per a.

    References
    ----------
    [KlypinHoltzman1997] Eq. (9), (15), (16).

    Validity
    --------
    The force between two particles is on average Newton's from 2 cells on (0.4 of it at 1 cell); it depends on the
    direction and on the place in the cell, with a scatter of 15 % at 2 cells, 4 % at 4 and 1 % at 8.

    Verification
    ------------
    tests/unit/test_particle_mesh.py: the sum of all forces vanishes; two particles against Newton's law; a plane wave.
    """
    x = np.asarray(positions, dtype=float)
    if x.ndim != 2 or x.shape[0] != 3 or x.shape[1] == 0:
        raise ValueError("positions must have the shape (3, N)")
    n = int(cells)
    if n < 4:
        raise ValueError("the grid needs at least 4 cells per side")
    count = np.zeros(n**3)
    corners = []
    for (i, j, k), weight in _corners(x, n, box_size):
        index = (i * n + j) * n + k
        count += np.bincount(index, weights=weight, minlength=n**3)
        corners.append((index, weight))
    density = (count.reshape(n, n, n) * (n**3 / x.shape[1]) - 1.0).astype(
        np.float32 if single_precision else np.float64
    )
    del count
    phi = mesh_potential(density, box_size)
    del density
    scale = 0.5 * n / box_size
    out = np.zeros_like(x)
    slope = np.empty_like(phi)
    for axis in range(3):
        p, s = np.moveaxis(phi, axis, 0), np.moveaxis(slope, axis, 0)
        np.subtract(p[:-2], p[2:], out=s[1:-1])
        s[0], s[-1] = p[-1] - p[1], p[-2] - p[0]
        flat = slope.ravel()
        for index, weight in corners:
            out[axis] += weight * flat[index]
    return out * scale


def _factors(a_0: float, a_1: float, e_function: EFunction) -> tuple[float, float]:
    """Integrals of dt / a and dt / a^2 between two scale factors, in units of 1 / H0."""
    n_0, n_1 = np.log(a_0), np.log(a_1)
    n = 0.5 * (n_1 + n_0) + 0.5 * (n_1 - n_0) * _NODES
    s = np.exp(n)
    dt = 0.5 * (n_1 - n_0) * _WEIGHTS / np.asarray(e_function(np.maximum(1.0 / s - 1.0, 0.0)))
    return float(np.sum(dt / s)), float(np.sum(dt / s**2))


@source(
    "KlypinHoltzman1997",
    where="Eq. (8), (10), (14): leapfrog in the scale factor (arXiv:astro-ph/9712217 page 3)",
    status="read",
    note="written as half a kick, a drift and half a kick, with the integrals of the factors over the step instead of their "
    "values in the middle; this allows steps of different length",
)
def evolve(
    particles: Particles,
    scale_factors: ArrayLike,
    e_function: EFunction,
    omega_m: float,
    cells: int,
    box_size: float,
    *,
    single_precision: bool = False,
    progress: Callable[[Particles], None] | None = None,
) -> Particles:
    """Follow the particles through an expanding universe.

    Parameters
    ----------
    particles : Particles
        State at the start.
    scale_factors : ndarray
        Ends of the steps, increasing, the first one after ``particles.a``.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.
    omega_m : float
        Matter density parameter today.
    cells : int
        Cells of the grid per side.
    box_size : float
        Side of the box.
    single_precision : bool, optional
        As in ``mesh_force``.
    progress : callable, optional
        Called with the state after every step.

    Returns
    -------
    Particles
        State at the last scale factor.

    References
    ----------
    [KlypinHoltzman1997] Eq. (1)-(4), (8)-(10), (14).

    Validity
    --------
    A particle should not move much more than a cell per step; steps of 0.01 in a are usual, shorter ones in proportion to
    a at the start.

    Verification
    ------------
    tests/unit/test_particle_mesh.py: linear growth, the exact solution for a plane wave until the flows cross, conservation of
    momentum, reversal of time.
    """
    steps = np.atleast_1d(np.asarray(scale_factors, dtype=float))
    if steps.size == 0 or not steps[0] > particles.a or not np.all(np.diff(steps) > 0.0):
        raise ValueError("the scale factors must increase, starting after that of the particles")
    x, p, a = particles.positions.copy(), particles.momenta.copy(), particles.a
    state = particles
    gravity = mesh_force(x, cells, box_size, single_precision=single_precision)
    for a_next in steps:
        middle = float(np.sqrt(a * a_next))
        p += 1.5 * omega_m * _factors(a, middle, e_function)[0] * gravity
        x = np.mod(x + _factors(a, float(a_next), e_function)[1] * p, box_size)
        gravity = mesh_force(x, cells, box_size, single_precision=single_precision)
        p += 1.5 * omega_m * _factors(middle, float(a_next), e_function)[0] * gravity
        a = float(a_next)
        state = Particles(a, x, p)
        if progress is not None:
            progress(state)
    return state
