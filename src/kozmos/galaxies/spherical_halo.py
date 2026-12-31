"""Haloes as spheres around peaks of the density, and their spin with the error that a finite number of particles causes.

Groups of friends (``halo_finder``) have any shape, and two haloes that touch are one group. Published spin parameters belong
to spheres: around the densest place, as large as the mean density inside reaches a given multiple of the mean density of
the universe. A sphere contains matter that only falls through, and its angular momentum is the mean over few particles
that move fast and in all directions; both widen the distribution of the spins of a sample. The functions here return
what is needed to take the two effects apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from kozmos._sources import source
from kozmos.galaxies.halo_finder import HaloMembers

Array = NDArray[np.float64]
Integers = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class SphericalHalo:
    """A sphere around a peak of the density.

    Attributes
    ----------
    centre : ndarray, shape (3,)
        Position of the densest particle.
    radius : float
        Distance of the outermost particle.
    members : ndarray of int
        Indices of the particles inside, the nearest first.
    """

    centre: Array
    radius: float
    members: Integers


@dataclass(frozen=True, slots=True)
class HaloSpin:
    """Spin parameter of a halo and what limits it.

    Attributes
    ----------
    spin : float
        lambda' = J / (sqrt(2) M V R).
    error : float
        Standard error of the spin from the finite number of particles.
    noise : float
        Length of the random part of the spin as a vector: a halo without any rotation has this spin on average (root mean
        square).
    bound_share : float
        Share of the particles that are bound to the halo.
    offset : float
        Distance between the centre of mass and the densest place, in units of the radius; large after a merger.
    """

    spin: float
    error: float
    noise: float
    bound_share: float
    offset: float


class _Cells:
    """Particles of a periodic box sorted into cells, to find those near a point with little memory."""

    def __init__(self, x: NDArray[np.floating], box: float, per_side: int) -> None:
        self.x, self.box, self.n = x, box, per_side
        cell = np.zeros(x.shape[1], dtype=np.int64)
        for axis in range(3):
            cell = cell * per_side + np.mod((x[axis] * (per_side / box)).astype(np.int64), per_side)
        self.order = np.argsort(cell, kind="stable")
        self.start = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=per_side**3))])

    def around(self, point: Array, radius: float) -> tuple[Integers, Array]:
        """Indices of the particles within the radius, by distance, and their positions relative to the point (3, n)."""
        side = self.box / self.n
        near = [
            np.unique(
                np.arange(np.floor((p - radius) / side), np.floor((p + radius) / side) + 1).astype(np.int64) % self.n
            )
            for p in point
        ]
        cells = ((near[0][:, None, None] * self.n + near[1][:, None]) * self.n + near[2]).ravel()
        who = np.concatenate([self.order[self.start[c] : self.start[c + 1]] for c in cells])
        d = self.x[:, who].astype(float) - point[:, None]
        d -= self.box * np.round(d / self.box)
        r2 = np.sum(d**2, axis=0)
        inside = np.flatnonzero(r2 <= radius**2)
        inside = inside[np.argsort(r2[inside], kind="stable")]
        return who[inside], d[:, inside]


@source(
    "Bullock2001",
    where="Section 2.1: distinct haloes, virial radius from the mean overdensity (arXiv:astro-ph/0011001 page 3)",
    status="read",
    note="the search for the centres is this project's: the particle with the nearest 24th neighbour in a group of friends, "
    "then the densest one outside of the spheres found so far",
)
def spherical_haloes(
    positions: ArrayLike,
    box_size: float,
    overdensity: float,
    groups: HaloMembers,
    *,
    minimum: int = 1000,
    neighbours: int = 24,
    peaks: int = 12,
) -> list[SphericalHalo]:
    """Find the distinct spherical haloes in a simulation.

    A sphere ends where the mean density inside falls below ``overdensity`` times the mean density of the box, for the last
    time. A halo is distinct if its centre does not lie inside a larger one.

    Parameters
    ----------
    positions : ndarray (3, N)
        Positions in a periodic box, between 0 and ``box_size``.
    box_size : float
        Side of the box.
    overdensity : float
        Mean density of a halo in units of the mean density of the box.
    groups : HaloMembers
        Groups of friends in which to look for centres; they should go down to about half of ``minimum``.
    minimum : int
        Smallest number of particles in a halo.
    neighbours : int
        Number of neighbours whose distance measures the density.
    peaks : int
        Largest number of centres that are tried in one group.

    Returns
    -------
    list of SphericalHalo
        The largest first.

    Raises
    ------
    ValueError
        If the positions do not have the shape (3, N) or the overdensity is not larger than 1.

    References
    ----------
    [Bullock2001] section 2.1.

    Validity
    --------
    Spheres smaller than a quarter of the box. A halo in the middle of a merger is one sphere around its denser part.

    Verification
    ------------
    tests/unit/test_spherical_halo.py: spheres of known size, a pair, a small one inside a large one, the border of the box.
    """
    x = np.asarray(positions)
    if x.ndim != 2 or x.shape[0] != 3:
        raise ValueError("positions must have the shape (3, N)")
    if not overdensity > 1.0:
        raise ValueError("the overdensity must be larger than 1")
    spacing = box_size / x.shape[1] ** (1.0 / 3.0)
    cells = _Cells(x, box_size, int(np.clip(x.shape[1] ** (1.0 / 3.0) / 4.0, 4, 100)))

    def radius_of(count: int) -> float:
        return float(spacing * (3.0 * count / (4.0 * np.pi * overdensity)) ** (1.0 / 3.0))

    found: list[tuple[int, float, Array]] = []
    for g in np.flatnonzero(groups.sizes >= max(0.5 * minimum, neighbours + 1)):
        who = groups.members(int(g))
        y = x[:, who].astype(float) - x[:, who[:1]]
        y -= box_size * np.round(y / box_size)
        density = -cKDTree(y.T).query(y.T, k=neighbours + 1)[0][:, -1]
        free = np.ones(who.size, dtype=bool)
        for _ in range(peaks):
            if free.sum() < 0.5 * minimum:
                break
            i = int(np.argmax(np.where(free, density, -np.inf)))
            centre = x[:, who[i]].astype(float)
            reach = 1.5 * radius_of(max(who.size, 4 * minimum))
            _, d = cells.around(centre, min(reach, 0.49 * box_size))
            r = np.sqrt(np.sum(d**2, axis=0))
            inside = np.arange(1, r.size + 1) / (4.0 / 3.0 * np.pi * np.maximum(r, 1e-9 * spacing) ** 3) * spacing**3
            dense = np.flatnonzero(inside >= overdensity)
            free[i] = False
            if dense.size:
                count, radius = int(dense[-1]) + 1, float(r[dense[-1]])
                free &= np.sum((y - y[:, [i]]) ** 2, axis=0) >= radius**2
                if count >= minimum:
                    found.append((count, radius, centre))
    out: list[SphericalHalo] = []
    for count, radius, centre in sorted(found, key=lambda h: -h[0]):
        gaps = [h.centre - centre - box_size * np.round((h.centre - centre) / box_size) for h in out]
        if all(np.linalg.norm(gap) >= h.radius for gap, h in zip(gaps, out, strict=True)):
            out.append(SphericalHalo(centre, radius, cells.around(centre, radius * (1.0 + 1e-9))[0][:count]))
    return out


@source(
    "Bullock2001",
    where="Eq. (4), (5): angular momentum about the centre of mass, lambda' = J / (sqrt 2 M V R) (arXiv:astro-ph/0011001 page 3)",
    status="read",
    note="the error is the scatter of the contributions of single particles divided by the root of their number, and the "
    "potential of the test for bound particles is that of a sphere, both this project's",
)
def halo_spin(
    positions: ArrayLike,
    momenta: ArrayLike,
    halo: SphericalHalo,
    box_size: float,
    *,
    a: float,
    hubble_ratio: float,
    mass_strength: float,
    softening_length: float,
    bound: bool = True,
) -> HaloSpin:
    """Measure the spin parameter of a spherical halo.

    Parameters
    ----------
    positions, momenta : ndarray (3, N)
        All particles of the simulation: comoving positions, and a^2 dx/dt in units of H0.
    halo : SphericalHalo
        From ``spherical_haloes``.
    box_size : float
        Side of the box.
    a, hubble_ratio : float
        Scale factor, and H / H0 at that time.
    mass_strength : float
        G m / H0^2 for the mass m of one particle, in the cube of the unit of length: 3 Omega_m0 box_size^3 / (8 pi N).
    softening_length : float
        Distance, comoving, below which the potential does not grow.
    bound : bool
        If true (default) only particles that are bound to the halo count for the angular momentum. Mass and radius are those
        of the whole sphere in both cases.

    Returns
    -------
    HaloSpin

    Raises
    ------
    ValueError
        If fewer than ten particles are left.

    References
    ----------
    [Bullock2001] Eq. (4), (5).

    Validity
    --------
    The error assumes particles that are independent of each other. For a halo of n particles the noise is about 0.4 / sqrt(n)
    whatever its rotation: 0.013 for 1000 particles, a third of a typical spin.

    Verification
    ------------
    tests/unit/test_spherical_halo.py: a sphere with known rotation; the scatter over many realizations; fast particles added.
    """
    if not (a > 0.0 and np.isfinite(hubble_ratio)):
        raise ValueError("the scale factor must be positive and the expansion rate finite")
    if not (box_size > 0.0 and softening_length >= 0.0 and mass_strength >= 0.0):
        raise ValueError("the box must have a positive size, and mass and softening length must not be negative")
    x, p = np.asarray(positions), np.asarray(momenta)
    d = x[:, halo.members].astype(float) - halo.centre[:, None]
    d -= box_size * np.round(d / box_size)
    q = p[:, halo.members].astype(float)
    n = halo.members.size
    r = np.maximum(np.sqrt(np.sum(d**2, axis=0)), softening_length)
    outer = np.cumsum((1.0 / r)[::-1])[::-1] - 1.0 / r
    depth = mass_strength / a * (np.arange(n) / r + outer)  # the members are sorted by distance
    kept = np.ones(n, dtype=bool)
    speed = q + a**2 * hubble_ratio * d
    for _ in range(100):
        relative = speed - speed[:, kept].mean(axis=1, keepdims=True)
        still = np.sum(relative**2, axis=0) / (2.0 * a**2) < depth
        if np.array_equal(still, kept) or still.sum() < 10:
            break
        kept = still
    share = float(kept.mean())
    chosen = kept if bound else np.ones(n, dtype=bool)
    if chosen.sum() < 10:
        raise ValueError("fewer than ten particles are left")
    d1 = d[:, chosen] - d[:, chosen].mean(axis=1, keepdims=True)
    q1 = q[:, chosen] - q[:, chosen].mean(axis=1, keepdims=True)
    single = np.cross(d1.T, q1.T) / np.sqrt(2.0 * mass_strength * n * a * halo.radius)
    total = single.mean(axis=0)
    spin = float(np.linalg.norm(total))
    covariance = np.cov(single.T) / len(single)
    along = total / spin if spin > 0.0 else np.array([0.0, 0.0, 1.0])
    return HaloSpin(
        spin=spin,
        error=float(np.sqrt(along @ covariance @ along)),
        noise=float(np.sqrt(np.trace(covariance))),
        bound_share=share,
        offset=float(np.linalg.norm(d.mean(axis=1)) / halo.radius),
    )
