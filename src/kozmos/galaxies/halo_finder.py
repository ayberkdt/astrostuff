"""Haloes in an N-body simulation: friends of friends, centres and angular momenta in a periodic box, their expected number."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from kozmos._sources import source

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class HaloMembers:
    """Groups of particles, the largest first.

    Attributes
    ----------
    order : ndarray of int
        Indices of all member particles, group after group.
    offsets : ndarray of int, shape (number of groups + 1,)
        Group i consists of ``order[offsets[i]:offsets[i + 1]]``.
    """

    order: NDArray[np.int64]
    offsets: NDArray[np.int64]

    def __len__(self) -> int:
        return self.offsets.size - 1

    @property
    def sizes(self) -> NDArray[np.int64]:
        """Number of particles in each group."""
        return np.diff(self.offsets)

    def members(self, group: int) -> NDArray[np.int64]:
        """Indices of the particles of one group."""
        return self.order[self.offsets[group] : self.offsets[group + 1]]


@source(
    "Porciani2002",
    where="Section 3: groups with a linking length of 0.2 mean particle separations (arXiv:astro-ph/0105123 page 4)",
    status="read",
)
def friends_of_friends(
    positions: ArrayLike, linking_length: float, box_size: float, *, minimum: int = 20
) -> HaloMembers:
    """Group particles: two particles closer than the linking length belong to the same group.

    Parameters
    ----------
    positions : ndarray (3, N)
        Positions in a periodic box, between 0 and ``box_size``.
    linking_length : float
        In the unit of the positions. 0.2 times the mean separation, box_size / N^(1/3), selects regions of about 180
        times the mean density.
    box_size : float
        Side of the box.
    minimum : int, optional
        Smallest number of particles of a group that is returned, default 20.

    Returns
    -------
    HaloMembers

    References
    ----------
    [Porciani2002] section 3.

    Validity
    --------
    Two haloes that touch are joined, and particles that only pass by are included; ``bound_members`` removes these. The
    source finds that 2 to 6 % of the mass is not bound.

    Verification
    ------------
    tests/unit/test_halo_finder.py: brute force on random points, groups across the border of the box.
    """
    x = np.asarray(positions, dtype=float)
    if x.ndim != 2 or x.shape[0] != 3:
        raise ValueError("positions must have the shape (3, N)")
    if not 0.0 < linking_length < 0.5 * box_size:
        raise ValueError("the linking length must be positive and less than half the box")
    n = x.shape[1]
    tree = cKDTree(np.mod(x, box_size).T, boxsize=box_size)
    pairs = tree.query_pairs(linking_length, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    sizes = np.bincount(labels)
    keep = np.flatnonzero(sizes >= minimum)
    keep = keep[np.argsort(-sizes[keep], kind="stable")]
    rank = np.full(sizes.size, keep.size, dtype=np.int64)
    rank[keep] = np.arange(keep.size)
    order = np.argsort(rank[labels], kind="stable")
    offsets = np.concatenate([[0], np.cumsum(sizes[keep])]).astype(np.int64)
    return HaloMembers(order[: offsets[-1]], offsets)


@source(
    "Porciani2002",
    where="Section 3: iterative removal of the most unbound particle (arXiv:astro-ph/0105123 page 4)",
    status="read",
    note="the source also lets a removed particle return if it becomes bound later; the energy includes the expansion of the "
    "box, velocity = peculiar velocity + H r, and the potential is that of the members alone (both this project's)",
)
def bound_members(
    positions: ArrayLike,
    momenta: ArrayLike,
    box_size: float,
    *,
    a: float,
    hubble_ratio: float,
    mass_strength: float,
    softening_length: float,
) -> NDArray[np.bool_]:
    """Find the particles of a group that are gravitationally bound to it.

    E_i = |p_i - p_mean + a^2 (H / H0) (x_i - x_mean)|^2 / (2 a^2) - (g / a) sum_j 1 / sqrt(|x_i - x_j|^2 + s^2)

    The particle with the largest energy is removed as long as it is positive, and the mean position, the mean momentum and
    the potential are updated each time; a removed particle whose energy becomes negative is taken back. Every step lowers
    the total energy of the group, because the kinetic energy of one particle relative to the others enters it with a factor
    n / (n - 1) on leaving and n / (n + 1) on returning; so no group occurs twice and the procedure ends.

    Parameters
    ----------
    positions : ndarray (3, n)
        Comoving positions of the members; the group must be smaller than half the box.
    momenta : ndarray (3, n)
        a^2 dx/dt in units of H0, as in ``particle_mesh.Particles``.
    box_size : float
        Side of the box.
    a : float
        Scale factor.
    hubble_ratio : float
        H / H0 at that time.
    mass_strength : float
        g = G m / H0^2 for the mass m of one particle, in the cube of the unit of length:
        3 Omega_m0 box_size^3 / (8 pi N) for N particles in the box.
    softening_length : float
        s, comoving; about one cell for a particle-mesh simulation.

    Returns
    -------
    ndarray of bool (n,)
        True for the particles that are bound.

    References
    ----------
    [Porciani2002] section 3.

    Validity
    --------
    Groups of up to some 10^4 particles (the time grows as n^2). The energy ignores the matter around the group.

    Verification
    ------------
    tests/unit/test_halo_finder.py: a virialized cluster with fast particles added, a pair that flies apart.
    """
    x, p = np.asarray(positions, dtype=float), np.asarray(momenta, dtype=float)
    if x.shape != p.shape or x.ndim != 2 or x.shape[0] != 3 or x.shape[1] == 0:
        raise ValueError("positions and momenta must have the same shape (3, n)")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p))):
        raise ValueError("positions and momenta must be finite")
    if not (box_size > 0.0 and softening_length > 0.0 and a > 0.0):
        raise ValueError("the size of the box, the softening length and the scale factor must be positive")
    if not (np.isfinite(hubble_ratio) and np.isfinite(mass_strength)):
        raise ValueError("hubble_ratio and mass_strength must be finite")
    n = x.shape[1]
    centre = halo_angular_momentum(x, p, box_size)[0]
    d = x - centre[:, None]
    d -= box_size * np.round(d / box_size)
    s2 = softening_length**2

    def pull(i: int | slice) -> Array:
        """Potential at all particles of the given ones, without the prefactor and the share of the particle itself."""
        r2 = np.sum((d[:, :, None] - d[:, i].reshape(3, 1, -1)) ** 2, axis=0) + s2
        return np.sum(1.0 / np.sqrt(r2), axis=1)

    potential = np.zeros(n)
    for start in range(0, n, 512):
        potential += pull(slice(start, min(start + 512, n)))
    potential -= 1.0 / softening_length  # no particle attracts itself
    inside = np.ones(n, dtype=bool)
    count, sum_x, sum_p = n, d.sum(axis=1), p.sum(axis=1)
    while count > 1:
        velocity = p - (sum_p / count)[:, None] + a**2 * hubble_ratio * (d - (sum_x / count)[:, None])
        energy = np.sum(velocity**2, axis=0) / (2.0 * a**2) - mass_strength / a * potential
        worst = np.where(inside, energy, -np.inf)
        i = int(np.argmax(worst))
        if worst[i] > 0.0:
            change = -1
        else:  # nobody to remove: is there somebody to take back?
            best = np.where(inside, np.inf, energy)
            i = int(np.argmin(best))
            if not best[i] < 0.0:
                break
            change = 1
        inside[i] = change > 0
        count += change
        sum_x, sum_p = sum_x + change * d[:, i], sum_p + change * p[:, i]
        share = pull(slice(i, i + 1))
        share[i] = 0.0
        potential += change * share
    if count < 2:
        inside[:] = False  # a single particle is not a group
    return inside


@source(
    "Porciani2002",
    where="Eq. (1) and (3): angular momentum about the centre of mass (arXiv:astro-ph/0105123 pages 2-3)",
    status="read",
    note="per unit mass; the momentum a^2 dx/dt makes it equal in comoving and in proper coordinates",
)
def halo_angular_momentum(positions: ArrayLike, momenta: ArrayLike, box_size: float) -> tuple[Array, Array]:
    """Compute the centre of mass and the angular momentum per unit mass of a group in a periodic box.

    l = mean of (x - x_mean) x (p - p_mean),  p = a^2 dx/dt

    Parameters
    ----------
    positions : ndarray (3, n)
        Comoving positions of the members; the group must be smaller than half the box.
    momenta : ndarray (3, n)
        a^2 dx/dt, as in ``particle_mesh.Particles``.
    box_size : float
        Side of the box.

    Returns
    -------
    centre : ndarray (3,)
        Centre of mass, inside the box.
    specific_angular_momentum : ndarray (3,)
        In the unit of position times momentum.

    References
    ----------
    [Porciani2002] Eq. (1), (3).

    Validity
    --------
    Equal masses.

    Verification
    ------------
    tests/unit/test_halo_finder.py: a rotating sphere across the border of the box.
    """
    x, p = np.asarray(positions, dtype=float), np.asarray(momenta, dtype=float)
    if x.shape != p.shape or x.ndim != 2 or x.shape[0] != 3 or x.shape[1] == 0:
        raise ValueError("positions and momenta must have the same shape (3, n)")
    # a first centre from the mean direction on a circle, then ordinary means of the nearest images
    phase = 2.0 * np.pi * x / box_size
    centre = np.arctan2(np.sin(phase).mean(axis=1), np.cos(phase).mean(axis=1)) * box_size / (2.0 * np.pi)
    d = x - centre[:, None]
    d -= box_size * np.round(d / box_size)
    shift = d.mean(axis=1)
    d -= shift[:, None]
    momentum = np.cross(d, p - p.mean(axis=1)[:, None], axis=0).mean(axis=1)
    return np.mod(centre + shift, box_size), momentum


@source(
    "Jenkins2001",
    where="Eq. (9): f = 0.315 exp(-|ln(1/sigma) + 0.61|^3.8) for friends-of-friends haloes with a linking length of 0.2 "
    "(arXiv:astro-ph/0005260 page 9)",
    status="read",
)
@source(
    "Warren2006",
    where="Eq. (5), (8): f = A (sigma^-a + b) exp(-c / sigma^2) (arXiv:astro-ph/0506395 pages 2-3)",
    status="read",
)
def halo_multiplicity(sigma: ArrayLike, *, fit: Literal["jenkins", "warren"] = "jenkins") -> Array:
    """Compute the fraction of mass in haloes per unit of ln(1 / sigma): f = (M / rho_mean) dn / dln(1 / sigma).

    Parameters
    ----------
    sigma : float or ndarray
        Standard deviation of the linear density contrast in spheres that contain the mass M on average.
    fit : {"jenkins", "warren"}
        Whose fit to simulations. That of Warren et al. belongs to sizes of haloes that were corrected with
        ``corrected_halo_size``; it has up to 10 % fewer small haloes.

    Returns
    -------
    float or ndarray
        f, dimensionless.

    References
    ----------
    [Jenkins2001] Eq. (9); [Warren2006] Eq. (5), (8).

    Validity
    --------
    Friends-of-friends haloes with a linking length of 0.2 mean separations. "jenkins": -1.2 <= ln(1 / sigma) <= 1.05, better
    than 20 % for matter densities between 0.3 and 1. "warren": for a flat universe with a matter density near 0.3, where
    the simulations scatter by a few per cent around the fit; other parameters change it by 5 to 20 %.

    Verification
    ------------
    tests/unit/test_halo_finder.py: the largest value; the difference between the two fits in Fig. 2 of [Warren2006].
    projects/galaxies/spin_comparison.py: haloes of simulations with two codes.
    """
    s = np.asarray(sigma, dtype=float)
    if fit == "jenkins":
        return 0.315 * np.exp(-(np.abs(0.61 - np.log(s)) ** 3.8))
    if fit == "warren":
        return 0.7234 * (s**-1.625 + 0.2538) * np.exp(-1.1982 / s**2)
    raise ValueError(f"fit must be 'jenkins' or 'warren', not {fit!r}")


@source("Warren2006", where="Eq. (3) (arXiv:astro-ph/0506395 page 2)", status="read")
def corrected_halo_size(particles: ArrayLike) -> Array:
    """Correct the size of a friends-of-friends halo for its finite number of particles.

    corrected = particles (1 - particles^(-0.6))

    Neighbours that happen to lie close to each other link particles outside a halo to it. The fewer particles, the larger
    the effect.

    Parameters
    ----------
    particles : int, float or ndarray
        Number of particles of the group, at least one.

    Returns
    -------
    float or ndarray
        Number of particles of the same halo in a simulation with very many particles.

    References
    ----------
    [Warren2006] Eq. (3).

    Validity
    --------
    A linking length of 0.2 mean separations. Found by leaving out particles of simulations; the source uses it from 400
    particles on, where it takes away 2.7 %.

    Verification
    ------------
    tests/unit/test_halo_finder.py: by hand. projects/galaxies/spin_comparison.py: the same box with eight times more
    particles.
    """
    n = np.asarray(particles, dtype=float)
    if np.any(n < 1.0):
        raise ValueError("a halo has at least one particle")
    return n * (1.0 - n**-0.6)
