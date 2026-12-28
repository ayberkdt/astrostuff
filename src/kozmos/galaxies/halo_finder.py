"""Haloes in an N-body simulation: friends of friends, centres and angular momenta in a periodic box, their expected number."""

from __future__ import annotations

from dataclasses import dataclass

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
    Two haloes that touch are joined, and particles that only pass by are included: the source removes these and finds
    that 2 to 6 % of the mass is not bound.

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
def halo_multiplicity(sigma: ArrayLike) -> Array:
    """Compute the fraction of mass in haloes per unit of ln(1 / sigma): f = (M / rho_mean) dn / dln(1 / sigma).

    Parameters
    ----------
    sigma : float or ndarray
        Standard deviation of the linear density contrast in spheres that contain the mass M on average.

    Returns
    -------
    float or ndarray
        f, dimensionless.

    References
    ----------
    [Jenkins2001] Eq. (9).

    Validity
    --------
    -1.2 <= ln(1 / sigma) <= 1.05, better than 20 % for matter densities between 0.3 and 1.

    Verification
    ------------
    tests/unit/test_halo_finder.py: the largest value; projects/galaxies/halo_spin.py: haloes of a simulation.
    """
    s = np.asarray(sigma, dtype=float)
    return 0.315 * np.exp(-(np.abs(0.61 - np.log(s)) ** 3.8))[()]
