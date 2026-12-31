"""Topology of a region of a grid: Euler characteristic, components, tunnels, cavities, and windings of a periodic box.

A region is given by the pixels or voxels that belong to it (a boolean array) and is the union of these closed cubes.
Two cubes of the region are connected when they touch, even in a corner; two cubes of the empty space are connected
when they share a face. This is the only choice for which the region and the space around it do not contradict each
other.

The numbers that count its shape are the Betti numbers: beta_0 components, beta_1 tunnels, beta_2 cavities. In a
periodic box the region can also wind around the box. The set of directions in which it does is a topological
property too (``wrapping_rank``): the moment at which it stops being zero is the percolation threshold.

Method (this project's combination). beta_0 is counted with connected components. The cavities follow from the
components of the empty space by Lefschetz duality: for a region A of the d-torus T,

    beta_(d-1)(A) = beta_0(T - A) - 1 + d - rank[H_1(T - A) -> H_1(T)],

where the last term is the number of independent directions in which the empty space winds around the box; for a
region of ordinary space it is absent and the outside is one component. beta_1 of a three-dimensional region follows
from the Euler characteristic, which is a sum over cells. No matrix is reduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, sparse

from kozmos._sources import source

Array = NDArray[np.float64]
Integers = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class ComponentPersistence:
    """Life of the components of {field >= t} as t falls.

    Attributes
    ----------
    birth : ndarray
        Value at the peak that starts the component, in descending order.
    death : ndarray
        Value at which it merges with a component that has a higher peak; -inf for the one that never does.
    peak : ndarray (n, ndim)
        Grid indices of the peak.
    """

    birth: Array
    death: Array
    peak: Integers

    @property
    def persistence(self) -> Array:
        """birth - death."""
        return self.birth - self.death


def _mask(mask: ArrayLike, periodic: bool) -> NDArray[np.bool_]:
    m = np.asarray(mask)
    if m.dtype != bool:
        raise TypeError("the region must be a boolean array")
    if m.ndim not in (2, 3):
        raise ValueError("the region must have two or three dimensions")
    if min(m.shape) < (3 if periodic else 1):
        raise ValueError("the grid is too small")
    return m


@source(
    "SchmalzingBuchert1997",
    where="Eq. (5)-(10): numbers of cubes, faces, edges and lattice points of the body (arXiv:astro-ph/9702130 page 4)",
    status="read",
)
def cell_counts(mask: ArrayLike, *, periodic: bool = False) -> tuple[int, ...]:
    """Count the cells of a union of closed cubes: (N_0 corners, N_1 edges, N_2 faces, N_3 cubes).

    Parameters
    ----------
    mask : ndarray of bool, two or three dimensions
        Cubes that belong to the region.
    periodic : bool
        If true, opposite sides of the grid are identified.

    Returns
    -------
    tuple of int
        Number of cells of dimension 0 ... d.

    References
    ----------
    [SchmalzingBuchert1997] Eq. (5)-(10).

    Validity
    --------
    With ``periodic``, at least 3 cubes along each axis.

    Verification
    ------------
    tests/unit/test_cubical.py: single cube, full torus.
    """
    m = _mask(mask, periodic)
    d = m.ndim
    if not periodic:
        m = np.pad(m, [(0, 1)] * d)
    counts = [0] * (d + 1)
    for size in range(d + 1):
        for axes in combinations(range(d), size):
            # a cell that is flat along these axes belongs to the region if a cube on either side of it does
            present = m
            for axis in axes:
                present = present | np.roll(present, 1, axis=axis)
            counts[d - size] += int(np.count_nonzero(present))
    return tuple(counts)


@source(
    "Pranav2019",
    where="Eq. (35): chi = beta_0 - beta_1 + beta_2 (arXiv:1812.07310 page 9)",
    status="read",
    note="computed from the cells: chi = N_0 - N_1 + N_2 - N_3; Eq. (24) of the source, the mean for a Gaussian field, is "
    "that of the boundary surface and is twice as large",
)
def euler_characteristic(mask: ArrayLike, *, periodic: bool = False) -> int:
    """Compute the Euler characteristic of a union of closed cubes: chi = N_0 - N_1 + N_2 - N_3.

    Parameters
    ----------
    mask, periodic
        As in ``cell_counts``.

    Returns
    -------
    int
        Components minus tunnels plus cavities.

    References
    ----------
    [Pranav2019] Eq. (35).

    Validity
    --------
    As ``cell_counts``.

    Verification
    ------------
    tests/unit/test_cubical.py; tests/oracle/test_topology_oracle.py: against scikit-image and GUDHI.
    """
    return sum((-1) ** k * n for k, n in enumerate(cell_counts(mask, periodic=periodic)))


class _Windings:
    """Union-find on labels in which every label also stores its position in units of the box."""

    def __init__(self, n: int, d: int):
        self.parent = list(range(n + 1))
        self.shift = [(0,) * d for _ in range(n + 1)]
        self.count = n
        self.loops: set[tuple[int, tuple[int, ...]]] = set()  # a label, and how often a closed path from it winds

    def find(self, i: int) -> tuple[int, tuple[int, ...]]:
        path = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        total = (0,) * len(self.shift[i])
        for j in reversed(path):  # the shift of the label next to the root is final; go outwards
            total = tuple(a + b for a, b in zip(self.shift[j], total, strict=True))
            self.parent[j], self.shift[j] = i, total
        return i, total

    def join(self, a: int, b: int, step: tuple[int, ...]) -> None:
        """Label b, moved by ``step`` boxes, touches label a."""
        (root_a, at_a), (root_b, at_b) = self.find(a), self.find(b)
        gap = tuple(x + s - y for x, s, y in zip(at_a, step, at_b, strict=True))
        if root_a != root_b:
            self.parent[root_b], self.shift[root_b] = root_a, gap
            self.count -= 1
        elif any(gap):
            self.loops.add((a, gap))


def _joined(m: NDArray[np.bool_], periodic: bool, corners: bool) -> tuple[NDArray[np.int32], _Windings]:
    """Labels of the components inside the box, and how they are joined through its sides."""
    d = m.ndim
    structure = ndimage.generate_binary_structure(d, d if corners else 1)
    labels, n = ndimage.label(m, structure)
    windings = _Windings(int(n), d)
    if not periodic or n == 0:
        return labels, windings
    offsets = [o for o in product((-1, 0, 1), repeat=d) if o > (0,) * d and (corners or sum(map(abs, o)) == 1)]
    for offset in offsets:
        for crossing in product(*[(0, 1) if x else (0,) for x in offset]):
            if not any(crossing):
                continue  # inside the box the labels are complete
            here, there = [], []
            for x, crosses, size in zip(offset, crossing, m.shape, strict=True):
                if x == 0:
                    near = far = slice(None)
                elif crosses:
                    near, far = slice(size - 1, size), slice(0, 1)
                else:
                    near, far = slice(0, size - 1), slice(1, size)
                here.append(near if x >= 0 else far)
                there.append(far if x >= 0 else near)
            a, b = labels[tuple(here)].ravel(), labels[tuple(there)].ravel()
            both = (a > 0) & (b > 0)
            step = tuple(x * c for x, c in zip(offset, crossing, strict=True))
            for i, j in np.unique(np.stack([a[both], b[both]], axis=1), axis=0).tolist():
                windings.join(i, j, step)
    return labels, windings


def _components(m: NDArray[np.bool_], periodic: bool, corners: bool) -> tuple[int, int]:
    """Number of components and number of independent directions in which they wind around the box."""
    _, windings = _joined(m, periodic, corners)
    loops = sorted({gap for _, gap in windings.loops})
    return windings.count, int(np.linalg.matrix_rank(np.array(loops))) if loops else 0


@source(
    "NewmanZiff2001",
    where="Section II.D, 'Cluster wrapping': displacement vectors to the root of the cluster "
    "(arXiv:cond-mat/0101295 pages 8-9)",
    status="read",
    note="the source asks whether a cluster wraps; here the wrapping vectors are kept and their rank is counted",
)
def wrapping_rank(mask: ArrayLike, *, corners: bool = True) -> int:
    """Count the independent directions in which a region winds around a periodic box.

    It is the rank of the map H_1(region) -> H_1(torus): 0 if the region consists of islands, 1 for a filament that
    closes on itself around the box, 2 for a sheet, 3 for a network that percolates in every direction.

    Parameters
    ----------
    mask : ndarray of bool, two or three dimensions
        Region of a periodic grid.
    corners : bool
        If true (default) cubes that touch in a corner are connected, as in a union of closed cubes; if false they
        must share a face.

    Returns
    -------
    int
        Between 0 and the number of dimensions.

    References
    ----------
    [NewmanZiff2001] Section II.D.

    Validity
    --------
    At least 3 cubes along each axis.

    Verification
    ------------
    tests/unit/test_cubical.py: the exact wrapping probabilities at the percolation threshold of the square lattice,
    Eq. (15) of the source.
    """
    return _components(_mask(mask, True), True, corners)[1]


@source(
    "NewmanZiff2001",
    where="Section II.D, 'Cluster wrapping': displacement vectors to the root of the cluster "
    "(arXiv:cond-mat/0101295 pages 8-9)",
    status="read",
    note="the displacements unroll a component that crosses the sides of the box; its length is this project's addition",
)
def component_lengths(mask: ArrayLike, *, periodic: bool = False, corners: bool = True) -> Array:
    """Measure how long each connected component is along every axis.

    A component that crosses a side of a periodic box is followed to the other side as if boxes stood in a row, so its
    length can exceed that of the box. If it winds around the box along an axis it has no end there.

    Parameters
    ----------
    mask : ndarray of bool, two or three dimensions
    periodic : bool
        If true, opposite sides of the grid are identified.
    corners : bool
        If true (default) cubes that touch in a corner are connected; if false they must share a face.

    Returns
    -------
    ndarray, shape (components, dimensions)
        Lengths in cells; infinite along the axes around which the component winds.

    References
    ----------
    [NewmanZiff2001] Section II.D.

    Validity
    --------
    Two definitions of percolation meet here: a component as long as the box, and one that winds around it. The first is
    always reached no later than the second when the region grows; in an infinite box they coincide.

    Verification
    ------------
    tests/unit/test_cubical.py: bodies of known length; ``wrapping_rank``.
    """
    m = _mask(mask, periodic)
    labels, windings = _joined(m, periodic, corners)
    size = np.array(m.shape)
    low: dict[int, NDArray[np.int64]] = {}
    high: dict[int, NDArray[np.int64]] = {}
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        root, shift = windings.find(label)
        moved = np.array(shift) * size
        first, last = (np.array([getattr(s, end) for s in box]) + moved for end in ("start", "stop"))
        low[root] = np.minimum(low.get(root, first), first)
        high[root] = np.maximum(high.get(root, last), last)
    lengths = {root: (high[root] - low[root]).astype(float) for root in low}
    for label, gap in windings.loops:
        lengths[windings.find(label)[0]][np.array(gap) != 0] = np.inf
    return np.array(list(lengths.values())).reshape(-1, m.ndim)


@source(
    "Pranav2019",
    where="Section 3.3: beta_0 components, beta_1 tunnels, beta_2 cavities; Eq. (35) (arXiv:1812.07310 pages 8-9)",
    status="read",
    note="the computation by duality is described in the module docstring",
)
def betti_numbers(mask: ArrayLike, *, periodic: bool = False) -> tuple[int, ...]:
    """Compute the Betti numbers of a union of closed cubes: (components, tunnels, cavities, ...).

    Parameters
    ----------
    mask, periodic
        As in ``cell_counts``.

    Returns
    -------
    tuple of int
        beta_0 ... beta_d; beta_d is 1 for a completely filled periodic box and 0 otherwise. Their alternating sum is
        ``euler_characteristic``.

    References
    ----------
    [Pranav2019] Section 3.3, Eq. (35).

    Validity
    --------
    Two or three dimensions; rational homology. In a periodic box of three dimensions the field of the coefficients can
    matter: outside a tube that winds twice around the box before it closes, homology modulo two, as in
    ``persistence_diagram``, has one tunnel and one cavity more.

    Verification
    ------------
    tests/unit/test_cubical.py: bodies with known numbers. tests/oracle/test_topology_oracle.py: random regions
    against the persistent homology of GUDHI, with and without periodic sides.
    """
    m = _mask(mask, periodic)
    d = m.ndim
    if not m.any():
        return (0,) * (d + 1)
    if m.all():
        return tuple(comb(d, k) for k in range(d + 1)) if periodic else (1, *[0] * d)
    components, _ = _components(m, periodic, True)
    if periodic:
        empty, winding = _components(~m, True, False)
        cavities = empty - 1 + d - winding
    else:
        cavities = _components(np.pad(~m, 1, constant_values=True), False, False)[0] - 1
    if d == 2:
        return components, cavities, 0
    tunnels = components + cavities - euler_characteristic(m, periodic=periodic)
    return components, tunnels, cavities, 0


@source(
    "Pranav2019",
    where="Section 3.3: Betti numbers of the superlevel sets as functions of the threshold (arXiv:1812.07310 page 9)",
    status="read",
)
def betti_curves(field: ArrayLike, thresholds: ArrayLike, *, periodic: bool = False) -> Integers:
    """Compute the Betti numbers of {field >= t} for a list of thresholds t.

    Parameters
    ----------
    field : ndarray, two or three dimensions
        Values at the cubes of the grid.
    thresholds : ndarray (n,)
        Thresholds in the units of ``field``.
    periodic : bool
        If true, opposite sides of the grid are identified.

    Returns
    -------
    ndarray (n, d + 1)
        beta_0 ... beta_d for every threshold.

    References
    ----------
    [Pranav2019] Section 3.3.

    Validity
    --------
    As ``betti_numbers``. Structures of the size of a cube are noise: smooth the field first.

    Verification
    ------------
    tests/oracle/test_topology_oracle.py: against GUDHI.
    """
    values = np.asarray(field, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("the field must be finite")
    if np.any(np.isnan(thresholds)):
        raise ValueError("the thresholds must be numbers")
    return np.array([betti_numbers(values >= t, periodic=periodic) for t in np.atleast_1d(thresholds)], dtype=np.int64)


@source(
    "NewmanZiff2001",
    where="Section II.B: weighted union-find, sites added in a given order (arXiv:cond-mat/0101295 pages 5-6)",
    status="read",
    note="the rule that the component with the lower peak ends is the convention of persistent homology; the order of "
    "the merges is taken from the maximum spanning tree of the grid",
)
def component_persistence(
    field: ArrayLike, *, periodic: bool = False, corners: bool = True, smallest: float = 0.0
) -> ComponentPersistence:
    """Follow the components of {field >= t} while t falls: where each starts and where it merges into a higher one.

    A peak that is only noise merges at once; one that stands alone keeps its component over a long range of t. The
    difference birth - death is therefore a measure of its significance that needs no smoothing length.

    Parameters
    ----------
    field : ndarray, one to three dimensions
        Values on the grid. For cavities and minima pass ``-field``.
    periodic : bool
        If true, opposite sides of the grid are identified.
    corners : bool
        If true (default) cells that touch in a corner are neighbours.
    smallest : float
        Components with birth - death not larger than this are left out.

    Returns
    -------
    ComponentPersistence

    References
    ----------
    [NewmanZiff2001] Section II.B.

    Validity
    --------
    Zero-dimensional persistent homology only. Equal values are ordered by their position in the grid.

    Verification
    ------------
    tests/unit/test_cubical.py; tests/oracle/test_topology_oracle.py: against GUDHI.
    """
    values = np.asarray(field, dtype=float)
    if values.ndim not in (1, 2, 3) or values.size == 0:
        raise ValueError("the field must have one to three dimensions and not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("the field must be finite")
    if periodic and min(values.shape) < 3:
        raise ValueError("the grid is too small")
    n, d = values.size, values.ndim
    # rank 1 ... n in ascending order; ties are broken by position, so all ranks differ
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(values, axis=None, kind="stable")] = np.arange(1, n + 1)
    grid = np.arange(n).reshape(values.shape)
    rows, columns = [], []
    for offset in product((-1, 0, 1), repeat=d):
        if offset <= (0,) * d or (not corners and sum(map(abs, offset)) != 1):
            continue
        if periodic:
            here, there = grid, np.roll(grid, [-x for x in offset], axis=tuple(range(d)))
        else:
            here = grid[tuple(slice(max(0, -x), None if x <= 0 else -x) for x in offset)]
            there = grid[tuple(slice(max(0, x), None if x >= 0 else x) for x in offset)]
        rows.append(here.ravel())
        columns.append(there.ravel())
    i, j = np.concatenate(rows), np.concatenate(columns)
    # an edge exists as soon as both ends do; the merges are the edges of the maximum spanning tree
    cost = n + 1.0 - np.minimum(rank[i], rank[j])
    graph = sparse.coo_matrix((cost, (i, j)), shape=(n, n)).tocsr()
    tree = sparse.csgraph.minimum_spanning_tree(graph).tocoo()
    order = np.argsort(tree.data, kind="stable")
    parent = np.arange(n).tolist()
    ranks, flat = rank.tolist(), values.ravel()
    birth, death = [], []
    peak = []

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in zip(tree.row[order].tolist(), tree.col[order].tolist(), strict=True):
        ra, rb = find(a), find(b)  # every root is the peak of its component
        if ranks[ra] < ranks[rb]:
            ra, rb = rb, ra
        level = flat[a] if ranks[a] < ranks[b] else flat[b]
        parent[rb] = ra
        if flat[rb] - level > smallest:
            birth.append(flat[rb])
            death.append(level)
            peak.append(rb)
    top = int(np.argmax(rank))
    birth, death, peak = [flat[top], *birth], [-np.inf, *death], [top, *peak]
    order = np.argsort(-np.array(birth), kind="stable")
    return ComponentPersistence(
        np.array(birth)[order],
        np.array(death)[order],
        np.stack(np.unravel_index(np.array(peak)[order], values.shape), axis=1).astype(np.int64),
    )
