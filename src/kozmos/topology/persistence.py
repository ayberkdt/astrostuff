"""Persistent homology of a field on a grid: the levels at which components, tunnels and cavities appear and disappear.

While the level t falls, the region {field >= t} grows. New pieces appear, pieces merge, rings close, holes are filled.
Persistent homology gives every feature the level of its birth and that of its death; the difference says how much the
field would have to change for the feature to vanish. The Betti numbers of the region at any level follow by counting.

Method. The grid is a complex of cells: points, edges, squares and cubes. Every cell belongs to the voxel that brings it
into the region, and within the cells of one voxel those that change nothing are matched in pairs (a discrete gradient,
[Reininghaus2012] algorithm 1). What is left, the critical cells, are the discrete counterparts of the maxima, saddles
and minima of the field, a small share of all cells for a field that is smooth on the scale of the grid. The gradient
leads from every saddle to the extrema beside it along paths that do not branch, which are followed for all voxels at
once, and from one kind of saddle to the other, in three dimensions, along paths that do, which are followed with every
partial result kept. Components and cavities are then paired by the rule that the elder one lives on, and tunnels by
reducing a matrix of critical cells over the field with two elements.

Regions made of closed cubes (cells touch in corners) and regions whose cubes are connected through faces only are
complements of each other; the persistence of one follows from that of the other by duality ([Bleile2022]).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from kozmos._sources import source

Array = NDArray[np.float64]
Integers = NDArray[np.int64]
Ranks = NDArray[np.int32]
Booleans = NDArray[np.bool_]

_CRITICAL, _ABSENT = -1, -2


@dataclass(frozen=True)
class PersistenceDiagram:
    """Birth and death of the topological features of the regions {field >= level} or {field <= level} of a grid.

    Attributes
    ----------
    dimension : ndarray of int
        0 for a component, 1 for a tunnel (in two dimensions a hole), 2 for a cavity, 3 for the full periodic box.
    birth, death : ndarray
        Level at which the feature appears, and at which it is gone. A feature that never ends has the death -inf (+inf if
        the level rises). Sorted by dimension, then by the length of the life.
    birth_cell, death_cell : ndarray of int
        Index of the voxel, in the flattened field, that brings the feature or ends it; -1 for one that never ends.
    """

    dimension: Integers
    birth: Array
    death: Array
    birth_cell: Integers
    death_cell: Integers

    def __len__(self) -> int:
        """Number of features."""
        return len(self.dimension)

    @cached_property
    def winding_levels(self) -> Array:
        """Levels at which the region begins to wind around a periodic box: in one, then two, then three directions.

        They are the births of the tunnels that never end. In a box without periodic sides there are none.
        """
        never = (self.dimension == 1) & ~np.isfinite(self.death)
        rising = bool(np.any(self.death == np.inf))
        levels = np.sort(self.birth[never])
        return levels if rising else levels[::-1]

    @cached_property
    def persistence(self) -> Array:
        """Length of the life, abs(birth - death); infinite for features that never end."""
        return np.abs(self.birth - self.death)

    def of_dimension(self, dimension: int, least: float = 0.0) -> Array:
        """Return (birth, death) of the features of one dimension that live longer than ``least``, shape (n, 2)."""
        chosen = (self.dimension == dimension) & (self.persistence > least)
        return np.column_stack([self.birth[chosen], self.death[chosen]])

    def betti_numbers(self, levels: ArrayLike) -> Integers:
        """Return the number of features of every dimension at each level, shape (levels, 4)."""
        t = np.atleast_1d(np.asarray(levels, dtype=float))[:, None]
        falling = np.where(self.birth >= self.death, 1.0, -1.0)
        alive = (falling * t <= falling * self.birth) & (falling * t > falling * self.death)
        return np.stack([alive[:, self.dimension == k].sum(axis=1) for k in range(4)], axis=1).astype(np.int64)


@lru_cache(maxsize=2)
def _directions(d: int) -> tuple[NDArray[np.int64], dict[tuple[int, ...], int], tuple[tuple[int, ...], ...]]:
    """Directions of the cells around a point, (0, 0, 0) first and sorted by dimension; their numbers; their faces."""
    every = sorted(product((-1, 0, 1), repeat=d), key=lambda v: (sum(map(abs, v)), v))
    number = {v: i for i, v in enumerate(every)}
    faces = tuple(tuple(number[(*v[:a], 0, *v[a + 1 :])] for a in range(d) if v[a]) for v in every)
    return np.array(every), number, faces


@lru_cache(maxsize=200_000)
def _matching(d: int, code: int) -> tuple[int, ...]:
    """Pair the cells that enter with one point ([Reininghaus2012] algorithm 1, lines 3 to 25).

    Bit i of the code says whether direction i + 1 enters. The value for each direction is its partner, _CRITICAL or
    _ABSENT; the point itself has the number 0.
    """
    directions, _, faces = _directions(d)
    size = np.abs(directions).sum(axis=1)
    present = [i for i in range(1, len(directions)) if code >> (i - 1) & 1]
    partner = [_ABSENT] * len(directions)
    if not present:
        partner[0] = _CRITICAL
        return tuple(partner)
    cofaces: dict[int, list[int]] = {i: [] for i in present}
    for i in present:
        for f in faces[i]:
            if f:
                cofaces[f].append(i)
    first = present[0]  # an edge: the directions are sorted by dimension
    partner[0], partner[first] = first, 0
    waiting = {i for i in present if i != first}  # neither paired nor critical

    def open_faces(i: int) -> list[int]:
        return [f for f in faces[i] if f in waiting]

    zero = {i for i in waiting if size[i] == 1}
    one = {i for i in cofaces[first] if len(open_faces(i)) == 1}
    while one or zero:
        while one:
            cell = min(one)
            one.discard(cell)
            if cell not in waiting:
                continue
            free = open_faces(cell)
            if not free:
                zero.add(cell)
                continue
            face = free[0]
            partner[face], partner[cell] = cell, face
            waiting -= {face, cell}
            zero.discard(face)
            one |= {c for part in (cell, face) for c in cofaces[part] if c in waiting and len(open_faces(c)) == 1}
        if zero:
            cell = min(zero)
            zero.discard(cell)
            if cell in waiting:
                partner[cell] = _CRITICAL
                waiting.discard(cell)
                one |= {c for c in cofaces[cell] if c in waiting and len(open_faces(c)) == 1}
    return tuple(partner)


class _Elders:
    """Union-find in which the member with the smallest seniority number represents its set."""

    def __init__(self, seniority: list[int]) -> None:
        self.parent = list(range(len(seniority)))
        self.seniority = seniority

    def find(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(self, i: int, j: int) -> int:
        """Join two sets and return the representative that is one no more, or -1 if they were one already."""
        a, b = self.find(i), self.find(j)
        if a == b:
            return -1
        if self.seniority[a] > self.seniority[b]:
            a, b = b, a
        self.parent[b] = a
        return b


def _follow(target: NDArray[np.int64]) -> NDArray[np.int64]:
    """End of the path i -> target[i] -> ... for all i at once."""
    while True:
        further = target[target]
        if np.array_equal(further, target):
            return target
        target = further


class _Gradient:
    """Discrete gradient of a field on a periodic grid of points, and the persistence of its sublevel sets.

    ``rank`` orders the points. Points that are not ``inside`` form a frame around the field. If their rank is -1, chains are
    taken modulo the frame; if it is larger than all others, no cell of the complex touches it.
    """

    def __init__(self, rank: Ranks, inside: Booleans) -> None:
        self.shape, self.d = rank.shape, rank.ndim
        self.rank = rank.ravel()
        self.inside = inside.ravel()
        self.directions, self.number, self.faces = _directions(self.d)
        axes = tuple(range(self.d))
        code = np.zeros(self.shape, dtype=np.int32)  # bit i - 1: the cell in direction i enters with the point
        for i in range(1, len(self.directions)):
            here = np.roll(rank, (-self.directions[i]).tolist(), axes) < rank
            for f in self.faces[i]:
                if f:
                    here &= (code >> (f - 1) & 1).astype(bool)
            code |= here.astype(np.int32) << (i - 1)
        patterns, pattern = np.unique(code, return_inverse=True)
        self.pattern = pattern.ravel().astype(np.int32)
        self.partner = np.array([_matching(self.d, int(c)) for c in patterns], dtype=np.int8)

    def step(self, points: NDArray[np.int64], v: ArrayLike) -> NDArray[np.int64]:
        """Index of the point at the distance v on the periodic grid."""
        index = np.zeros(points.shape, dtype=np.int64)
        for x, n, by in zip(np.unravel_index(points, self.shape), self.shape, np.asarray(v).tolist(), strict=True):
            index = index * n + np.mod(x + by, n)
        return index

    def critical(self, size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Points and directions of the critical cells of one dimension, in the order in which they enter."""
        points, directions = [], []
        for i in np.flatnonzero(np.abs(self.directions).sum(axis=1) == size):
            at = np.flatnonzero((self.partner[self.pattern, i] == _CRITICAL) & self.inside)
            points.append(at)
            directions.append(np.full(at.size, i))
        p, c = np.concatenate(points), np.concatenate(directions)
        order = np.lexsort((c, self.rank[p]))
        return p[order], c[order]

    def bottom_ends(self, points: NDArray[np.int64], directions: NDArray[np.int64]) -> NDArray[np.int64]:
        """The two critical points below each critical edge; -1 for the frame. Shape (edges, 2)."""
        target = np.arange(self.rank.size)
        for i in range(1, 2 * self.d + 1):
            at = np.flatnonzero((self.partner[self.pattern, 0] == i) & self.inside)
            target[at] = self.step(at, self.directions[i])
        end = _follow(target)
        end = np.where(self.inside[end], end, -1)
        other = np.empty_like(points)
        for i in range(1, 2 * self.d + 1):
            chosen = directions == i
            other[chosen] = self.step(points[chosen], self.directions[i])
        return np.column_stack([end[points], end[other]])

    def _corner(self, points: NDArray[np.int64], v: NDArray[np.int64]) -> NDArray[np.int64]:
        """Number of a cell of full dimension: the index of its lowest corner."""
        return self.step(points, np.minimum(v, 0))

    def top_ends(
        self, points: NDArray[np.int64], directions: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], dict[int, tuple[int, int]]]:
        """The two critical cells of full dimension above each critical facet; -1 for the frame.

        Also the point and the direction of every critical cell of full dimension, by its number.
        """
        target = np.full(self.rank.size, -1, dtype=np.int64)
        critical = {}
        size = np.abs(self.directions).sum(axis=1)
        for i in np.flatnonzero(size == self.d):
            v = self.directions[i]
            partner = self.partner[self.pattern, i]
            at = np.flatnonzero((partner == _CRITICAL) & self.inside)
            cells = self._corner(at, v)
            target[cells] = cells
            critical |= {int(c): (int(p), int(i)) for c, p in zip(cells, at, strict=True)}
            for f in self.faces[i]:
                at = np.flatnonzero((partner == f) & self.inside)
                axis = int(np.flatnonzero(self.directions[f] != v)[0])
                beyond = v.copy()
                beyond[axis] = -v[axis]
                target[self._corner(at, v)] = self._corner(at, beyond)
        frame = self.rank.size  # paths that leave the complex end here
        target = np.append(np.where(target < 0, frame, target), frame)
        end = _follow(target)
        end = np.where(end == frame, -1, end)
        out = np.empty((points.size, 2), dtype=np.int64)
        for i in np.unique(directions):
            chosen = np.flatnonzero(directions == i)
            v = self.directions[i]
            axis = int(np.flatnonzero(v == 0)[0])
            for side in (0, 1):
                w = v.copy()
                w[axis] = 2 * side - 1
                out[chosen, side] = end[self._corner(points[chosen], w)]
        return out, critical


def _descend(gradient: _Gradient, squares: list[tuple[int, int]], edge_number: dict[int, int]) -> list[frozenset[int]]:
    """Critical edges below each critical square in three dimensions, an odd number of paths away.

    A cell is the point times 27 plus the direction. ``edge_number`` has the critical edges that count.
    """
    directions, number, faces = gradient.directions, gradient.number, gradient.faces
    pattern, rank, inside = (memoryview(x) for x in (gradient.pattern, gradient.rank, gradient.inside))
    partner = gradient.partner.tolist()
    n0, n1, n2 = gradient.shape
    steps = [tuple(v) for v in directions.tolist()]
    reverse = [number[tuple((-v).tolist())] for v in directions]
    empty: frozenset[int] = frozenset()
    known: dict[int, frozenset[int]] = {}

    def step(point: int, direction: int) -> int:
        x, z = divmod(point, n2)
        x, y = divmod(x, n1)
        a, b, c = steps[direction]
        return ((x + a) % n0 * n1 + (y + b) % n1) * n2 + (z + c) % n2

    def boundary(point: int, square: int) -> list[int]:
        """The edges at the point, and the two away from it: from the end of one along the direction of the other."""
        a, b = faces[square]
        cells = [point * 27 + a, point * 27 + b]
        far = step(step(point, a), b)
        for first, second in ((a, b), (b, a)):
            start = step(point, first)
            cells.append(start * 27 + second if rank[start] > rank[far] else far * 27 + reverse[second])
        return cells

    def below(cell: int) -> frozenset[int]:
        stack = [cell]
        while stack:
            current = stack[-1]
            if current in known:
                stack.pop()
                continue
            point, edge = divmod(current, 27)
            square = partner[pattern[point]][edge]
            if square <= 0 or not inside[point]:  # critical, paired with a point, or part of the frame
                counted = square == _CRITICAL and inside[point] and current in edge_number
                known[current] = frozenset((edge_number[current],)) if counted else empty
                stack.pop()
                continue
            others = [c for c in boundary(point, square) if c != current]
            missing = [c for c in others if c not in known]
            if missing:
                stack.extend(missing)
                continue
            result = empty
            for c in others:
                part = known[c]
                if part:
                    result = part if not result else result ^ part
            known[current] = result
            stack.pop()
        return known[cell]

    out = []
    for point, square in squares:
        total = empty
        for cell in boundary(point, square):
            total ^= below(cell)
        out.append(total)
    return out


Pairs = list[tuple[int, int, int]]


def _sublevel_pairs(rank: Ranks, inside: Booleans) -> tuple[Pairs, list[tuple[int, int]]]:
    """Pairs (dimension, point of birth, point of death) and unpaired cells (dimension, point) of a discrete gradient."""
    g = _Gradient(rank, inside)
    d = g.d
    pairs: Pairs = []
    lonely: list[tuple[int, int]] = []

    # components: critical edges join critical points
    minima, _ = g.critical(0)
    edge_points, edge_directions = g.critical(1)
    ends = g.bottom_ends(edge_points, edge_directions)
    place = np.full(g.rank.size + 1, len(minima), dtype=np.int64)  # the frame, index -1, is the eldest
    place[minima] = np.arange(len(minima))
    elders = _Elders([*range(1, len(minima) + 1), 0])
    closing = np.ones(len(edge_points), dtype=bool)  # edges that close a ring in place of joining two components
    for e, (a, b) in enumerate(place[ends].tolist()):
        lost = elders.merge(a, b)
        if lost >= 0:
            pairs.append((0, int(minima[lost]), int(edge_points[e])))
            closing[e] = False
    frame = elders.find(len(minima))
    touched = bool(np.any(ends == -1))
    lonely += [(0, int(p)) for i, p in enumerate(minima) if elders.find(i) == i and not (touched and i == frame)]

    # cells of full dimension fill cavities: the same from above
    facet_points, facet_directions = (edge_points, edge_directions) if d == 2 else g.critical(2)
    ends, top = g.top_ends(facet_points, facet_directions)
    cells = sorted(top, key=lambda c: (-int(g.rank[top[c][0]]), -top[c][1]))
    place = np.full(g.rank.size + 1, len(cells), dtype=np.int64)
    place[cells] = np.arange(len(cells))
    outside = bool(np.any(ends == -1))
    elders = _Elders([*range(1, len(cells) + 1), 0])
    filled = np.zeros(len(facet_points), dtype=bool)
    for f in range(len(facet_points) - 1, -1, -1):
        lost = elders.merge(int(place[ends[f, 0]]), int(place[ends[f, 1]]))
        if lost >= 0:
            pairs.append((d - 1, int(facet_points[f]), top[cells[lost]][0]))
            filled[f] = True
    frame = elders.find(len(cells))
    lonely += [(d, top[c][0]) for i, c in enumerate(cells) if elders.find(i) == i and not (outside and i == frame)]
    if d == 2:
        lonely += [(1, int(p)) for p in edge_points[closing & ~filled]]
        return pairs, lonely

    # tunnels: reduce the boundary of the squares that close no cavity, modulo two, on the edges that close a ring
    rings = np.flatnonzero(closing)
    numbers = {int(edge_points[e]) * 27 + int(edge_directions[e]): i for i, e in enumerate(rings)}
    chosen = np.flatnonzero(~filled)
    squares = list(zip(facet_points[chosen].tolist(), facet_directions[chosen].tolist(), strict=True))
    owner: dict[int, int] = {}
    for (point, _), boundary in zip(squares, _descend(g, squares, numbers), strict=True):
        column = 0
        for e in boundary:
            column |= 1 << e
        while column:
            last = column.bit_length() - 1
            if last not in owner:
                owner[last] = column
                pairs.append((1, int(edge_points[rings[last]]), point))
                break
            column ^= owner[last]
        else:
            lonely.append((2, point))
    lonely += [(1, int(edge_points[e])) for i, e in enumerate(rings) if i not in owner]
    return pairs, lonely


def _ranks(field: ArrayLike, periodic: bool) -> tuple[Array, Ranks]:
    """Checked values, and the place of each one in ascending order; equal values are ordered by their position."""
    values = np.asarray(field, dtype=float)
    if values.ndim not in (2, 3):
        raise ValueError("the field must have two or three dimensions")
    if min(values.shape) < (3 if periodic else 2):
        raise ValueError("the grid is too small")
    if not np.all(np.isfinite(values)):
        raise ValueError("the field must be finite")
    rank = np.empty(values.size, dtype=np.int32)
    rank[np.argsort(values, axis=None, kind="stable")] = np.arange(values.size, dtype=np.int32)
    return values, rank.reshape(values.shape)


@source(
    "Reininghaus2012",
    where="Algorithm 1: the gradient, one lower star after the other (arXiv:1208.6523 page 5)",
    status="read",
)
@source(
    "Bleile2022",
    where="Theorem 6.1: [p, q) in dimension k becomes [-q, -p) in dimension d - k - 1 (arXiv:2102.11397 page 16)",
    status="read",
    note="the frame around the field is divided out in place of a layer of large values; on a periodic grid the dimension "
    "k of a feature that never ends becomes d - k",
)
def persistence_diagram(
    field: ArrayLike, *, periodic: bool = False, corners: bool = True, falling: bool = True
) -> PersistenceDiagram:
    """Compute the persistent homology of the regions {field >= t} while t falls, or {field <= t} while it rises.

    Parameters
    ----------
    field : ndarray, two or three dimensions
        Values on the grid.
    periodic : bool
        If true, opposite sides of the grid are identified.
    corners : bool
        If true (default) cubes that touch in a corner are connected, as in a union of closed cubes; if false they
        must share a face.
    falling : bool
        If true (default) the region is {field >= t}, otherwise {field <= t}.

    Returns
    -------
    PersistenceDiagram
        Every feature with a life longer than zero, in all dimensions; homology modulo two (see ``betti_numbers`` for the
        rare regions of a periodic box in which this makes a difference).

    Raises
    ------
    ValueError
        If the field has another number of dimensions, is not finite, or has fewer than 2 (periodic: 3) voxels along an axis.

    References
    ----------
    [Reininghaus2012] algorithm 1; [Bleile2022] theorem 6.1.

    Validity
    --------
    Exact for the grid, whatever the field; the time depends on it. A Gaussian field that is smooth over 2.5 voxels takes
    5 s for 128^3 voxels on one core, noise without any smoothing about 1 s for 40^3. Equal values are ordered by their
    position, and what lives only between equal values is left out. A grid adds features of its own to a smooth field where
    a valley or a ridge runs obliquely to its axes; their life is short, about the change of the slope over one voxel.

    Verification
    ------------
    tests/unit/test_persistence.py: bodies with known features; Betti numbers, components and windings of random fields as
    counted by the other functions of this package. tests/oracle/test_topology_oracle.py: against GUDHI.
    """
    values, rank = _ranks(field, periodic)
    if falling != corners:  # sublevel sets of the negative field; the order of equal values is reversed with it
        rank = values.size - 1 - rank
    inside = np.ones(values.shape, dtype=bool)
    if not periodic:
        frame = [(0, 1)] * values.ndim
        rank = np.pad(rank, frame, constant_values=-1 if corners else values.size)
        inside = np.pad(inside, frame, constant_values=False)
    place = np.full(rank.size, -1, dtype=np.int64)
    place[inside.ravel()] = np.arange(values.size)
    pairs, lonely = _sublevel_pairs(rank, inside)
    d, flat = values.ndim, values.ravel()
    k, birth, death = np.array(pairs, dtype=np.int64).reshape(-1, 3).T
    single, start = np.array(lonely, dtype=np.int64).reshape(-1, 2).T
    if corners:  # duality: the region is the complement of the one that was followed
        k, birth, death, single = d - 1 - k, death, birth, d - single
    birth, death, start = place[birth], place[death], place[start]
    lives = flat[birth] != flat[death]
    k, birth, death = k[lives], birth[lives], death[lives]
    end = -np.inf if falling else np.inf
    dimension = np.concatenate([k, single])
    levels = np.concatenate([flat[birth], flat[start]]), np.concatenate([flat[death], np.full(start.size, end)])
    cells = np.concatenate([birth, start]), np.concatenate([death, np.full(start.size, -1, dtype=np.int64)])
    order = np.lexsort((cells[0], -np.abs(levels[0] - levels[1]), dimension))
    return PersistenceDiagram(dimension[order], levels[0][order], levels[1][order], cells[0][order], cells[1][order])


@source(
    "GayPichonPogosyan2012",
    where="Eq. (42)-(44) and (76), first terms; R* = sigma_1 / sigma_2 on page 3 (arXiv:1110.0261 pages 3, 10, 16)",
    status="read",
)
def gaussian_critical_points(scale: float, dimension: int) -> Array:
    """Compute how many maxima, saddles and minima a Gaussian random field has per unit of volume.

    In three dimensions maxima and minima have the density (29 sqrt(15) - 18 sqrt(10)) / (1800 pi^2 R^3) and each of the two
    kinds of saddles (29 sqrt(15) + 18 sqrt(10)) / (1800 pi^2 R^3), 3.05 times as many.

    Parameters
    ----------
    scale : float
        R = sigma_1 / sigma_2, the ratio of the standard deviations of the gradient and of the Laplacian of the field.
    dimension : {2, 3}
        Number of dimensions.

    Returns
    -------
    ndarray
        Number per unit of volume of each kind, from the maxima to the minima.

    Raises
    ------
    ValueError
        If the scale is not positive or the dimension is another one.

    References
    ----------
    [GayPichonPogosyan2012] Eq. (42)-(44), (76).

    Validity
    --------
    Homogeneous, isotropic Gaussian fields with a finite variance of the second derivatives.

    Verification
    ------------
    tests/unit/test_persistence.py: maxima and minima of random fields; the integral over random matrices.
    """
    if not scale > 0.0:
        raise ValueError("the scale must be positive")
    if dimension == 2:
        extrema, saddles = 1.0 / (8.0 * np.sqrt(3.0) * np.pi), 1.0 / (4.0 * np.sqrt(3.0) * np.pi)
        return np.array([extrema, saddles, extrema]) / scale**2
    if dimension == 3:
        a, b = 29.0 * np.sqrt(15.0), 18.0 * np.sqrt(10.0)
        return np.array([a - b, a + b, a + b, a - b]) / (1800.0 * np.pi**2 * scale**3)
    raise ValueError("the dimension must be 2 or 3")


def _finite_and_endless(points: ArrayLike) -> tuple[Array, Array]:
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if np.any(np.isnan(p)) or not np.all(np.isfinite(p[:, 0])):
        raise ValueError("births must be finite, and no value may be missing")
    ends = np.isfinite(p[:, 1])
    return p[ends], np.sort(p[~ends, 0])


@source(
    "KerberMorozovNigmetov2016",
    where="Lemma 2 and Eq. (2): the bottleneck cost of a matching with the diagonal (arXiv:1606.03357 pages 4-5)",
    status="read",
    note="the two sides are matched separately: a matching that covers the points of long life on both sides exists if and "
    "only if there is one for each side",
)
def bottleneck_distance(first: ArrayLike, second: ArrayLike) -> float:
    """Compute the largest shift that is needed to turn one persistence diagram into another.

    Every feature is paired with one of the other diagram, or shrinks to nothing, which costs half of its life. The
    distance is the cost of the most expensive step in the best pairing.

    Parameters
    ----------
    first, second : array_like, shape (n, 2) and (m, 2)
        Birth and death of the features of one dimension, as ``PersistenceDiagram.of_dimension`` gives them.

    Returns
    -------
    float
        Infinite if the diagrams do not have the same number of features that never end.

    References
    ----------
    [KerberMorozovNigmetov2016] lemma 2.

    Validity
    --------
    Exact. If two fields differ by at most e everywhere, the distance of their diagrams is at most e (the stability
    theorem of Cohen-Steiner, Edelsbrunner and Harer). A few thousand features on each side.

    Verification
    ------------
    tests/unit/test_persistence.py: by hand; the stability theorem. tests/oracle/test_topology_oracle.py: against GUDHI.
    """
    (a, a0), (b, b0) = _finite_and_endless(first), _finite_and_endless(second)
    if a0.size != b0.size:
        return float("inf")
    endless = float(np.max(np.abs(a0 - b0))) if a0.size else 0.0
    life_a, life_b = 0.5 * np.abs(a[:, 0] - a[:, 1]), 0.5 * np.abs(b[:, 0] - b[:, 1])
    if not a.size or not b.size:
        return max(endless, float(np.max(life_a, initial=0.0)), float(np.max(life_b, initial=0.0)))
    cost = np.maximum(np.abs(a[:, None, 0] - b[None, :, 0]), np.abs(a[:, None, 1] - b[None, :, 1]))

    def enough(limit: float) -> bool:
        for costs, life in ((cost, life_a), (cost.T, life_b)):
            rows = np.flatnonzero(life > limit)
            if rows.size:
                graph = sparse.csr_matrix(costs[rows] <= limit)
                if np.any(sparse.csgraph.maximum_bipartite_matching(graph, perm_type="column") < 0):
                    return False
        return True

    candidates = np.unique(np.concatenate([cost.ravel(), life_a, life_b, [0.0]]))
    low, high = 0, candidates.size - 1  # the largest candidate is always enough
    while low < high:
        middle = (low + high) // 2
        if enough(float(candidates[middle])):
            high = middle
        else:
            low = middle + 1
    return max(endless, float(candidates[low]))


@source(
    "KerberMorozovNigmetov2016",
    where="Lemma 2 and Eq. (2): the q-Wasserstein cost of a matching with the diagonal (arXiv:1606.03357 pages 4-5)",
    status="read",
)
def wasserstein_distance(first: ArrayLike, second: ArrayLike, power: float = 2.0) -> float:
    """Compute the total shift that is needed to turn one persistence diagram into another.

    The steps are those of ``bottleneck_distance``; the distance is (sum of cost^power)^(1 / power) for the best pairing.

    Parameters
    ----------
    first, second : array_like, shape (n, 2) and (m, 2)
        Birth and death of the features of one dimension.
    power : float
        At least 1.

    Returns
    -------
    float
        Infinite if the diagrams do not have the same number of features that never end.

    Raises
    ------
    ValueError
        If the power is smaller than 1.

    References
    ----------
    [KerberMorozovNigmetov2016] lemma 2.

    Validity
    --------
    Exact, by an assignment problem of the size n + m; about a thousand features on each side.

    Verification
    ------------
    tests/unit/test_persistence.py: by hand. tests/oracle/test_topology_oracle.py: against Hera, which is part of GUDHI.
    """
    if not power >= 1.0:
        raise ValueError("the power must be at least 1")
    (a, a0), (b, b0) = _finite_and_endless(first), _finite_and_endless(second)
    if a0.size != b0.size:
        return float("inf")
    n, m = len(a), len(b)
    cost = np.zeros((n + m, n + m))
    if n and m:
        cost[:n, :m] = np.maximum(np.abs(a[:, None, 0] - b[None, :, 0]), np.abs(a[:, None, 1] - b[None, :, 1]))
    cost[:n, m:] = 0.5 * np.abs(a[:, 0] - a[:, 1])[:, None]
    cost[n:, :m] = 0.5 * np.abs(b[:, 0] - b[:, 1])[None, :]
    rows, columns = linear_sum_assignment(cost**power)
    total = float(np.sum(cost[rows, columns] ** power)) + float(np.sum(np.abs(a0 - b0) ** power))
    return total ** (1.0 / power)
