"""An upper bound for the number of Killing tensors that is a proof: the search of ``kozmos.relativity.killing`` in exact arithmetic.

A quantity I = K^{a...b}(x) p_a ... p_b of degree d in the momenta is conserved along the geodesics of a metric if its Poisson
bracket with H = g^{ab} p_a p_b / 2 vanishes. Its derivatives at one point up to order d determine it, and they obey the
linear equations that one gets by differentiating {I, H} = 0. For every J >= d therefore

    number of Killing tensors  <=  dim { Taylor polynomials of order J that solve the equations up to order J - 1 },

at any point at which the metric is analytic ([KruglikovMatveev2012] section 2.1). ``killing_tensors`` finds this dimension in
floating point and has to tell weak conditions from rounding errors. Here the point and the parameters are rational, the
equations are solved modulo a prime p, and rounding does not exist. Because ranks can only drop modulo p
(``kozmos.core.finite_field``), the dimension found is still an upper bound for the true number.

The metric and the momenta of the cyclic coordinates are always conserved, and so are the polynomials in them; there are

    N_0 = number of (c, e_1, ..., e_m) with 2 c + e_1 + ... + e_m = d

independent ones of degree d. If the bound equals N_0, nothing else exists, and the statement "no Killing tensor of valence
d besides the products of the known ones" is proved, for this metric with these values of its parameters. Two theorems
extend it. The Killing tensors of an analytic metric can be continued along every path, so that the statement holds at every
point and on every branch, not only near the point used. And if the metric depends analytically on a parameter, the rank
found at one value is the rank at almost all values: the statement then holds for all parameters except isolated ones
(Kerr has a = 0 among its exceptions, where more symmetries appear).

Light. A null geodesic conserves more: {I, H} need only be a multiple of H, because H = 0 along it, and I itself matters only
up to multiples of H. If the metric has a cyclic coordinate s, both can be removed. Multiply the metric with the function
that makes g^{ss} constant, which light does not notice; then H = 0 replaces every p_s^2, so that I and its bracket are
polynomials of the first degree in p_s, and the leading operator E keeps this form. The rest is as before.

The other direction is not covered. A bound larger than N_0 may mean a further symmetry, a point that is not regular, an
order that is too low or an unlucky prime; ``killing_tensors`` constructs what there is.

Speed. The highest derivatives enter through E = sum_c p_c d/dx^c alone, which conserves the sum of the exponents of x^c and
p_c and so falls apart into tiny blocks. Eliminating order by order needs matrices of the size of the space of solutions,
not of the space of unknowns. The computation of [KruglikovMatveev2012] (valence 6, "few days") takes a fraction of a second,
the one of [Vollmer2016] (valence 11, seven days) a few seconds.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from kozmos._sources import source
from kozmos.core.finite_field import (
    FIELD_PRIMES,
    IrrationalValueError,
    ModularSeries,
    RationalAngle,
    _echelon,
    _fraction,
    _null_space,
    _product,
    modular_variables,
    residue,
)
from kozmos.core.taylor import _algebra, _exponents
from kozmos.relativity.killing import _index

Array = NDArray[np.float64]
Metric = Callable[[NDArray], ArrayLike]


@dataclass(frozen=True)
class KillingBound:
    """Upper bound for the number of Killing tensors, found in exact arithmetic.

    Attributes
    ----------
    valence : int
    bound : int
        No more than this many linearly independent Killing tensors of this valence commute with the cyclic momenta.
    known : int
        Number of independent products of the metric and the cyclic momenta.
    sequence : tuple of int
        Number of free constants in a Taylor polynomial of order 0, 1, 2, ... that solves the equations.
    classes : tuple of (label, sequence, known)
        The same for the parts with different parities in the cyclic momenta, which can be treated separately.
    prime : int
        The computation was done modulo this prime.
    rational : bool
        False if a square root was not rational at the point, so that a branch of the metric function was chosen.
    ignorable : tuple of int
    light : bool
        True if quantities are counted that only null geodesics conserve, up to multiples of the metric; ``known`` is then
        the number of products of the cyclic momenta.
    """

    valence: int
    bound: int
    known: int
    sequence: tuple[int, ...]
    classes: tuple[tuple[tuple[int, ...], tuple[int, ...], int], ...]
    prime: int
    rational: bool
    ignorable: tuple[int, ...]
    light: bool = False

    @property
    def undecided(self) -> int:
        """How many Killing tensors beyond the known products are not excluded."""
        return self.bound - self.known

    @property
    def excluded(self) -> bool:
        """True if it is proved that there is nothing but the known products."""
        return self.bound == self.known


# ---------------------------------------------------------------------- the Hamiltonian around the point


def _inverse_mod(a: NDArray[np.int64], p: int) -> NDArray[np.int64]:
    n = len(a)
    reduced, pivots = _echelon(np.hstack([a % p, np.eye(n, dtype=np.int64)]).astype(float), p)
    if len(pivots) < n or pivots[n - 1] != n - 1:
        raise IrrationalValueError(f"a matrix at the point is singular (modulo {p}, or altogether)")
    return reduced[:, n:].astype(np.int64)


def _congruence(a: NDArray[np.int64], p: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """N and the diagonal of N A N^T for a symmetric, regular matrix modulo an odd prime."""
    n = len(a)
    a, change = a % p, np.eye(n, dtype=np.int64)
    for i in range(n):
        if not a[i, i]:
            swap = [j for j in range(i + 1, n) if a[j, j]]
            mix = [j for j in range(i + 1, n) if a[i, j]]
            step = np.eye(n, dtype=np.int64)
            if swap:
                step[[i, swap[0]]] = step[[swap[0], i]]
            elif mix:
                step[i, mix[0]] = 1  # the new diagonal element is 2 a_ij
            else:
                raise IrrationalValueError(f"the metric is singular at the point (modulo {p}, or altogether)")
            a, change = step @ a % p @ step.T % p, step @ change % p
        step = np.eye(n, dtype=np.int64)
        step[i + 1 :, i] = -a[i + 1 :, i] * pow(int(a[i, i]), -1, p) % p
        a, change = step @ a % p @ step.T % p, step @ change % p
    return change, np.diag(a).copy()


class _Hamiltonian:
    """Taylor coefficients of g^{ab} modulo p in coordinates in which the leading operator is E = sum_c p_c d/dy^c.

    The first ``active`` coordinates are the ones the metric depends on. For ``light`` the metric is multiplied with a
    function that makes the last diagonal element of g^{ab} constant; the last coordinate is a cyclic one.
    """

    def __init__(
        self, metric: Metric, x0: Sequence[Any], ignorable: tuple[int, ...], order: int, prime: int, light: bool = False
    ) -> None:
        self.metric, self.x0, self.prime, self.light = metric, list(x0), prime, light
        self.n = n = len(self.x0)
        cyclic = [c % n for c in ignorable]
        if len(set(cyclic)) != len(ignorable) or len(cyclic) >= n:
            raise ValueError("ignorable must name different coordinates, and not all of them")
        others = [c for c in range(n) if c not in cyclic]
        self.active, self.places = len(others), others + cyclic
        self._check(cyclic)
        k = self.active
        g0 = self._covariant(0, np.eye(k, dtype=np.int64))[..., 0]
        inverse = _inverse_mod(g0, prime)
        change = np.zeros((n, n), dtype=np.int64)
        change[:k, :k], front = _congruence(inverse[:k, :k], prime)
        back = np.zeros(0, dtype=np.int64)
        if cyclic:
            mix = inverse[k:, :k] @ _inverse_mod(inverse[:k, :k], prime) % prime
            rest = (inverse[k:, k:] - mix @ inverse[:k, k:]) % prime
            change[k:, k:], back = _congruence(rest, prime)
            change[k:, :k] = -change[k:, k:] @ mix % prime
        self.change, self.diagonal = change, np.concatenate([front, back])
        self.weights = [pow(int(v), -1, prime) for v in front]  # y_c counts in units of the diagonal element
        self.directions = _inverse_mod(change[:k, :k], prime)
        self.characters = np.zeros((0, n), dtype=np.int64)
        self._expand(order)
        self._parities()

    def _check(self, cyclic: list[int]) -> None:
        """The metric is symmetric and does not depend on the cyclic coordinates, up to second derivatives."""
        x = modular_variables(self.x0, 2, self.prime)
        g = np.asarray(self.metric(x), dtype=object)
        if g.shape != (self.n, self.n):
            raise ValueError("the metric must return an n x n matrix")
        exponents = x[0].exponents
        moved = exponents[:, cyclic].any(axis=1)
        for a in range(self.n):
            for b in range(self.n):
                entry, mirror = self._entry(g[a, b], len(exponents)), self._entry(g[b, a], len(exponents))
                if np.any(entry != mirror):
                    raise ValueError("the metric must be symmetric")
                if np.any(entry[moved]):
                    raise ValueError("the metric depends on a coordinate that was named as ignorable")
        self.rational = all(e.rational for e in g.ravel() if isinstance(e, ModularSeries))

    def _entry(self, x: Any, size: int) -> NDArray[np.int64]:
        if isinstance(x, ModularSeries):
            return x.coefficients
        out = np.zeros(size, dtype=np.int64)
        out[0] = residue(x, self.prime)
        return out

    def _covariant(self, order: int, directions: NDArray[np.int64]) -> NDArray[np.int64]:
        """g_ab(x0 + M y), sorted so that the active coordinates come first."""
        k = self.active
        algebra = _algebra(k, order)
        points = modular_variables(self.x0, 0, self.prime)
        x = np.empty(self.n, dtype=object)
        for i, place in enumerate(self.places):
            c = np.zeros(len(algebra.exponents), dtype=np.int64)
            c[0] = points[place].coefficients[0]
            if i < k and order:
                c[1 : k + 1] = directions[i] % self.prime
            x[place] = ModularSeries(algebra, c, self.prime, points[place].value, angle=points[place]._angle)
        g = np.asarray(self.metric(x), dtype=object)
        size = len(algebra.exponents)
        return np.array([[self._entry(g[a, b], size) for b in self.places] for a in self.places])

    def _expand(self, order: int) -> None:
        p, n, k = self.prime, self.n, self.active
        algebra = _algebra(k, order)
        g = self._covariant(order, self.directions)
        start = _inverse_mod(g[..., 0], p)
        h = g.copy()
        h[..., 0] = 0
        inverse = np.zeros_like(g)
        inverse[..., 0] = start
        for m in range(1, order + 1):
            low, high = algebra.offsets[m], algebra.offsets[m + 1]
            partial = np.zeros((n, n, high - low), dtype=np.int64)
            for i in range(n):
                for mid in range(n):
                    if h[i, mid].any():
                        for j in range(n):
                            if inverse[mid, j].any():
                                term = algebra.multiply(h[i, mid], inverse[mid, j] % p)[low:high]
                                partial[i, j] = (partial[i, j] + term) % p
            inverse[..., low:high] = -np.einsum("ij,jkl->ikl", start, partial) % p
        local = np.einsum("ij,jkl->ikl", self.change, inverse) % p
        local = np.einsum("ikl,jk->ijl", local, self.change) % p
        if self.light:
            ratio = local[-1, -1] * pow(int(local[-1, -1, 0]), -1, p) % p
            ratio[0] = 0
            factor = np.zeros_like(ratio)
            factor[0] = 1
            for m in range(1, order + 1):
                low, high = algebra.offsets[m], algebra.offsets[m + 1]
                factor[low:high] = -algebra.multiply(ratio, factor)[low:high] % p
            local = np.array([[algebra.multiply(entry, factor) % p for entry in row] for row in local])
        units = np.ones(len(algebra.exponents), dtype=np.int64)
        for c in range(k):
            powers = [1]
            for _ in range(order):
                powers.append(powers[-1] * int(self.diagonal[c]) % p)
            units = units * np.array(powers)[algebra.exponents[:, c]] % p
        self.order, self._algebra, self._inverse = order, algebra, local * units % p

    def _parities(self) -> None:
        """Sets of cyclic momenta in which H is even: their parity splits the problem."""
        n, k = self.n, self.active
        occurs = self._inverse.any(axis=2)
        found = []
        for signs in itertools.product((0, 1), repeat=n - k):
            full = np.array((0,) * k + signs)
            if any(signs) and not np.any(occurs[(full[:, None] + full[None, :]) % 2 == 1]):
                found.append(full)
        self.characters = np.array(found, dtype=np.int64).reshape(-1, n)

    def degree(self, m: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Exponents (K, k) and coefficients (K, n, n) of the terms of degree m."""
        if m > self.order:
            before = self.characters
            self._expand(m + 3)
            self._parities()
            if not np.array_equal(before, self.characters):
                raise ValueError("the metric is even in a momentum only up to some order; give a higher starting order")
        low, high = self._algebra.offsets[m], self._algebra.offsets[m + 1]
        block = np.moveaxis(self._inverse[..., low:high], -1, 0)
        keep = block.any(axis=(1, 2))
        return self._algebra.exponents[low:high][keep], block[keep]


# ---------------------------------------------------------------------- elimination


@lru_cache(maxsize=100000)
def _block(tau: tuple[int, ...], j: int, prime: int) -> tuple:
    """E on the monomials y^alpha p^(tau - alpha), |alpha| = j: monomials, left null space, a solution operator, kernel."""
    k = len(tau)
    within = [
        [a for a in map(tuple, _exponents(k, q)) if all(x <= t for x, t in zip(a, tau, strict=True))]
        for q in (j - 1, j)
    ]
    rows, columns = within
    place = {a: i for i, a in enumerate(rows)}
    e = np.zeros((len(rows), len(columns)))
    for c, a in enumerate(columns):
        for q in range(k):
            if a[q]:
                e[place[a[:q] + (a[q] - 1,) + a[q + 1 :]], c] = a[q]
    reduced, pivots = _echelon(np.hstack([e, np.eye(len(rows))]), prime)
    used = pivots[pivots < len(columns)]
    solve = np.zeros((len(columns), len(rows)))
    solve[used] = reduced[: len(used), len(columns) :]
    return rows, columns, reduced[len(used) :, len(columns) :], solve, _null_space(e, prime)


class _Elimination:
    """Taylor coefficients of all I with {I, H} = 0, for one parity class, order by order."""

    def __init__(self, h: _Hamiltonian, valence: int, label: tuple[int, ...]) -> None:
        self.h, self.d, self.label = h, valence, label
        most = 1 if h.light else None  # highest power of the last momentum
        self.sigma, self.place = self._momenta(valence, most)
        self.upper, self.upper_place = self._momenta(valence + 1, most)
        self.bracket, self.bracket_place = self._momenta(valence + 1, 2) if h.light else (self.upper, self.upper_place)
        self.multiplier, _ = self._momenta(valence - 1, 0)
        self.multiples: list[Array] = []  # Q in {I, H} = Q H, order by order, for light
        self.series: list[Array] = [np.eye(len(self.sigma))]
        self.sequence = [len(self.sigma)]

    def _momenta(self, degree: int, most: int | None) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        table = _index(self.h.n, degree).table
        keep = np.all(table @ self.h.characters.T % 2 == np.array(self.label, dtype=np.int64), axis=1)
        if most is not None:
            keep &= table[:, -1] <= most
        place = np.full(len(table), -1)
        place[keep] = np.arange(int(keep.sum()))
        return table[keep], place

    def step(self) -> int:
        """Add the next order and return the number of free constants."""
        p, j, k = self.h.prime, len(self.series), self.h.active
        right = np.zeros((len(_index(k, j - 1).table) * len(self.bracket), self.sequence[-1]), dtype=np.int64)
        for m in range(1, j + 1):
            matrix = self._coupling(m, j - m)
            if matrix is not None:
                right = (right - (matrix @ self.series[j - m].astype(np.int64)) % p) % p
        if self.h.light:
            right = self._without_square(right, j - 1)
        left, solve, kernel = self._leading(j)
        conditions = ((left @ right) % p).astype(float)
        solution = ((solve @ right) % p).astype(float)
        conditions = conditions[conditions.any(axis=1)]
        if len(conditions):
            free = _null_space(conditions, p)
            self.series = [_product(block, free, p) for block in self.series]
            self.multiples = [_product(block, free, p) for block in self.multiples]
            solution = _product(solution, free, p)
        if kernel.shape[1]:
            empty = kernel.shape[1]
            self.series = [np.hstack([block, np.zeros((len(block), empty))]) for block in self.series]
            self.multiples = [np.hstack([block, np.zeros((len(block), empty))]) for block in self.multiples]
            solution = np.hstack([solution, kernel.toarray().astype(float)])
        self.series.append(solution)
        self.sequence.append(solution.shape[1])
        return solution.shape[1]

    def _without_square(self, right: NDArray[np.int64], order: int) -> NDArray[np.int64]:
        """Add Q H to minus the bracket, with the Q that removes the square of the last momentum."""
        p, k = self.h.prime, self.h.active
        monomials, free = len(_index(k, order).table), right.shape[1]
        rows = right.reshape(monomials, len(self.bracket), free)
        square = self.multiplier.copy()
        square[:, -1] = 2
        position = self.bracket_place[_index(self.h.n, self.d + 1)(square)]
        q = rows[:, position] * (-2 * pow(int(self.h.diagonal[-1]), -1, p) % p) % p
        self.multiples.append(q.reshape(monomials * len(self.multiplier), free).astype(float))
        out = rows[:, self.bracket[:, -1] <= 1].reshape(monomials * len(self.upper), free)
        up, unit, half = _index(self.h.n, self.d + 1), np.eye(self.h.n, dtype=np.int64), (p + 1) // 2
        for m in range(order + 1):
            exponents, coefficients = self.h.degree(m)
            table, target = _index(k, order - m).table, _index(k, order)
            parts: list[list[NDArray]] = [[], [], []]
            for gamma, g in zip(exponents, coefficients, strict=True):
                outer = target(table + gamma)
                for x in range(self.h.n):
                    for y in range(x, self.h.n):
                        if not g[x, y] or x == y == self.h.n - 1:
                            continue
                        place = self.upper_place[up(self.multiplier + unit[x] + unit[y])]
                        value = int(g[x, y]) * (half if x == y else 1) % p
                        parts[0].append((outer[:, None] * len(self.upper) + place[None, :]).ravel())
                        parts[1].append(np.arange(len(table) * len(self.multiplier)))
                        parts[2].append(np.full(len(table) * len(self.multiplier), value))
            shape = (len(out), len(table) * len(self.multiplier))
            out = (out + _sparse(parts, shape) @ self.multiples[order - m].astype(np.int64)) % p
        return out

    def _leading(self, j: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        """Left null space, solution operator and kernel of E on all monomials of order j."""
        k, n, d = self.h.active, self.h.n, self.d
        inner, outer = _index(k, j), _index(k, j - 1)
        low, high = _index(n, d), _index(n, d + 1)
        parts: list[list[list[NDArray]]] = [[[], [], []] for _ in range(3)]
        count = [0, 0]
        cyclic = np.unique(np.vstack([self.sigma[:, k:], self.upper[:, k:]]), axis=0)
        for rho in cyclic:
            e = d - int(rho.sum())
            if e < -1:
                continue
            for tau in _exponents(k, j + e):
                rows, columns, left, solve, kernel = _block(tuple(int(t) for t in tau), j, self.h.prime)
                if columns:
                    alpha = np.array(columns)
                    momenta = np.hstack([tau - alpha, np.tile(rho, (len(alpha), 1))])
                    column = inner(alpha) * len(self.sigma) + self.place[low(momenta)]
                if rows:
                    alpha = np.array(rows)
                    momenta = np.hstack([tau - alpha, np.tile(rho, (len(alpha), 1))])
                    row = outer(alpha) * len(self.upper) + self.upper_place[high(momenta)]
                if len(left):
                    r, c = np.nonzero(left)
                    for store, values in zip(parts[0], (count[0] + r, row[c], left[r, c]), strict=True):
                        store.append(values)
                    count[0] += len(left)
                if rows and columns:
                    r, c = np.nonzero(solve)
                    for store, values in zip(parts[1], (column[r], row[c], solve[r, c]), strict=True):
                        store.append(values)
                if columns and kernel.shape[1]:
                    r, c = np.nonzero(kernel)
                    for store, values in zip(parts[2], (column[r], count[1] + c, kernel[r, c]), strict=True):
                        store.append(values)
                    count[1] += kernel.shape[1]
        size_out, size_in = len(outer.table) * len(self.upper), len(inner.table) * len(self.sigma)
        shapes = ((count[0], size_out), (size_in, size_out), (size_in, count[1]))
        return tuple(_sparse(part, shape) for part, shape in zip(parts, shapes, strict=True))  # type: ignore[return-value]

    def _coupling(self, m: int, i: int) -> sparse.csr_matrix | None:
        """{I, H} from the terms of degree m of g^{ab}: order i of I to order i + m - 1 of the equation."""
        n, k, p = self.h.n, self.h.active, self.h.prime
        exponents, coefficients = self.h.degree(m)
        table, target = _index(k, i).table, _index(k, i + m - 1)
        up, unit, half = _index(n, self.d + 1), np.eye(n, dtype=np.int64), (p + 1) // 2
        rows, columns, values = [], [], []

        def add(a: NDArray, q: NDArray, outer: NDArray, momenta: NDArray, v: NDArray) -> None:
            rows.append((outer[:, None] * len(self.bracket) + self.bracket_place[up(momenta)][None, :]).ravel())
            columns.append((a[:, None] * len(self.sigma) + q[None, :]).ravel())
            values.append(np.broadcast_to(v % p, (len(a), len(q))).ravel())

        everything = np.arange(len(self.sigma))
        for gamma, g in zip(exponents, coefficients, strict=True):
            for c in range(k):
                weight = self.h.weights[c]
                a = np.flatnonzero(table[:, c])
                if a.size:  # p_b g^{cb} dI/dy^c
                    outer = target(table[a] - unit[c, :k] + gamma)
                    for b in np.flatnonzero(g[c]):
                        factor = weight * int(g[c, b]) % p
                        add(a, everything, outer, self.sigma + unit[b], table[a, c][:, None] * factor)
                q = np.flatnonzero(self.sigma[:, c])
                if q.size and gamma[c]:  # - p_a p_b dg^{ab}/dy^c dI/dp_c / 2
                    outer = target(table - unit[c, :k] + gamma)
                    for x in range(n):
                        for y in range(x, n):
                            if g[x, y]:
                                factor = -int(g[x, y]) * int(gamma[c]) * weight % p * (half if x == y else 1) % p
                                momenta = self.sigma[q] - unit[c] + unit[x] + unit[y]
                                add(np.arange(len(table)), q, outer, momenta, self.sigma[q, c][None, :] * factor)
        if not rows:
            return None
        shape = (len(target.table) * len(self.bracket), len(table) * len(self.sigma))
        return _sparse([rows, columns, values], shape)


def _sparse(parts: list[list[NDArray]], shape: tuple[int, int]) -> sparse.csr_matrix:
    if not parts[0]:
        return sparse.csr_matrix(shape, dtype=np.int64)
    rows, columns, values = (np.concatenate(part) for part in parts)
    return sparse.csr_matrix((values.astype(np.int64), (rows, columns)), shape=shape)


# ---------------------------------------------------------------------- the public functions


@source(
    "Vollmer2016",
    where="the number Lambda^0_d of trivial integrals in section 3.1.1 (arXiv:1602.08968 page 9), there for one tensor of degree 2",
    status="read",
    note="counted here for generators of any degrees, as coefficient of t^d in prod_i 1 / (1 - t^{d_i})",
)
def independent_products(degrees: Sequence[int], valence: int) -> int:
    """Count the products of independent conserved quantities with a given total degree in the momenta.

    N_d = number of (e_1, ..., e_m) with sum_i d_i e_i = d

    Parameters
    ----------
    degrees : sequence of int
        Degrees d_i of the quantities: 2 for the metric, 1 for every Killing vector, 2 for the Carter constant, ...
    valence : int
        d.

    Returns
    -------
    int

    References
    ----------
    [Vollmer2016] section 3.1.1.

    Validity
    --------
    The quantities must be algebraically independent. The rotations of a sphere are not: their three components, the
    metric and the energy of a Schwarzschild black hole obey no relation, but L^2 is one of the products.

    Verification
    ------------
    tests/unit/test_killing_exact.py: 20 for Tomimatsu-Sato at valence 7 and 42 at valence 11, 2, 5, 8, 14 for Kerr
    ([Vollmer2016] pages 9-12).
    """
    if valence < 0 or any(d < 1 for d in degrees):
        raise ValueError("the degrees must be positive and the valence not negative")
    ways = [1] + [0] * valence
    for d in degrees:
        for total in range(d, valence + 1):
            ways[total] += ways[total - d]
    return ways[valence]


def _known(h: _Hamiltonian, valence: int, label: tuple[int, ...]) -> int:
    """Products of H and the cyclic momenta in one parity class; for light H is zero."""
    m = h.n - h.active
    total = 0
    for power in range(1 if h.light else valence // 2 + 1):
        rest = valence - 2 * power
        table = _exponents(m, rest) if m else np.zeros((int(rest == 0), 0), dtype=np.int64)
        parity = table @ h.characters[:, h.active :].T % 2
        total += int(np.sum(np.all(parity == np.array(label, dtype=np.int64), axis=1)))
    return total


@source(
    "KruglikovMatveev2012",
    where="Section 2: prolongation at one rational point, rank of the exact linear system (arXiv:1111.4690 pages 2-6)",
    status="read",
    note="the source computes the rank with rational numbers; here modulo a prime, which can only raise the bound, and order "
    "by order. Splitting by the parities of the cyclic momenta as in [Vollmer2016] figure 2",
)
@source("Vollmer2016", where="Sections 2, 3 and theorems 1-3 (arXiv:1602.08968 pages 3-13)", status="read")
def killing_tensor_bound(
    metric: Metric,
    x0: Sequence[Any],
    valence: int = 2,
    *,
    ignorable: tuple[int, ...] = (),
    max_order: int | None = None,
    prime: int | None = None,
) -> KillingBound:
    """Bound the number of Killing tensors of a metric from above, without rounding.

    dim { K : nabla^(a K^{b...c)} = 0 } <= bound,  known = number of products of g and the cyclic momenta

    Parameters
    ----------
    metric : callable
        ``metric(x)`` with x of shape (n,), returning the covariant components g_ab as an n x n array, written with
        numpy operations. Parameters must be integers, short binary fractions such as 0.75, or ``ExactNumber``.
    x0 : sequence of int, Fraction or RationalAngle, length n
        Point at which the metric is analytic, away from symmetric places.
    valence : int, optional
        Degree in the momenta, default 2.
    ignorable : tuple of int, optional
        Coordinates on which the metric does not depend (checked) and K shall not depend either.
    max_order : int, optional
        Stop at this order of the Taylor polynomials at the latest, default 2 valence + 6.
    prime : int, optional
        By default the first of ``FIELD_PRIMES`` modulo which the metric can be evaluated.

    Returns
    -------
    KillingBound
        ``excluded`` is True if the bound equals the number of known products; that there is nothing else is then proved.

    Raises
    ------
    IrrationalValueError
        If a root at the point exists modulo none of the primes, or the metric is singular there.

    References
    ----------
    [KruglikovMatveev2012] section 2; [Vollmer2016] sections 2 and 3; [Dumas2009] for the arithmetic.

    Validity
    --------
    Metrics built from arithmetic, square roots, logarithms and trigonometric functions. The elimination stops when the
    number of known products is reached, or when the count stays the same for two orders beyond the valence.

    Verification
    ------------
    tests/unit/test_killing_exact.py: every number of the two tables on page 5 of [KruglikovMatveev2012]; theorems 1 and 2
    and the table for Kerr of [Vollmer2016]; constant curvature, where the maximum is reached; agreement with
    ``killing_tensors``.
    """
    return _search(metric, x0, valence, ignorable, max_order, prime, False)


@source(
    "KubiznakKrtous2007",
    where="Eq. (6) and footnote 1: conformal Killing tensors, defined up to multiples of the metric, are the quantities that "
    "null geodesics conserve (arXiv:0707.0409 page 2)",
    status="read",
    note="the elimination of the square of a cyclic momentum by H = 0 is this project's",
)
@source(
    "KruglikovMatveev2012",
    where="Section 2: prolongation at one rational point (arXiv:1111.4690 pages 2-6)",
    status="read",
)
def conformal_killing_tensor_bound(
    metric: Metric,
    x0: Sequence[Any],
    valence: int = 2,
    *,
    ignorable: tuple[int, ...],
    max_order: int | None = None,
    prime: int | None = None,
) -> KillingBound:
    """Bound the number of quantities that light conserves, polynomials in the momenta, without rounding.

    dim { K modulo g : nabla^(a K^{b...c)} = g^{(ab} Q^{...c)} } <= bound,  known = number of products of the cyclic momenta

    Parameters
    ----------
    metric, x0, valence
        As in ``killing_tensor_bound``.
    ignorable : tuple of int
        Coordinates on which the metric does not depend (checked) and K shall not depend either; at least one.
    max_order, prime
        As in ``killing_tensor_bound``.

    Returns
    -------
    KillingBound
        ``excluded`` is True if it is proved that light conserves nothing of this degree but the products of the momenta that
        belong to ``ignorable``.

    Raises
    ------
    ValueError
        If no coordinate is named as ignorable.
    IrrationalValueError
        As in ``killing_tensor_bound``.

    References
    ----------
    [KubiznakKrtous2007] Eq. (6); [KruglikovMatveev2012] section 2.

    Validity
    --------
    As ``killing_tensor_bound``. The result is the same for every metric that differs by a factor Omega(x)^2.

    Verification
    ------------
    tests/unit/test_killing_exact.py: flat space; a factor changes nothing; every Killing tensor counts; Kerr black holes that
    are accelerated keep Carter's constant for light alone ([KubiznakKrtous2007] Eq. (17)).
    """
    if not ignorable:
        raise ValueError("the search for light needs a cyclic coordinate")
    return _search(metric, x0, valence, ignorable, max_order, prime, True)


def _search(
    metric: Metric,
    x0: Sequence[Any],
    valence: int,
    ignorable: tuple[int, ...],
    max_order: int | None,
    prime: int | None,
    light: bool,
) -> KillingBound:
    if valence < 1:
        raise ValueError("the valence must be at least 1")
    top = 2 * valence + 6 if max_order is None else max_order
    if top < valence:
        raise ValueError("max_order must be at least the valence: lower derivatives do not determine a Killing tensor")
    points = list(x0)
    for a in points:
        if not isinstance(a, RationalAngle):
            _fraction(a)
    problem: Exception | None = None
    for p in FIELD_PRIMES if prime is None else (prime,):
        try:
            h = _Hamiltonian(metric, points, tuple(ignorable), min(top, valence + 2), p, light)
            return _bound(h, valence, tuple(ignorable), top)
        except IrrationalValueError as error:
            problem = error
    assert problem is not None
    raise problem


def _bound(h: _Hamiltonian, valence: int, ignorable: tuple[int, ...], top: int) -> KillingBound:
    labels = sorted({tuple(int(v) for v in row) for row in _exponents(h.n, valence) @ h.characters.T % 2})
    classes = []
    for label in labels:
        known = _known(h, valence, label)
        elimination = _Elimination(h, valence, label)
        for order in range(1, top + 1):
            count = elimination.step()
            if order >= valence:
                before = elimination.sequence[-3:]
                if count == known or (order >= valence + 2 and before[0] == before[1] == before[2]):
                    break
        classes.append((label, tuple(elimination.sequence), known))
    longest = max(len(sequence) for _, sequence, _ in classes)
    total = tuple(sum(s[min(i, len(s) - 1)] for _, s, _ in classes) for i in range(longest))
    return KillingBound(
        valence=valence,
        bound=total[-1],
        known=sum(known for *_, known in classes),
        sequence=total,
        classes=tuple(classes),
        prime=h.prime,
        rational=h.rational,
        ignorable=ignorable,
        light=h.light,
    )


@source(
    "Houri2017",
    where="Eq. (5): the number of Killing tensors of a space of constant curvature, the largest possible",
    status="read",
)
def maximal_killing_tensors(dimension: int, valence: int) -> int:
    """Count the Killing tensors of a space of constant curvature.

    N_max = (1 / n) C(n + d, d + 1) C(n + d - 1, d)

    Parameters
    ----------
    dimension : int
        n.
    valence : int
        d.

    Returns
    -------
    int

    References
    ----------
    [Houri2017] Eq. (5).

    Validity
    --------
    n >= 2, d >= 1. No metric of this dimension has more.

    Verification
    ------------
    tests/unit/test_killing_exact.py: equal to the count for flat space and a sphere, n = 2, 3, 4.
    """
    if dimension < 2 or valence < 1:
        raise ValueError("the dimension must be at least 2 and the valence at least 1")
    n, d = dimension, valence
    return math.comb(n + d, d + 1) * math.comb(n + d - 1, d) // n
