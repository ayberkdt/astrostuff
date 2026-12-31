"""The square roots of hidden symmetries: how many Killing-Yano forms does a metric have?

``kozmos.relativity.killing`` counts Killing tensors. Many of these are squares. If k is a p-form whose covariant derivative
is totally antisymmetric,

    nabla_a k_{b1...bp} = nabla_[a k_{b1...bp]}        (Killing-Yano equation),

then K_ab = k_{a c2...cp} k_b^{c2...cp} is a Killing tensor, and more than its value is conserved: along a geodesic with the
tangent u the whole form u^a k_{a b2...bp} is parallel-transported. For a rotating black hole the length of this vector is
Carter's constant. Forms of rank 1 are Killing vectors. The Hodge duals of Killing-Yano forms of rank n - p are the closed
conformal Killing-Yano forms of rank p, so the same numbers count these.

The method follows [HouriYasui2015]. A form k and its derivative F_{a b1...bp} = nabla_a k_{b1...bp} obey a closed system,

    nabla_a k = X_a | F,        nabla_a F = R+(X_a) k / p,

that is, (k, F) is parallel for a connection on forms of rank p and p + 1. The values of k and F at one point, at most
C(n + 1, p + 1) numbers, fix the solution. The curvature of the connection and its derivatives limit these numbers; the
source uses the curvature and its first derivative and gets an upper bound, which it then confirms by known solutions. Here
the metric is expanded in a Taylor series (``kozmos.core.taylor``), the system is solved along the straight lines through
the point for every starting value, and what is left of the equations in the other directions is set to zero degree by
degree. Degree j contains the j - 1st derivative of the curvature. When a degree adds no condition at a regular point, no
later one does, and the count is exact there; at any point it is an upper bound.

Rounding. The whole calculation is repeated with coordinates of other lengths, which changes all rounding errors. The
difference bounds the change of every singular value (Weyl's inequality), and the rule of ``kozmos.relativity.killing``
applies: a condition exceeds it a thousandfold, a zero is comparable to it, and anything in between raises
``KillingResolutionError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core._linalg import svd
from kozmos.core.taylor import TaylorSeries, _Algebra, _algebra, taylor_variables
from kozmos.relativity.killing import _ROUNDING, _SURE, _cut, _norm, _orthonormal

Array = NDArray[np.float64]
Metric = Callable[[NDArray], ArrayLike]

_STRETCHES = (1.37, 0.83)  # lengths of the coordinates in the repetitions


@dataclass(frozen=True, slots=True)
class KillingYanoSearch:
    """The Killing-Yano forms of one rank at one point.

    Attributes
    ----------
    rank : int
        Number p of indices of the forms.
    dimension : int
        Number of linearly independent Killing-Yano forms.
    parallel : int
        How many of these are covariantly constant. The basis is ordered: numbers 0 to ``parallel`` - 1 span these.
    sequence : tuple of int
        Numbers that are free at the point after the conditions of degree 0, 1, 2, ...: the first is the largest possible
        number of forms, the second belongs to the curvature, the third to its first derivative.
    separation : float
        Smallest ratio between a singular value that counts as a condition and the rounding error; infinite if there was
        no condition. At least 1000.
    resolution : float
        Strength, relative to the terms of the equations, below which a condition counts as zero.
    point : ndarray, shape (n,)
        Where the metric was expanded.
    frame : ndarray, shape (n, n)
        F in x = point + F y: y are the coordinates used inside, orthonormal at the point up to one length.
    """

    rank: int
    dimension: int
    parallel: int
    sequence: tuple[int, ...]
    separation: float
    resolution: float
    point: Array
    frame: Array
    _series: Array = field(repr=False)  # (monomials, components, solutions) of k in the coordinates y
    _order: int = field(repr=False)
    _metric: Metric = field(repr=False)

    def form(self, index: int, x: ArrayLike) -> Array:
        """Covariant components k_{b1...bp}(x) of the form number ``index``, at a point near ``point``.

        The value is a truncated Taylor series: accurate within a fraction of the length on which the metric changes. A
        larger ``extra`` in the search makes the series longer.
        """
        n = self.point.size
        inverse = np.linalg.inv(self.frame)
        y = inverse @ (np.asarray(x, dtype=float) - self.point)
        monomials = np.prod(y ** _algebra(n, self._order).exponents, axis=1)
        out = np.zeros((n,) * self.rank)
        for value, members in zip(
            monomials @ self._series[:, :, index], combinations(range(n), self.rank), strict=True
        ):
            for order in _signed_orders(self.rank):
                out[tuple(members[i] for i in order[1])] = order[0] * value
        for axis in range(self.rank):
            out = np.moveaxis(np.tensordot(inverse, out, axes=(0, axis)), 0, axis)
        return out

    def killing_tensor(self, first: int, second: int, x: ArrayLike) -> Array:
        """Contravariant components at x of the Killing tensor k_{(a|c...} k'_{b)}^{c...} of two of the forms."""
        up = np.linalg.inv(np.asarray(self._metric(np.asarray(x, dtype=float)), dtype=float))
        a, b = self.form(first, x), self.form(second, x)
        for axis in range(self.rank):
            b = np.moveaxis(np.tensordot(up, b, axes=(1, axis)), 0, axis)
        rest = list(range(1, self.rank))
        mixed = up @ np.tensordot(a, b, axes=(rest, rest))
        return 0.5 * (mixed + mixed.T)


# --------------------------------------------------------------------------------------
# linear maps between forms, in the basis of increasing indices
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _signed_orders(p: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """All permutations of p things with their signs."""
    if p == 0:
        return ((1, ()),)
    out = []
    for sign, order in _signed_orders(p - 1):
        for place in range(p):
            out.append((sign * (-1) ** (p - 1 - place), (*order[:place], p - 1, *order[place:])))
    return tuple(out)


@lru_cache(maxsize=64)
def _substitution(n: int, p: int) -> Array:
    """S[e, b] on p-forms with (T k)_{b1...bp} = sum_i T^e_{b_i} k_{b1...e...bp} = sum_{e, b} T^e_b S[e, b] k."""
    basis = {members: i for i, members in enumerate(combinations(range(n), p))}
    out = np.zeros((n, n, len(basis), len(basis)))
    for members, row in basis.items():
        for i, b in enumerate(members):
            for e in range(n):
                replaced = [*members[:i], e, *members[i + 1 :]]
                if len(set(replaced)) == p:
                    swaps = sum(replaced[r] > replaced[s] for r in range(p) for s in range(r + 1, p))
                    out[e, b, row, basis[tuple(sorted(replaced))]] = (-1.0) ** swaps
    return out


@lru_cache(maxsize=64)
def _insertion(n: int, p: int) -> Array:
    """I[a] from (p + 1)-forms to p-forms: (X_a | F)_{b1...bp} = F_{a b1...bp}. Its transpose is e^a ^ (.)."""
    low = {members: i for i, members in enumerate(combinations(range(n), p))}
    out = np.zeros((n, len(low), math.comb(n, p + 1)))
    for column, members in enumerate(combinations(range(n), p + 1)):
        for i, a in enumerate(members):
            out[a, low[members[:i] + members[i + 1 :]], column] = (-1.0) ** i
    return out


# --------------------------------------------------------------------------------------
# the connection as a Taylor series; the first axis of every array counts the monomials
# --------------------------------------------------------------------------------------


def _multiply(algebra: _Algebra, a: Array, b: Array) -> Array:
    """Products of matrices whose entries are Taylor series."""
    return np.add.reduceat(a[algebra.left] @ b[algebra.right], algebra.first, axis=0)


def _derivatives(algebra: _Algebra, a: Array) -> Array:
    """d/dy_c of every entry, c on the second axis; the highest degree is lost and set to zero."""
    out = np.zeros((a.shape[0], algebra.n, *a.shape[1:]))
    rank = np.argsort(algebra.codes)
    for c in range(algebra.n):
        source_rows = np.flatnonzero(algebra.exponents[:, c])
        lowered = algebra.codes[source_rows] - (algebra.order + 1) ** c
        target = rank[np.searchsorted(algebra.codes, lowered, sorter=rank)]
        factor = algebra.exponents[source_rows, c].reshape(-1, *[1] * (a.ndim - 1))
        out[target, c] = factor * a[source_rows]
    return out


def _metric_series(metric: Metric, point: Array, frame: Array, order: int, stretch: float) -> Array:
    """Taylor coefficients of g(e_a, e_b) in y, x = point + stretch frame y, for the vectors e = columns of frame."""
    n = point.size
    algebra = _algebra(n, order)
    variables = taylor_variables(np.zeros(n), order)
    x = np.array([sum((stretch * frame[a, b] * variables[b] for b in range(n)), start=point[a]) for a in range(n)])
    g = np.asarray(metric(x), dtype=object)
    coefficients = np.zeros((len(algebra.exponents), n, n))
    for a in range(n):
        for b in range(n):
            entry = g[a, b]
            if isinstance(entry, TaylorSeries):
                if np.iscomplexobj(entry.coefficients):
                    raise ValueError("the metric is complex at this point")
                coefficients[:, a, b] = entry.coefficients
            else:
                coefficients[0, a, b] = entry
    local = frame.T @ coefficients @ frame
    return 0.5 * (local + local.transpose(0, 2, 1))


def _connection(g: Array, signs: Array, algebra: _Algebra, p: int) -> Array:
    """M in d(k, F)/dy_a = M_a (k, F): shape (monomials, n, N, N), right up to the degree order - 2."""
    n = algebra.n
    # inverse metric: G = (eta + h)^-1 = eta - eta h G, one degree more on every pass
    h = g.copy()
    h[0] = 0.0
    up = np.zeros_like(g)
    up[0] = np.diag(signs)
    for m in range(1, algebra.order + 1):
        low, high = algebra.offsets[m], algebra.offsets[m + 1]
        up[low:high] = -signs[:, None] * _multiply(algebra, h, up)[low:high]
    dg = _derivatives(algebra, g)  # [., c, a, b] = d_c g_ab
    lower = 0.5 * (dg.transpose(0, 2, 1, 3) + dg.transpose(0, 2, 3, 1) - dg)  # [., d, a, b] = Gamma_{d ab}
    gamma = _multiply(algebra, up, lower.reshape(len(g), n, n * n)).reshape(-1, n, n, n)  # [., c, a, b] = Gamma^c_ab
    gamma = gamma.transpose(0, 2, 1, 3)  # [., a, c, b]: one matrix for every direction a
    # R^d_c for the directions a, b: d_a Gamma_b - d_b Gamma_a + [Gamma_a, Gamma_b]
    product = np.stack([_multiply(algebra, gamma[:, a, None], gamma) for a in range(n)], axis=1)
    half = _derivatives(algebra, gamma) + product
    riemann = half - half.transpose(0, 2, 1, 3, 4)
    few, more = _substitution(n, p), _substitution(n, p + 1)
    insertion = _insertion(n, p)
    d_low, d_high = insertion.shape[1:]
    out = np.zeros((len(g), n, d_low + d_high, d_low + d_high))
    out[:, :, :d_low, :d_low] = np.einsum("maeb,ebij->maij", gamma, few, optimize=True)
    out[:, :, d_low:, d_low:] = np.einsum("maeb,ebij->maij", gamma, more, optimize=True)
    out[0, :, :d_low, d_low:] = insertion
    # (1/p) sum_c e^c ^ R(X_a, X_c) k, and R(X, Y) acts on the lower indices of k with a minus sign
    out[:, :, d_low:, :d_low] = -np.einsum("cir,maceb,ebij->marj", insertion, riemann, few, optimize=True) / p
    return out


def _conditions(m: Array, algebra: _Algebra) -> tuple[Array, Array, float]:
    """Solutions U along the rays for every starting value, and what is left: dU/dy_a - M_a U (monomials, n, N, N)."""
    n, size = algebra.n, m.shape[-1]
    y = np.zeros((len(m), n, 1, 1))
    y[1 : 1 + n, :, 0, 0] = np.eye(n)
    radial = sum(_multiply(algebra, np.broadcast_to(y[:, a], (len(m), 1, 1)) * np.eye(size), m[:, a]) for a in range(n))
    u = np.zeros((len(m), size, size))
    u[0] = np.eye(size)
    for j in range(1, algebra.order + 1):
        low, high = algebra.offsets[j], algebra.offsets[j + 1]
        u[low:high] = _multiply(algebra, radial, u)[low:high] / j
    slope = _derivatives(algebra, u)
    rest = np.stack([_multiply(algebra, m[:, a], u) for a in range(n)], axis=1)
    return u, slope - rest, float(np.max(np.abs(rest)))


@source(
    "HouriYasui2015",
    where="Eq. (25)-(32): the equations of a Killing-Yano form as a connection on forms of rank p and p + 1, the largest "
    "number of forms (arXiv:1410.1023v2 pages 6-7); Eq. (37), (40): conditions from its curvature (page 7)",
    status="read",
    note="the source uses the curvature and its first derivative and symbolic algebra; the solution along rays, all higher "
    "derivatives and the control of rounding errors are this project's",
)
def killing_yano_forms(
    metric: Metric, x0: ArrayLike, rank: int, *, max_order: int = 8, extra: int = 0
) -> KillingYanoSearch:
    """Find all Killing-Yano forms of a metric near a point: nabla_a k_{b1...bp} = nabla_[a k_{b1...bp]}.

    Parameters
    ----------
    metric : callable
        ``metric(x) -> g`` (n x n), written with functions that accept Taylor series (see ``kozmos.core.taylor``); the metrics
        of ``kozmos.relativity.metrics`` do.
    x0 : array_like, shape (n,)
        Where to look, away from coordinate singularities. Choose no special place such as the equatorial plane.
    rank : int
        p, from 1 (Killing vectors) to n - 1.
    max_order : int, optional
        Highest degree of the conditions, default 8.
    extra : int, optional
        Further degrees after the count has stopped changing: an additional check, and longer series in the result.

    Returns
    -------
    KillingYanoSearch
        The number of forms, how it was reached, the forms and their squares.

    Raises
    ------
    KillingResolutionError
        If a condition cannot be told from a rounding error.
    ValueError
        If the metric is singular at the point, if the rank is not between 1 and n - 1, or if the count still changes at
        ``max_order``.

    References
    ----------
    [HouriYasui2015] Eq. (25)-(32), (37), (40); [Crawley2022] abstract.

    Validity
    --------
    Exact at a regular point, which almost every point is; an upper bound at any point. Four and five dimensions take 0.1 to
    2 s.

    Verification
    ------------
    tests/unit/test_killing_yano.py: Tables 1 to 3 of the source, 51 of 52 numbers (the self-dual Kerr-bolt metric without
    cosmological constant has four Killing vectors, not two: [Crawley2022] shows that it is Taub-NUT in other coordinates);
    the form printed in its Eq. (92) and that of a rotating black hole; the Killing-Yano equation by finite differences;
    squares against ``killing_tensors``.
    """
    point = np.asarray(x0, dtype=float)
    if point.ndim != 1:
        raise ValueError("the point must be an array of shape (n,)")
    n = point.size
    if not 1 <= rank < n:
        raise ValueError(f"the rank must be between 1 and {n - 1}")
    g0 = np.asarray(metric(point))
    if np.iscomplexobj(g0):
        raise ValueError("the metric is complex at this point")
    g0 = g0.astype(float)
    if g0.shape != (n, n) or not np.allclose(g0, g0.T, rtol=1e-12, atol=0.0):
        raise ValueError("the metric must return a symmetric n x n matrix")
    frame, signs = _orthonormal(g0)
    d_low = math.comb(n, rank)
    for top in range(3 + extra, max(max_order, 3 + extra) + 1):
        algebra = _algebra(n, top + 2)
        degree = algebra.exponents.sum(axis=1)
        g = _metric_series(metric, point, frame, top + 2, 1.0)
        # the length on which the metric changes: with it no degree has coefficients larger than one
        weight = 1.0 / _norm(algebra.exponents)
        size = [np.max(np.abs(g[degree == m]) * weight[degree == m, None, None]) for m in range(top + 3)]
        length = min((size[m] ** (-1.0 / m) for m in range(1, top + 3) if size[m] > 1e-13), default=1.0)
        u, left, scale = _conditions(_connection(g * length ** degree[:, None, None], signs, algebra, rank), algebra)

        # the same with other lengths: k'' = k, F'' = s F, y'' = y / s
        difference = np.zeros_like(left)
        for s in _STRETCHES:
            again = _metric_series(metric, point, frame, top + 2, length * s)
            other = _conditions(_connection(again, signs, algebra, rank), algebra)[1]
            part = np.concatenate([np.ones(d_low), np.full(left.shape[-1] - d_low, s)])
            other = other * part / part[:, None] / s ** (degree[:, None, None, None] + 1.0)
            difference = np.maximum(difference, np.abs(other - left))

        sequence, separation, noise = [left.shape[-1]], math.inf, 0.0
        for j in range(1, top + 1):
            used = degree <= j
            rows = (left * weight[:, None, None, None])[used].reshape(-1, left.shape[-1])
            errors = (difference * weight[:, None, None, None])[used].reshape(rows.shape)
            noise = max(float(np.linalg.norm(errors)), _ROUNDING * scale)
            _, s, vt = svd(rows, full_matrices=False)
            count = _cut(s, noise, scale, f"Killing-Yano forms of rank {rank}, degree {j}")
            separation = min(separation, s[count - 1] / noise) if count else separation
            sequence.append(s.size - count)
            space = vt[count:].T
            if sequence[-1] == 0:
                break
        if sequence[-1] == 0 or len(set(sequence[-2 - extra :])) == 1:
            break
    else:
        raise ValueError(f"the count still changes at degree {top}: {tuple(sequence)}; raise max_order")

    # covariantly constant forms first: F = 0 everywhere
    dimension, parallel = sequence[-1], 0
    if dimension:
        kept = degree <= top + 1
        derivative = (u[kept][:, d_low:] @ space).reshape(-1, dimension)
        _, s, vt = svd(derivative, full_matrices=False)
        parallel = int(np.sum(s < max(1e-9, 1e3 * noise / scale) * max(1.0, float(s[0]))))
        space = space @ vt[::-1].T
    series = u[:, :d_low] @ space
    series[degree > top + 1] = 0.0
    return KillingYanoSearch(
        rank, dimension, parallel, tuple(sequence), float(separation), float(_SURE * noise / scale), point, frame * length,
        series, top + 2, metric,
    )  # fmt: skip
