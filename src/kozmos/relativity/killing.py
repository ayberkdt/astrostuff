"""Symmetries of a spacetime, visible and hidden: how many Killing vectors and Killing tensors does a metric have?

``kozmos.mechanics.symmetry`` finds the symmetries of a Lagrangian inside a family of polynomials. For the motion of
free particles in a spacetime no family has to be chosen. A quantity

    I = K^{a...b}(x) p_a ... p_b        (degree d in the momenta)

is conserved along every geodesic if and only if its Poisson bracket with H = g^{ab} p_a p_b / 2 vanishes; K is then a
Killing vector (d = 1, a symmetry of the metric) or a Killing tensor (d > 1, a hidden symmetry, such as the one behind the
Carter constant of a rotating black hole). The equation {I, H} = 0 is linear and overdetermined: the derivatives of K at one
point up to order d fix K everywhere ([Houri2017] Eq. (5) counts them). What remains is a linear system for these numbers.

The method is the prolongation of [KruglikovSteneker2022] Algorithm 1. The metric is expanded in a Taylor series around
the point (``kozmos.core.taylor``, exact derivatives of a metric written as a Python function), K is an unknown Taylor
series, and the equation is imposed order by order. After k derivatives of the equation delta_k numbers are free. The
compatibility conditions reduce delta_k; once it stays the same for one step beyond k = d, at a regular point, it is the
dimension of the space of Killing tensors. Here the orders are eliminated one after the other: the highest derivatives
enter through a constant matrix that couples only few of them at a time, so that the systems stay small.

Rounding. The source works with rational numbers; here the ranks are read from singular values, and a weak condition (a
black hole that rotates very slowly breaks the symmetry of Schwarzschild only a little) has to be told from a rounding
error. Two things make this a measurement and not a guess. The point is mapped to an orthonormal frame and to the length on
which the metric changes, so that all coefficients are of order one. And the size of the rounding errors is followed
through the whole elimination: a few extra columns carry random realizations of them, including the amplification by
1/s when a condition of strength s has been used. A singular value counts as a condition if it exceeds the error at its step
a thousandfold and as zero if it is comparable to it; anything in between raises ``KillingResolutionError``.

Cyclic coordinates. If the metric does not depend on some coordinates, the search can be restricted to tensors that do not
depend on them either, that is to quantities whose bracket with the cyclic momenta vanishes, as Carter's does with the
energy and the angular momentum. The unknowns are then functions of the other coordinates only, which brings valences of
six and more within reach.

What the answer means. At a regular point the count is exact; almost every point is regular, but symmetric places, such as
the equatorial plane of a black hole, need not be. At any point the count is an upper bound: "none" is a statement that
holds, whatever the point.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from kozmos._sources import source
from kozmos.core.taylor import TaylorSeries, _algebra, _exponents, taylor_variables

Array = NDArray[np.float64]
Metric = Callable[[NDArray], ArrayLike]

_ROUNDING = 1e-15  # relative error of one step of the elimination, a few units in the last place
_SURE = 1e3  # a condition exceeds the rounding error at its step by at least this factor
_DOUBT = 30.0  # what is smaller than this multiple of the rounding error counts as zero
_COARSE = 1e-8  # no count is given if the rounding errors reach this part of the terms of the equation
_PROBES = 4  # number of realizations of the rounding errors


class KillingResolutionError(ValueError):
    """Conditions and rounding errors cannot be told apart."""


def _cut(s: Array, noise: float, scale: float, what: str) -> int:
    """How many of the singular values (descending) are conditions, given the rounding error of the matrix."""
    count = int(np.sum(s > _SURE * noise))
    if noise > _COARSE * scale or (count < s.size and s[count] > _DOUBT * noise):
        below = f"{s[count] / scale:.2g}" if count < s.size else "none"
        raise KillingResolutionError(
            f"{what}: rounding errors of {noise / scale:.2g} (relative to the terms of the equation) do not allow a decision; "
            f"the largest unclear singular value is {below}. The metric is close to one with more symmetry, the point is close "
            "to a singular one, or the valence is too high for double precision; try another point"
        )
    return count


@dataclass(frozen=True, slots=True)
class KillingSearch:
    """The Killing tensors of one valence at one point.

    Attributes
    ----------
    valence : int
        Degree d of the conserved quantity in the momenta: 1 for vectors, 2 for tensors such as Carter's.
    dimension : int
        Number of linearly independent Killing tensors.
    reducible : int
        How many of these are known beforehand: combinations of products of Killing tensors of lower valence and of the
        metric, and for valence 1 the directions named as ``ignorable``. The basis is ordered: numbers 0 to
        ``reducible`` - 1 span these, the remaining ones are new.
    sequence : tuple of int
        delta_0, delta_1, ...: free derivatives of K after 0, 1, 2, ... derivatives of the Killing equation.
    separation : float
        Smallest ratio, over all steps, between a singular value that counts as a condition and the rounding error at that
        step; infinite if there was no condition. At least 1000.
    resolution : float
        Strength, relative to the terms of the equation, below which a condition counts as zero. A metric that breaks a
        symmetry by less than this is counted as if it had the symmetry; the count is then too large, never too small.
    product_defect : float
        Largest part of a product of lower Killing tensors (normalized) that lies outside the space found: an independent
        check, zero up to rounding. Zero for valence 1.
    point : ndarray, shape (n,)
        Where the metric was expanded.
    frame : ndarray, shape (n, n)
        F in x = point + F y: y are the coordinates used inside, orthonormal at the point up to one length.
    ignorable : tuple of int
        Cyclic coordinates on which K was required not to depend.
    """

    valence: int
    dimension: int
    reducible: int
    sequence: tuple[int, ...]
    separation: float
    resolution: float
    product_defect: float
    point: Array
    frame: Array
    ignorable: tuple[int, ...]
    _series: tuple[Array, ...] = field(repr=False)

    @property
    def irreducible(self) -> int:
        """Killing tensors that no symmetry known beforehand explains."""
        return self.dimension - self.reducible

    @property
    def momentum_exponents(self) -> NDArray[np.int64]:
        """Exponents sigma of the monomials p^sigma, in the order used by ``polynomial``."""
        return _exponents(self.point.size, self.valence)

    def polynomial(self, index: int, x: ArrayLike) -> Array:
        """Coefficients of the conserved quantity number ``index`` in the momenta F^T p, at a point near ``point``.

        The value is a truncated Taylor series: accurate within a fraction of the length on which the metric changes. A
        larger ``extra`` in the search makes the series longer.
        """
        y = np.linalg.solve(self.frame, np.asarray(x) - self.point)
        active = y.size - len(self.ignorable)
        total = np.zeros(len(self.momentum_exponents), dtype=y.dtype)
        for j, block in enumerate(self._series):
            alpha = _exponents(active, j)
            monomials = _norm(alpha) * np.prod(y[:active] ** alpha, axis=1)
            total += monomials @ block[:, index].reshape(len(alpha), -1)
        return total * _norm(self.momentum_exponents)

    def tensor(self, index: int, x: ArrayLike) -> Array:
        """Contravariant components K^{a...b}(x) in the coordinates of the metric, symmetric in their ``valence`` indices."""
        n, d = self.point.size, self.valence
        coefficients = self.polynomial(index, x)
        position = {tuple(e): k for k, e in enumerate(self.momentum_exponents.tolist())}
        out = np.empty((n,) * d, dtype=coefficients.dtype)
        for entry in np.ndindex(*out.shape):
            sigma = tuple(entry.count(i) for i in range(n))
            orderings = math.factorial(d) // math.prod(math.factorial(s) for s in sigma)
            out[entry] = coefficients[position[sigma]] / orderings
        for axis in range(d):
            out = np.moveaxis(np.tensordot(self.frame, out, axes=(1, axis)), 0, axis)
        return out

    def conserved(self, index: int, x: ArrayLike, momentum: ArrayLike) -> float:
        """Value of the conserved quantity number ``index`` for the covariant momentum p_a at x near ``point``."""
        p = self.frame.T @ np.asarray(momentum, dtype=float)
        return float(self.polynomial(index, x) @ np.prod(p**self.momentum_exponents, axis=1))


# --------------------------------------------------------------------------------------
# polynomials y^alpha p^sigma, normalized as sqrt(|alpha|! / alpha!) y^alpha
# --------------------------------------------------------------------------------------


def _norm(exponents: NDArray[np.int64]) -> Array:
    """sqrt(|alpha|! / alpha!): with these factors the sum of the squared monomials is |y|^(2 |alpha|)."""
    log_factorial = np.cumsum([0.0, *np.log(np.arange(1, max(1, int(exponents.sum(axis=1).max(initial=0))) + 1))])
    return np.exp(0.5 * (log_factorial[exponents.sum(axis=1)] - log_factorial[exponents].sum(axis=1)))


class _Index:
    """Position of an exponent among those of the given degree in the first ``active`` of n variables."""

    def __init__(self, n: int, degree: int, active: int) -> None:
        self.table = np.pad(_exponents(active, degree), ((0, 0), (0, n - active)))
        self.base = (degree + 1) ** np.arange(n, dtype=np.int64)
        codes = self.table @ self.base
        self.order = np.argsort(codes)
        self.codes = codes[self.order]

    def __call__(self, exponents: NDArray[np.int64]) -> NDArray[np.int64]:
        return self.order[np.searchsorted(self.codes, exponents @ self.base)]


@lru_cache(maxsize=512)
def _index(n: int, degree: int, active: int | None = None) -> _Index:
    return _Index(n, degree, n if active is None else active)


@lru_cache(maxsize=128)
def _leading(
    signs: tuple[float, ...], active: int, d: int, j: int
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """The operator sum_c eta^c p_c d/dy_c from degree (j, d) to (j - 1, d + 1): matrix, pseudoinverse and kernel.

    It moves one unit of the exponent from y_c to p_c and so keeps alpha + sigma: the matrix is block diagonal.
    """
    n = len(signs)
    alpha, sigma = _index(n, j, active).table, _index(n, d).table
    y_low, p_high = _index(n, j - 1, active), _index(n, d + 1)
    n_in, n_out = len(alpha) * len(sigma), len(y_low.table) * len(p_high.table)
    rows, cols, values = [], [], []
    for c in range(active):
        a = np.flatnonzero(alpha[:, c])
        unit = np.eye(n, dtype=np.int64)[c]
        target_y, target_p = y_low(alpha[a] - unit), p_high(sigma + unit)
        rows.append((target_y[:, None] * len(p_high.table) + target_p[None, :]).ravel())
        cols.append((a[:, None] * len(sigma) + np.arange(len(sigma))[None, :]).ravel())
        # j alpha_c (sigma_c + 1) / (d + 1) under the root: the ratio of the norms times the derivative
        values.append((signs[c] * np.sqrt(j * alpha[a, c][:, None] * (sigma[:, c][None, :] + 1.0) / (d + 1.0))).ravel())
    matrix = sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n_out, n_in)
    )
    # blocks: equal alpha + sigma
    base = (j + d + 1) ** np.arange(n, dtype=np.int64)
    key_in = ((alpha @ base)[:, None] + (sigma @ base)[None, :]).ravel()
    key_out = ((y_low.table @ base)[:, None] + (p_high.table @ base)[None, :]).ravel()
    order_in, order_out = np.argsort(key_in, kind="stable"), np.argsort(key_out, kind="stable")
    labels, first_in, count_in = np.unique(key_in[order_in], return_index=True, return_counts=True)
    first_out = np.searchsorted(key_out[order_out], labels, side="left")
    last_out = np.searchsorted(key_out[order_out], labels, side="right")
    inverse, kernel, kernel_size = ([], [], []), ([], [], []), 0
    for start, count, low, high in zip(first_in, count_in, first_out, last_out, strict=True):
        ins, outs = order_in[start : start + count], order_out[low:high]
        block = matrix[outs][:, ins].toarray()
        u, s, vt = np.linalg.svd(block, full_matrices=True)
        rank = int(np.sum(s > 1e-9))
        pseudo = (vt[:rank].T / s[:rank]) @ u[:, :rank].T
        inverse[0].append(np.repeat(ins, outs.size))
        inverse[1].append(np.tile(outs, ins.size))
        inverse[2].append(pseudo.ravel())
        null = vt[rank:]
        kernel[0].append(np.tile(ins, len(null)))
        kernel[1].append(np.repeat(np.arange(kernel_size, kernel_size + len(null)), ins.size))
        kernel[2].append(null.ravel())
        kernel_size += len(null)
    pinv = sparse.csr_matrix(
        (np.concatenate(inverse[2]), (np.concatenate(inverse[0]), np.concatenate(inverse[1]))), shape=(n_in, n_out)
    )
    null_space = sparse.csr_matrix(
        (np.concatenate(kernel[2]), (np.concatenate(kernel[0]), np.concatenate(kernel[1]))), shape=(n_in, kernel_size)
    )
    return matrix, pinv, null_space


# --------------------------------------------------------------------------------------
# the inverse metric as a Taylor series in an orthonormal frame
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _LocalMetric:
    point: Array
    frame: Array  # x = point + frame y; the first ``active`` y are the ones the metric depends on
    signs: tuple[float, ...]
    active: int
    terms: tuple[tuple[NDArray[np.int64], Array], ...]  # degree m -> exponents and coefficients (K, n, n) of g^{ab}(y)
    error: float  # of the coefficients, which are at most one


def _orthonormal(g: Array) -> tuple[Array, Array]:
    """Columns E and signs s with E^T g E = diag(s)."""
    largest = np.max(np.abs(g), axis=1)
    if np.all(np.isfinite(g)) and np.all(largest > 0.0):
        scale = np.sqrt(np.maximum(np.abs(np.diag(g)), largest**2 / np.max(largest)))
        values, vectors = np.linalg.eigh(g / np.outer(scale, scale))
        regular = np.min(np.abs(values)) >= 1e-12 * np.max(np.abs(values))
    else:
        regular = False
    if not regular:
        raise ValueError("the metric is singular at this point (or on the orbits of the cyclic coordinates)")
    return vectors / scale[:, None] / np.sqrt(np.abs(values))[None, :], np.sign(values)


def _local_metric(metric: Metric, x0: ArrayLike, ignorable: tuple[int, ...], order: int) -> _LocalMetric:
    point = np.asarray(x0, dtype=float)
    if point.ndim != 1:
        raise ValueError("the point must be an array of shape (n,)")
    n = point.size
    g0 = np.asarray(metric(point))
    if np.iscomplexobj(g0):
        raise ValueError("the metric is complex at this point")
    g0 = g0.astype(float)
    if g0.shape != (n, n) or not np.allclose(g0, g0.T, rtol=1e-12, atol=0.0):
        raise ValueError("the metric must return a symmetric n x n matrix")
    cyclic = [c % n for c in ignorable]
    if len(set(cyclic)) != len(ignorable) or len(cyclic) >= n:
        raise ValueError("ignorable must name different coordinates, and not all of them")
    others = [c for c in range(n) if c not in cyclic]
    # frame: the last vectors span the cyclic directions, the first are orthogonal to them
    frame, signs = np.zeros((n, n)), np.zeros(n)
    k = len(others)
    if cyclic:
        inner = g0[np.ix_(cyclic, cyclic)]
        vectors, signs[k:] = _orthonormal(inner)
        frame[np.ix_(cyclic, range(k, n))] = vectors
        mix = -np.linalg.solve(inner, g0[np.ix_(cyclic, others)])
        vectors, signs[:k] = _orthonormal(g0[np.ix_(others, others)] + g0[np.ix_(others, cyclic)] @ mix)
        frame[np.ix_(others, range(k))] = vectors
        frame[np.ix_(cyclic, range(k))] = mix @ vectors
        shifted = point + frame[:, k:] @ np.linspace(0.3, 0.7, n - k)
        if not np.allclose(np.asarray(metric(shifted), dtype=float), g0, rtol=1e-12, atol=1e-14 * np.max(np.abs(g0))):
            raise ValueError("the metric depends on a coordinate that was named as ignorable")
    else:
        frame, signs = _orthonormal(g0)

    inverse = _inverse_series(metric, point, frame, signs, k, order)
    # the same expansion in coordinates of another length: the difference shows the rounding error of the metric function
    stretch = np.concatenate([np.full(k, 1.37), np.ones(n - k)])
    again = _inverse_series(metric, point, frame * stretch, signs, k, order, stretch)
    algebra = _algebra(k, order)
    degree = algebra.exponents.sum(axis=1)
    difference = np.abs(again / 1.37**degree - inverse)

    # the length on which the metric changes: with it no degree has coefficients larger than one
    largest = np.array(
        [
            np.max(np.abs(inverse[..., algebra.offsets[m] : algebra.offsets[m + 1]]) / _norm(_exponents(k, m)))
            for m in range(order + 1)
        ]
    )
    present = [m for m in range(1, order + 1) if largest[m] > 1e-13 * max(1.0, float(largest[:m].max()))]
    length = min((largest[m] ** (-1.0 / m) for m in present), default=1.0)
    terms = []
    error = float(np.max(difference * length**degree))
    for m in range(order + 1):
        block = inverse[..., algebra.offsets[m] : algebra.offsets[m + 1]] * length**m
        exponents = np.pad(algebra.exponents[algebra.offsets[m] : algebra.offsets[m + 1]], ((0, 0), (0, n - k)))
        keep = np.max(np.abs(block), axis=(0, 1)) > 1e-15
        terms.append((exponents[keep], np.moveaxis(block[..., keep], -1, 0)))
    return _LocalMetric(point, frame * length, tuple(float(x) for x in signs), k, tuple(terms), error)


def _inverse_series(
    metric: Metric, point: Array, frame: Array, signs: Array, k: int, order: int, stretch: Array | float = 1.0
) -> Array:
    """Taylor coefficients of g^{ab} in y, x = point + frame y, for components along frame / stretch."""
    n = point.size
    variables = taylor_variables(np.zeros(k), order)
    algebra = _algebra(k, order)
    x = np.array(
        [sum((frame[a, b] * variables[b] for b in range(k)), start=variables[0] * 0.0 + point[a]) for a in range(n)]
    )
    g = np.asarray(metric(x), dtype=object)
    size = len(algebra.exponents)
    coefficients = np.zeros((n, n, size))
    for a in range(n):
        for b in range(n):
            entry = g[a, b]
            if isinstance(entry, TaylorSeries):
                if np.iscomplexobj(entry.coefficients):
                    raise ValueError("the metric is complex at this point")
                coefficients[a, b] = entry.coefficients
            else:
                coefficients[a, b, 0] = entry
    basis = frame / stretch
    local = np.einsum("ai,abk,bj->ijk", basis, coefficients, basis)
    # G = (eta + h)^-1 = eta - eta h G: each pass fixes one more order
    h = 0.5 * (local + local.transpose(1, 0, 2))
    h[..., 0] = 0.0
    inverse = np.zeros_like(h)
    inverse[..., 0] = np.diag(signs)
    for m in range(1, order + 1):
        low, high = algebra.offsets[m], algebra.offsets[m + 1]
        partial = np.zeros((n, n, size))
        for i in range(n):
            for mid in range(n):
                if np.any(h[i, mid]):
                    for j in range(n):
                        if np.any(inverse[mid, j]):
                            partial[i, j] += algebra.multiply(h[i, mid], inverse[mid, j])
        inverse[..., low:high] = -signs[:, None, None] * partial[..., low:high]
    return inverse


def _coupling(local: _LocalMetric, m: int, i: int, d: int) -> sparse.csr_matrix:
    """Terms of {I, H} that take the part of I of degree i in y and the part of g^{ab} of degree m.

    p_b g^{cb} dI/dy_c - (1/2) p_a p_b dg^{ab}/dy_c dI/dp_c, from degree (i, d) to (i + m - 1, d + 1).
    """
    n = len(local.signs)
    gamma, g = local.terms[m]
    alpha, sigma = _index(n, i, local.active).table, _index(n, d).table
    y_out, p_out = _index(n, i + m - 1, local.active), _index(n, d + 1)
    units = np.eye(n, dtype=np.int64)
    shape = (len(y_out.table) * len(p_out.table), len(alpha) * len(sigma))
    norm_in = np.outer(_norm(alpha), _norm(sigma))
    norm_out_y, norm_out_p = _norm(y_out.table), _norm(p_out.table)
    rows, cols, values = [], [], []

    def add(a, s, target_y, target_p, factor) -> None:
        """a, s: positions in alpha and sigma; factor broadcasts to (len(a), len(s))."""
        value = factor * norm_in[np.ix_(a, s)] / (norm_out_y[target_y][:, None] * norm_out_p[target_p][None, :])
        rows.append((target_y[:, None] * len(p_out.table) + target_p[None, :]).ravel())
        cols.append((a[:, None] * len(sigma) + s[None, :]).ravel())
        values.append(np.broadcast_to(value, (a.size, s.size)).ravel())

    everything = np.arange(len(sigma))
    all_alpha = np.arange(len(alpha))
    for k in range(len(gamma)):
        for c in range(local.active):
            a = np.flatnonzero(alpha[:, c])
            if a.size:
                target_y = y_out(alpha[a] - units[c] + gamma[k])
                for b in np.flatnonzero(g[k, c]):
                    add(a, everything, target_y, p_out(sigma + units[b]), alpha[a, c][:, None] * g[k, c, b])
            s = np.flatnonzero(sigma[:, c])
            if s.size and gamma[k, c]:
                target_y = y_out(alpha - units[c] + gamma[k])
                for a1, b1 in zip(*np.nonzero(np.triu(g[k])), strict=True):
                    weight = -0.5 * gamma[k, c] * g[k, a1, b1] * (1.0 if a1 == b1 else 2.0)
                    target_p = p_out(sigma[s] - units[c] + units[a1] + units[b1])
                    add(all_alpha, s, target_y, target_p, weight * sigma[s, c][None, :])
    if not rows:
        return sparse.csr_matrix(shape)
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=shape)


# --------------------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Solution:
    series: list[Array]  # degree j -> (monomials of degree j) x (momentum monomials) rows, one column per solution
    sequence: list[int]
    separation: float
    resolution: float


def _prolong(
    metric: Metric, x0: ArrayLike, ignorable: tuple[int, ...], d: int, max_order: int, extra: int
) -> tuple[_LocalMetric, _Solution]:
    order = d + 3  # of the Taylor series of the metric; raised when needed
    local = _local_metric(metric, x0, ignorable, order)
    n = len(local.signs)
    series: list[Array] = [np.eye(math.comb(n + d - 1, d))]
    rng = np.random.default_rng(0)  # only for the size of the rounding errors
    probes: list[Array] = [np.zeros((len(series[0]), _PROBES))]  # realizations of the error of one column of ``series``
    sequence, separation, resolution, stable = [], math.inf, 0.0, 0
    for j in range(1, max_order + 1):
        if j > order:
            # the frame and the length may change with the order: keep the ones in use
            order = min(max_order, order + 3)
            local = _extend(metric, local, ignorable, order)
        matrix, pinv, kernel = _leading(local.signs, local.active, d, j)
        free = series[0].shape[1]
        right = np.zeros((matrix.shape[0], free + _PROBES))
        for m in range(1, j + 1):
            if len(local.terms[m][0]):
                right -= _coupling(local, m, j - m, d) @ np.hstack([series[j - m], probes[j - m]])
        solved = pinv @ right
        rest = right - matrix @ solved
        solved, probe = solved[:, :free], solved[:, free:]
        if free and np.any(rest[:, :free]):
            scale = max(1.0, float(np.linalg.norm(right[:, :free], 2)))
            step = (_ROUNDING + local.error) * scale
            errors = rest[:, free:] + step / math.sqrt(len(rest)) * rng.normal(size=(len(rest), _PROBES))
            noise = float(np.linalg.norm(errors) / math.sqrt(_PROBES))
            resolution = max(resolution, _DOUBT * noise / scale)
            basis, small = np.linalg.qr(rest[:, :free])
            u, values, vt = np.linalg.svd(small, full_matrices=True)
            conditions = _cut(values, noise, scale, f"order {j}, valence {d}")
            if conditions:
                separation = min(separation, float(values[conditions - 1]) / noise)
                # the null vectors react to the errors with components along the directions that were removed
                reaction = -(vt[:conditions].T / values[:conditions]) @ (u[:, :conditions].T @ (basis.T @ errors))
                probes = [p + block @ reaction for p, block in zip(probes, series, strict=True)]
                probe = probe + solved @ reaction
                null = vt[conditions:].T
                series = [block @ null for block in series]
                solved = solved @ null
        if solved.size:
            entry = (_ROUNDING + local.error) * float(np.linalg.norm(solved)) / math.sqrt(solved.size)
            probe = probe + entry * rng.normal(size=probe.shape)
        new = kernel.shape[1]
        if new:
            series = [np.hstack([block, np.zeros((block.shape[0], new))]) for block in series]
            solved = np.hstack([solved, kernel.toarray()])
        series.append(solved)
        probes.append(probe)
        sequence.append(solved.shape[1])
        if j >= d + 2 and sequence[-1] == sequence[-2]:
            stable += 1
        else:
            stable = 0
        if stable > extra or sequence[-1] == 0:
            return local, _Solution(series, sequence, separation, resolution)
    raise KillingResolutionError(
        f"the count did not settle within {max_order} orders (valence {d}): {sequence}. Raise max_order"
    )


def _extend(metric: Metric, local: _LocalMetric, ignorable: tuple[int, ...], order: int) -> _LocalMetric:
    """More orders of the same expansion, in the frame and with the length already chosen."""
    fresh = _local_metric(metric, local.point, ignorable, order)
    ratio = float(np.linalg.norm(local.frame) / np.linalg.norm(fresh.frame))
    terms = tuple((e, c * ratio**m) for m, (e, c) in enumerate(fresh.terms))
    return _LocalMetric(local.point, local.frame, local.signs, local.active, terms, max(local.error, fresh.error))


def _truncated(solution: _Solution, n: int, active: int, d: int, top: int) -> tuple[Array, NDArray, NDArray]:
    """Plain coefficients of y^alpha p^sigma up to degree ``top`` in y: solutions x alpha x sigma."""
    alpha = np.concatenate([_exponents(active, j) for j in range(top + 1)])
    norms = np.concatenate([_norm(_exponents(active, j)) for j in range(top + 1)])
    sigma = _exponents(n, d)
    stacked = np.concatenate(solution.series[: top + 1])
    values = stacked.T.reshape(-1, len(alpha), len(sigma)) * norms[None, :, None] * _norm(sigma)[None, None, :]
    return values, alpha, sigma


def _products(left: tuple, right: tuple, top: int, same: bool) -> Array:
    """All products of two sets of quantities, truncated at degree ``top`` in y."""
    a, alpha_a, sigma_a = left
    b, alpha_b, sigma_b = right
    n, active = sigma_a.shape[1], alpha_a.shape[1]
    degree = int(sigma_a[0].sum() + sigma_b[0].sum())
    y_codes = (top + 1) ** np.arange(active, dtype=np.int64)
    alpha = np.concatenate([_exponents(active, j) for j in range(top + 1)])
    codes = alpha @ y_codes
    rank = np.argsort(codes)
    i, j = np.nonzero(alpha_a.sum(axis=1)[:, None] + alpha_b.sum(axis=1)[None, :] <= top)
    y_to = rank[np.searchsorted(codes, (alpha_a[i] + alpha_b[j]) @ y_codes, sorter=rank)]
    p_index = _index(n, degree)
    p_to = p_index((sigma_a[:, None, :] + sigma_b[None, :, :]).reshape(-1, n)).reshape(len(sigma_a), len(sigma_b))
    out = []
    for u in range(len(a)):
        for v in range(u if same else 0, len(b)):
            total = np.zeros((len(alpha), len(p_index.table)))
            products = a[u][i][:, :, None] * b[v][j][:, None, :]
            np.add.at(total, (y_to[:, None, None], p_to[None, :, :]), products)
            out.append(total.ravel())
    return np.array(out).reshape(len(out), -1)


def _reducible_part(rows: Array, space: Array, resolution: float) -> tuple[int, float, Array]:
    """Rank of the products (rows), their distance from the space found, and a basis of the space that starts with them."""
    dimension = len(space)
    norms = np.linalg.norm(rows, axis=1)
    if dimension == 0 or not np.any(norms > 0.0):
        return 0, 0.0, np.eye(dimension)
    rows = rows[norms > 0] / norms[norms > 0][:, None]
    combination = np.linalg.lstsq(space.T, rows.T, rcond=None)[0]
    defect = float(np.max(np.linalg.norm(rows.T - space.T @ combination, axis=0)))
    # singular values of the products themselves; the combination coefficients only provide the basis
    values = np.linalg.svd(rows, compute_uv=False)
    rank = _cut(values, max(defect, resolution / _DOUBT, _ROUNDING), values[0], "products of Killing tensors")
    basis = np.linalg.svd(combination, full_matrices=True)[0]
    return rank, defect, basis


@source(
    "KruglikovSteneker2022",
    where="Algorithm 1 (prolongation of {I, H} = 0 at a regular point, stopped when two values of delta agree) and Algorithm 2 "
    "(products of Killing tensors) (arXiv:2207.03474 pages 4-5)",
    status="read",
    note="the elimination order by order in an orthonormal frame, with floating-point numbers and measured gaps, is this "
    "project's",
)
@source(
    "Houri2017",
    where="Eq. (5): the largest possible number is C(n + d, d + 1) C(n + d - 1, d) / n, reached in spaces of constant "
    "curvature (arXiv:1704.02074 page 3)",
    status="read",
)
def killing_tensors(
    metric: Metric,
    x0: ArrayLike,
    valence: int = 2,
    *,
    ignorable: tuple[int, ...] = (),
    max_order: int = 20,
    extra: int = 0,
) -> KillingSearch:
    """Count and construct the Killing tensors of a metric near a point.

    Parameters
    ----------
    metric : callable
        ``metric(x)`` with x of shape (n,), returning the covariant components g_ab as an n x n array. It must be
        written with operations that ``kozmos.core.taylor`` supports, as the metrics of
        ``kozmos.relativity.metrics`` are.
    x0 : array_like, shape (n,)
        Point at which the metric is analytic. Avoid symmetric places (the equatorial plane, an axis).
    valence : int, optional
        1 for Killing vectors, 2 (default) for the Killing tensors behind quantities quadratic in the momentum such as
        the Carter constant, and so on.
    ignorable : tuple of int, optional
        Coordinates on which the metric does not depend (checked) and K shall not depend either; default none.
        For a stationary, axisymmetric metric in (t, r, theta, phi) the choice (0, 3) finds everything that commutes with the
        energy and the angular momentum, much faster.
    max_order : int, optional
        Largest order of the Taylor series of K, default 20.
    extra : int, optional
        Orders to go on after the count has settled, default 0. A larger value costs time and guards against a point
        that is not regular.

    Returns
    -------
    KillingSearch

    Raises
    ------
    KillingResolutionError
        If conditions cannot be told from rounding errors, or the count does not settle within ``max_order``.
    ValueError
        If the metric is not a symmetric, regular matrix at the point, or not analytic there.

    References
    ----------
    [KruglikovSteneker2022] Algorithms 1 and 2; [Houri2017] Eq. (5).

    Validity
    --------
    Any dimension and signature. The count is local and exact at regular points; at others it is an upper bound. The
    order needed grows with the valence (up to 7 for valence 2, 13 for valence 3 in the examples of the source) and rounding
    grows with the order.

    Verification
    ------------
    tests/unit/test_killing.py: the numbers of [Houri2017] Table 1 (Schwarzschild 4 and 11, Kerr 2 and 5,
    Reissner-Nordstrom 4 and 11, constant curvature 10 and 50) and the sequences of [KruglikovSteneker2022] Table 1; the
    printed Killing tensor of Kerr lies in the space found; conservation along integrated geodesics.
    """
    if valence < 1:
        raise ValueError("the valence must be at least 1")
    ignorable = tuple(ignorable)
    local, solution = _prolong(metric, x0, ignorable, valence, max_order, extra)
    n = len(local.signs)
    reducible, defect = 0, 0.0
    series = solution.series
    rows = []
    if valence == 1:
        inverse_frame = np.linalg.inv(local.frame)
        for c in ignorable:  # the momentum p_c in terms of F^T p, a constant
            row = np.zeros((1 + local.active, n))
            row[0] = inverse_frame[:, c]
            rows.append(row.reshape(1, -1))
    else:
        lower = {}
        for d in range(1, valence):
            other, found = _prolong(metric, x0, ignorable, d, max(max_order, valence + 1), max(extra, valence - d))
            ratio = float(np.linalg.norm(local.frame) / np.linalg.norm(other.frame))
            values, alpha, sigma = _truncated(found, n, local.active, d, valence)
            lower[d] = (values * ratio ** alpha.sum(axis=1)[None, :, None], alpha, sigma)
        if valence == 2:
            rows.append(_metric_power(local, valence))
        for d in range(1, valence // 2 + 1):
            if len(lower[d][0]) and len(lower[valence - d][0]):
                rows.append(_products(lower[d], lower[valence - d], valence, same=2 * d == valence))
    if rows:
        space = _truncated(solution, n, local.active, valence, valence)[0].reshape(solution.sequence[-1], -1)
        reducible, defect, basis = _reducible_part(np.concatenate(rows), space, solution.resolution)
        series = [block @ basis for block in series]
    return KillingSearch(
        valence=valence,
        dimension=solution.sequence[-1],
        reducible=reducible,
        sequence=tuple(solution.sequence),
        separation=solution.separation,
        resolution=solution.resolution,
        product_defect=defect,
        point=local.point,
        frame=local.frame,
        ignorable=ignorable,
        _series=tuple(series),
    )


def _metric_power(local: _LocalMetric, top: int) -> Array:
    """The metric itself as a Killing tensor, g^{ab} p_a p_b, truncated at degree ``top`` in y."""
    n, active = len(local.signs), local.active
    offsets = np.cumsum([0, *(len(_exponents(active, j)) for j in range(top + 1))])
    p_index = _index(n, 2)
    total = np.zeros((int(offsets[-1]), len(p_index.table)))
    units = np.eye(n, dtype=np.int64)
    for m in range(top + 1):
        gamma, g = local.terms[m]
        if len(gamma):
            rows = offsets[m] + _index(n, m, active)(gamma)
            for a in range(n):
                for b in range(n):
                    total[rows, p_index((units[a] + units[b])[None, :])[0]] += g[:, a, b]
    return total.ravel()[None, :]


@source(
    "Houri2017",
    where="Eq. (2)-(4): the Killing equation and its prolongation (arXiv:1704.02074 pages 2-3)",
    status="read",
)
def killing_vectors(metric: Metric, x0: ArrayLike, *, max_order: int = 20, extra: int = 0) -> KillingSearch:
    """Count and construct the Killing vectors of a metric near a point: the continuous symmetries of the spacetime.

    Parameters
    ----------
    metric, x0, max_order, extra
        As in ``killing_tensors``.

    Returns
    -------
    KillingSearch
        With ``valence`` 1; ``tensor(i, x)`` returns the components xi^a of vector number i.

    References
    ----------
    [Houri2017] Eq. (2)-(4).

    Validity
    --------
    As ``killing_tensors``.

    Verification
    ------------
    tests/unit/test_killing.py: the number of symmetries of the spacetimes in the tables of [Houri2017] and
    [KruglikovSteneker2022]; ``geodesics.killing_equation_defect`` of the vectors found.
    """
    return killing_tensors(metric, x0, 1, max_order=max_order, extra=extra)
