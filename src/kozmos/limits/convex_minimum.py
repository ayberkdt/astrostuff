"""The smallest value of a convex function on a convex set, together with a bound that proves it.

A search for a best fit normally ends at a point from which no small step helps, and nothing says whether a better point
exists elsewhere. For a convex function f on a set {x: c_j(x) >= 0} with concave c_j there is such a statement. For any
numbers l_j >= 0 and any point y, convexity gives for every x of the set

    f(x) >= f(y) - sum_j l_j c_j(y) + r . (x - y),        r = grad f(y) - sum_j l_j grad c_j(y),        (1)

so that a point y with multipliers l bounds the minimum from below, whatever led to them. Point and multipliers come from
the primal-dual interior-point method [Boyd2004]: Newton steps towards grad f = sum_j l_j grad c_j and l_j c_j = 1 / t
for growing t.

The bound (1) uses nothing but the values and gradients at one point; it does not rest on the convergence of the search.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from kozmos._sources import source

Array = NDArray[np.float64]
Rows = tuple[Array, Array]
"""Linear conditions A x >= b as the pair (A, b)."""
Objective = Callable[[Array, bool], tuple[float, Array, Array]]
"""``f(x, derivatives) -> (value, gradient, Hessian)``; without derivatives only the value is used."""
_ROUNDING = 64 * np.finfo(float).eps  # share of the numbers in a bound that rounding may have changed


class Conditions(Protocol):
    """Concave functions c_j at one point, with what a Newton step needs of their derivatives."""

    values: Array

    def pull(self, weights: Array) -> Array:
        """sum_j w_j grad c_j."""

    def push(self, step: Array) -> Array:
        """grad c_j . step for every j."""

    def square(self, weights: Array) -> Array:
        """sum_j w_j (grad c_j) (grad c_j)^T."""

    def curvature(self, weights: Array) -> Array:
        """sum_j w_j Hessian of c_j."""


class ConvexRegion(Protocol):
    """A convex set given by concave functions, {x: c_j(x) >= 0}.

    Attributes
    ----------
    reach : ndarray
        For every coordinate a number that |x_i| does not exceed anywhere in the set.
    """

    reach: Array

    def values(self, x: Array) -> Array | None:
        """Values c_j(x), or None where they are not defined."""

    def conditions(self, x: Array) -> Conditions:
        """Values and derivatives of all c_j at x."""


@dataclass(frozen=True)
class DenseConditions:
    """Conditions with a full Jacobian and one Hessian for each of them (or none, if they are linear)."""

    values: Array
    jacobian: Array
    hessians: Array | None = None

    def pull(self, weights: Array) -> Array:
        return weights @ self.jacobian

    def push(self, step: Array) -> Array:
        return self.jacobian @ step

    def square(self, weights: Array) -> Array:
        return self.jacobian.T @ (self.jacobian * weights[:, None])

    def curvature(self, weights: Array) -> Array:
        size = self.jacobian.shape[1]
        return np.zeros((size, size)) if self.hessians is None else np.tensordot(weights, self.hessians, axes=1)


@dataclass(frozen=True)
class CertifiedMinimum:
    """A point of a convex set and a proof of how close it is to the best one.

    Attributes
    ----------
    point : ndarray
    value : float
        Value of the function there: the minimum cannot be larger.
    lower_bound : float
        No point of the set has a smaller value: inequality (1) of the module, less an allowance for rounding.
    multipliers : ndarray
        One number l_j >= 0 for every condition: how fast the minimum would fall if c_j(x) >= -s were allowed. Those of
        the extra rows come last.
    steps : int
        Newton steps.
    """

    point: Array
    value: float
    lower_bound: float
    multipliers: Array
    steps: int


class EmptyRegionError(ValueError):
    """No point satisfies all conditions, or none was found."""


class _WithRows:
    """Conditions of a region followed by linear ones and by "a convex function stays below a limit"."""

    def __init__(self, region: ConvexRegion, rows: Rows | None, ceiling: tuple[Objective, float] | None) -> None:
        self.region, self.rows, self.ceiling = region, rows, ceiling

    def values(self, x: Array) -> Array | None:
        c = self.region.values(x)
        if c is None:
            return None
        if self.rows is not None:
            c = np.concatenate([c, self.rows[0] @ x - self.rows[1]])
        if self.ceiling is not None:
            c = np.append(c, self.ceiling[1] - self.ceiling[0](x, False)[0])
        return c

    def conditions(self, x: Array) -> _Joined:
        inner = self.region.conditions(x)
        values, slopes, hessians = np.zeros(0), np.zeros((0, x.size)), None
        if self.rows is not None:
            values, slopes = self.rows[0] @ x - self.rows[1], self.rows[0]
        if self.ceiling is not None:
            value, gradient, hessian = self.ceiling[0](x, True)
            values, slopes = np.append(values, self.ceiling[1] - value), np.vstack([slopes, -gradient])
            hessians = -hessian
        extra = DenseConditions(values, slopes) if values.size else None
        return _Joined(inner, extra, hessians)


class _Joined:
    def __init__(self, inner: Conditions, extra: DenseConditions | None, last_hessian: Array | None) -> None:
        self.inner, self.extra, self.n, self.last_hessian = inner, extra, inner.values.size, last_hessian
        self.values = inner.values if extra is None else np.concatenate([inner.values, extra.values])

    def pull(self, w: Array) -> Array:
        first = self.inner.pull(w[: self.n])
        return first if self.extra is None else first + self.extra.pull(w[self.n :])

    def push(self, step: Array) -> Array:
        first = self.inner.push(step)
        return first if self.extra is None else np.concatenate([first, self.extra.push(step)])

    def square(self, w: Array) -> Array:
        first = self.inner.square(w[: self.n])
        return first if self.extra is None else first + self.extra.square(w[self.n :])

    def curvature(self, w: Array) -> Array:
        first = self.inner.curvature(w[: self.n])
        return first if self.last_hessian is None else first + w[-1] * self.last_hessian


def _solver(hessian: Array) -> Callable[[Array], Array]:
    """Factorize H after scaling its diagonal to one; a matrix that is not positive is made so."""
    diagonal = np.diag(hessian)
    scale = 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, float(np.max(np.abs(diagonal)))))
    scaled = hessian * scale * scale[:, None]
    added = 0.0
    for _ in range(40):
        try:
            factor = cho_factor(scaled + added * np.eye(scale.size), lower=True, check_finite=False)
            return lambda right: scale * cho_solve(factor, scale * right, check_finite=False)
        except np.linalg.LinAlgError:
            added = max(1e-14, 10.0 * added)
    raise np.linalg.LinAlgError("no positive matrix near the Hessian")


class _Directions:
    """Newton steps of the point and of the multipliers at one place; the matrix is factorized once."""

    def __init__(self, inside: _WithRows, x: Array, state: tuple[float, Array, Array], c: _Joined, now: Array) -> None:
        self.inside, self.x, self.gradient, self.c, self.now = inside, x, state[1], c, now
        self.inverse = 1.0 / c.values
        self.solve = _solver(state[2] + c.square(now * self.inverse) - c.curvature(now))

    def _towards(self, aim: Array) -> tuple[Array, Array, float]:
        """Steps for given aims of l_j, and the longest one that keeps l_j > 0."""
        step = self.solve(self.c.pull(aim) - self.gradient)
        change = aim - self.now - self.now * self.inverse * self.c.push(step)
        falling = change < 0.0
        longest = 0.99 * float(np.min(-self.now[falling] / change[falling])) if falling.any() else 1.0
        return step, change, min(1.0, longest)

    def plain(self, target: float) -> tuple[Array, Array, float]:
        """Towards l_j c_j = target for every j."""
        return self._towards(target * self.inverse)

    def corrected(self, target: float) -> tuple[Array, Array, float]:
        """The same with the curvature of the conditions along the step (Mehrotra 1992)."""
        step, change, size = self.plain(target)
        ahead = self.inside.values(self.x + size * step)
        if ahead is None:
            return step, change, size
        linear = self.c.push(step)
        bent = (ahead - self.c.values - size * linear) / size**2
        return self._towards((target - self.now * bent - change * linear) * self.inverse)


@source(
    "Boyd2004",
    where="algorithm 11.2, page 612 (primal-dual interior-point method), and Eq. (5.2), page 216 (lower bound from "
    "multipliers)",
    status="read",
    note="the remainder r in the bound is the first-order condition of convexity, Eq. (3.2), applied to the Lagrangian "
    "at a point where its gradient is not exactly zero; the second-order correction of the step is that of Mehrotra "
    "(SIAM Journal on Optimization 2, 575, 1992)",
)
def minimize_convex(
    objective: Objective,
    region: ConvexRegion,
    start: Array,
    *,
    rows: Rows | None = None,
    ceiling: tuple[Objective, float] | None = None,
    gap: float = 1e-6,
    growth: float = 12.0,
    maximum_steps: int = 400,
    stop: Callable[[Array], bool] | None = None,
) -> CertifiedMinimum:
    """Minimize a convex function on a convex set and bound the minimum from below.

    f_min >= f(y) - sum_j l_j c_j(y) - sum_i |r_i| (reach_i + |y_i|).

    Parameters
    ----------
    objective : callable
        ``objective(x, derivatives)`` returns value, gradient and Hessian.
    region : ConvexRegion
        Concave functions c_j that must not be negative.
    start : ndarray
        A point with c_j > 0 for every j, that also satisfies the additional conditions strictly.
    rows : (A, b), optional
        Additional linear conditions A x >= b.
    ceiling : (callable, float), optional
        A second convex function, in the form of ``objective``, and a limit that it must not exceed.
    gap : float
        The search ends when the value lies less than this above its lower bound.
    growth : float
        Factor by which every step tries to reduce the distance from the bound.
    maximum_steps : int
    stop : callable, optional
        ``stop(x)`` ends the search early; the bound is then weak but still valid.

    Returns
    -------
    CertifiedMinimum

    Raises
    ------
    EmptyRegionError
        If the start is not inside the set.

    References
    ----------
    [Boyd2004] Eq. (3.2), (5.2) and algorithm 11.2.

    Validity
    --------
    The lower bound needs a convex objective and concave conditions; the point and its value do not.

    Verification
    ------------
    tests/unit/test_convex_minimum.py: known minima of quadratic programs, a general solver of scipy, bounds that hold
    when the search is stopped early.
    """
    inside = _WithRows(region, rows, ceiling)
    x = np.array(start, dtype=float)
    first = inside.values(x)
    if first is None or first.min() <= 0.0:
        raise EmptyRegionError("the starting point is not strictly inside the set")
    reach = region.reach
    state = objective(x, True)
    c = inside.conditions(x)
    count = c.values.size
    # first multipliers: every condition carries the same share of the size of the objective
    multipliers = max(float(np.abs(state[1]) @ reach), 1e-300) / count / c.values
    bound, best = -np.inf, multipliers
    steps = 0
    while True:
        value, gradient, _ = state
        products = multipliers * c.values
        surplus = float(np.sum(products))
        rest = gradient - c.pull(multipliers)
        candidate = value - surplus - float(np.abs(rest) @ (reach + np.abs(x)))
        candidate -= _ROUNDING * (abs(value) + surplus + float(np.abs(gradient) @ reach))
        if candidate > bound:
            bound, best = candidate, multipliers
        if value - bound < gap or steps >= maximum_steps or (stop is not None and stop(x)):
            break
        directions = _Directions(inside, x, state, c, multipliers)
        before = float(np.linalg.norm(rest * reach)) + surplus
        # no condition may run far ahead of the others
        behind = min(1e-3, 0.3 * float(products.min()) * count / surplus)
        moved = None
        for find, share in ((directions.corrected, growth), (directions.plain, growth), (directions.corrected, 1.5)):
            step, change, size = find(surplus / count / share)
            while moved is None and size > 1e-5:
                y = x + size * step
                around = inside.values(y)
                if around is not None and around.min() > 0.0:
                    new = multipliers + size * change
                    there, ahead = inside.conditions(y), objective(y, True)
                    products = new * there.values
                    off = float(np.linalg.norm((ahead[1] - there.pull(new)) * reach))
                    falls = off + float(products.sum()) <= (1.0 - 0.01 * size) * before
                    if falls and products.min() >= behind * products.mean():
                        moved = y, new, there, ahead
                size *= 0.5
            if moved is not None:
                break
        steps += 1
        if moved is None:
            break
        x, multipliers, c, state = moved
    return CertifiedMinimum(x, float(value), bound, best, steps)


@source(
    "Boyd2004",
    where="Section 11.4.1, Eq. (11.19) and page 580 (phase I method: a point strictly inside from a minimization)",
    status="read",
    note="the violated rows are pushed one after another instead of all at once",
)
def point_inside(region: ConvexRegion, start: Array, rows: Rows) -> Array:
    """Find a point of a convex set that also satisfies linear conditions A x > b.

    max (A x - b)_r  for every violated row r in turn, until it is positive.

    Parameters
    ----------
    region : ConvexRegion
    start : ndarray
        A point strictly inside ``region``; it need not satisfy the rows.
    rows : (A, b)

    Returns
    -------
    ndarray
        A point strictly inside both.

    Raises
    ------
    EmptyRegionError
        If a row cannot be satisfied.

    References
    ----------
    [Boyd2004] Section 11.4.1.

    Validity
    --------
    Finds a point whenever the set has an interior on the right side of every row.

    Verification
    ------------
    tests/unit/test_convex_minimum.py
    """
    matrix = np.atleast_2d(np.asarray(rows[0], dtype=float))
    limit = np.atleast_1d(np.asarray(rows[1], dtype=float))
    x = np.array(start, dtype=float)
    flat = np.zeros((x.size, x.size))
    accepted: list[int] = []
    for r in range(limit.size):
        size = float(np.max(region.reach))
        scale = float(np.max(np.abs(matrix[r])))
        margin = 1e-9 * scale * size
        if matrix[r] @ x <= limit[r] + margin:
            direction = -matrix[r] / scale
            found = minimize_convex(
                lambda y, _, d=direction: (float(d @ y), d, flat),
                region,
                x,
                rows=(matrix[accepted], limit[accepted]) if accepted else None,
                gap=1e-10 * size,
                stop=lambda y, r=r, margin=margin: bool(matrix[r] @ y > limit[r] + margin),
            )
            x = found.point
            if matrix[r] @ x <= limit[r] + margin:
                raise EmptyRegionError("the extra conditions exclude every point of the set")
        accepted.append(r)
    return x
