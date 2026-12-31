"""Limits on properties of an unknown function that use only what is known about it: its sign, or its monotony.

Measurements y_i = integral K_i(t) f(t) dt + e_i determine a function f as little as a few shadows determine a body. A
regularized solution picks one f among infinitely many and says nothing about the others. The questions of physics are
often simpler: how large can the integral of f be, or its value at one place, whatever f looks like? If f is not negative
there is an answer without any assumption about its smoothness. For every vector c of numbers with

    sum_i c_i K_i(t) >= w(t)   for all t                                                                              (1)

and every f >= 0 the property q = integral w f dt satisfies q <= sum_i c_i integral K_i f dt, the noiseless data weighted
with c. So c . y, enlarged by its own error, is an upper limit on q. Two choices of c are offered:

* ``strict_range``: the c that gives the lowest limit for all f whose chi-square is below a bound. By duality this limit
  is attained: it is the largest q that occurs. With the bound for all n data it holds for every property at once.
* ``confidence_limit``: a c chosen before looking at the data, best for an expected function. The limit then has its
  confidence for every f of the class, exactly, by the argument above and nothing else.

Monotone functions are positive mixtures of steps, so they are covered by the same theorem with integrated kernels. Functions
with one maximum are positive mixtures of blocks that contain the maximum, for each place of the maximum.

The optimal c is found by the least-distance algorithm of Lawson and Hanson, which ends after finitely many steps. SciPy has
it; every solution is checked against the conditions of an optimum, and found again with orthogonal factorizations if it
fails them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, nnls
from scipy.stats import norm

from kozmos._sources import source

Array = NDArray[np.float64]
Integers = NDArray[np.int64]
Shape = Literal["positive", "decreasing", "increasing", "unimodal"]
SHAPES = ("positive", "decreasing", "increasing", "unimodal")
_EPS = float(np.finfo(float).eps)


@dataclass(frozen=True)
class LinearData:
    """Measurements that are linear in an unknown function on a grid, y = K f + noise.

    Attributes
    ----------
    grid : ndarray (M,)
        Increasing values of the variable t.
    kernel : ndarray (N, M)
        ``kernel[i, j]`` times the value of f in cell j is its contribution to datum i: K_i(t_j) times the cell width.
    values : ndarray (N,)
        The data.
    factor : ndarray (N, N)
        Lower Cholesky factor of the covariance matrix of the noise.
    """

    grid: Array
    kernel: Array
    values: Array
    factor: Array

    def whitened(self, x: Array) -> Array:
        """L^-1 x, with unit covariance if x has the covariance of the data."""
        return solve_triangular(self.factor, x, lower=True)

    def chi_square(self, f: ArrayLike) -> float:
        """Chi-square of a function given by its values on the grid."""
        r = self.whitened(self.kernel @ np.asarray(f, dtype=float) - self.values)
        return float(r @ r)


@source(
    "Hansen2008",
    where="Eq. (2.1): integral K(s, t) f(t) dt = g(s), a Fredholm equation of the first kind (page 9 of the manual)",
    status="read",
    note="discretized with one value of f in every cell",
)
def linear_data(
    grid: ArrayLike,
    kernel: Callable[[Array], ArrayLike] | ArrayLike,
    values: ArrayLike,
    sigma_or_covariance: ArrayLike,
) -> LinearData:
    """Prepare measurements y_i = integral K_i(t) f(t) dt + noise for the functions of this module.

    Parameters
    ----------
    grid : ndarray (M,)
        Increasing t. The function is taken as constant in the cells between the midpoints.
    kernel : callable or ndarray
        ``kernel(t)`` returns K_i(t) as an array (N, M); the cell widths are applied here. An array is used as it is, and
        must contain the widths; an identity matrix stands for direct measurements of f at the grid points.
    values : ndarray (N,)
        The data.
    sigma_or_covariance : ndarray (N,) or (N, N)
        Standard deviations, or the covariance matrix.

    Returns
    -------
    LinearData

    References
    ----------
    [Hansen2008] Eq. (2.1).

    Validity
    --------
    The kernels should not change much within a cell; refine the grid until the results stay the same.

    Verification
    ------------
    tests/unit/test_inversion.py: whitening with correlated noise, rejection of wrong shapes.
    """
    t, y = np.asarray(grid, dtype=float), np.asarray(values, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.diff(t) > 0.0):
        raise ValueError("the grid must be increasing and have at least two points")
    if callable(kernel):
        edges = np.concatenate([[t[0]], 0.5 * (t[1:] + t[:-1]), [t[-1]]])
        k = np.asarray(kernel(t), dtype=float) * np.diff(edges)
    else:
        k = np.asarray(kernel, dtype=float)
    if y.ndim != 1 or k.shape != (y.size, t.size) or not np.all(np.isfinite(k)) or not np.all(np.isfinite(y)):
        raise ValueError("need one finite row of the kernel for every datum and one column for every grid point")
    c = np.asarray(sigma_or_covariance, dtype=float)
    if c.shape == y.shape and np.all(c > 0.0):
        factor = np.diag(c)
    elif c.shape == (y.size, y.size):
        try:
            factor = np.linalg.cholesky(c)
        except np.linalg.LinAlgError:
            raise ValueError("the covariance matrix must be positive definite") from None
    else:
        raise ValueError("give a positive standard deviation for every datum or a covariance matrix")
    return LinearData(t, k, y, factor)


def _blocks(size: int, pairs: Integers) -> Array:
    """Columns that are one from the first to the last cell of every pair, and zero elsewhere."""
    place = np.arange(size)[:, None]
    return ((place >= pairs[:, 0]) & (place <= pairs[:, 1])).astype(float)


def _first_pairs(size: int, shape: Shape, mode: int | None) -> Integers:
    """Blocks whose positive mixtures are the functions of the class on the grid.

    Single cells make every positive function, and blocks that reach one end of the grid every monotone one. For a
    function with its maximum in a given cell these are only the blocks that begin or end there; see ``_over_blocks``.
    """
    place = np.arange(size)
    if shape == "positive":
        return np.column_stack([place, place])
    if shape == "increasing":
        return np.column_stack([place, np.full(size, size - 1)])
    if shape == "decreasing":
        return np.column_stack([np.zeros(size, dtype=np.int64), place])
    assert mode is not None
    return np.column_stack([np.minimum(place, mode), np.maximum(place, mode)])


def _over_blocks[T](
    cells: Array, pairs: Integers, mode: int | None, attempt: Callable[[Array], tuple[T, Array, float]]
) -> tuple[T, Integers]:
    """Solve a problem for all functions of a class; return its solution and the blocks that were needed.

    ``attempt(basis)`` solves it for the positive mixtures of some blocks. It also returns one number for every cell, the sum of
    which over a block says how much the solution is worse than it would be with this block, and how large such a sum may be by
    rounding. A function with its maximum in the cell ``mode`` is a mixture of all blocks that contain this cell, up to
    M^2 / 4 of them. Few take part in a solution, so those that the solution misses are added until it misses none.
    """
    size = cells.shape[1]
    while True:
        solution, missing, rounding = attempt(_blocks(size, pairs))
        if mode is None:
            return solution, pairs
        left, right = _sums(missing, mode)
        sums = left[:, None] + right  # over the block from a (rows) to b (columns)
        before, after = _sums(cells, mode)
        reach = np.sum(before**2, axis=0)[:, None] + np.sum(after**2, axis=0) + 2.0 * before.T @ after
        depth = sums / np.sqrt(np.maximum(reach, 1e-300))
        a, b = np.arange(mode + 1), np.arange(size - mode)
        wanted = np.zeros(sums.shape, dtype=bool)
        wanted[a, np.argmax(depth, axis=1)] = wanted[np.argmax(depth, axis=0), b] = True
        wanted &= sums > rounding
        wanted[pairs[:, 0], pairs[:, 1] - mode] = False
        if not wanted.any():
            return solution, pairs
        new = np.argwhere(wanted)
        pairs = np.vstack([pairs, np.column_stack([new[:, 0], new[:, 1] + mode])])


def _sums(cells: Array, mode: int) -> tuple[Array, Array]:
    """Sums from every cell a <= mode to the mode, and from behind the mode to every cell b >= mode (none for b = mode)."""
    before = np.cumsum(cells[..., mode::-1], axis=-1)[..., ::-1]
    after = np.cumsum(cells[..., mode + 1 :], axis=-1)
    return before, np.concatenate([np.zeros((*cells.shape[:-1], 1)), after], axis=-1)


def _active_set(matrix: Array, target: Array) -> Array:
    """x >= 0 with the smallest |matrix @ x - target|, for columns and a target of length about one.

    The method of Lawson and Hanson: columns enter one by one while they shorten the rest, and leave when their share would
    become negative. The least squares in between are solved by singular values, not by normal equations, so columns that
    depend on each other do no harm.
    """
    n = matrix.shape[1]
    x, used, useless = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    tolerance = 10.0 * max(matrix.shape) * _EPS
    for _ in range(50 * n):
        gain = np.where(used | useless, -np.inf, matrix.T @ (target - matrix @ x))
        new = int(np.argmax(gain))
        if gain[new] <= tolerance:
            return x
        used[new] = True
        while True:
            trial = np.zeros(n)
            trial[used] = np.linalg.lstsq(matrix[:, used], target, rcond=None)[0]
            if x[new] == 0.0 and trial[new] <= 0.0:  # its gain was rounding
                used[new], useless[new] = False, True
                break
            falling = used & (trial <= 0.0)
            if not falling.any():
                x = trial
                useless[:] = False
                break
            steps = np.where(falling, x / np.where(falling, x - trial, 1.0), np.inf)
            x = x + steps.min() * (trial - x)
            used &= ~(falling & (steps <= steps.min() * (1.0 + 1e-12))) & (x > 0.0)
            x[~used] = 0.0
    raise RuntimeError("the active set does not settle")


def _positive_least_squares(matrix: Array, target: Array) -> tuple[Array, float]:
    """x >= 0 with the smallest |matrix @ x - target|, for columns of length about one, and that distance.

    Some releases of SciPy solve normal equations here and compare with an absolute tolerance. They stop with an error, or too
    early, if the columns depend on each other; whether they do can hang on the last bits, and so on the processor.
    """
    length = float(np.linalg.norm(target))
    if length == 0.0:
        return np.zeros(matrix.shape[1]), 0.0
    goal = target / length
    try:
        x = nnls(matrix, goal, maxiter=50 * matrix.shape[1])[0]
        gain = matrix.T @ (goal - matrix @ x)
        settled = bool(np.max(np.where(x > 0.0, np.abs(gain), gain)) < 1e-11)
    except (RuntimeError, np.linalg.LinAlgError):
        settled = False
    if not settled:
        x = _active_set(matrix, goal)
    return x * length, float(np.linalg.norm(matrix @ x - goal)) * length


def _least_distance(matrix: Array, limit: Array) -> tuple[Array, Array] | None:
    """The shortest u with matrix @ u >= limit, and multipliers; None if there is no such u."""
    size = np.maximum(np.linalg.norm(matrix, axis=1), 1e-300)
    a, b = matrix / size[:, None], limit / size
    scale = max(float(np.max(np.abs(b))), 1e-300)
    e = np.vstack([a.T, b / scale])
    f = np.zeros(e.shape[0])
    f[-1] = 1.0
    x, rest = _positive_least_squares(e, f)
    if rest < 1e-10:
        return None
    r = e @ x - f
    u = -r[:-1] / r[-1] * scale
    return u, x / -r[-1] * scale / size


def _nearest(columns: Array, target: Array) -> tuple[Array, float]:
    """The positive combination of the columns that is closest to the target, and the distance."""
    size = np.maximum(np.linalg.norm(columns, axis=0), 1e-300)
    x, rest = _positive_least_squares(columns / size, target)
    return x / size, rest


def _nearest_function(cells: Array, target: Array, shape: Shape, mode: int | None) -> tuple[Array, float, Integers]:
    """The function of a class whose whitened data are closest to the target, the distance, and the blocks it needs."""

    def attempt(basis: Array) -> tuple[tuple[Array, float], Array, float]:
        x, rest = _nearest(cells @ basis, target)
        f = basis @ x
        gain = cells.T @ (target - cells @ f)
        return (f, rest), gain, 1e-11 * float(np.linalg.norm(target)) * float(np.max(np.linalg.norm(cells, axis=0)))

    (f, rest), pairs = _over_blocks(cells, _first_pairs(cells.shape[1], shape, mode), mode, attempt)
    return f, rest, pairs


class _NoLimitError(ValueError):
    """No combination of the data exceeds the weight everywhere."""

    def __init__(self) -> None:
        super().__init__("the data do not limit this property: no combination of the kernels exceeds its weight")


def _dominate(rows: Array, weight: Array, target: Array, radius: float) -> tuple[Array, Array]:
    """Minimize target . u + radius |u| over all u with rows @ u >= weight.

    For a given length s of u the solution is that of a least-distance problem around -s target / radius, and the length
    has to come out as s. Returns u and the multipliers, which are the function that attains the limit.
    """
    first = _least_distance(rows, weight)
    if first is None:
        raise _NoLimitError
    if not np.any(target):
        return first
    high = _least_distance(rows, np.full(weight.size, float(np.max(np.abs(weight)))))
    size = float(np.linalg.norm(high[0])) if high is not None else 1.0
    low = max(float(np.linalg.norm(first[0])), 1e-9 * size)

    def solve(s: float) -> tuple[Array, Array]:
        shift = s / radius * target
        found = _least_distance(rows, weight + rows @ shift)
        assert found is not None
        return found[0] - shift, found[1]

    def excess(log_s: float) -> float:
        return float(np.linalg.norm(solve(float(np.exp(log_s)))[0])) / float(np.exp(log_s)) - 1.0

    a = b = float(np.log(low))
    if excess(a) <= 0.0:
        if low > 1e-9 * size:
            return solve(low)
        # the limit is zero: a function that fits the data and does not have the property at all
        without = weight <= 1e-9 * float(np.max(np.abs(weight)))
        x = np.zeros(weight.size)
        x[without] = _nearest(rows[without].T, target)[0]
        return np.zeros(rows.shape[1]), x
    while excess(b) > 0.0:
        a, b = b, b + 1.0
        if b > np.log(low) + 60.0:
            raise ValueError("no function of the class reaches the bound of chi-square")
    return solve(float(np.exp(brentq(excess, a, b, xtol=1e-10))))


@dataclass(frozen=True)
class Limit:
    """A limit on a linear property of an unknown function.

    Attributes
    ----------
    value : float
        The limit. It holds for every function of the class (given the noise that belongs to the bound).
    attained : float
        The property of ``extreme``; the difference from ``value`` is the numerical gap.
    coefficients : ndarray (N,)
        c of the linear combination of the data that proves the limit.
    margin : float
        Smallest value of (sum_i c_i K_i - w) / max |w| over all generators of the class; not below -1e-9.
    extreme : ndarray (M,)
        A function of the class that attains the limit, on the grid.
    """

    value: float
    attained: float
    coefficients: Array
    margin: float
    extreme: Array


def _check(data: LinearData, weight: ArrayLike, shape: str) -> Array:
    w = np.asarray(weight, dtype=float)
    if w.shape != data.grid.shape or not np.all(np.isfinite(w)):
        raise ValueError("the weight needs one finite value for every grid point (with the cell width)")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    return w


def _limit(data: LinearData, weight: Array, target: Array, radius: float, shape: Shape, sign: int) -> Limit:
    """The limit c . target + radius |c| for the best c; ``target`` and the noise are whitened."""
    cells = data.whitened(data.kernel)

    def attempt(basis: Array) -> tuple[Limit, Array, float]:
        rows, w = (cells @ basis).T, sign * (weight @ basis)
        reach = np.linalg.norm(rows, axis=1)
        seen = reach > 1e-13 * float(np.max(reach))  # what no datum sees is free: it must not add to the property
        largest = max(float(np.max(np.abs(w))), 1e-300)
        if np.any(w[~seen] > 1e-12 * largest):
            raise _NoLimitError
        x = np.zeros(w.size)
        u, x[seen] = _dominate(rows[seen], w[seen] + 1e-11 * largest, target, radius)  # absorbs rounding errors
        length = float(np.linalg.norm(u))
        f = basis @ (x * (radius / length if length > 0.0 else 1.0))
        found = Limit(
            sign * (float(target @ u) + radius * length),
            float(weight @ f),
            sign * solve_triangular(data.factor, u, lower=True, trans=1),
            float(np.min(rows[seen] @ u - w[seen])) / largest,
            f,
        )
        return found, sign * weight - u @ cells, 1e-10 * largest

    best: Limit | None = None
    for mode in range(data.grid.size) if shape == "unimodal" else (None,):
        pairs = _first_pairs(data.grid.size, shape, mode)
        if mode is not None:
            _, rest, pairs = _nearest_function(cells, target, shape, mode)
            if rest >= radius:
                continue  # no function with its maximum here fits the data
        found, _ = _over_blocks(cells, pairs, mode, attempt)
        if best is None or sign * found.value > sign * best.value:
            best = found
    assert best is not None
    return best


@source(
    "Stark1990",
    where="section 2.2, Eq. (11), (12): the interval [inf H, sup H] over the models that fit the data; section 3.2, Eq. (26): "
    "its dual for x >= 0, sup {lambda . delta - chi |lambda| : lambda . f(t) <= h(t)}; section 3.1: v(D) <= v(P)",
    status="read",
    note="the technical report of the paper in J. Geophys. Res. 97, 14055 (1992)",
)
def strict_range(
    data: LinearData, weight: ArrayLike, chi2_limit: float, shape: Shape = "positive"
) -> tuple[Limit, Limit]:
    """Compute the range of q = sum_j w_j f_j over all functions f of a class whose chi-square is below a bound.

    Both ends are attained by a function (``Limit.extreme``) and proved by a combination of the data
    (``Limit.coefficients``): no function of the class that fits the data is outside.

    Parameters
    ----------
    data : LinearData
        From ``linear_data``.
    weight : ndarray (M,)
        w_j, containing the width of the cell for an integral; a unit vector asks for the value of f at one point.
    chi2_limit : float
        Bound of chi-square. The quantile of the chi-square distribution for all N data gives a range that holds with
        this confidence for every property at the same time. The minimum plus 1 or 3.84 gives the usual profile range,
        whose coverage is approximate only and can fall short of its nominal value.
    shape : str
        "positive"; "decreasing" or "increasing" (and positive); "unimodal" (positive, rising to a maximum at any place
        and falling after it).

    Returns
    -------
    low, high : Limit
        An end that the data do not limit is infinite and has no coefficients.

    References
    ----------
    [Stark1990] Eq. (11), (12), (26).

    Validity
    --------
    Functions that are constant within the cells of the grid. ``uncovered`` tests the proof for functions with any
    structure between the grid points.

    Verification
    ------------
    tests/unit/test_inversion.py: closed forms with one and two data, a general convex solver, and random functions.
    tests/unit/test_gaps_second_lot.py: functions with one maximum, against a general solver and random functions.
    """
    w = _check(data, weight, shape)
    if not chi2_limit > 0.0:
        raise ValueError("the bound of chi-square must be positive")
    target, radius = data.whitened(data.values), float(np.sqrt(chi2_limit))
    if smallest_chi_square(data, shape)[0] >= chi2_limit:
        raise ValueError("no function of the class reaches the bound of chi-square")

    def end(sign: int) -> Limit:
        try:
            return _limit(data, w, target, radius, shape, sign)
        except _NoLimitError:
            nothing = np.full(data.values.size, np.nan)
            return Limit(sign * np.inf, sign * np.inf, nothing, float("nan"), np.full(w.size, np.nan))

    return end(-1), end(1)


@source(
    "Stark1990",
    where="section 3.1, Eq. (25), (26): lambda . delta bounds the functional for every model of the class if "
    "lambda . f(t) dominates its kernel",
    status="read",
    note="for coefficients fixed in advance the error of lambda . delta is Gaussian, which gives the exact confidence; they "
    "are chosen as in [Armstrong2018] to give the best expected limit at a given function",
)
def confidence_limit(
    data: LinearData,
    weight: ArrayLike,
    expected: ArrayLike,
    confidence: float = 0.95,
    side: Literal["upper", "lower"] = "upper",
    shape: Shape = "positive",
) -> Limit:
    """Compute a limit on q = sum_j w_j f_j that holds with at least the given confidence for every f of a class.

    The coefficients c are chosen for the ``expected`` function, without use of the measured values: among all c that
    make c . y an upper limit in the mean, those with the lowest expected limit including z standard deviations of the
    noise. For every f of the class, expected or not, P(q <= c . y + z sigma_c) >= confidence. No assumption is needed
    about the behaviour of chi-square near the edge of the class.

    Parameters
    ----------
    data : LinearData
        From ``linear_data``.
    weight : ndarray (M,)
        As in ``strict_range``.
    expected : ndarray (M,)
        A function of the class for which the limit should be good. It must not be derived from ``data``.
    confidence : float
        Between 0.5 and 1, for one side.
    side : str
        "upper" or "lower".
    shape : str
        As in ``strict_range``, without "unimodal" (which is not convex).

    Returns
    -------
    Limit
        ``extreme`` is the least favourable function of the class at the noise-free expected data.

    References
    ----------
    [Stark1990] Eq. (25), (26).

    Validity
    --------
    Gaussian noise with known covariance; functions that are constant within the cells of the grid.

    Verification
    ------------
    tests/unit/test_inversion.py: coverage in simulations for the least favourable functions.
    """
    w = _check(data, weight, shape)
    f = np.asarray(expected, dtype=float)
    if f.shape != data.grid.shape or np.any(f < 0.0):
        raise ValueError("the expected function needs one value for every grid point, none of them negative")
    if shape == "unimodal":
        raise ValueError("unimodal functions do not form a convex set; use strict_range")
    if not 0.5 < confidence < 1.0 or side not in ("upper", "lower"):
        raise ValueError("the confidence must lie between 0.5 and 1 and the side be 'upper' or 'lower'")
    sign = 1 if side == "upper" else -1
    z = float(norm.ppf(confidence))
    plan = _limit(data, w, data.whitened(data.kernel @ f), z, shape, sign)
    error = float(np.linalg.norm(data.factor.T @ plan.coefficients))
    value = float(plan.coefficients @ data.values) + sign * z * error
    return Limit(value, plan.attained, plan.coefficients, plan.margin, plan.extreme)


@source(
    "Stark1990",
    where="section 2.2, Eq. (21): the misfit |f*[x] - delta| that defines the models consistent with the data",
    status="read",
    note="its minimum over the class, by the non-negative least squares of Lawson and Hanson in SciPy",
)
def smallest_chi_square(data: LinearData, shape: Shape = "positive") -> tuple[float, Array]:
    """Find the function of a class that fits best, and its chi-square.

    If even this chi-square is improbable, the data contradict the class: a test of positivity or monotony.

    Parameters
    ----------
    data : LinearData
        From ``linear_data``.
    shape : str
        As in ``strict_range``.

    Returns
    -------
    chi2 : float
    f : ndarray (M,)
        The best function; as a rule a few spikes or steps, and not unique.

    References
    ----------
    [Stark1990] Eq. (21).

    Validity
    --------
    Functions that are constant within the cells of the grid.

    Verification
    ------------
    tests/unit/test_inversion.py: isotonic regression by averaging adjacent data, and optimality conditions.
    tests/unit/test_gaps_second_lot.py: functions with one maximum, against all blocks at once in another solver.
    """
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    cells, y = data.whitened(data.kernel), data.whitened(data.values)
    best: tuple[float, Array] | None = None
    for mode in range(data.grid.size) if shape == "unimodal" else (None,):
        f, rest, _ = _nearest_function(cells, y, shape, mode)
        if best is None or rest**2 < best[0]:
            best = (rest**2, f)
    assert best is not None
    return best


@source(
    "Stark1990",
    where="section 5.2: for functions x >= 0 a vector lambda is admissible exactly if h(t) - lambda . f(t) >= 0 for all t",
    status="read",
    note="evaluated for the upper limit, with the opposite sign",
)
def uncovered(
    limit: Limit,
    kernel: Callable[[Array], ArrayLike],
    weight: Callable[[Array], ArrayLike],
    points: ArrayLike,
    side: Literal["upper", "lower"] = "upper",
) -> float:
    """Test between the grid points whether a limit holds for functions with any structure.

    An upper limit is proved for every positive function if sum_i c_i K_i(t) >= w(t) for all t.

    Parameters
    ----------
    limit : Limit
        A result for the shape "positive".
    kernel, weight : callable
        K_i(t) as an array (N, points), and w(t), without cell widths.
    points : ndarray
        Dense values of t.
    side : str
        "upper" or "lower".

    Returns
    -------
    float
        The largest violation of the inequality, in the units of w; zero or negative if there is none.

    References
    ----------
    [Stark1990] section 5.2.

    Validity
    --------
    As dense as the points: a proof needs a bound for the derivatives in addition.

    Verification
    ------------
    tests/unit/test_inversion.py: a smooth weight, and one with an edge between two grid points.
    """
    t = np.asarray(points, dtype=float)
    sign = 1.0 if side == "upper" else -1.0
    covered = limit.coefficients @ np.asarray(kernel(t), dtype=float) - np.asarray(weight(t), dtype=float)
    return float(np.max(-sign * covered))
