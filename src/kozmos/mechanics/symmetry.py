"""Finding the Noether symmetries of a Lagrangian, and the Lie algebra they form.

``kozmos.mechanics.noether`` answers "is this transformation a symmetry, and what is its charge?". This module
answers the question before it: which transformations are symmetries? For a Lagrangian given as a Python function
it returns all of them inside a stated family, with the evidence that there are no others in that family.

The condition. A point transformation t -> t + eps xi(t, q), q -> q + eps eta(t, q) is a Noether symmetry when
functions xi, eta and f(t, q) exist with

    xi dL/dt + eta . dL/dq + (d eta/dt - v d xi/dt) . dL/dv + L d xi/dt = df/dt     for all (t, q, v),

[TsamparlisPaliathanasis2018] Eq. (48), written out in Eq. (49) (the generalized Killing equations). The first
integral is I = f - L xi - dL/dv . (eta - xi v), Eq. (47). In the language of ``kozmos.mechanics.noether``
([BanadosReyes2016]) the same symmetry is delta_s q = eta - xi v with the boundary term K = f - xi L, and I is the
charge Q = K - p . delta_s q with the same sign.

The method. The condition is linear in (xi, eta, f). With polynomials of bounded order as the family it becomes a
homogeneous linear system for their coefficients, one equation for every state (t, q, v). The equations at more
random states than there are unknowns form a matrix whose null space is the space of symmetries: a sample of finite
size has the right null space almost surely once it is large enough ([Otto2023] Prop. 11, Eq. (57), for the
symmetries of a manifold; the argument for this system is that the columns are analytic functions of the state, so
that columns that are linearly independent as functions are independent at almost every choice of as many points).
The null space is read from a singular value decomposition. What rounding leaves open is measured and returned:
the ratio of the smallest singular value that counts as non-zero to the largest one that counts as zero, and the
defect of every symmetry at fresh states that were not used to find it. If the two groups of singular values are
not clearly apart, ``SymmetryResolutionError`` is raised.

What the answer covers. "None" means none of the stated order in t and q, not none at all: the oscillator has five
Noether point symmetries, four of which contain sin and cos of t. Symmetries that depend on the velocity, such as
the one behind the Runge-Lenz vector, are searched with ``generalized_symmetries`` in a family that the caller
writes down.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core._differentiation import Method, jacobian
from kozmos.core._linalg import svd
from kozmos.mechanics.lagrangian import Lagrangian, euler_lagrange_accelerations
from kozmos.mechanics.noether import BoundaryTerm, Generator, _variation_rate, noether_charge

Array = NDArray[np.float64]

_NULL = {"complex": 1e-10, "finite": 1e-6}  # singular values below this fraction of the largest count as zero
_SEPARATION = 1e3  # least ratio between the two groups of singular values
_DEFECT = {"complex": 1e-8, "finite": 1e-5}  # largest relative defect at the fresh states
_CHECKED = 8  # states at which the complex-step derivatives are compared with finite differences


class SymmetryResolutionError(ValueError):
    """The singular values do not separate symmetries from non-symmetries."""


@dataclass(frozen=True, slots=True)
class PointSymmetry:
    """A Noether point symmetry whose xi, eta and f are polynomials in (t, q_1, ..., q_n).

    Attributes
    ----------
    exponents : ndarray of int, shape (m, n + 1)
        Exponents of (t, q_1, ..., q_n) in the m monomials.
    xi : ndarray, shape (m,)
        Coefficients of xi(t, q), the change of t.
    eta : ndarray, shape (n, m)
        Coefficients of eta_i(t, q), the changes of q_i.
    boundary : ndarray, shape (m,)
        Coefficients of the boundary function f(t, q).
    """

    exponents: NDArray[np.int64]
    xi: Array
    eta: Array
    boundary: Array

    def __str__(self) -> str:
        parts = []
        for name, row in [
            ("xi", self.xi),
            *((f"eta_{i + 1}", r) for i, r in enumerate(self.eta)),
            ("f", self.boundary),
        ]:
            terms = _format(self.exponents, row)
            if terms:
                parts.append(f"{name} = {terms}")
        return ", ".join(parts) if parts else "0"


@dataclass(frozen=True, slots=True)
class SymmetrySearch:
    """The symmetries found in a family, with the evidence that these are all of them.

    Attributes
    ----------
    symmetries : tuple of PointSymmetry
        A basis in reduced form. Empty if the family contains no symmetry.
    order, t_order : int
        The family: monomials of total order at most ``order`` in (t, q) and at most ``t_order`` in t.
    singular_values : ndarray
        Singular values of the scaled matrix, divided by the largest.
    separation : float
        Smallest singular value that counts as non-zero divided by the largest that counts as zero (at least the
        machine epsilon).
    largest_defect : float
        Largest violation of the condition, over all symmetries, at states that were not used to find them, relative to
        the size of the coefficients of the equation and of the solution.
    samples : int
        Number of states used.
    """

    symmetries: tuple[PointSymmetry, ...]
    order: int
    t_order: int
    singular_values: Array
    separation: float
    largest_defect: float
    samples: int


@dataclass(frozen=True, slots=True)
class GeneralizedSymmetrySearch:
    """Symmetries found among combinations of given generators and boundary terms.

    Attributes
    ----------
    generator_coefficients : ndarray, shape (k, m)
        Row by row the combination of the m generators.
    boundary_coefficients : ndarray, shape (k, p)
        The combination of the p boundary terms that goes with it.
    generators : tuple of callable
        The k combined generators, ready for ``noether_charge``.
    boundary_terms : tuple of callable
        The k combined boundary terms.
    singular_values, separation, largest_defect, samples
        As in ``SymmetrySearch``.
    """

    generator_coefficients: Array
    boundary_coefficients: Array
    generators: tuple[Generator, ...]
    boundary_terms: tuple[BoundaryTerm, ...]
    singular_values: Array
    separation: float
    largest_defect: float
    samples: int


@dataclass(frozen=True, slots=True)
class SymmetryAlgebra:
    """The Lie algebra of a set of point symmetries and the Poisson algebra of their charges.

    Attributes
    ----------
    structure : ndarray, shape (k, k, k)
        Structure constants, [X_a, X_b] = structure[a, b, c] X_c.
    closed : bool
        True if every commutator is a combination of the given symmetries.
    closure_defect : float
        Largest coefficient of a commutator that the given symmetries do not reproduce.
    central : ndarray, shape (k, k)
        Central terms of the charges, {Q_a, Q_b} = structure[a, b, c] Q_c + central[a, b].
    central_spread : float
        Largest deviation of a central term from its mean over the states used: zero if they are constants.
    killing_form : ndarray, shape (k, k)
        K_ab = structure[a, c, d] structure[b, d, c].
    signature : tuple of int
        Numbers of positive, negative and zero eigenvalues of the Killing form.
    derived_dimension : int
        Dimension of the algebra spanned by all commutators.
    """

    structure: Array
    closed: bool
    closure_defect: float
    central: Array
    central_spread: float
    killing_form: Array
    signature: tuple[int, int, int]
    derived_dimension: int


def _format(exponents: NDArray[np.int64], row: Array) -> str:
    names = ["t", *(f"q{i + 1}" for i in range(exponents.shape[1] - 1))]
    terms = []
    for e, c in zip(exponents, row, strict=True):
        if c == 0.0:
            continue
        factors = [n if k == 1 else f"{n}^{k}" for n, k in zip(names, e, strict=True) if k]
        number = f"{c:.6g}"
        if factors and number in ("1", "-1"):
            number = number[:-1]
        terms.append(number + (" " if factors and number not in ("", "-") else "") + " ".join(factors))
    return " + ".join(terms).replace("+ -", "- ")


def _monomials(n: int, order: int, t_order: int) -> NDArray[np.int64]:
    """Exponents of all monomials in (t, q) of total order at most ``order`` and at most ``t_order`` in t."""
    rows = [
        e for e in itertools.product(range(order + 1), repeat=n + 1) if sum(e) <= order and e[0] <= t_order
    ]  # fmt: skip
    return np.array(sorted(rows, key=lambda e: (sum(e), e)), dtype=np.int64)


def _values(exponents: NDArray[np.int64], z: Array) -> Array:
    return np.prod(z[None, :] ** exponents, axis=1)


def _rates(exponents: NDArray[np.int64], z: Array, z_rate: Array) -> Array:
    """Total time derivatives of the monomials along the motion, with z_rate = (1, v)."""
    total = np.zeros(exponents.shape[0])
    for j in range(exponents.shape[1]):
        lowered = exponents.copy()
        lowered[:, j] = np.maximum(lowered[:, j] - 1, 0)
        total += exponents[:, j] * np.prod(z[None, :] ** lowered, axis=1) * z_rate[j]
    return total


def _ranges(bounds: ArrayLike, n: int, name: str) -> Array:
    arr = np.asarray(bounds, dtype=float)
    if arr.shape == (2,):
        arr = np.tile(arr, (n, 1))
    if arr.shape != (n, 2) or not np.all(arr[:, 1] > arr[:, 0]):
        raise ValueError(f"{name} must be (low, high) or an array of shape (n, 2) with low < high")
    return arr


class _Sampler:
    def __init__(self, n: int, q_range: ArrayLike, v_range: ArrayLike, t_range: tuple[float, float], rng) -> None:
        self.q = _ranges(q_range, n, "q_range")
        self.v = _ranges(v_range, n, "v_range")
        self.t = _ranges(t_range, 1, "t_range")[0]
        self.rng = np.random.default_rng(0) if rng is None else rng

    def state(self) -> tuple[Array, Array, float]:
        return (
            self.rng.uniform(self.q[:, 0], self.q[:, 1]),
            self.rng.uniform(self.v[:, 0], self.v[:, 1]),
            float(self.rng.uniform(*self.t)),
        )


def _null_space(matrix: Array, threshold: float) -> tuple[Array, Array, Array, float]:
    """Null space of a matrix whose rows and columns have different units.

    Returns the null vectors y (rows) in scaled coordinates, the column scales d (the null vectors of the matrix
    are y / d), the singular values over the largest one, and how far their two groups are apart.
    """
    rows = np.max(np.abs(matrix), axis=1, keepdims=True)
    scaled = matrix / np.where(rows > 0.0, rows, 1.0)
    columns = np.linalg.norm(scaled, axis=0)
    columns = np.where(columns > 0.0, columns, 1.0)
    _, s, vt = svd(scaled / columns, full_matrices=True)
    s = np.concatenate([s, np.zeros(matrix.shape[1] - s.size)])
    s = s / s[0] if s[0] > 0.0 else s
    null = s <= threshold
    eps = float(np.finfo(float).eps)
    if np.all(null):
        separation = np.inf
    else:
        separation = float(np.min(s[~null])) / max(eps, float(np.max(s[null])) if np.any(null) else 0.0)
    if separation < _SEPARATION:
        raise SymmetryResolutionError(
            f"the singular values do not fall into two groups (ratio {separation:.1e} at the threshold {threshold:.0e}): "
            "the Lagrangian is almost, but not exactly, symmetric at this precision, or its terms differ by many "
            "orders of magnitude in the sampled region. Rescale the coordinates or change the ranges"
        )
    return vt[null], columns, s, separation


def _reduced(vectors: Array, columns: Array, preference: Sequence[int]) -> Array:
    """Reduced row echelon form of the null vectors, pivots taken in the order of ``preference`` and set to 1.

    The elimination is done in the scaled coordinates, where the sizes of the entries can be compared; the result
    is returned in the units of the matrix.
    """
    rows = vectors.copy()
    pivots: list[int] = []
    for column in preference:
        done = len(pivots)
        if done == rows.shape[0]:
            break
        pivot = done + int(np.argmax(np.abs(rows[done:, column])))
        if abs(rows[pivot, column]) <= 1e-6 * np.max(np.abs(rows[done:])):
            continue
        rows[[done, pivot]] = rows[[pivot, done]]
        rows[done] /= rows[done, column]
        others = np.arange(rows.shape[0]) != done
        rows[others] -= np.outer(rows[others, column], rows[done])
        pivots.append(column)
    if not pivots:
        return rows
    rows = np.where(np.abs(rows) <= 1e-9 * np.max(np.abs(rows), axis=1, keepdims=True), 0.0, rows) / columns
    return rows / rows[np.arange(len(pivots)), pivots][:, None]


def _relative_defect(matrix: Array, vectors: Array, columns: Array) -> float:
    """Largest cosine between an equation (a row) and a solution, in the scaled coordinates of ``_null_space``.

    The size of the terms of one equation is no measure: for the translation of time every term vanishes, and the
    ratio of the rounding errors of two such zeros can be anything.
    """
    if not vectors.size:
        return 0.0
    rows, solutions = matrix / columns, vectors * columns
    length = np.linalg.norm(rows, axis=1, keepdims=True) * np.linalg.norm(solutions, axis=1)
    return float(np.max(np.abs(rows @ solutions.T) / np.where(length > 0.0, length, 1.0)))


@source(
    "TsamparlisPaliathanasis2018",
    where="Section 5.4-5.5, Eq. (48) (Noether condition), Eq. (49) (generalized Killing equations), Eq. (47) (first "
    "integral), arXiv:1806.05888 pages 10-11",
    status="read",
    note="the reduction to a null space for polynomial xi, eta, f, and the evidence that is returned, are this project's",
)
@source(
    "Otto2023",
    where="Section 5, Theorem 4, Eq. (32) (symmetries are the null space of a linear operator); Section 7.1, "
    "Proposition 11, Eq. (57) (a finite sample has the same null space almost surely)",
    status="read",
    note="the source states the proposition for a group acting on a manifold; the argument for the condition of "
    "Eq. (48) is in the module docstring",
)
def point_symmetries(
    lagrangian: Lagrangian,
    n: int,
    *,
    order: int = 2,
    t_order: int | None = None,
    q_range: ArrayLike = (0.5, 1.5),
    v_range: ArrayLike = (-1.0, 1.0),
    t_range: tuple[float, float] = (0.5, 1.5),
    samples: int | None = None,
    rng: np.random.Generator | None = None,
    method: Method = "complex",
) -> SymmetrySearch:
    """Find all Noether point symmetries whose xi, eta and f are polynomials of bounded order.

    Parameters
    ----------
    lagrangian : callable
        ``lagrangian(q, v, t) -> float``.
    n : int
        Number of coordinates.
    order : int, optional
        Largest total order of the monomials in (t, q_1, ..., q_n). Default 2, enough for translations, rotations,
        Galilean boosts, scalings and the conformal transformations of the 1/q^2 potential.
    t_order : int, optional
        Largest power of t; default ``order``.
    q_range, v_range : array_like, optional
        Where the states are drawn: (low, high) for all coordinates or an array of shape (n, 2). Choose a region in
        which the Lagrangian is analytic and its terms are of comparable size.
    t_range : tuple of float, optional
        The same for t.
    samples : int, optional
        Number of states; default three per unknown coefficient plus ten.
    rng : numpy.random.Generator, optional
        Source of the states; default ``numpy.random.default_rng(0)``.
    method : {"complex", "finite"}, optional
        Differentiation method for the Lagrangian.

    Returns
    -------
    SymmetrySearch
        A basis of the symmetries and the evidence for it.

    Raises
    ------
    SymmetryResolutionError
        If the singular values do not separate, or a symmetry fails at the fresh states.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (47), (48), (49). [Otto2023] Theorem 4, Prop. 11.

    Validity
    --------
    The statement is about polynomials of the given order. A larger order finds at least as many symmetries; the
    cost grows as the square of the number of monomials. A Lagrangian that is a total time derivative has every
    transformation as a symmetry. The sampled region stands for all states because the Lagrangian is analytic there.

    Verification
    ------------
    tests/unit/test_symmetry.py: the free particle (5 symmetries in one dimension, 12 in three), Kepler (4), the
    1/q^2 potential (3), uniform force; the classification of scalar-field cosmologies printed on page 26 of
    [TsamparlisPaliathanasis2018]; an almost symmetric Lagrangian.
    """
    if n < 1 or order < 0:
        raise ValueError("n must be at least 1 and order at least 0")
    t_max = order if t_order is None else min(t_order, order)
    exponents = _monomials(n, order, t_max)
    m = exponents.shape[0]
    unknowns = m * (n + 2)
    constant = int(np.flatnonzero(np.sum(exponents, axis=1) == 0)[0])
    kept = np.array([k for k in range(unknowns) if k != m * (n + 1) + constant])  # f = const is no symmetry
    count = 3 * unknowns + 10 if samples is None else samples
    if count < unknowns:
        raise ValueError(f"at least {unknowns} samples are needed for {unknowns} unknown coefficients")
    sampler = _Sampler(n, q_range, v_range, t_range, rng)

    def whole(y: Array) -> ArrayLike:
        return lagrangian(y[:n], y[n : 2 * n], y[2 * n])

    def equations(number: int, checked: int) -> Array:
        rows = np.empty((number, unknowns))
        for i in range(number):
            q, v, t = sampler.state()
            state = np.concatenate([q, v, [t]])
            value = float(np.real(lagrangian(q, v, t)))
            slope = jacobian(whole, state, method, check=i < checked)
            if slope.shape != (2 * n + 1,) or not np.isfinite(value) or not np.all(np.isfinite(slope)):
                raise ValueError("the Lagrangian must return a finite scalar in the sampled region")
            z = np.concatenate([[t], q])
            values = _values(exponents, z)
            rates = _rates(exponents, z, np.concatenate([[1.0], v]))
            by_q, by_v, by_t = slope[:n], slope[n : 2 * n], slope[2 * n]
            rows[i, :m] = values * by_t + rates * (value - float(v @ by_v))
            for k in range(n):
                rows[i, m * (k + 1) : m * (k + 2)] = values * by_q[k] + rates * by_v[k]
            rows[i, m * (n + 1) :] = -rates
        return rows[:, kept]

    vectors, columns, singular_values, separation = _null_space(equations(count, _CHECKED), _NULL[method])
    # pivots: low orders first, eta before xi before f, so that translations and rotations come out in plain form
    block = kept // m
    rank_of_block = np.where(block == 0, 1, np.where(block == n + 1, 2, 0))
    preference = np.lexsort((block, rank_of_block, np.sum(exponents[kept % m], axis=1)))
    vectors = _reduced(vectors, columns, [int(k) for k in preference])
    defect = _relative_defect(equations(max(20, unknowns // 4), _CHECKED), vectors, columns)
    if defect > _DEFECT[method]:
        raise SymmetryResolutionError(f"a symmetry fails at states that were not used to find it (defect {defect:.1e})")
    symmetries = []
    for vector in vectors:
        full = np.zeros(unknowns)
        full[kept] = vector
        table = full.reshape(n + 2, m)
        symmetries.append(PointSymmetry(exponents, table[0], table[1 : n + 1], table[n + 1]))
    return SymmetrySearch(tuple(symmetries), order, t_max, singular_values, separation, defect, count)


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (47): the combination eta^i - xi qdot^i, arXiv:1806.05888 page 10",
    status="read",
    note="identified with delta_s q of [BanadosReyes2016] line 190, the difference q'(t) - q(t) at equal argument",
)
def symmetry_generator(symmetry: PointSymmetry) -> Generator:
    """Build delta_s q = eta(t, q) - xi(t, q) v of a point symmetry, for the functions of ``noether``.

    Parameters
    ----------
    symmetry : PointSymmetry
        A symmetry from ``point_symmetries``.

    Returns
    -------
    callable
        ``generator(q, v, t)``.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (47).

    Validity
    --------
    Depends on the velocity if xi is not zero; ``symmetry_defect`` then needs the acceleration.

    Verification
    ------------
    tests/unit/test_symmetry.py: ``symmetry_defect`` vanishes at random (q, v, a, t) for every symmetry found.
    """

    def generator(q: Array, v: Array, t: float) -> ArrayLike:
        z = np.concatenate([[t], q])
        values = np.prod(z[None, :] ** symmetry.exponents, axis=1)
        return symmetry.eta @ values - (symmetry.xi @ values) * np.asarray(v)

    return generator


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (47): the terms f - L xi, arXiv:1806.05888 page 10",
    status="read",
    note="K = f - xi L makes the charge Q = K - p . delta_s q of [BanadosReyes2016] equal to the first integral",
)
def symmetry_boundary_term(lagrangian: Lagrangian, symmetry: PointSymmetry) -> BoundaryTerm:
    """Build the boundary term K = f(t, q) - xi(t, q) L of a point symmetry, for the functions of ``noether``.

    Parameters
    ----------
    lagrangian : callable
        The Lagrangian the symmetry belongs to.
    symmetry : PointSymmetry
        A symmetry from ``point_symmetries``.

    Returns
    -------
    callable
        ``boundary_term(q, v, t)``.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (47).

    Validity
    --------
    Only together with ``symmetry_generator`` of the same symmetry.

    Verification
    ------------
    tests/unit/test_symmetry.py: the defect and the conservation of the charge along integrated orbits.
    """

    def boundary_term(q: Array, v: Array, t: float) -> ArrayLike:
        z = np.concatenate([[t], q])
        values = np.prod(z[None, :] ** symmetry.exponents, axis=1)
        k = symmetry.boundary @ values
        xi = symmetry.xi @ values
        return k - xi * lagrangian(q, v, t) if np.any(symmetry.xi) else k

    return boundary_term


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (47): I = f - L xi - dL/dqdot^i (eta^i - xi qdot^i), arXiv:1806.05888 page 10",
    status="read",
)
def symmetry_charge(
    lagrangian: Lagrangian,
    symmetry: PointSymmetry,
    q: ArrayLike,
    v: ArrayLike,
    t: float = 0.0,
    method: Method = "complex",
) -> float:
    """Evaluate the conserved quantity of a point symmetry: I = f - xi L - p . (eta - xi v).

    Parameters
    ----------
    lagrangian : callable
        ``lagrangian(q, v, t) -> float``.
    symmetry : PointSymmetry
        A symmetry from ``point_symmetries``.
    q, v : array_like
        Coordinates and velocities, 1-D arrays of equal length.
    t : float, optional
        Value of the independent variable.
    method : {"complex", "finite"}, optional
        Differentiation method for p = dL/dv.

    Returns
    -------
    float
        I. The sign is that of ``noether_charge``: minus the momentum for a translation, plus the energy function
        for xi = -1.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (47).

    Validity
    --------
    Conserved on solutions of the Euler-Lagrange equations of the same Lagrangian.

    Verification
    ------------
    tests/unit/test_symmetry.py: constant along integrated orbits; energy, momentum and angular momentum of the
    free particle and the Kepler problem.
    """
    return noether_charge(
        lagrangian, q, v, t, symmetry_generator(symmetry), symmetry_boundary_term(lagrangian, symmetry), method
    )


@source(
    "BanadosReyes2016",
    where="Eq. (sym) (line 139) and Eq. (sym3) (line 226): delta_s L = dK/dt for any q(t)",
    status="read",
    note="linear in the generator and the boundary term; the reduction to a null space over a family given by the caller "
    "is this project's",
)
@source(
    "Otto2023",
    where="Section 7.1, Proposition 11, Eq. (57) (a finite sample has the same null space almost surely)",
    status="read",
    note="see the module docstring",
)
def generalized_symmetries(
    lagrangian: Lagrangian,
    generators: Sequence[Generator],
    boundary_terms: Sequence[BoundaryTerm],
    n: int,
    *,
    q_range: ArrayLike = (0.5, 1.5),
    v_range: ArrayLike = (-1.0, 1.0),
    t_range: tuple[float, float] = (0.5, 1.5),
    samples: int | None = None,
    rng: np.random.Generator | None = None,
    method: Method = "complex",
) -> GeneralizedSymmetrySearch:
    """Find all symmetries delta_s q = sum c_k g_k(q, v, t), K = sum b_j K_j(q, v, t) in a family of the caller.

    The generators may depend on the velocity. The condition delta_s L = dK/dt must hold for every q(t), so the
    states are drawn with independent accelerations.

    Parameters
    ----------
    lagrangian : callable
        ``lagrangian(q, v, t) -> float``.
    generators : sequence of callable
        ``g_k(q, v, t) -> array of length n``.
    boundary_terms : sequence of callable
        ``K_j(q, v, t) -> float``; may be empty.
    n : int
        Number of coordinates.
    q_range, v_range, t_range, samples, rng, method
        As in ``point_symmetries``; accelerations are drawn from ``v_range``. Default number of samples: three per
        unknown plus ten.

    Returns
    -------
    GeneralizedSymmetrySearch
        The coefficients, the combined callables and the evidence. Combinations of boundary terms alone that are
        constant (they carry no transformation) are left out.

    Raises
    ------
    SymmetryResolutionError
        As in ``point_symmetries``.

    References
    ----------
    [BanadosReyes2016] Eq. (sym), Eq. (sym3). [Otto2023] Prop. 11.

    Validity
    --------
    The statement is about the given family only.

    Verification
    ------------
    tests/unit/test_symmetry.py: the two components of the Runge-Lenz vector of the plane Kepler problem from
    generators bilinear in q and v, conserved along an integrated orbit; none for the potential 1/r^1.1.
    """
    m, p = len(generators), len(boundary_terms)
    if m == 0:
        raise ValueError("at least one generator is needed")
    unknowns = m + p
    count = 3 * unknowns + 10 if samples is None else samples
    if count < unknowns:
        raise ValueError(f"at least {unknowns} samples are needed for {unknowns} unknown coefficients")
    sampler = _Sampler(n, q_range, v_range, t_range, rng)

    def total_rate(f: Callable, q: Array, v: Array, a: Array, t: float, check: bool) -> tuple[Array, Array]:
        """The value of f(q, v, t) and its total time derivative for the acceleration a."""
        state = np.concatenate([q, v, [t]])
        slope = jacobian(lambda y: f(y[:n], y[n : 2 * n], y[2 * n]), state, method, check=check)
        return np.asarray(np.real(f(q, v, t)), dtype=float), slope @ np.concatenate([v, a, [1.0]])

    def equations(number: int) -> Array:
        rows = np.empty((number, unknowns))
        for i in range(number):
            q, v, t = sampler.state()
            a = sampler.state()[1]
            check = i < _CHECKED
            state = np.concatenate([q, v, [t]])
            slope = jacobian(lambda y: lagrangian(y[:n], y[n : 2 * n], y[2 * n]), state, method, check=check)
            for k, g in enumerate(generators):
                shift, rate = total_rate(g, q, v, a, t, check)
                rows[i, k] = slope[:n] @ shift + slope[n : 2 * n] @ rate
            for j, term in enumerate(boundary_terms):
                rows[i, m + j] = -total_rate(term, q, v, a, t, check)[1]
        return rows

    vectors, columns, singular_values, separation = _null_space(equations(count), _NULL[method])
    vectors = _reduced(vectors, columns, list(range(unknowns)))
    vectors = vectors[np.any(vectors[:, :m] != 0.0, axis=1)]
    defect = _relative_defect(equations(max(20, unknowns // 4)), vectors, columns)
    if defect > _DEFECT[method]:
        raise SymmetryResolutionError(f"a symmetry fails at states that were not used to find it (defect {defect:.1e})")

    def combined_generator(c: Array) -> Generator:
        used = [(ck, g) for ck, g in zip(c, generators, strict=True) if ck != 0.0]
        return lambda q, v, t: sum(ck * np.asarray(g(q, v, t)) for ck, g in used)

    def combined_boundary(b: Array) -> BoundaryTerm:
        used = [(bj, term) for bj, term in zip(b, boundary_terms, strict=True) if bj != 0.0]
        return lambda q, v, t: sum((bj * np.asarray(term(q, v, t)) for bj, term in used), start=0.0 * q[0])

    return GeneralizedSymmetrySearch(
        vectors[:, :m],
        vectors[:, m:],
        tuple(combined_generator(row[:m]) for row in vectors),
        tuple(combined_boundary(row[m:]) for row in vectors),
        singular_values,
        separation,
        defect,
        count,
    )


def _as_dicts(symmetry: PointSymmetry) -> list[dict[tuple[int, ...], float]]:
    return [
        {tuple(int(k) for k in e): float(c) for e, c in zip(symmetry.exponents, row, strict=True) if c != 0.0}
        for row in [symmetry.xi, *symmetry.eta]
    ]


def _directional(x: list[dict], component: dict) -> dict[tuple[int, ...], float]:
    """X(g) = X^j dg/dz_j for a vector field X and a function g, both polynomial."""
    result: dict[tuple[int, ...], float] = {}
    for j, xj in enumerate(x):
        for e, c in component.items():
            if e[j] == 0:
                continue
            for d, b in xj.items():
                key = tuple(p + r - (1 if i == j else 0) for i, (p, r) in enumerate(zip(e, d, strict=True)))
                result[key] = result.get(key, 0.0) + e[j] * c * b
    return result


@source(
    "Govaerts2008",
    where="Section 5.5, Eq. (401) and Eq. (404): {gamma^a, gamma^b} = C^ab_c gamma^c + C^ab with constants C^ab, the "
    "central extension; Eq. (442)-(445): the free particle, C^ab = m; arXiv:0812.0721 pages 70, 76",
    status="read",
    note="the source's charge gamma is minus the charge Q used here, which leaves the brackets of two charges unchanged",
)
@source(
    "BanadosReyes2016",
    where="Section 2.2, Eq. (2.47) (a charge generates its symmetry through the Poisson bracket) and Eq. (2.51)",
    status="read",
    note="derivation in this project: {Q_a, Q_b} = delta_a Q_b = dQ_b/dq . delta_a q + dQ_b/dv . d(delta_a q)/dt on a "
    "solution, evaluated without the Legendre transform",
)
def symmetry_algebra(
    lagrangian: Lagrangian,
    symmetries: Sequence[PointSymmetry],
    *,
    q_range: ArrayLike = (0.5, 1.5),
    v_range: ArrayLike = (-1.0, 1.0),
    t_range: tuple[float, float] = (0.5, 1.5),
    samples: int = 6,
    rng: np.random.Generator | None = None,
) -> SymmetryAlgebra:
    """Compute the structure constants, the Killing form and the central charges of a set of symmetries.

    The commutator of two symmetries, as vector fields X = xi d/dt + eta . d/dq, is again a symmetry. The Poisson
    brackets of the charges repeat the structure constants up to constants, {Q_a, Q_b} = C_ab^c Q_c + Z_ab. A Z that
    no redefinition of the charges removes is a central extension: for translations and boosts of a free particle
    it is the mass.

    Parameters
    ----------
    lagrangian : callable
        ``lagrangian(q, v, t) -> float``, with a regular matrix d2L/dv dv.
    symmetries : sequence of PointSymmetry
        For example ``point_symmetries(...).symmetries``.
    q_range, v_range, t_range, rng
        As in ``point_symmetries``, for the states at which the central terms are measured.
    samples : int, optional
        Number of these states.

    Returns
    -------
    SymmetryAlgebra
        Structure constants, closure, central terms, Killing form with its signature, dimension of the derived
        algebra.

    References
    ----------
    [Govaerts2008] Eq. (401), (404), (442)-(445). [BanadosReyes2016] Section 2.2.

    Validity
    --------
    ``closed`` is False when the search was limited to an order that a commutator exceeds; the structure constants
    are then a least-squares fit and mean nothing. ``central`` depends on the choice of the constants that may be
    added to the charges (here f has no constant term); that some Z cannot be removed does not depend on it. A
    Killing form without zero eigenvalues means a semisimple algebra; all eigenvalues negative, a compact one.

    Verification
    ------------
    tests/unit/test_symmetry.py: so(3) for the Kepler rotations (signature (0, 3, 0)), sl(2, R) for the 1/q^2
    potential (2, 1, 0), the Jacobi identity, and the mass as the central charge of a free particle.
    """
    k = len(symmetries)
    if k == 0:
        raise ValueError("at least one symmetry is needed")
    fields = [_as_dicts(s) for s in symmetries]
    brackets: dict[tuple[int, int], list[dict[tuple[int, ...], float]]] = {}
    keys: set[tuple[int, tuple[int, ...]]] = {(i, e) for f in fields for i, part in enumerate(f) for e in part}
    for a in range(k):
        for b in range(a + 1, k):
            parts = []
            for i in range(len(fields[a])):
                first, second = _directional(fields[a], fields[b][i]), _directional(fields[b], fields[a][i])
                parts.append({e: first.get(e, 0.0) - second.get(e, 0.0) for e in {*first, *second}})
            brackets[a, b] = parts
            keys |= {(i, e) for i, part in enumerate(parts) for e in part}
    index = {key: r for r, key in enumerate(sorted(keys))}

    def column(parts: list[dict[tuple[int, ...], float]]) -> Array:
        out = np.zeros(len(index))
        for i, part in enumerate(parts):
            for e, c in part.items():
                out[index[i, e]] = c
        return out

    basis = np.stack([column(f) for f in fields], axis=1)
    structure = np.zeros((k, k, k))
    closure = 0.0
    for (a, b), parts in brackets.items():
        target = column(parts)
        c = np.linalg.lstsq(basis, target, rcond=None)[0]
        closure = max(closure, float(np.max(np.abs(basis @ c - target))))
        c = np.where(np.abs(c) < 1e-9 * max(1.0, float(np.max(np.abs(c)))), 0.0, c)
        structure[a, b], structure[b, a] = c, -c
    closed = closure <= 1e-7

    n = symmetries[0].eta.shape[0]
    sampler = _Sampler(n, q_range, v_range, t_range, rng)
    generators = [symmetry_generator(s) for s in symmetries]
    central = np.zeros((samples, k, k))
    for i in range(samples):
        q, v, t = sampler.state()
        # (this call also tests that the Lagrangian is analytic at the state)
        acceleration = euler_lagrange_accelerations(lagrangian, q, v, t)

        def all_charges(y: Array, t: float = t) -> Array:
            """Eq. (47) of [TsamparlisPaliathanasis2018] for every symmetry, with one evaluation of L and p."""
            position, rate = y[:n], y[n:]
            value = float(np.real(lagrangian(position, rate, t)))
            momentum = jacobian(lambda x: lagrangian(position, x, t), rate, "complex", check=False)
            z = np.concatenate([[t], position])
            charges = []
            for s in symmetries:
                monomials = _values(s.exponents, z)
                xi = float(s.xi @ monomials)
                charges.append(s.boundary @ monomials - xi * value - momentum @ (s.eta @ monomials - xi * rate))
            return np.array(charges)

        state = np.concatenate([q, v])
        charges = all_charges(state)
        slopes = jacobian(all_charges, state, "finite")  # slopes[b, :]
        for a, g in enumerate(generators):
            shift = np.asarray(g(q, v, t), dtype=float)
            rate = _variation_rate(g, q, v, acceleration, t, "complex")
            central[i, a] = slopes @ np.concatenate([shift, rate]) - structure[a] @ charges
    mean = np.mean(central, axis=0)
    spread = float(np.max(np.abs(central - mean)))
    mean = np.where(np.abs(mean) <= max(1e-9, 10.0 * spread), 0.0, mean)

    killing = np.einsum("acd,bdc->ab", structure, structure)
    eigenvalues = np.linalg.eigvalsh(killing)
    limit = 1e-8 * max(1.0, float(np.max(np.abs(eigenvalues))))
    signature = (
        int(np.sum(eigenvalues > limit)),
        int(np.sum(eigenvalues < -limit)),
        int(np.sum(np.abs(eigenvalues) <= limit)),
    )
    derived = int(
        np.linalg.matrix_rank(structure.reshape(-1, k), tol=1e-8 * max(1.0, float(np.max(np.abs(structure)))))
    )
    return SymmetryAlgebra(structure, closed, closure, mean, spread, killing, signature, derived)
