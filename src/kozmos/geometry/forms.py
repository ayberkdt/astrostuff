"""Differential forms: the calculus in which conservation laws and topological numbers are the same kind of statement.

A p-form is what can be integrated over a surface of p dimensions. Three operations are enough for most of classical field
theory: the wedge product, the exterior derivative d and, if there is a metric, the Hodge star. Two facts make them useful here:

- d d = 0 and Stokes' theorem, int_S d omega = oint_dS omega: the integral of a closed form (d omega = 0) over a closed surface
  does not change when the surface is deformed. This is how a conserved charge can be measured at any distance, and how
  the integral of a curvature counts something;
- a closed form need not be the derivative of another one, and where it is not, the space has a hole
  (de Rham, [Carroll1997] Eq. (1.85)).

A form is given by a Python function that returns its independent components, those with increasing indices, in
lexicographic order: for a 2-form in three dimensions (12, 13, 23), counted from zero (01, 02, 12). All operations act on
Taylor polynomials (``kozmos.core.taylor``) and return a form again, so that derivatives of any order are exact to rounding and
operations can be nested: ``exterior_derivative(hodge_star(exterior_derivative(a), metric))``.

Conventions: [Carroll1997], (A ^ B) = (p + q)! / (p! q!) A_[.. B_..], (dA) = (p + 1) d_[mu A_..], and

    (*A)_{m_1 .. m_{n-p}} = (1 / p!) eps^{k_1 .. k_p}_{m_1 .. m_{n-p}} A_{k_1 .. k_p},   eps_{0 1 .. n-1} = + sqrt(|g|).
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

from kozmos._sources import source
from kozmos.core.taylor import TaylorSeries, _algebra, taylor_variables

Array = NDArray[np.float64]
Field = Callable[[NDArray], ArrayLike]


# ---------------------------------------------------------------------- tables of indices


@lru_cache(maxsize=256)
def _indices(n: int, p: int) -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.combinations(range(n), p))


@lru_cache(maxsize=256)
def _place(n: int, p: int) -> dict[tuple[int, ...], int]:
    return {index: i for i, index in enumerate(_indices(n, p))}


def _sign(sequence: Sequence[int]) -> int:
    """Sign of the permutation that sorts a sequence of different numbers."""
    return -1 if sum(a > b for a, b in itertools.combinations(sequence, 2)) % 2 else 1


@lru_cache(maxsize=256)
def _wedge_table(n: int, p: int, q: int) -> tuple[tuple[int, int, int, int], ...]:
    out = []
    for i, a in enumerate(_indices(n, p)):
        for j, b in enumerate(_indices(n, q)):
            if not set(a) & set(b):
                out.append((i, j, _place(n, p + q)[tuple(sorted(a + b))], _sign(a + b)))
    return tuple(out)


@lru_cache(maxsize=256)
def _slope_table(n: int, order: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """For d/dx_i of a polynomial of degree order + 1: places (n, N) of alpha + e_i and factors alpha_i + 1."""
    upper = _algebra(n, order + 1)
    exponents = _algebra(n, order).exponents
    rank = np.argsort(upper.codes)
    base = (order + 2) ** np.arange(n, dtype=np.int64)
    codes = exponents @ base + base[:, None]
    return rank[np.searchsorted(upper.codes, codes, sorter=rank)], (exponents + 1).T


def _jet_of(function: Field, x: NDArray, shape: tuple[int, ...]) -> NDArray:
    """Taylor coefficients (*shape, N) of a function evaluated on Taylor variables."""
    size = len(x[0].exponents)
    values = np.asarray(function(x), dtype=object)
    if values.size != math.prod(shape):
        raise ValueError(f"the function must return {math.prod(shape)} components, not {values.size}")
    flat = values.reshape(-1)
    kind = np.result_type(
        float, *(v.coefficients.dtype if isinstance(v, TaylorSeries) else np.asarray(v).dtype for v in flat)
    )
    out = np.zeros((flat.size, size), dtype=kind)
    for i, v in enumerate(flat):
        if isinstance(v, TaylorSeries):
            out[i] = v.coefficients
        else:
            out[i, 0] = v
    return out.reshape(*shape, size)


def _multiply(n: int, order: int, a: NDArray, b: NDArray) -> NDArray:
    return _algebra(n, order).multiply(a, b)


# ---------------------------------------------------------------------- the class


class DifferentialForm:
    """A differential form on an open set of R^n.

    Attributes
    ----------
    dimension, degree : int
        n and p.
    """

    __slots__ = ("_jet", "degree", "dimension")

    def __init__(self, dimension: int, degree: int, components: Field) -> None:
        """``components(x)`` returns the C(n, p) components with increasing indices; a number for p = 0."""
        if not 0 <= degree <= dimension:
            raise ValueError("the degree must lie between 0 and the dimension")
        self.dimension, self.degree = dimension, degree
        shape = (math.comb(dimension, degree),)

        def jet(point: Array, order: int) -> NDArray:
            return _jet_of(components, taylor_variables(point, order), shape)

        self._jet = jet

    @classmethod
    def _made(cls, dimension: int, degree: int, jet: Callable[[Array, int], NDArray]) -> DifferentialForm:
        out = cls.__new__(cls)
        out.dimension, out.degree, out._jet = dimension, degree, jet
        return out

    def _point(self, point: ArrayLike) -> Array:
        x = np.asarray(point, dtype=float)
        if x.shape != (self.dimension,):
            raise ValueError(f"the point must have {self.dimension} coordinates")
        return x

    @property
    def indices(self) -> tuple[tuple[int, ...], ...]:
        """The index tuples of the components, in their order."""
        return _indices(self.dimension, self.degree)

    def __call__(self, point: ArrayLike) -> NDArray:
        """The independent components at a point, shape (C(n, p),)."""
        return self._jet(self._point(point), 0)[:, 0]

    def tensor(self, point: ArrayLike) -> NDArray:
        """All components at a point as an antisymmetric array with p axes of length n."""
        values = self(point)
        out = np.zeros((self.dimension,) * self.degree, dtype=values.dtype)
        for value, index in zip(values, self.indices, strict=True):
            for order in itertools.permutations(range(self.degree)):
                out[tuple(index[k] for k in order)] = _sign(order) * value
        return out

    def evaluate(self, point: ArrayLike, *vectors: ArrayLike) -> Any:
        """The value on p vectors, omega(v_1, ..., v_p) = sum over components of omega_I det(v_I)."""
        if len(vectors) != self.degree:
            raise ValueError(f"a form of degree {self.degree} needs {self.degree} vectors")
        values = self(point)
        if not vectors:
            return values[0]
        v = np.array([np.asarray(x) for x in vectors])
        minors = np.linalg.det(np.stack([v[:, list(index)] for index in self.indices]))
        return values @ minors

    def _same(self, other: DifferentialForm) -> None:
        if (other.dimension, other.degree) != (self.dimension, self.degree):
            raise ValueError("only forms of the same degree on the same space can be added")

    def __add__(self, other: DifferentialForm) -> DifferentialForm:
        self._same(other)
        return self._made(self.dimension, self.degree, lambda x, m: self._jet(x, m) + other._jet(x, m))

    def __neg__(self) -> DifferentialForm:
        return self * -1.0

    def __sub__(self, other: DifferentialForm) -> DifferentialForm:
        return self + (-other)

    def __mul__(self, factor: object) -> DifferentialForm:
        """Multiply by a number or by a function of the point."""
        if callable(factor) and not isinstance(factor, DifferentialForm):
            return wedge(DifferentialForm(self.dimension, 0, factor), self)
        if isinstance(factor, DifferentialForm):
            raise TypeError("use wedge() for the product of two forms")
        return self._made(self.dimension, self.degree, lambda x, m: self._jet(x, m) * factor)

    __rmul__ = __mul__

    def __xor__(self, other: DifferentialForm) -> DifferentialForm:
        """``a ^ b`` is ``wedge(a, b)``. In Python ^ binds more weakly than + and *: use brackets."""
        return wedge(self, other)


# ---------------------------------------------------------------------- operations


@source("Carroll1997", where="Eq. (1.79): the coordinate basis dx^mu (arXiv:gr-qc/9712019 page 21)", status="read")
def coordinate_forms(dimension: int) -> tuple[DifferentialForm, ...]:
    """Return the basis dx^0, ..., dx^(n-1) of the 1-forms.

    dx^i (v) = v^i

    Parameters
    ----------
    dimension : int
        n.

    Returns
    -------
    tuple of DifferentialForm

    References
    ----------
    [Carroll1997] section 1.

    Validity
    --------
    Any dimension.

    Verification
    ------------
    tests/unit/test_forms.py: areas of parallelograms from dx ^ dy.
    """

    def basis(i: int) -> DifferentialForm:
        def jet(x: Array, order: int) -> NDArray:
            out = np.zeros((dimension, len(_algebra(dimension, order).exponents)))
            out[i, 0] = 1.0
            return out

        return DifferentialForm._made(dimension, 1, jet)

    return tuple(basis(i) for i in range(dimension))


@source("Carroll1997", where="Eq. (1.79), (1.81) (arXiv:gr-qc/9712019 pages 21, 22)", status="read")
def wedge(a: DifferentialForm, b: DifferentialForm) -> DifferentialForm:
    """Return the wedge product of two forms.

    (A ^ B)_{m_1 .. m_{p+q}} = (p + q)! / (p! q!) A_[m_1 .. B_ .. m_{p+q}],   A ^ B = (-1)^{p q} B ^ A

    Parameters
    ----------
    a, b : DifferentialForm
        On the same space, with p + q <= n.

    Returns
    -------
    DifferentialForm
        Degree p + q.

    References
    ----------
    [Carroll1997] Eq. (1.79).

    Validity
    --------
    ``ValueError`` if p + q > n, where the product is zero.

    Verification
    ------------
    tests/unit/test_forms.py: sign rule, associativity, the determinant as a product of n 1-forms.
    """
    if a.dimension != b.dimension:
        raise ValueError("the forms live on spaces of different dimension")
    n, p, q = a.dimension, a.degree, b.degree
    if p + q > n:
        raise ValueError("the product vanishes: its degree exceeds the dimension")

    def jet(x: Array, order: int) -> NDArray:
        left, right = a._jet(x, order), b._jet(x, order)
        out = np.zeros((math.comb(n, p + q), left.shape[1]), dtype=np.result_type(left, right))
        for i, j, k, sign in _wedge_table(n, p, q):
            if left[i].any() and right[j].any():
                out[k] += sign * _multiply(n, order, left[i], right[j])
        return out

    return DifferentialForm._made(n, p + q, jet)


@source("Carroll1997", where="Eq. (1.82)-(1.84) (arXiv:gr-qc/9712019 page 22)", status="read")
def exterior_derivative(a: DifferentialForm) -> DifferentialForm:
    """Return the exterior derivative of a form.

    (dA)_{m_1 .. m_{p+1}} = (p + 1) partial_[m_1 A_{m_2 .. m_{p+1}]},   d d A = 0

    Parameters
    ----------
    a : DifferentialForm
        Degree p < n.

    Returns
    -------
    DifferentialForm
        Degree p + 1.

    References
    ----------
    [Carroll1997] Eq. (1.82).

    Validity
    --------
    Derivatives are exact to rounding. ``ValueError`` for p = n, where the derivative is zero.

    Verification
    ------------
    tests/unit/test_forms.py: d d = 0, the product rule, gradient, curl and divergence in three dimensions, Stokes' theorem.
    """
    n, p = a.dimension, a.degree
    if p == n:
        raise ValueError("the derivative of a form of the highest degree is zero")

    def jet(x: Array, order: int) -> NDArray:
        c = a._jet(x, order + 1)
        places, factors = _slope_table(n, order)
        out = np.zeros((math.comb(n, p + 1), factors.shape[1]), dtype=c.dtype)
        for k, index in enumerate(_indices(n, p + 1)):
            for position, i in enumerate(index):
                rest = _place(n, p)[index[:position] + index[position + 1 :]]
                out[k] += (-1) ** position * c[rest][places[i]] * factors[i]
        return out

    return DifferentialForm._made(n, p + 1, jet)


@source(
    "Carroll1997",
    where="Eq. (5.5): the value of a form on a vector (arXiv:gr-qc/9712019 page 130)",
    status="read",
    note="for a p-form the first index is contracted, and a form of degree p - 1 remains",
)
def interior_product(vector: Field, a: DifferentialForm) -> DifferentialForm:
    """Return the contraction of a form with a vector field.

    (i_X A)_{m_2 .. m_p} = X^m A_{m m_2 .. m_p}

    Parameters
    ----------
    vector : callable
        ``vector(x)`` returns the components X^m, shape (n,).
    a : DifferentialForm
        Degree p >= 1.

    Returns
    -------
    DifferentialForm
        Degree p - 1.

    References
    ----------
    [Carroll1997].

    Validity
    --------
    Any vector field written with numpy operations.

    Verification
    ------------
    tests/unit/test_forms.py: i_X i_X = 0, the product rule, the value on vectors.
    """
    n, p = a.dimension, a.degree
    if p == 0:
        raise ValueError("a function cannot be contracted")

    def jet(x: Array, order: int) -> NDArray:
        c, v = a._jet(x, order), _jet_of(vector, taylor_variables(x, order), (n,))
        out = np.zeros((math.comb(n, p - 1), c.shape[1]), dtype=np.result_type(c, v))
        for k, index in enumerate(_indices(n, p)):
            for position, i in enumerate(index):
                rest = _place(n, p - 1)[index[:position] + index[position + 1 :]]
                if v[i].any():
                    out[rest] += (-1) ** position * _multiply(n, order, v[i], c[k])
        return out

    return DifferentialForm._made(n, p - 1, jet)


@source(
    "Carroll1997",
    where="Eq. (5.19)-(5.24): Lie derivative of a tensor (arXiv:gr-qc/9712019 page 136)",
    status="read",
    note="computed from Cartan's formula, which is equivalent for forms (checked in the tests against Eq. (5.24) and components)",
)
def lie_derivative(vector: Field, a: DifferentialForm) -> DifferentialForm:
    """Return the Lie derivative of a form along a vector field.

    L_X A = d(i_X A) + i_X(dA)

    Parameters
    ----------
    vector : callable
        ``vector(x)`` returns the components X^m, shape (n,).
    a : DifferentialForm

    Returns
    -------
    DifferentialForm
        Of the same degree; zero if the flow of X leaves the form unchanged.

    References
    ----------
    [Carroll1997] Eq. (5.19)-(5.24).

    Validity
    --------
    As ``interior_product``.

    Verification
    ------------
    tests/unit/test_forms.py: X^k partial_k A_m + A_k partial_m X^k for a 1-form; L_X d = d L_X.
    """
    n, p = a.dimension, a.degree
    first = exterior_derivative(interior_product(vector, a)) if p else None
    second = interior_product(vector, exterior_derivative(a)) if p < n else None
    if first is None:
        assert second is not None
        return second
    return first if second is None else first + second


def _series_inverse(n: int, order: int, g: NDArray) -> NDArray:
    """Taylor coefficients of the inverse of a matrix function, (n, n, N)."""
    algebra = _algebra(n, order)
    start = np.linalg.inv(g[..., 0])
    h = g.copy()
    h[..., 0] = 0.0
    out = np.zeros_like(g)
    out[..., 0] = start
    for m in range(1, order + 1):
        low, high = algebra.offsets[m], algebra.offsets[m + 1]
        partial = np.zeros((n, n, high - low), dtype=g.dtype)
        for i, k, j in itertools.product(range(n), repeat=3):
            if h[i, k].any() and out[k, j].any():
                partial[i, j] += algebra.multiply(h[i, k], out[k, j])[low:high]
        out[..., low:high] = -np.einsum("ij,jkl->ikl", start, partial)
    return out


def _minor(n: int, order: int, g: NDArray, rows: tuple[int, ...], columns: tuple[int, ...]) -> NDArray:
    """Determinant of a submatrix of Taylor polynomials, by expansion along the first row."""
    if not rows:
        one = np.zeros(g.shape[-1], dtype=g.dtype)
        one[0] = 1.0
        return one
    total = np.zeros(g.shape[-1], dtype=g.dtype)
    for k, column in enumerate(columns):
        if g[rows[0], column].any():
            rest = _minor(n, order, g, rows[1:], columns[:k] + columns[k + 1 :])
            total = total + (-1) ** k * _multiply(n, order, g[rows[0], column], rest)
    return total


@source(
    "Carroll1997",
    where="Eq. (1.87), (1.88) with the tensor of Eq. (2.42) (arXiv:gr-qc/9712019 pages 23, 52)",
    status="read",
)
def hodge_star(a: DifferentialForm, metric: Field, orientation: int = 1) -> DifferentialForm:
    """Return the Hodge dual of a form.

    (*A)_{m_1 .. m_{n-p}} = (1 / p!) eps^{k_1 .. k_p}_{m_1 .. m_{n-p}} A_{k_1 .. k_p},   eps_{0 1 ..} = +- sqrt(|det g|)

    Parameters
    ----------
    a : DifferentialForm
        Degree p.
    metric : callable
        ``metric(x)`` returns g_mn, shape (n, n).
    orientation : {1, -1}, optional
        Sign of eps_{0 1 .. n-1}, default +1.

    Returns
    -------
    DifferentialForm
        Degree n - p. ** A = s (-1)^{p (n - p)} A with s = sign(det g).

    References
    ----------
    [Carroll1997] Eq. (1.87), (2.42).

    Validity
    --------
    Regular metrics of any signature.

    Verification
    ------------
    tests/unit/test_forms.py: ** for both signatures and all degrees, A ^ *A = |A|^2 times the volume, the cross product.
    """
    n, p = a.dimension, a.degree
    if orientation not in (1, -1):
        raise ValueError("the orientation must be 1 or -1")

    def jet(x: Array, order: int) -> NDArray:
        c = a._jet(x, order)
        g = _jet_of(metric, taylor_variables(x, order), (n, n))
        everything = tuple(range(n))
        algebra = _algebra(n, order)
        determinant = TaylorSeries(algebra, _minor(n, order, g, everything, everything))
        if determinant.value == 0.0 or not np.isfinite(determinant.value):
            raise ValueError("the metric is singular at this point")
        volume = np.sqrt(abs(determinant)).coefficients
        inverse = _series_inverse(n, order, g)
        out = np.zeros((math.comb(n, n - p), c.shape[1]), dtype=np.result_type(c, g))
        # A^{K} = sum_J minor_{K J}(g^-1) A_J, then eps_{K M}
        for upper in _indices(n, p):
            raised = np.zeros(c.shape[1], dtype=out.dtype)
            for j, lower in enumerate(_indices(n, p)):
                if c[j].any():
                    raised = raised + _multiply(n, order, _minor(n, order, inverse, upper, lower), c[j])
            if raised.any():
                rest = tuple(i for i in range(n) if i not in upper)
                out[_place(n, n - p)[rest]] += orientation * _sign(upper + rest) * _multiply(n, order, volume, raised)
        return out

    return DifferentialForm._made(n, n - p, jet)


@source(
    "Carroll1997",
    where="Eq. (1.82), (1.87), (1.88): the exterior derivative and the dual (arXiv:gr-qc/9712019 pages 22, 23)",
    status="read",
    note="the source does not name the combination; the sign is fixed by delta A = -nabla^m A_m in every dimension and signature",
)
def codifferential(a: DifferentialForm, metric: Field) -> DifferentialForm:
    """Return the codifferential of a form, minus its divergence.

    delta A = s (-1)^{n (p + 1) + 1} * d * A,   (delta A)_{m_2 .. m_p} = -nabla^m A_{m m_2 .. m_p}

    Parameters
    ----------
    a : DifferentialForm
        Degree p >= 1.
    metric : callable
        ``metric(x)`` returns g_mn.

    Returns
    -------
    DifferentialForm
        Degree p - 1.

    References
    ----------
    [Carroll1997] section 1.

    Validity
    --------
    As ``hodge_star``.

    Verification
    ------------
    tests/unit/test_forms.py: divergences in polar coordinates and in Minkowski space; delta delta = 0.
    """
    n, p = a.dimension, a.degree
    if p == 0:
        raise ValueError("the codifferential of a function is zero")
    dual = hodge_star(exterior_derivative(hodge_star(a, metric)), metric)

    def jet(x: Array, order: int) -> NDArray:
        s = np.sign(np.linalg.det(np.asarray(metric(x), dtype=float)))
        return s * (-1) ** (n * (p + 1) + 1) * dual._jet(x, order)

    return DifferentialForm._made(n, p - 1, jet)


@source(
    "Carroll1997",
    where="Eq. (5.5), (5.6): the pullback of 1-forms (arXiv:gr-qc/9712019 page 130)",
    status="read",
)
def pullback(a: DifferentialForm, mapping: Field, dimension: int) -> DifferentialForm:
    """Return the form that a map carries back to the space it starts from.

    (phi^* A)_{i_1 .. i_p}(y) = A_{m_1 .. m_p}(phi(y)) d phi^{m_1}/dy^{i_1} ... d phi^{m_p}/dy^{i_p}

    Parameters
    ----------
    a : DifferentialForm
        On R^n, degree p.
    mapping : callable
        ``mapping(y)`` returns the n coordinates of the image of y.
    dimension : int
        Number of coordinates y, at least p.

    Returns
    -------
    DifferentialForm
        On the space of y, of the same degree.

    References
    ----------
    [Carroll1997] Eq. (5.5), (5.6).

    Validity
    --------
    Maps written with numpy operations; they need not be invertible.

    Verification
    ------------
    tests/unit/test_forms.py: d(phi^* A) = phi^*(dA), polar coordinates.
    """
    n, p, k = a.dimension, a.degree, dimension
    if p > k:
        raise ValueError("the degree of the form exceeds the dimension of the space that the map starts from")

    def jet(y: Array, order: int) -> NDArray:
        image = _jet_of(mapping, taylor_variables(y, order + 1), (n,))
        places, factors = _slope_table(k, order)
        slopes = np.stack([image[:, places[i]] * factors[i] for i in range(k)], axis=1)  # (n, k, N)
        algebra = _algebra(k, order)
        size = len(algebra.exponents)
        shift = image[:, :size].copy()
        shift[:, 0] = 0.0
        # substitute the map into the Taylor polynomial of the form around the image point
        c = a._jet(np.real(image[:, 0]).astype(float), order)
        exponents = _algebra(n, order).exponents
        one = np.zeros(size)
        one[0] = 1.0
        powers: dict[tuple[int, ...], NDArray] = {(0,) * n: one}
        values = np.zeros((c.shape[0], size), dtype=np.result_type(c, image))
        for number, alpha in enumerate(map(tuple, exponents)):
            if alpha not in powers:
                i = next(i for i in range(n) if alpha[i])
                lower = alpha[:i] + (alpha[i] - 1,) + alpha[i + 1 :]
                powers[alpha] = algebra.multiply(powers[lower], shift[i])
            values += c[:, number, None] * powers[alpha]
        out = np.zeros((math.comb(k, p), size), dtype=values.dtype)
        for row, index in enumerate(_indices(n, p)):
            if values[row].any():
                for column, target in enumerate(_indices(k, p)):
                    minor = _minor(k, order, slopes, index, target)
                    out[column] += algebra.multiply(values[row], minor)
        return out

    return DifferentialForm._made(k, p, jet)


@dataclass(frozen=True)
class FormIntegral:
    """Integral of a form over a parametrized surface.

    Attributes
    ----------
    value : float or complex
    error : float
        Change of the value at the last refinement.
    nodes : int
        Gauss nodes along every parameter.
    """

    value: Any
    error: float
    nodes: int


@source(
    "Carroll1997",
    where="Eq. (2.45)-(2.49): integration of forms, Stokes' theorem (arXiv:gr-qc/9712019 pages 53, 54)",
    status="read",
)
def integrate_form(
    a: DifferentialForm,
    surface: Field,
    limits: Sequence[tuple[float, float]],
    *,
    constant: tuple[int, ...] = (),
    rtol: float = 1e-10,
    atol: float = 1e-12,
    nodes: int = 8,
    max_nodes: int = 128,
) -> FormIntegral:
    """Integrate a p-form over a surface with p parameters.

    int_S A = int A(dx/du_1, ..., dx/du_p) du_1 ... du_p

    Parameters
    ----------
    a : DifferentialForm
        Degree p >= 1.
    surface : callable
        ``surface(u)`` with u of shape (p,), returning the n coordinates. The order of the parameters gives the
        orientation.
    limits : sequence of (float, float), length p
        Ranges of the parameters.
    constant : tuple of int, optional
        Parameters on which the integrand does not depend because of a symmetry; one node is used for them. This is taken on
        trust.
    rtol, atol : float, optional
        The number of nodes is doubled until the value changes by less than atol + rtol |value|.
    nodes, max_nodes : int, optional
        First and largest number of Gauss nodes per parameter, default 8 and 128.

    Returns
    -------
    FormIntegral

    Raises
    ------
    ValueError
        If the accuracy is not reached with ``max_nodes``.

    References
    ----------
    [Carroll1997] section 2.

    Validity
    --------
    Smooth surfaces and forms. The nodes never lie on the ends of the ranges, so that the poles of a sphere are harmless.

    Verification
    ------------
    tests/unit/test_forms.py: area and volume of an ellipsoid; Stokes' theorem on a curved patch; the winding number.
    """
    p = a.degree
    if p < 1 or len(limits) != p:
        raise ValueError("a form of degree p >= 1 and one range for each of its p parameters are needed")
    if not (rtol >= 0.0 and atol >= 0.0):
        raise ValueError("the tolerances must not be negative")
    low = np.array([x[0] for x in limits], dtype=float)
    width = np.array([x[1] for x in limits], dtype=float) - low

    def total(count: int) -> Any:
        rules = [np.polynomial.legendre.leggauss(1 if i in constant else count) for i in range(p)]
        result = 0.0
        for choice in itertools.product(*(range(len(rule[0])) for rule in rules)):
            x = np.array([rule[0][i] for rule, i in zip(rules, choice, strict=True)])
            w = np.array([rule[1][i] for rule, i in zip(rules, choice, strict=True)])
            u = low + 0.5 * width * (x + 1.0)
            jet = _jet_of(surface, taylor_variables(u, 1), (a.dimension,))
            place = np.real(jet[:, 0]).astype(float)
            weight = float(np.prod(0.5 * width * w))
            result = result + weight * a.evaluate(place, *(jet[:, 1 + i] for i in range(p)))
        return result

    before, count = total(nodes), nodes
    while True:
        count *= 2
        if count > max_nodes:
            raise ValueError(f"the integral did not settle with {count // 2} nodes per parameter")
        value = total(count)
        change = float(abs(value - before))
        if change <= atol + rtol * abs(value):
            return FormIntegral(value, change, count)
        before = value
