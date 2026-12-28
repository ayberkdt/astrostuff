"""Truncated Taylor series in several variables: all partial derivatives of a Python function, exact to rounding.

A number is replaced by the polynomial p = p_0 + p_hat of total degree at most m in the displacements dx = x - a.
Sums, products and quotients of such polynomials, with everything above degree m dropped, are again the Taylor
polynomials of the sums, products and quotients ([Izzo2016] section 3). Because p_hat is nilpotent (its power m + 1
vanishes), any analytic function of p is the finite sum

    f(p) = sum_{k=0}^{m} f^(k)(p_0) / k! p_hat^k.

So a function written with ordinary numpy operations, evaluated once on the variables a_i + dx_i, returns its Taylor
polynomial, and the coefficient of dx^alpha is the partial derivative of order alpha divided by alpha!. There is no step
size and no truncation error; the cost grows with the number of monomials, (n + m)! / (n! m!).

What the function may do: arithmetic, powers, and sqrt, cbrt, exp, log, sin, cos, tan, sinh, cosh, tanh, arcsin, arccos,
arctan, arctan2, arcsinh, arccosh, arctanh and abs, called as ``np.sin(x)`` and so on. Comparisons look at the value at
the expansion point, so that a branch is followed as it is at that point. A conversion to a float would lose the
derivatives and raises ``TypeError``; a point where a function is not analytic (the square root at zero) raises
``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source

Array = NDArray[np.float64]

_MAX_MONOMIALS = 20000


class _Algebra:
    """Monomials of n variables up to degree m, and the table of their products."""

    __slots__ = ("codes", "exponents", "first", "left", "n", "offsets", "order", "right", "target")

    def __init__(self, n: int, order: int) -> None:
        size = math.comb(n + order, n)
        if size > _MAX_MONOMIALS:
            raise ValueError(
                f"{size} monomials ({n} variables to order {order}) are too many; the limit is {_MAX_MONOMIALS}"
            )
        self.n, self.order = n, order
        by_degree = [_exponents(n, d) for d in range(order + 1)]
        self.exponents = np.concatenate(by_degree)
        self.offsets = np.cumsum([0, *(len(e) for e in by_degree)])
        degree = self.exponents.sum(axis=1)
        # exponents as digits of a number: no carry occurs up to the order kept
        self.codes = self.exponents @ (order + 1) ** np.arange(n, dtype=np.int64)
        rank = np.argsort(self.codes)
        left, right = [], []
        for d in range(order + 1):  # every factor of degree d with every partner that keeps the product
            partners = self.offsets[order - d + 1]
            rows = np.arange(self.offsets[d], self.offsets[d + 1])
            left.append(np.repeat(rows, partners))
            right.append(np.tile(np.arange(partners), rows.size))
        i, j = np.concatenate(left), np.concatenate(right)
        k = rank[np.searchsorted(self.codes, self.codes[i] + self.codes[j], sorter=rank)]
        by_target = np.argsort(k, kind="stable")
        self.left, self.right, self.target = i[by_target], j[by_target], k[by_target]
        self.first = np.flatnonzero(np.r_[True, np.diff(self.target) > 0])
        assert int(degree.max(initial=0)) == order

    def multiply(self, a: NDArray, b: NDArray) -> NDArray:
        return np.add.reduceat(a[self.left] * b[self.right], self.first)


@lru_cache(maxsize=1024)
def _exponents(n: int, degree: int) -> NDArray[np.int64]:
    """All exponents of n variables with the given sum, in descending lexicographic order (read-only)."""
    if n == 1:
        out = np.array([[degree]], dtype=np.int64)
    else:
        blocks = []
        for head in range(degree, -1, -1):
            tail = _exponents(n - 1, degree - head)
            blocks.append(np.column_stack([np.full(len(tail), head, dtype=np.int64), tail]))
        out = np.concatenate(blocks)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=32)
def _algebra(n: int, order: int) -> _Algebra:
    return _Algebra(n, order)


def _quadratic_power(q0: float, q1: float, q2: float, exponent: float, order: int) -> list[float]:
    """Taylor coefficients in h of (q0 + q1 h + q2 h^2)^exponent, from the differential equation it satisfies."""
    c = [q0**exponent]
    for k in range(1, order + 1):
        total = (exponent - (k - 1)) * q1 * c[k - 1]
        if k > 1:
            total += (2.0 * exponent - (k - 2)) * q2 * c[k - 2]
        c.append(total / (k * q0))
    return c


class TaylorSeries:
    """A truncated Taylor polynomial that behaves like a number.

    Attributes
    ----------
    coefficients : ndarray
        Coefficients of the monomials in the order of ``exponents``.
    exponents : ndarray of int, shape (N, n)
        Exponents of the n displacements in every monomial, sorted by total degree.
    """

    __slots__ = ("_algebra", "coefficients")
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, algebra: _Algebra, coefficients: NDArray) -> None:
        self._algebra, self.coefficients = algebra, coefficients

    # ------------------------------------------------------------------ access

    @property
    def exponents(self) -> NDArray[np.int64]:
        return self._algebra.exponents

    @property
    def value(self) -> Any:
        """The value at the expansion point."""
        return self.coefficients[0]

    @property
    def real(self) -> TaylorSeries:
        return TaylorSeries(self._algebra, np.real(self.coefficients))

    @property
    def imag(self) -> TaylorSeries:
        return TaylorSeries(self._algebra, np.imag(self.coefficients))

    def conjugate(self) -> TaylorSeries:
        return TaylorSeries(self._algebra, np.conj(self.coefficients))

    def __repr__(self) -> str:
        return f"TaylorSeries(value={self.value!r}, variables={self._algebra.n}, order={self._algebra.order})"

    def __float__(self) -> float:
        raise TypeError("a Taylor series cannot be converted to a float: its derivatives would be lost")

    # ------------------------------------------------------------------ arithmetic

    def _other(self, other: object) -> NDArray | None:
        """Coefficients of the other operand; None if it is no number."""
        if isinstance(other, TaylorSeries):
            if other._algebra is not self._algebra:
                raise ValueError("the two Taylor series have different variables or orders")
            return other.coefficients
        if isinstance(other, (int, float, complex, np.number)) or (isinstance(other, np.ndarray) and other.ndim == 0):
            constant = np.zeros(
                self.coefficients.size, dtype=np.result_type(float, type(other) if np.isscalar(other) else other)
            )
            constant[0] = other
            return constant
        return None

    def __add__(self, other: object) -> TaylorSeries:
        c = self._other(other)
        return NotImplemented if c is None else TaylorSeries(self._algebra, self.coefficients + c)

    __radd__ = __add__

    def __neg__(self) -> TaylorSeries:
        return TaylorSeries(self._algebra, -self.coefficients)

    def __pos__(self) -> TaylorSeries:
        return self

    def __sub__(self, other: object) -> TaylorSeries:
        c = self._other(other)
        return NotImplemented if c is None else TaylorSeries(self._algebra, self.coefficients - c)

    def __rsub__(self, other: object) -> TaylorSeries:
        c = self._other(other)
        return NotImplemented if c is None else TaylorSeries(self._algebra, c - self.coefficients)

    def __mul__(self, other: object) -> TaylorSeries:
        if isinstance(other, TaylorSeries):
            return TaylorSeries(self._algebra, self._algebra.multiply(self.coefficients, self._other(other)))
        if self._other(other) is None:
            return NotImplemented
        return TaylorSeries(self._algebra, self.coefficients * other)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> TaylorSeries:
        if isinstance(other, TaylorSeries):
            return self * other**-1
        if self._other(other) is None:
            return NotImplemented
        if other == 0:
            raise ZeroDivisionError("division of a Taylor series by zero")
        return TaylorSeries(self._algebra, self.coefficients / other)

    def __rtruediv__(self, other: object) -> TaylorSeries:
        return NotImplemented if self._other(other) is None else self**-1 * other

    def __pow__(self, exponent: object) -> TaylorSeries:
        if isinstance(exponent, TaylorSeries):
            return (exponent * self.log()).exp()
        if self._other(exponent) is None:
            return NotImplemented
        power = exponent.item() if isinstance(exponent, (np.ndarray, np.number)) else exponent
        if isinstance(power, float) and power.is_integer():
            power = int(power)
        if isinstance(power, int) and power >= 0:  # valid at zero as well
            result, base = None, self
            while power:
                if power & 1:
                    result = base if result is None else result * base
                power >>= 1
                if power:
                    base = base * base
            return self * 0.0 + 1.0 if result is None else result
        if self.value == 0:
            raise ValueError(f"the power {exponent} is not analytic at zero")
        if not isinstance(power, int) and np.isrealobj(self.coefficients) and self.value < 0:
            raise ValueError(f"the power {exponent} of a negative number is not real")
        return self._compose(_quadratic_power(self.value, 1.0, 0.0, power, self._algebra.order))

    def __rpow__(self, base: object) -> TaylorSeries:
        if self._other(base) is None:
            return NotImplemented
        return (self * np.log(base)).exp()

    # ------------------------------------------------------------------ comparisons look at the value

    def _value_of(self, other: object) -> Any:
        return other.value if isinstance(other, TaylorSeries) else other

    def __eq__(self, other: object) -> Any:
        return self.value == self._value_of(other)

    def __ne__(self, other: object) -> Any:
        return self.value != self._value_of(other)

    def __lt__(self, other: object) -> Any:
        return self.value < self._value_of(other)

    def __le__(self, other: object) -> Any:
        return self.value <= self._value_of(other)

    def __gt__(self, other: object) -> Any:
        return self.value > self._value_of(other)

    def __ge__(self, other: object) -> Any:
        return self.value >= self._value_of(other)

    def __abs__(self) -> TaylorSeries:
        if self.value == 0:
            raise ValueError("the absolute value is not analytic at zero")
        return self if self.value > 0 else -self

    # ------------------------------------------------------------------ functions of one variable

    def _compose(self, taylor: ArrayLike) -> TaylorSeries:
        """f(p) from the Taylor coefficients f^(k)(p_0) / k!, by Horner's scheme in the nilpotent part."""
        t = list(np.asarray(taylor))
        if not np.all(np.isfinite(t)):
            raise ValueError(f"the function is not analytic at {self.value!r}")
        nilpotent = self.coefficients.copy()
        nilpotent[0] = 0.0
        result = np.zeros(nilpotent.size, dtype=np.result_type(nilpotent, t[-1]))
        result[0] = t[-1]
        for c in reversed(t[:-1]):
            result = self._algebra.multiply(result, nilpotent)
            result[0] = result[0] + c
        return TaylorSeries(self._algebra, result)

    def _periodic(self, values: tuple[Any, ...]) -> TaylorSeries:
        """Functions whose derivatives repeat."""
        n = len(values)
        return self._compose([values[k % n] / math.factorial(k) for k in range(self._algebra.order + 1)])

    def _from_derivative(self, value: Any, quadratic: tuple[float, float, float], exponent: float, sign: float = 1.0):
        """Functions whose derivative is a power of a quadratic polynomial."""
        slope = _quadratic_power(*quadratic, exponent, max(self._algebra.order - 1, 0))
        coefficients = [value, *(sign * c / (k + 1) for k, c in enumerate(slope))]
        return self._compose(coefficients[: self._algebra.order + 1])

    def exp(self) -> TaylorSeries:
        return self._periodic((np.exp(self.value),))

    def expm1(self) -> TaylorSeries:
        result = self.exp()
        result.coefficients[0] = np.expm1(self.value)
        return result

    def log(self) -> TaylorSeries:
        x = self.value
        if x == 0 or (np.isrealobj(self.coefficients) and x < 0):
            raise ValueError(f"the logarithm is not real and analytic at {x!r}")
        return self._compose([np.log(x), *((-1.0) ** (k + 1) / (k * x**k) for k in range(1, self._algebra.order + 1))])

    def log1p(self) -> TaylorSeries:
        result = (self + 1.0).log()
        result.coefficients[0] = np.log1p(self.value)
        return result

    def log10(self) -> TaylorSeries:
        return self.log() / math.log(10.0)

    def sqrt(self) -> TaylorSeries:
        return self**0.5

    def cbrt(self) -> TaylorSeries:
        if self.value == 0:
            raise ValueError("the cube root is not analytic at zero")
        return self ** (1.0 / 3.0) if self.value > 0 else -((-self) ** (1.0 / 3.0))

    def sin(self) -> TaylorSeries:
        s, c = np.sin(self.value), np.cos(self.value)
        return self._periodic((s, c, -s, -c))

    def cos(self) -> TaylorSeries:
        s, c = np.sin(self.value), np.cos(self.value)
        return self._periodic((c, -s, -c, s))

    def tan(self) -> TaylorSeries:
        return self.sin() / self.cos()

    def sinh(self) -> TaylorSeries:
        return self._periodic((np.sinh(self.value), np.cosh(self.value)))

    def cosh(self) -> TaylorSeries:
        return self._periodic((np.cosh(self.value), np.sinh(self.value)))

    def tanh(self) -> TaylorSeries:
        return self.sinh() / self.cosh()

    def arctan(self) -> TaylorSeries:
        x = self.value
        return self._from_derivative(np.arctan(x), (1.0 + x * x, 2.0 * x, 1.0), -1.0)

    def arcsinh(self) -> TaylorSeries:
        x = self.value
        return self._from_derivative(np.arcsinh(x), (1.0 + x * x, 2.0 * x, 1.0), -0.5)

    def _inside(self, name: str, allowed: bool) -> None:
        if not allowed:
            raise ValueError(f"{name} is not real and analytic at {self.value!r}")

    def arcsin(self) -> TaylorSeries:
        x = self.value
        self._inside("arcsin", -1.0 < x < 1.0)
        return self._from_derivative(np.arcsin(x), (1.0 - x * x, -2.0 * x, -1.0), -0.5)

    def arccos(self) -> TaylorSeries:
        x = self.value
        self._inside("arccos", -1.0 < x < 1.0)
        return self._from_derivative(np.arccos(x), (1.0 - x * x, -2.0 * x, -1.0), -0.5, -1.0)

    def arctanh(self) -> TaylorSeries:
        x = self.value
        self._inside("arctanh", -1.0 < x < 1.0)
        return self._from_derivative(np.arctanh(x), (1.0 - x * x, -2.0 * x, -1.0), -1.0)

    def arccosh(self) -> TaylorSeries:
        x = self.value
        self._inside("arccosh", x > 1.0)
        return self._from_derivative(np.arccosh(x), (x * x - 1.0, 2.0 * x, 1.0), -0.5)

    def arctan2(self, other: object) -> TaylorSeries:
        """The angle of the point (other, self), as ``np.arctan2(self, other)``."""
        x = self * 0.0 + other
        if self.value == 0 and x.value == 0:
            raise ValueError("arctan2 is not analytic at the origin")
        if abs(x.value) >= abs(self.value):
            angle = (self / x).arctan()
        else:
            angle = -(x / self).arctan()
        angle.coefficients[0] = np.arctan2(self.value, x.value)
        return angle


@source(
    "Izzo2016",
    where="Section 3.1, Eq. (2) and the example after it: the variables are x_i = a_i + dx_i (arXiv:1611.04766 page 4)",
    status="read",
)
def taylor_variables(point: ArrayLike, order: int) -> NDArray[np.object_]:
    """Return the coordinates of a point as Taylor series a_i + dx_i, to be passed to a function.

    Parameters
    ----------
    point : array_like, shape (n,)
        Expansion point.
    order : int
        Highest total degree that is kept, at least 0.

    Returns
    -------
    ndarray of object, shape (n,)
        ``TaylorSeries`` that behave like numbers.

    Raises
    ------
    ValueError
        If the order is negative or the number of monomials exceeds 20000.

    References
    ----------
    [Izzo2016] section 3, Eq. (1), (2).

    Validity
    --------
    See the module docstring for the operations that a function may use.

    Verification
    ------------
    tests/unit/test_taylor.py: the worked example of the source.
    """
    a = np.asarray(point, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("the point must be an array of shape (n,)")
    if order < 0:
        raise ValueError("the order must not be negative")
    algebra = _algebra(a.size, int(order))
    out = np.empty(a.size, dtype=object)
    for i in range(a.size):
        c = np.zeros(len(algebra.exponents))
        c[0] = a[i]
        if order > 0:
            c[1 + i] = 1.0
        out[i] = TaylorSeries(algebra, c)
    return out


@source(
    "Izzo2016",
    where="Section 3: the algebra of truncated polynomials, Eq. (1) for the inverse and Eq. (2) for the link to derivatives; "
    "section 3.2 for functions that are not rational (arXiv:1611.04766 pages 3-5)",
    status="read",
    note="the last formula of section 3.2 repeats the exponential series without its factorials; the sum before it is the "
    "right one",
)
def taylor_coefficients(
    function: Callable[[NDArray], ArrayLike], point: ArrayLike, order: int
) -> tuple[NDArray[np.int64], Array]:
    """Expand a function of n variables: f(a + dx) = sum over alpha of c_alpha dx^alpha, up to a total degree.

    Parameters
    ----------
    function : callable
        ``function(x)`` with x of shape (n,), returning a number or an array of any shape.
    point : array_like, shape (n,)
        Expansion point a.
    order : int
        Highest total degree.

    Returns
    -------
    exponents : ndarray of int, shape (N, n)
        The exponents alpha, sorted by total degree.
    coefficients : ndarray, shape (..., N)
        c_alpha = (partial derivative of order alpha at a) / alpha!, for every entry of the result of ``function``.

    Raises
    ------
    TypeError
        If the function converts its argument to floats.
    ValueError
        If the function is not analytic at the point.

    References
    ----------
    [Izzo2016] section 3.

    Validity
    --------
    Exact to rounding. The rounding errors are those of evaluating the polynomial operations: relative to the largest
    coefficient of the same degree, unless the function itself cancels.

    Verification
    ------------
    tests/unit/test_taylor.py: closed forms, the complex step, every supported function against its derivative.
    """
    variables = taylor_variables(point, order)
    algebra = variables[0]._algebra
    result = np.asarray(function(variables), dtype=object)
    flat = np.zeros((result.size, len(algebra.exponents)), dtype=float)
    for i, entry in enumerate(result.ravel()):
        if isinstance(entry, TaylorSeries):
            if np.iscomplexobj(entry.coefficients):
                flat = flat.astype(complex)
            flat[i] = entry.coefficients
        else:
            flat[i, 0] = entry
    return algebra.exponents.copy(), flat.reshape(*result.shape, -1)


@source(
    "Izzo2016",
    where="Eq. (2): the coefficient of (x - a)^alpha is (partial^alpha f)(a) / alpha! (arXiv:1611.04766 page 4)",
    status="read",
)
def partial_derivatives(function: Callable[[NDArray], ArrayLike], point: ArrayLike, order: int) -> list[Array]:
    """Compute all partial derivatives of a function up to a given order.

    Parameters
    ----------
    function, point, order
        As in ``taylor_coefficients``.

    Returns
    -------
    list of ndarray
        Entry k holds the derivatives of order k with shape (..., n, ..., n): k axes of length n, symmetric in them,
        after the axes of the function's own result.

    References
    ----------
    [Izzo2016] Eq. (2).

    Validity
    --------
    As ``taylor_coefficients``.

    Verification
    ------------
    tests/unit/test_taylor.py: closed forms of a function of three variables.
    """
    exponents, coefficients = taylor_coefficients(function, point, order)
    n = exponents.shape[1]
    lookup = {tuple(e): k for k, e in enumerate(exponents.tolist())}
    factorial = np.array([math.prod(math.factorial(a) for a in e) for e in exponents.tolist()], dtype=float)
    out = []
    for k in range(order + 1):
        block = np.empty((*coefficients.shape[:-1], *(n,) * k), dtype=coefficients.dtype)
        for index in np.ndindex(*(n,) * k):
            position = lookup[tuple(index.count(i) for i in range(n))]
            block[(..., *index)] = coefficients[..., position] * factorial[position]
        out.append(block)
    return out
