"""Exact arithmetic modulo a prime: ranks and Taylor series without rounding.

Whether a system of linear equations has a further solution is a question about a rank, and in floating point a rank is
a judgement: a small singular value may be zero or a weak condition. Computed with rational numbers it is certain, but
the numbers grow until the computation stands still. Modulo a prime p they stay small, every operation is exact, and
what is lost can be said precisely. If a matrix A has rational entries whose denominators p does not divide, every minor
of A that vanishes also vanishes modulo p, so that

    rank_p(A) <= rank(A),    dim ker_p(A) >= dim ker(A).

A number of solutions found modulo p is therefore an upper bound for the true number, whatever p is. If the bound equals
the number of solutions already known, there are no others: that is a proof, not an estimate.

Matrices. The entries are kept as whole numbers in double precision, so that the fast matrix product of numpy can be used
as it is. Its sums are exact as long as they stay below 2^53, that is for up to lambda terms with

    lambda (p - 1)^2 < 2^53        ([Dumas2009] Eq. (1));

with the primes below 2^23 used here lambda is 128, and the reduction modulo p is delayed that long.

Series. ``ModularSeries`` is the truncated Taylor polynomial of ``kozmos.core.taylor`` with coefficients modulo p. A
function written with ordinary numpy operations and evaluated on ``modular_variables`` returns its exact Taylor
coefficients at a rational point. Three things have to be said about numbers that are not rational:

- sin and cos are exact at a ``RationalAngle``, whose sine and cosine are rational;
- a square root of a number that is no square of a rational number becomes one of the two numbers modulo p with that
  square. That selects a branch of the function; ``rational`` is then False;
- the logarithm of the value at the point is replaced by zero. This is right where an additive constant has no effect, as
  in a potential.

A float stands for exactly the binary fraction it stores. The parameter 0.9 is not 9/10, and a rounded product is not the
product, so floats that need more than 40 bits are refused. ``ExactNumber`` carries a rational parameter through
functions that also contain floats such as 0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.taylor import _Algebra, _algebra

Array = NDArray[np.float64]

FIELD_PRIMES = (
    8388587,
    8388571,
    8388547,
    8388539,
    8388451,
    8388439,
    8388427,
    8388371,
    8388319,
    8388287,
    8388283,
    8388239,
    8388187,
    8388091,
    8388071,
    8388059,
    8388019,
    8387999,
    8387959,
    8387947,
    8387891,
    8387879,
    8387867,
    8387839,
)
"""The 24 largest primes below 2^23 that are 3 modulo 4 (square roots are then powers). A square root that is not rational
exists modulo half of them."""

_FLOAT_BITS = 40


class IrrationalValueError(ArithmeticError):
    """The value has no image in the finite field that was asked for; another prime or point may have one."""


class ExactNumber(Fraction):
    """A rational number that stays exact when it meets a float: 0.5 * ExactNumber("9/10") is 9/20."""

    __slots__ = ()

    def _exact(self, other: object) -> Any:
        if isinstance(other, (float, np.floating)):
            return Fraction(float(other))
        if isinstance(other, np.integer):
            return Fraction(int(other))
        return other if isinstance(other, Rational) else NotImplemented

    def sqrt(self) -> ExactNumber:
        root = _rational_root(self)
        if root is None:
            raise IrrationalValueError(f"the square root of {self} is not rational")
        return ExactNumber(root)


def _exact_operator(name: str):
    parent = getattr(Fraction, name)

    def operator(self: ExactNumber, other: object) -> Any:
        value = self._exact(other)
        result = NotImplemented if value is NotImplemented else parent(self, value)
        return ExactNumber(result) if isinstance(result, Fraction) else result

    return operator


for _name in ("add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "pow"):
    setattr(ExactNumber, f"__{_name}__", _exact_operator(f"__{_name}__"))


@dataclass(frozen=True)
class RationalAngle:
    """An angle whose sine and cosine are rational, from t = tan(angle / 2).

    Attributes
    ----------
    half_tangent : Fraction or int
        t. sin = 2 t / (1 + t^2), cos = (1 - t^2) / (1 + t^2).
    """

    half_tangent: Fraction | int

    @property
    def sine(self) -> Fraction:
        t = Fraction(self.half_tangent)
        return 2 * t / (1 + t * t)

    @property
    def cosine(self) -> Fraction:
        t = Fraction(self.half_tangent)
        return (1 - t * t) / (1 + t * t)

    def __float__(self) -> float:
        return 2.0 * math.atan(float(self.half_tangent))


def _rational_root(x: Fraction) -> Fraction | None:
    """The positive square root of a rational number if it is rational."""
    if x < 0:
        return None
    numerator, denominator = math.isqrt(x.numerator), math.isqrt(x.denominator)
    exact = numerator**2 == x.numerator and denominator**2 == x.denominator
    return Fraction(numerator, denominator) if exact else None


def _fraction(value: Any) -> Fraction:
    """An integer, rational number or short float as a fraction."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, np.integer):
        return Fraction(int(value))
    if isinstance(value, Rational):
        return Fraction(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise ValueError(f"{value} is no number")
        exact = Fraction(float(value))
        odd = abs(exact.numerator)
        while odd and odd % 2 == 0:
            odd //= 2
        if odd.bit_length() > _FLOAT_BITS:
            raise ValueError(
                f"the float {float(value)!r} is not exact enough: give the parameter as an ExactNumber or a Fraction"
            )
        return exact
    raise TypeError(f"no exact number can be made of {type(value).__name__}")


@source(
    "Peraro2016",
    where="Eq. (2.2), (2.3): the image of a rational number in a prime field (arXiv:1608.01902 page 6)",
    status="read",
)
def residue(value: Any, prime: int = FIELD_PRIMES[0]) -> int:
    """Map a rational number to the field of integers modulo a prime.

    a / b  ->  a b^{-1} mod p

    Parameters
    ----------
    value : int, Fraction or float
        A float is read as the binary fraction that it stores.
    prime : int, optional
        p, default the largest entry of ``FIELD_PRIMES``.

    Returns
    -------
    int
        Between 0 and p - 1.

    Raises
    ------
    IrrationalValueError
        If p divides the denominator.
    ValueError
        If a float needs more than 40 bits; it is then most likely the rounded result of a computation.

    References
    ----------
    [Peraro2016] Eq. (2.3).

    Validity
    --------
    Sums and products of rational numbers are mapped to sums and products modulo p.

    Verification
    ------------
    tests/unit/test_finite_field.py: sums, products and quotients of random fractions.
    """
    x = _fraction(value)
    if x.denominator % prime == 0:
        raise IrrationalValueError(f"the denominator of {x} is divisible by {prime}")
    return x.numerator % prime * pow(x.denominator, -1, prime) % prime


@source(
    "Peraro2016",
    where="Eq. (A.5)-(A.8): rational reconstruction by the extended Euclidean algorithm (arXiv:1608.01902 page 36)",
    status="read",
)
def rational_from_residue(value: int, m: int) -> Fraction | None:
    """Recover the fraction with small numerator and denominator that has a given residue.

    n = r d (mod m),  2 max(|n|, d)^2 < m

    Parameters
    ----------
    value : int
        r.
    m : int
        A prime or a product of primes.

    Returns
    -------
    Fraction or None
        None if there is no such fraction.

    References
    ----------
    [Peraro2016] section A.1, after an algorithm of P. S. Wang (1981).

    Validity
    --------
    The result is unique, but every residue has a chance to look like a fraction: a single number proves nothing, many
    that fit do.

    Verification
    ------------
    tests/unit/test_finite_field.py: round trip for random fractions; None for a residue without a small fraction.
    """
    limit = math.isqrt((m - 1) // 2)
    r0, r1, t0, t1 = m, value % m, 0, 1
    while r1 > limit:
        q = r0 // r1
        r0, r1, t0, t1 = r1, r0 - q * r1, t1, t0 - q * t1
    if t1 == 0 or abs(t1) > limit or math.gcd(r1, abs(t1)) != 1:
        return None
    return Fraction(r1, t1)


# ---------------------------------------------------------------------- matrices


def _mod(a: Array, p: int) -> Array:
    """a mod p for whole numbers below 2^53 in magnitude; exact because the quotient is then below 2^30."""
    return a - p * np.floor(a / p)


def _terms(p: int) -> int:
    terms = (2**53 - 1) // (p - 1) ** 2
    if terms < 1:
        raise ValueError(f"the prime {p} is too large for products in double precision")
    return int(terms)


def _matrix(a: ArrayLike, p: int) -> Array:
    out = np.asarray(a)
    if out.ndim != 2:
        raise ValueError("a matrix is needed")
    if out.dtype == object:
        return np.array([[residue(x, p) for x in row] for row in out], dtype=float).reshape(out.shape)
    if np.issubdtype(out.dtype, np.integer):
        return np.asarray(out % p, dtype=float)
    if not np.all(out == np.floor(out)):
        raise ValueError("the entries must be whole numbers; use an array of Fractions for others")
    return _mod(out.astype(float), p)


def _product(a: Array, b: Array, p: int) -> Array:
    """a b mod p for matrices with entries in [0, p)."""
    terms = _terms(p)
    out = np.zeros((a.shape[0], b.shape[1]))
    for start in range(0, a.shape[1], terms):
        out += _mod(a[:, start : start + terms] @ b[start : start + terms], p)
    return _mod(out, p)


@source(
    "Dumas2009",
    where="Eq. (1) and section 2.1: products in double precision with delayed reduction (arXiv:cs/0601133 page 7)",
    status="read",
)
def modular_product(a: ArrayLike, b: ArrayLike, prime: int = FIELD_PRIMES[0]) -> Array:
    """Multiply two matrices modulo a prime.

    C = A B mod p, reduced after lambda terms with lambda (p - 1)^2 < 2^53

    Parameters
    ----------
    a, b : array_like, shape (l, m) and (m, n)
        Whole numbers, or arrays of Fractions.
    prime : int, optional
        p, default the largest entry of ``FIELD_PRIMES``.

    Returns
    -------
    ndarray, shape (l, n)
        Whole numbers between 0 and p - 1, stored as floats.

    References
    ----------
    [Dumas2009] Eq. (1).

    Validity
    --------
    p < 2^26; the result is exact.

    Verification
    ------------
    tests/unit/test_finite_field.py: against Python integers of any size, for the largest possible entries.
    """
    left, right = _matrix(a, prime), _matrix(b, prime)
    if left.shape[1] != right.shape[0]:
        raise ValueError(f"shapes {left.shape} and {right.shape} do not fit")
    return _product(left, right, prime)


def _echelon(a: Array, p: int, block: int = 64) -> tuple[Array, NDArray[np.int64]]:
    """Reduced row echelon form of a matrix with entries in [0, p), panel by panel; and the pivot columns."""
    a = a.copy()
    rows, columns = a.shape
    pivots: list[int] = []
    row = column = 0
    while column < columns and row < rows:
        end = min(columns, column + block)
        panel = a[row:, column:end].copy()
        height, width = panel.shape
        factors = np.zeros((height, min(height, width)))
        order = np.arange(height)
        found: list[int] = []
        for j in range(width):
            k = len(found)
            if k == height:
                break
            candidates = np.flatnonzero(panel[k:, j])
            if not candidates.size:
                continue
            q = k + int(candidates[0])
            if q != k:
                for table in (panel, factors, order):
                    table[[k, q]] = table[[q, k]]
            factor = _mod(panel[k + 1 :, j] * pow(int(panel[k, j]), -1, p), p)
            factors[k + 1 :, k] = factor
            panel[k + 1 :, j:] = _mod(panel[k + 1 :, j:] - np.outer(factor, panel[k, j:]), p)
            found.append(j)
        k = len(found)
        if k:
            rest = a[row:, end:][order]
            top = rest[:k]
            for i in range(1, k):  # unit lower triangular system for the pivot rows
                top[i] = _mod(top[i] - _product(factors[i : i + 1, :i], top[:i], p)[0], p)
            a[row:, column:end] = panel
            a[row + k :, column:end] = 0.0
            a[row : row + k, end:] = top
            a[row + k :, end:] = _mod(rest[k:] - _product(factors[k:, :k], top, p), p)
            pivots += [column + j for j in found]
            row += k
        column = end
    a = a[:row]
    where = np.array(pivots, dtype=np.int64)
    for start in range((row - 1) // block * block if row else -1, -1, -block):
        stop = min(row, start + block)
        square = a[start:stop][:, where[start:stop]]
        size = stop - start
        inverse = np.zeros((size, size))
        for i in range(size - 1, -1, -1):
            line = np.zeros(size)
            line[i] = 1.0
            line = _mod(line - _product(square[i : i + 1, i + 1 :], inverse[i + 1 :], p)[0], p)
            inverse[i] = _mod(line * pow(int(square[i, i]), -1, p), p)
        a[start:stop] = _product(inverse, a[start:stop], p)
        if start:
            a[:start] = _mod(a[:start] - _product(a[:start][:, where[start:stop]], a[start:stop], p), p)
    return a, where


def _null_space(a: Array, p: int) -> Array:
    """Columns that span the kernel; the free variables form a unit matrix."""
    echelon, pivots = _echelon(a, p)
    free = np.setdiff1d(np.arange(a.shape[1]), pivots)
    out = np.zeros((a.shape[1], free.size))
    out[free, np.arange(free.size)] = 1.0
    if pivots.size and free.size:
        out[pivots] = _mod(-echelon[:, free], p)
    return out


@source(
    "Dumas2009",
    where="Section 5.1: triangular form of a singular matrix on top of the matrix product (arXiv:cs/0601133 page 24)",
    status="read",
    note="the source factorizes A = L Q U P recursively; here the elimination works in panels of 64 columns and goes on to "
    "the reduced form",
)
def modular_echelon(a: ArrayLike, prime: int = FIELD_PRIMES[0]) -> tuple[Array, NDArray[np.int64]]:
    """Bring a matrix to reduced row echelon form modulo a prime.

    R = T A mod p with T invertible, R[i, pivots[k]] = 1 if i = k else 0

    Parameters
    ----------
    a : array_like, shape (m, n)
        Whole numbers, or an array of Fractions.
    prime : int, optional
        p, default the largest entry of ``FIELD_PRIMES``.

    Returns
    -------
    echelon : ndarray, shape (rank, n)
        The rows that are not zero.
    pivots : ndarray of int, shape (rank,)

    References
    ----------
    [Dumas2009] section 5.

    Validity
    --------
    p < 2^23 (products of 128 terms at least). The rank modulo p is at most the rank of the rational matrix, and equal to it
    unless p divides certain minors.

    Verification
    ------------
    tests/unit/test_finite_field.py: against elimination with fractions; ranks of products of random matrices.
    """
    return _echelon(_matrix(a, prime), prime)


@source(
    "Dumas2009",
    where="Section 5: rank and null space from a triangular form (arXiv:cs/0601133 page 24)",
    status="read",
)
def modular_null_space(a: ArrayLike, prime: int = FIELD_PRIMES[0]) -> Array:
    """Solve A x = 0 modulo a prime.

    A N = 0 mod p, N of full column rank n - rank_p(A)

    Parameters
    ----------
    a : array_like, shape (m, n)
        Whole numbers, or an array of Fractions.
    prime : int, optional
        p, default the largest entry of ``FIELD_PRIMES``.

    Returns
    -------
    ndarray, shape (n, n - rank)
        Basis in the columns, a unit matrix in the free variables. The number of columns is an upper bound for the
        dimension of the rational null space.

    References
    ----------
    [Dumas2009] section 5.

    Validity
    --------
    As ``modular_echelon``.

    Verification
    ------------
    tests/unit/test_finite_field.py: A N = 0 and the dimension for matrices of known rank; the inequality for a matrix
    whose rank drops modulo p.
    """
    return _null_space(_matrix(a, prime), prime)


# ---------------------------------------------------------------------- Taylor series


class ModularSeries:
    """A truncated Taylor polynomial with coefficients modulo a prime that behaves like a number.

    Attributes
    ----------
    coefficients : ndarray of int
        Coefficients of the monomials in the order of ``exponents``, between 0 and p - 1.
    prime : int
    value : Fraction or None
        The value at the expansion point if it is known as a rational number.
    rational : bool
        False if a square root that is not rational entered (a branch was chosen).
    """

    __slots__ = ("_algebra", "_angle", "coefficients", "prime", "rational", "value")
    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        algebra: _Algebra,
        coefficients: NDArray[np.int64],
        prime: int,
        value: Fraction | None = None,
        rational: bool = True,
        angle: tuple[Fraction, Fraction] | None = None,
    ) -> None:
        self._algebra, self.coefficients, self.prime = algebra, coefficients, prime
        self.value, self.rational, self._angle = value, rational, angle

    @property
    def exponents(self) -> NDArray[np.int64]:
        return self._algebra.exponents

    def __repr__(self) -> str:
        return f"ModularSeries(value={self.value}, prime={self.prime}, order={self._algebra.order})"

    def __float__(self) -> float:
        raise TypeError("a Taylor series cannot be converted to a float: its derivatives would be lost")

    # ------------------------------------------------------------------ arithmetic

    def _constant(self, x: Any) -> ModularSeries:
        value = _fraction(x)
        c = np.zeros(self.coefficients.size, dtype=np.int64)
        c[0] = residue(value, self.prime)
        return ModularSeries(
            self._algebra, c, self.prime, value, angle=(Fraction(0), Fraction(1)) if not value else None
        )

    def _other(self, other: object) -> ModularSeries | None:
        if isinstance(other, ModularSeries):
            if other._algebra is not self._algebra or other.prime != self.prime:
                raise ValueError("the two series have different variables, orders or primes")
            return other
        number = isinstance(other, (int, float, Rational, np.number)) or (
            isinstance(other, np.ndarray) and other.ndim == 0
        )
        return self._constant(other) if number else None

    def _new(self, c: NDArray, value: Fraction | None, rational: bool, angle: Any = None) -> ModularSeries:
        return ModularSeries(self._algebra, c % self.prime, self.prime, value, rational, angle)

    def __add__(self, other: object) -> ModularSeries:
        o = self._other(other)
        if o is None:
            return NotImplemented
        value = None if self.value is None or o.value is None else self.value + o.value
        angle = None
        if self._angle and o._angle:
            (s, c), (u, v) = self._angle, o._angle
            angle = (s * v + c * u, c * v - s * u)
        return self._new(self.coefficients + o.coefficients, value, self.rational and o.rational, angle)

    __radd__ = __add__

    def __neg__(self) -> ModularSeries:
        angle = (-self._angle[0], self._angle[1]) if self._angle else None
        return self._new(-self.coefficients, None if self.value is None else -self.value, self.rational, angle)

    def __pos__(self) -> ModularSeries:
        return self

    def __sub__(self, other: object) -> ModularSeries:
        o = self._other(other)
        return NotImplemented if o is None else self + (-o)

    def __rsub__(self, other: object) -> ModularSeries:
        o = self._other(other)
        return NotImplemented if o is None else o + (-self)

    def __mul__(self, other: object) -> ModularSeries:
        o = self._other(other)
        if o is None:
            return NotImplemented
        value = None if self.value is None or o.value is None else self.value * o.value
        if isinstance(other, ModularSeries):
            product = self._algebra.multiply(self.coefficients, o.coefficients)
        else:
            product = self.coefficients * o.coefficients[0]
        return self._new(product, value, self.rational and o.rational)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> ModularSeries:
        o = self._other(other)
        return NotImplemented if o is None else self * o._reciprocal()

    def __rtruediv__(self, other: object) -> ModularSeries:
        o = self._other(other)
        return NotImplemented if o is None else o * self._reciprocal()

    def _reciprocal(self) -> ModularSeries:
        return self._power(Fraction(-1), None)

    def _invertible(self) -> int:
        first = int(self.coefficients[0])
        if first == 0:
            if self.value == 0:
                raise ZeroDivisionError("the function is not analytic: a value at the point is zero")
            raise IrrationalValueError(f"a value at the point is divisible by {self.prime}")
        return first

    def _power(self, exponent: Fraction, root: int | None) -> ModularSeries:
        """(p_0 + h)^e by the binomial series; ``root`` is the residue of p_0^e if e is no integer."""
        p, first = self.prime, self._invertible()
        value = None
        if exponent.denominator == 1:
            root = pow(first, int(exponent), p)
            value = None if self.value is None else self.value ** int(exponent)
        inverse = pow(first, -1, p)
        taylor = [root]
        for k in range(1, self._algebra.order + 1):
            taylor.append(taylor[-1] * residue((exponent - (k - 1)) / k, p) % p * inverse % p)
        return self._compose(taylor, value, self.rational)

    def _compose(self, taylor: list, value: Fraction | None, rational: bool) -> ModularSeries:
        """f(p) from the Taylor coefficients f^(k)(p_0) / k!, by Horner's scheme in the nilpotent part."""
        nilpotent = self.coefficients.copy()
        nilpotent[0] = 0
        result = np.zeros_like(nilpotent)
        result[0] = taylor[-1]
        for c in reversed(taylor[:-1]):
            result = self._algebra.multiply(result, nilpotent) % self.prime
            result[0] = (result[0] + c) % self.prime
        return ModularSeries(self._algebra, result, self.prime, value, rational)

    def __pow__(self, exponent: object) -> ModularSeries:
        if self._other(exponent) is None or isinstance(exponent, ModularSeries):
            return NotImplemented
        power = _fraction(exponent)
        if power.denominator == 2:
            return self.sqrt() ** power.numerator
        if power.denominator != 1:
            raise ValueError(f"the power {exponent} leaves the field; only whole and half powers are possible")
        k = int(power)
        if k < 0:
            return self._power(power, None)
        result, base = self._constant(1), self
        while k:
            if k & 1:
                result = result * base
            k >>= 1
            if k:
                base = base * base
        return result

    # ------------------------------------------------------------------ comparisons look at the value

    def _compare(self, other: object) -> tuple[Fraction, Fraction]:
        a, o = self.value, self._other(other)
        b = None if o is None else o.value
        if a is None or b is None:
            raise IrrationalValueError(
                "the value at the point is not known as a rational number and cannot be compared"
            )
        return a, b

    def __eq__(self, other: object) -> Any:
        a, b = self._compare(other)
        return a == b

    def __ne__(self, other: object) -> Any:
        return not self == other

    def __lt__(self, other: object) -> Any:
        a, b = self._compare(other)
        return a < b

    def __le__(self, other: object) -> Any:
        a, b = self._compare(other)
        return a <= b

    def __gt__(self, other: object) -> Any:
        a, b = self._compare(other)
        return a > b

    def __ge__(self, other: object) -> Any:
        a, b = self._compare(other)
        return a >= b

    def __abs__(self) -> ModularSeries:
        if self == 0:
            raise ValueError("the absolute value is not analytic at zero")
        return self if self > 0 else -self

    # ------------------------------------------------------------------ functions of one variable

    def sqrt(self) -> ModularSeries:
        p, first = self.prime, self._invertible()
        exact = None if self.value is None else _rational_root(self.value)
        if exact is not None:
            out = self._power(Fraction(1, 2), residue(exact, p))
            out.value = exact
            return out
        root = pow(first, (p + 1) // 4, p)
        if root * root % p != first:
            raise IrrationalValueError(f"a square root at the point does not exist modulo {p}")
        out = self._power(Fraction(1, 2), root)
        out.rational = False
        return out

    def log(self) -> ModularSeries:
        p = self.prime
        inverse = pow(self._invertible(), -1, p)
        taylor, power = [0], 1
        for k in range(1, self._algebra.order + 1):
            power = power * inverse % p
            taylor.append(power * residue(Fraction((-1) ** (k + 1), k), p) % p)
        return self._compose(taylor, None, self.rational)

    def _circle(self, shift: int) -> ModularSeries:
        if self._angle is None:
            raise IrrationalValueError("sin and cos are exact only at a RationalAngle (or its sums and differences)")
        s, c = self._angle
        cycle = [(s, c, -s, -c)[(k + shift) % 4] for k in range(4)]
        taylor = [residue(cycle[k % 4] / math.factorial(k), self.prime) for k in range(self._algebra.order + 1)]
        return self._compose(taylor, cycle[0], self.rational)

    def sin(self) -> ModularSeries:
        return self._circle(0)

    def cos(self) -> ModularSeries:
        return self._circle(1)

    def tan(self) -> ModularSeries:
        return self.sin() / self.cos()


@source(
    "Izzo2016",
    where="Section 3 (truncated power series as an algebra), here with coefficients in a finite field",
    status="read",
    note="the source works with floating-point coefficients; the rules hold over any field in which the integers up to the "
    "order are invertible",
)
def modular_variables(x0: ArrayLike, order: int, prime: int = FIELD_PRIMES[0]) -> NDArray:
    """Make the variables x_i = a_i + dx_i as Taylor polynomials with coefficients modulo a prime.

    f(a + dx) = sum_alpha c_alpha dx^alpha,  c_alpha = (partial^alpha f)(a) / alpha!  mod p

    Parameters
    ----------
    x0 : sequence of int, Fraction, float or RationalAngle, length n
        Expansion point a.
    order : int
        Highest total degree kept.
    prime : int, optional
        p, default the largest entry of ``FIELD_PRIMES``.

    Returns
    -------
    ndarray of ModularSeries, shape (n,)
        Pass it to a function written with numpy operations; the result has the exact coefficients of its Taylor
        polynomial.

    References
    ----------
    [Izzo2016] section 3.

    Validity
    --------
    order < p. Arithmetic, whole and half powers, sqrt, log, sin, cos, tan and abs; see the module text for what happens
    to numbers that are not rational.

    Verification
    ------------
    tests/unit/test_finite_field.py: against the coefficients of ``taylor_variables`` rounded to fractions, and against
    identities such as sin^2 + cos^2 = 1.
    """
    points = list(x0)  # type: ignore[arg-type]
    n = len(points)
    if not 0 <= order < prime:
        raise ValueError("the order must be at least 0 and smaller than the prime")
    algebra = _algebra(n, order)
    out = np.empty(n, dtype=object)
    for i, a in enumerate(points):
        c = np.zeros(len(algebra.exponents), dtype=np.int64)
        if order:
            c[1 + i] = 1
        if isinstance(a, RationalAngle):
            out[i] = ModularSeries(algebra, c, prime, None, angle=(a.sine, a.cosine))
        else:
            value = _fraction(a)
            c[0] = residue(value, prime)
            out[i] = ModularSeries(algebra, c, prime, value, angle=(Fraction(0), Fraction(1)) if not value else None)
    return out
