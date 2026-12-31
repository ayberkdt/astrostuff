"""Truncated Taylor arithmetic: exact partial derivatives of any order."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kozmos.core._differentiation import gradient
from kozmos.core.taylor import TaylorSeries, partial_derivatives, taylor_coefficients, taylor_variables


def test_the_worked_example_of_the_source():
    """[Izzo2016] section 3.1: h = (x - y) / (x + 2 x y + y^2) at (0, 1)."""

    def g(q):
        return q[0] + 2.0 * q[0] * q[1] + q[1] ** 2

    exponents, inverse = taylor_coefficients(lambda q: 1.0 / g(q), [0.0, 1.0], 2)
    assert exponents.tolist() == [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
    assert np.allclose(inverse, [1.0, -3.0, -2.0, 9.0, 10.0, 3.0], rtol=0, atol=1e-14)
    quotient = taylor_coefficients(lambda q: (q[0] - q[1]) / g(q), [0.0, 1.0], 2)[1]
    assert np.allclose(quotient, [-1.0, 4.0, 1.0, -12.0, -9.0, -1.0], rtol=0, atol=1e-14)


def test_partial_derivatives_of_a_function_of_three_variables():
    """f = exp(a x) sin(b y) z^3: every derivative is a product."""
    a, b = 0.7, 1.3
    x, y, z = 0.2, 0.9, -1.4
    out = partial_derivatives(lambda q: np.exp(a * q[0]) * np.sin(b * q[1]) * q[2] ** 3, [x, y, z], 5)
    assert [d.shape for d in out] == [(3,) * k for k in range(6)]
    for k, block in enumerate(out):
        for index in np.ndindex(*(3,) * k):
            i, j, m = (index.count(v) for v in range(3))
            expected = (
                a**i
                * np.exp(a * x)
                * b**j
                * np.sin(b * y + j * np.pi / 2)
                * (math.perm(3, m) * z ** (3 - m) if m <= 3 else 0.0)
            )
            assert block[index] == pytest.approx(expected, rel=1e-12, abs=1e-14)


FUNCTIONS = {
    "sqrt": (np.sqrt, 1.7),
    "cbrt": (np.cbrt, 2.3),
    "cbrt of a negative number": (np.cbrt, -2.3),
    "exp": (np.exp, 0.4),
    "expm1": (np.expm1, 0.4),
    "log": (np.log, 0.8),
    "log1p": (np.log1p, 0.8),
    "log10": (np.log10, 3.0),
    "sin": (np.sin, 0.6),
    "cos": (np.cos, 0.6),
    "tan": (np.tan, 0.6),
    "sinh": (np.sinh, -0.9),
    "cosh": (np.cosh, -0.9),
    "tanh": (np.tanh, -0.9),
    "arcsin": (np.arcsin, 0.35),
    "arccos": (np.arccos, 0.35),
    "arctan": (np.arctan, 1.9),
    "arcsinh": (np.arcsinh, 0.8),
    "arccosh": (np.arccosh, 1.9),
    "arctanh": (np.arctanh, -0.45),
    "power": (lambda x: x**2.7, 1.2),
    "negative power": (lambda x: x**-3, -1.2),
    "integer power as a float": (lambda x: x**4.0, -0.7),
    "power of a constant": (lambda x: 3.0**x, 0.2),
    "variable power": (lambda x: x**x, 1.3),
    "reciprocal": (lambda x: 2.0 / x, 0.9),
    "absolute value": (lambda x: abs(x) ** 3, -1.1),
    "arctan2, right": (lambda x: np.arctan2(x, 1.0 + x * x), 0.5),
    "arctan2, top": (lambda x: np.arctan2(1.0 + x * x, x), 0.5),
    "arctan2, left": (lambda x: np.arctan2(x, -1.0 - x * x), -0.5),
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_function_at_every_order(name):
    """The coefficients c_k(a) of f(a + h) satisfy c_{k+1} = c_k' / (k + 1), whatever the function."""
    f, a = FUNCTIONS[name]
    order, h = 7, 2e-3
    at = {s: taylor_coefficients(lambda q: f(q[0]), [a + s * h], order)[1] for s in (-3, -2, -1, 0, 1, 2, 3)}
    assert at[0][0] == pytest.approx(float(f(a)), rel=1e-15, abs=0.0)
    slope = (45.0 * (at[1] - at[-1]) - 9.0 * (at[2] - at[-2]) + (at[3] - at[-3])) / (60.0 * h)
    assert np.allclose(at[0][1:], slope[:-1] / np.arange(1, order + 1), rtol=1e-8, atol=1e-8)


def test_identities_between_the_functions():
    x, y = taylor_variables([0.43, 1.21], 9)
    pairs = [
        (np.sin(x * y) ** 2 + np.cos(x * y) ** 2, x * 0.0 + 1.0),
        (np.exp(np.log(x + y)), x + y),
        (np.tan(np.arctan(x * y)), x * y),
        (np.sin(np.arcsin(x)) + np.cos(np.arccos(x)), 2.0 * x),
        (np.sinh(np.arcsinh(y)), y),
        (np.cosh(np.arccosh(y)), y),
        (np.tanh(np.arctanh(x)), x),
        (np.sqrt(x * x + y * y) ** 2, x * x + y * y),
        (np.cbrt(y) ** 3, y),
        ((x + y) ** 3 / (x + y), (x + y) ** 2),
        (np.sqrt(x**2 + y**2) * np.cos(np.arctan2(y, x)), x),
    ]
    for left, right in pairs:
        assert np.allclose(left.coefficients, right.coefficients, rtol=0, atol=1e-11)


def test_the_first_order_agrees_with_the_complex_step():
    def f(q):
        return np.sqrt(q[0] ** 2 + np.sin(q[1] * q[2])) / (1.0 + np.exp(-q[1])) + np.arctan(q[2]) ** 3

    point = np.array([1.3, 0.4, 0.8])
    assert np.allclose(partial_derivatives(f, point, 1)[1], gradient(f, point), rtol=1e-14, atol=0)


def test_an_array_of_functions_keeps_its_shape():
    def matrix(q):
        out = np.zeros((2, 3), dtype=np.result_type(q, float))
        out[0, 0], out[1, 2] = q[0] * q[1], np.exp(q[1])
        out[0, 1] = 4.0
        return out

    exponents, c = taylor_coefficients(matrix, [2.0, 0.5], 3)
    assert c.shape == (2, 3, len(exponents)) == (2, 3, 10)
    assert c[0, 1, 0] == 4.0 and not np.any(c[0, 1, 1:]) and not np.any(c[1, :2])
    position = exponents.tolist().index([1, 1])
    assert c[0, 0, position] == 1.0
    assert c[1, 2, exponents.tolist().index([0, 3])] == pytest.approx(np.exp(0.5) / 6.0, rel=1e-15, abs=0.0)
    assert partial_derivatives(matrix, [2.0, 0.5], 2)[2].shape == (2, 3, 2, 2)


def test_complex_functions_and_branches():
    x, y = taylor_variables([0.3, 0.7], 6)
    wave = np.exp(1j * (x + 2.0 * y))
    assert np.allclose(wave.real.coefficients, np.cos(x + 2.0 * y).coefficients, atol=1e-15)
    assert np.allclose(wave.imag.coefficients, np.sin(x + 2.0 * y).coefficients, atol=1e-15)
    assert np.allclose((wave * np.conjugate(wave)).coefficients, (x * 0.0 + 1.0).coefficients, atol=1e-15)
    assert x < y and y > 0.5 and x <= 0.3 and y >= 0.7 and x == 0.3 and x != y
    assert repr(x) == "TaylorSeries(value=0.3, variables=2, order=6)" or "0.3" in repr(x)
    assert isinstance(+x, TaylorSeries) and (3.0 - x).value == 2.7


def test_arrays_of_numbers_combine_with_a_series_on_either_side():
    x, _ = taylor_variables([2.0, 1.0], 3)
    for left, right in (
        (np.eye(2) * x**2, x**2 * np.eye(2)),
        (np.array([1.0, 2.0]) + x, x + np.array([1.0, 2.0])),
        (np.array([1.0, 2.0]) - x, -(x - np.array([1.0, 2.0]))),
        (np.array([1.0, 2.0]) / x, 1.0 / (x / np.array([1.0, 2.0]))),
    ):
        assert left.shape == right.shape and left.dtype == object
        for a, b in zip(left.ravel(), right.ravel(), strict=True):
            assert np.allclose(a.coefficients, b.coefficients, atol=1e-15)
    for number in (np.float64(3.0), np.int64(3), np.array(3.0), 3):  # numpy scalars on the left as well
        for value in (number * x, number + x - 3.0 + 2.0 * x, number / (1.0 / x)):
            assert isinstance(value, TaylorSeries) and np.allclose(
                value.coefficients, (3.0 * x).coefficients, atol=1e-14
            )
    assert isinstance(np.float64(2.0) ** x, TaylorSeries) and isinstance(x ** np.float64(1.5), TaylorSeries)


def test_order_zero_is_the_value():
    assert taylor_coefficients(lambda q: q[0] ** 2 + np.sin(q[0]), [2.0], 0)[1].tolist() == [4.0 + math.sin(2.0)]


@pytest.mark.parametrize(
    ("function", "point"),
    [
        (np.sqrt, 0.0),
        (np.sqrt, -1.0),
        (np.cbrt, 0.0),
        (np.log, 0.0),
        (np.log, -2.0),
        (abs, 0.0),
        (np.arcsin, 1.0),
        (np.arccos, -1.5),
        (np.arctanh, 1.0),
        (np.arccosh, 1.0),
        (lambda x: x**-1, 0.0),
        (lambda x: x**1.5, -0.3),
        (lambda x: np.arctan2(x, x), 0.0),
    ],
)
def test_points_where_a_function_is_not_analytic_are_refused(function, point):
    with pytest.raises(ValueError):
        taylor_coefficients(lambda q: function(q[0]), [point], 2)


def test_misuse_is_refused():
    x = taylor_variables([1.0], 2)[0]
    with pytest.raises(TypeError, match="derivatives would be lost"):
        float(x)
    with pytest.raises(TypeError):
        math.sin(x)
    with pytest.raises(ZeroDivisionError):
        x / 0
    with pytest.raises(ValueError, match="different variables"):
        x + taylor_variables([1.0], 3)[0]
    with pytest.raises(TypeError):
        x + "1"
    with pytest.raises(ValueError, match="monomials"):
        taylor_variables(np.ones(10), 12)
    with pytest.raises(ValueError, match="negative"):
        taylor_variables([1.0], -1)
    with pytest.raises(ValueError, match="shape"):
        taylor_variables([[1.0]], 1)
