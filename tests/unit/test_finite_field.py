"""kozmos.core.finite_field against integers and fractions of any size, and against the floating-point Taylor series."""

from fractions import Fraction as F

import numpy as np
import pytest

from kozmos.core.finite_field import (
    FIELD_PRIMES,
    ExactNumber,
    IrrationalValueError,
    ModularSeries,
    RationalAngle,
    modular_echelon,
    modular_null_space,
    modular_product,
    modular_variables,
    rational_from_residue,
    residue,
)
from kozmos.core.taylor import taylor_variables

P = FIELD_PRIMES[0]


def _is_prime(n):
    return all(n % q for q in range(2, int(n**0.5) + 1))


def _rank(rows):
    """Rank by elimination with fractions."""
    a = [[F(int(x)) for x in row] for row in rows]
    rank = 0
    for column in range(len(a[0])):
        pivot = next((i for i in range(rank, len(a)) if a[i][column]), None)
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        for i in range(rank + 1, len(a)):
            factor = a[i][column] / a[rank][column]
            a[i] = [x - factor * y for x, y in zip(a[i], a[rank], strict=True)]
        rank += 1
    return rank


def test_the_primes_are_the_largest_of_their_kind():
    expected, n = [], 2**23 - 1
    while len(expected) < len(FIELD_PRIMES):
        if n % 4 == 3 and _is_prime(n):
            expected.append(n)
        n -= 1
    assert list(FIELD_PRIMES) == expected
    assert 128 * (P - 1) ** 2 < 2**53 <= 129 * (P - 1) ** 2  # [Dumas2009] Eq. (1)


def test_products_are_exact_for_the_largest_entries():
    rng = np.random.default_rng(1)
    a, b = np.full((3, 700), P - 1), np.full((700, 2), P - 1)
    assert np.array_equal(modular_product(a, b), np.full((3, 2), 700 % P))  # (-1)(-1) = 1
    a, b = rng.integers(0, P, (7, 400)), rng.integers(0, P, (400, 5))
    expected = (a.astype(object) @ b.astype(object)) % P
    assert np.array_equal(modular_product(a, b), expected.astype(float))
    with pytest.raises(ValueError, match="fit"):
        modular_product(a, a)
    with pytest.raises(ValueError, match="whole"):
        modular_product([[0.5]], [[1]])
    assert modular_product(np.array([[F(1, 3)]]), [[3]])[0, 0] == 1


def test_rank_and_null_space_agree_with_elimination_in_fractions():
    rng = np.random.default_rng(2)
    for _ in range(20):
        m, n, r = rng.integers(1, 9), rng.integers(1, 9), rng.integers(1, 6)
        a = rng.integers(-3, 4, (m, r)) @ rng.integers(-3, 4, (r, n))
        echelon, pivots = modular_echelon(a)
        null = modular_null_space(a)
        assert len(pivots) == _rank(a) == n - null.shape[1]
        assert np.array_equal(echelon[:, pivots], np.eye(len(pivots)))
        assert not modular_product(a, null).any()
        # the rows of the echelon form span the rows of the matrix
        assert len(modular_echelon(np.vstack([echelon, a % P]))[1]) == len(pivots)


@pytest.mark.parametrize("rank", [1, 63, 64, 65, 130, 200])
def test_large_matrices_of_known_rank(rank):
    rng = np.random.default_rng(rank)
    a = modular_product(rng.integers(0, P, (260, rank)), rng.integers(0, P, (rank, 200)))
    null = modular_null_space(a)
    assert null.shape == (200, 200 - rank)
    assert not modular_product(a, null).any()


def test_a_rank_can_only_drop_modulo_a_prime():
    a = np.array([[1, 1], [1, 1 + P]])
    assert _rank(a) == 2
    assert len(modular_echelon(a, P)[1]) == 1  # the determinant is P
    assert len(modular_echelon(a, FIELD_PRIMES[1])[1]) == 2
    assert modular_null_space(np.zeros((0, 3))).shape == (3, 3)


def test_rational_numbers_are_mapped_homomorphically_and_recovered():
    rng = np.random.default_rng(3)
    for _ in range(50):
        a, b = (F(int(rng.integers(-2000, 2000)), int(rng.integers(1, 2000))) for _ in range(2))
        assert residue(a + b) == (residue(a) + residue(b)) % P
        assert residue(a * b) == residue(a) * residue(b) % P
        assert rational_from_residue(residue(a), P) == a
    modulus = P * FIELD_PRIMES[1]
    big = F(-1234567, 5432109)
    assert rational_from_residue(big.numerator * pow(big.denominator, -1, modulus) % modulus, modulus) == big
    fails = sum(rational_from_residue(int(r), P) is None for r in rng.integers(0, P, 200))
    assert 60 < fails < 140  # 6 / pi^2 of all pairs (n, d) up to sqrt(m / 2) are reduced: 61 % have a fraction
    with pytest.raises(IrrationalValueError):
        residue(F(1, P))


def test_inexact_floats_are_refused():
    assert residue(0.75) == residue(F(3, 4))
    assert residue(np.float64(-2.5)) == residue(F(-5, 2))
    for bad in (0.9, 1.0 / 3.0):
        with pytest.raises(ValueError, match="ExactNumber"):
            residue(bad)
    with pytest.raises(ValueError):
        residue(float("nan"))
    with pytest.raises(TypeError):
        residue("x")


def test_exact_number_survives_floats():
    a = ExactNumber("9/10")
    for value, expected in (
        (0.5 * a, F(9, 20)),
        (a * np.float64(2.0), F(9, 5)),
        (1.0 - a, F(1, 10)),
        (a - 1.0, F(-1, 10)),
        (a**2, F(81, 100)),
        (1.0 / a, F(10, 9)),
        (a / 0.5, F(9, 5)),
        (np.int64(3) + a, F(39, 10)),
        (np.sqrt(ExactNumber("81/100")), F(9, 10)),
    ):
        assert isinstance(value, ExactNumber)
        assert value == expected
    with pytest.raises(IrrationalValueError):
        ExactNumber(2).sqrt()


def _function(x, y):
    r = np.sqrt(x**2 + y**2)
    return (1.5 * x * y - 2) / (r + 1) + r**-3 * abs(x - 7) + np.sqrt(y * 3) ** 3 - 1 / (2 - x**0.5)


def test_series_have_the_coefficients_of_the_floating_point_series():
    exact = _function(*modular_variables([9, 12], 4))  # sqrt(81 + 144) = 15, sqrt(36) = 6, sqrt(9) = 3
    rough = _function(*taylor_variables([9.0, 12.0], 4))
    assert exact.rational
    assert exact.value == F(1.5) * 108 / 16 - F(2, 16) + F(2, 15**3) + 216 + 1
    for c, expected in zip(exact.coefficients, rough.coefficients, strict=True):
        fraction = F(float(expected)).limit_denominator(10**7)
        candidates = [residue(F(float(expected)).limit_denominator(10**k)) for k in range(3, 10)]
        assert int(c) in candidates or abs(float(fraction) - expected) < 1e-9
    # the same function modulo two primes: small fractions agree
    other = _function(*modular_variables([9, 12], 1, FIELD_PRIMES[1]))
    assert other.value == exact.value
    assert int(other.coefficients[0]) == residue(exact.value, FIELD_PRIMES[1])


def test_first_derivatives_are_exact_fractions():
    x, y = modular_variables([3, 4], 2)
    r = np.sqrt(x**2 + y**2)
    expected = [5, F(3, 5), F(4, 5), F(16, 250), F(-12, 125), F(9, 250)]  # y^2 / (2 r^3), -x y / r^3, x^2 / (2 r^3)
    assert [rational_from_residue(int(c), P) for c in r.coefficients] == expected
    log = np.log(x)
    assert [rational_from_residue(int(c), P) for c in log.coefficients[[1, 3]]] == [F(1, 3), F(-1, 18)]
    assert log.value is None


def test_angles_with_rational_sine_and_cosine():
    theta, phi = modular_variables([RationalAngle(F(1, 2)), RationalAngle(F(1, 3))], 5)
    one = np.sin(theta) ** 2 + np.cos(theta) ** 2
    assert one.value == 1
    assert not one.coefficients[1:].any()
    assert np.sin(theta).value == F(4, 5)
    assert np.sin(theta + phi).value == F(4, 5) * F(4, 5) + F(3, 5) * F(3, 5) == 1
    addition = np.cos(theta - phi) - np.cos(theta) * np.cos(phi) - np.sin(theta) * np.sin(phi)
    assert not addition.coefficients.any()
    assert not (np.tan(theta) * np.cos(theta) - np.sin(theta)).coefficients.any()
    assert float(RationalAngle(1)) == pytest.approx(np.pi / 2)
    with pytest.raises(IrrationalValueError, match="RationalAngle"):
        np.sin(modular_variables([1], 2)[0])
    zero = modular_variables([0], 3)[0]
    assert [rational_from_residue(int(c), P) for c in np.sin(zero).coefficients] == [0, 1, 0, F(-1, 6)]


def test_an_irrational_root_is_one_of_the_two_branches():
    prime = next(p for p in FIELD_PRIMES if pow(2, (p - 1) // 2, p) == 1)
    x = modular_variables([2], 3, prime)[0]
    root = np.sqrt(x)
    assert not root.rational
    assert root.value is None
    assert not (root * root - x).coefficients.any()
    without = next(p for p in FIELD_PRIMES if pow(2, (p - 1) // 2, p) != 1)
    with pytest.raises(IrrationalValueError, match="square root"):
        np.sqrt(modular_variables([2], 3, without)[0])
    with pytest.raises(IrrationalValueError, match="compared"):
        assert root > 0


def test_what_is_not_analytic_or_not_exact_is_refused():
    x, y = modular_variables([1, 2], 2)
    with pytest.raises(ZeroDivisionError):
        1 / (x - 1)
    with pytest.raises(ValueError, match="analytic"):
        abs(x - 1)
    with pytest.raises(ValueError, match="half powers"):
        x ** F(1, 3)
    with pytest.raises(TypeError):
        float(x)
    with pytest.raises(TypeError):
        x + "1"
    with pytest.raises(ValueError, match="different"):
        x + modular_variables([1], 2)[0]
    with pytest.raises(IrrationalValueError):
        1 / (x + (P - 1))  # the value is P
    with pytest.raises(ValueError):
        modular_variables([1], -1)
    assert (x < y, x <= 1, y > x, y >= 3, x == 1, x != 1) == (True, True, True, False, True, False)
    assert isinstance(+x, ModularSeries)
    assert "value=1" in repr(x)
