"""Every operator of the four kinds of number of the library: quantities with units, exact numbers and both kinds of series.

They have to do with their values what Python does with plain numbers. The other tests use only the operators that a formula
happens to need; errors planted in the rest were not noticed (``verification/planted.py``).
"""

from __future__ import annotations

import operator
from fractions import Fraction

import numpy as np
import pytest

from kozmos.core.finite_field import FIELD_PRIMES, ExactNumber, modular_variables, residue
from kozmos.core.taylor import taylor_coefficients, taylor_variables
from kozmos.core.units import ONE, Quantity, Unit, UnitError

COMPARISONS = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
PAIRS = [(1.0, 2.0), (2.0, 1.0), (2.0, 2.0), (-3.0, 2.0)]


# ---- quantities -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("compare", COMPARISONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("pair", PAIRS)
def test_quantities_compare_like_their_values(compare, pair):
    a, b = pair
    assert bool(compare(Quantity(a, "km"), Quantity(1000.0 * b, "m"))) is compare(a, b)
    assert bool(compare(Quantity(a, "1"), b)) is compare(a, b)
    many = compare(Quantity([a, b], "km"), Quantity([1000.0 * b] * 2, "m"))
    assert many.tolist() == [compare(a, b), compare(b, b)]


def test_quantities_that_cannot_be_compared():
    length, time = Quantity(1.0, "m"), Quantity(1.0, "s")
    assert not length == time and length != time
    assert not length == "a metre" and length != "a metre" and not length == 1.0 and length != 1.0
    for compare in COMPARISONS[2:]:
        with pytest.raises(UnitError):
            compare(length, time)
        with pytest.raises(UnitError):
            compare(length, 1.0)
        with pytest.raises(TypeError):
            compare(length, "a metre")


def test_arithmetic_of_quantities():
    way, step, time = Quantity(3.0, "km"), Quantity(500.0, "m"), Quantity(2.0, "s")
    assert (
        (way + step).to_value("m") == 3500.0 and (way - step).to_value("m") == 2500.0 and (way - step).unit == way.unit
    )
    assert (-way).value == -3.0 and abs(-way) == way and (-way).unit == way.unit
    share = Quantity(0.25, "1")
    assert (1.0 - share).value == 0.75 and (share - 1.0).value == -0.75 and (1.0 + share).value == 1.25
    assert (2.0 * way).value == (way * 2.0).value == 6.0 and (way / 2.0).value == 1.5
    assert (way / time).to_value("m/s") == 1500.0 and (6.0 / time) == Quantity(3.0, "Hz")
    assert (way / step).value == 6.0 and (way / step).unit == ONE
    assert way / Unit.parse("s") == Quantity(3.0, "km/s") and way * Unit.parse("s") == Quantity(3.0, "km s")
    assert way**2 == Quantity(9.0, "km^2") and (way**2).sqrt() == way and way**-1 == Quantity(1.0 / 3.0, "km^-1")
    assert (way**0).value == 1.0 and (way**0).unit == ONE
    with pytest.raises(UnitError):
        way - 1.0


def test_a_single_quantity_gives_a_number_and_a_list_an_array():
    assert isinstance(Quantity(1.0, "m").value, float) and isinstance(Quantity(1.0, "km").to("m").value, float)
    assert isinstance(Quantity([1.0, 2.0], "m").value, np.ndarray) and Quantity([1.0, 2.0], "m").value.shape == (2,)
    same = Quantity(Quantity(3.0, "km"), "m")
    assert same.value == 3000.0 and same.unit == Unit.parse("m")
    assert Quantity(3.0, "km").to("m").unit == Unit.parse("m")


def test_units_print_what_was_done_with_them():
    speed = Unit.parse("km") / Unit.parse("s")
    assert str(speed) == "km s^-1" and str(speed * Unit.parse("s")) == "km" and str(speed / speed) == "1"
    assert str(speed**2) == "km^2 s^-2" and str(speed**0) == "1" and str(speed ** Fraction(1, 2)) == "km^1/2 s^-1/2"
    assert speed.is_convertible_to(Unit.parse("m/yr")) and not speed.is_convertible_to(Unit.parse("km"))
    for word in ("kmin", "khr", "kkg", "mMsun"):  # units that take no prefix
        with pytest.raises(UnitError):
            Unit.parse(word)
    with pytest.raises(UnitError, match="exponent"):
        speed**0.123456


# ---- series -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("compare", COMPARISONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("pair", PAIRS)
def test_series_and_exact_numbers_compare_like_their_values(compare, pair):
    a, b = pair
    x, y = taylor_variables([a, b], 2)
    assert bool(compare(x, y)) is compare(a, b) and bool(compare(x, b)) is compare(a, b)
    u, v = modular_variables([Fraction(a), Fraction(b)], 2, FIELD_PRIMES[0])
    assert bool(compare(u, v)) is compare(a, b) and bool(compare(u, b)) is compare(a, b)
    assert bool(compare(ExactNumber(a), b)) is compare(a, b)
    assert bool(compare(ExactNumber(a), Fraction(b))) is compare(a, b)


@pytest.mark.parametrize("value", [2.5, -2.5])
def test_absolute_values(value):
    (x,) = taylor_variables([value], 1)
    assert abs(x).coefficients.tolist() == [2.5, np.sign(value)]
    p = FIELD_PRIMES[0]
    (u,) = modular_variables([Fraction(value)], 1, p)
    assert abs(u).coefficients.tolist() == [residue(Fraction(5, 2), p), int(np.sign(value)) % p]
    for zero in (*taylor_variables([0.0], 1), *modular_variables([Fraction(0)], 1, p)):
        with pytest.raises(ValueError, match="analytic at zero"):
            abs(zero)


def test_operands_that_are_arrays_without_a_dimension():
    two = np.array(2.0)
    (x,) = taylor_variables([3.0], 1)
    assert (x + two).coefficients.tolist() == [5.0, 1.0] and (x * two).coefficients.tolist() == [6.0, 2.0]
    (u,) = modular_variables([Fraction(3)], 1, FIELD_PRIMES[0])
    assert (u + two).coefficients.tolist() == [5, 1] and (u * two).coefficients.tolist() == [6, 2]


def test_exact_numbers_stay_exact_and_refuse_words():
    x = ExactNumber("9/10")
    for result in (0.5 * x, x * 0.5, x / 2, x - Fraction(9, 20), np.int64(2) * x / 4, x * np.float64(0.5)):
        assert isinstance(result, ExactNumber) and result == Fraction(9, 20)
    for operation in (operator.add, operator.mul, operator.lt):
        with pytest.raises(TypeError):
            operation(x, "one half")


def test_refusals_say_which_function():
    (x,) = taylor_variables([2.0], 1)
    for name in ("arcsin", "arccos", "arctanh"):
        with pytest.raises(ValueError, match=name):
            getattr(x, name)()
    (zero,) = taylor_variables([0.0], 2)
    with pytest.raises(ValueError, match="not analytic"):  # the value of the root is finite, its derivatives are not
        zero.sqrt()
    exponents, coefficients = taylor_coefficients(lambda v: v[0] ** 3, [2.0], 3)
    assert dict(zip(exponents[:, 0].tolist(), coefficients.tolist(), strict=True)) == {0: 8.0, 1: 12.0, 2: 6.0, 3: 1.0}
