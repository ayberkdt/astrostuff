"""kozmos.relativity.killing_exact against the published theorems on Killing tensors and the search in floating point."""

from fractions import Fraction as F
from functools import partial

import numpy as np
import pytest

from kozmos.core.finite_field import FIELD_PRIMES, ExactNumber, IrrationalValueError, RationalAngle
from kozmos.relativity import (
    johannsen_psaltis_metric,
    kerr_metric,
    killing_tensors,
    schwarzschild_metric,
    tomimatsu_sato_metric,
    zipoy_voorhees_metric,
)
from kozmos.relativity.killing_exact import (
    _congruence,
    conformal_killing_tensor_bound,
    independent_products,
    killing_tensor_bound,
    maximal_killing_tensors,
)

KERR = partial(kerr_metric, mass_geometric_m=1, spin_a_m=ExactNumber("9/10"))
OUTSIDE = [0, 3, RationalAngle(F(1, 2)), 0]  # (t, r, theta, phi)
PROLATE = [0, F(1, 2), 2, 0]  # the point used in both papers


def test_the_tables_of_kruglikov_and_matveev_are_reproduced_number_by_number():
    """[KruglikovMatveev2012] page 5: dim(u) - rk(A) after 0, 1, 2, ... prolongations, valence 6."""
    found = killing_tensor_bound(zipoy_voorhees_metric, PROLATE, 6, ignorable=(0, 3))
    parts = {label: sequence for label, sequence, _ in found.classes}
    even = [s for label, s in parts.items() if label[-1] == 0]  # label of the joint parity of p_t and p_phi
    odd = [s for label, s in parts.items() if label[-1] == 1]
    assert (len(even), len(odd)) == (2, 2)
    assert [sum(s[n + 1] for s in odd) for n in range(6)] == [60, 60, 40, 10, 2, 0]
    differences = [sum(s[min(n + 1, len(s) - 1)] for s in even) - 16 for n in range(7)]
    assert differences == [56, 68, 64, 44, 20, 1, 0]
    assert found.known == found.bound == 16
    assert found.excluded


@pytest.mark.parametrize("valence", [1, 2, 3, 4, 5, 9, 10, 11])
def test_theorem_2_of_vollmer_zipoy_voorhees_has_nothing_up_to_valence_11(valence):
    found = killing_tensor_bound(zipoy_voorhees_metric, PROLATE, valence, ignorable=(0, 3))
    assert found.excluded
    assert found.undecided == 0
    assert found.bound == independent_products((2, 1, 1), valence)


@pytest.mark.parametrize("valence", [2, 4, 7, 8])
def test_theorem_1_of_vollmer_tomimatsu_sato_has_nothing_up_to_valence_7(valence):
    """delta = 2, kappa = 2, p = 3/5, q = 4/5. The source ends at 7; 8 is new here."""
    metric = partial(tomimatsu_sato_metric, p=ExactNumber("3/5"), q=ExactNumber("4/5"))
    found = killing_tensor_bound(metric, PROLATE, valence, ignorable=(0, 3))
    assert found.excluded
    assert found.bound == {2: 4, 4: 9, 7: 20, 8: 25}[valence]


def test_kerr_has_the_carter_constant_and_nothing_else():
    """[Vollmer2016] page 11: 2, 5, 8, 14 Killing tensors of valence 1 to 4 for Kerr."""
    for valence, expected in ((1, 2), (2, 5), (3, 8), (4, 14)):
        found = killing_tensor_bound(KERR, OUTSIDE, valence, ignorable=(0, 3))
        assert found.bound == expected == independent_products((2, 2, 1, 1), valence)
        assert found.excluded == (valence == 1)
        assert found.rational


def test_the_sequence_for_all_killing_tensors_is_the_one_found_in_floating_point():
    """[KruglikovSteneker2022] table 1, and killing_tensors at another point."""
    exact = killing_tensor_bound(KERR, OUTSIDE)
    rough = killing_tensors(partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.9), [0.0, 4.1, 1.1, 0.3])
    assert exact.sequence[1:7] == rough.sequence == (30, 50, 50, 10, 5, 5)  # that search does not report order 0
    assert exact.bound == rough.dimension == 5
    schwarzschild = killing_tensor_bound(partial(schwarzschild_metric, mass_geometric_m=1), OUTSIDE)
    assert (schwarzschild.bound, schwarzschild.known) == (11, 1)  # [Houri2017] table 1


@pytest.mark.parametrize(("n", "valence"), [(2, 1), (2, 2), (2, 5), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2)])
def test_constant_curvature_reaches_the_maximum(n, valence):
    def sphere(x):
        conformal = 4 / (1 + sum(c * c for c in x)) ** 2
        return np.array([[conformal if i == j else 0 for j in range(n)] for i in range(n)], dtype=object)

    point = [F(1, 2), F(1, 3), F(2, 5), F(3, 7)][:n]
    expected = maximal_killing_tensors(n, valence)
    assert killing_tensor_bound(sphere, point, valence).bound == expected
    assert killing_tensor_bound(lambda x: np.eye(n, dtype=object), point, valence).bound == expected


def test_a_black_hole_without_carter_constant():
    """Johannsen-Psaltis: excluded to valence 6 for epsilon_3 = 1/4; the count in floating point says the same for 2."""
    metric = partial(johannsen_psaltis_metric, mass_geometric_m=1, spin_a_m=0.5, epsilon_3=0.25)
    for valence in (2, 3, 6):
        assert killing_tensor_bound(metric, OUTSIDE, valence, ignorable=(0, 3)).excluded


def test_every_prime_gives_the_same_bound():
    counts = {killing_tensor_bound(KERR, OUTSIDE, prime=p).sequence for p in FIELD_PRIMES[:4]}
    assert len(counts) == 1


def test_products_are_counted():
    assert independent_products((2, 1, 1), 7) == 20  # [Vollmer2016] page 9
    assert independent_products((2, 1, 1), 11) == 42  # page 12
    assert independent_products((), 0) == 1
    assert independent_products((2,), 3) == 0
    assert maximal_killing_tensors(4, 1) == 10
    assert maximal_killing_tensors(4, 2) == 50
    for bad in ((1, 1), (3, 0)):
        with pytest.raises(ValueError):
            maximal_killing_tensors(*bad)
    with pytest.raises(ValueError):
        independent_products((0,), 2)


def test_congruence_diagonalizes_every_regular_symmetric_matrix():
    p = FIELD_PRIMES[0]
    for a in ([[0, 1], [1, 0]], [[0, 1, 0], [1, 0, 0], [0, 0, 5]], [[2, 3, 1], [3, 0, 4], [1, 4, 7]], [[0, 2], [2, 3]]):
        matrix = np.array(a, dtype=np.int64)
        n, diagonal = _congruence(matrix, p)
        assert np.array_equal(n @ matrix % p @ n.T % p, np.diag(diagonal))
        assert np.all(diagonal)
    with pytest.raises(IrrationalValueError, match="singular"):
        _congruence(np.array([[0, 0], [0, 1]], dtype=np.int64), p)


def test_wrong_input_is_reported():
    with pytest.raises(ValueError, match="ignorable"):
        killing_tensor_bound(KERR, OUTSIDE, ignorable=(1,))
    with pytest.raises(ValueError, match="different coordinates"):
        killing_tensor_bound(KERR, OUTSIDE, ignorable=(0, 0))
    with pytest.raises(ValueError, match="valence"):
        killing_tensor_bound(KERR, OUTSIDE, 0)
    with pytest.raises(ValueError, match="max_order"):
        killing_tensor_bound(KERR, OUTSIDE, 3, max_order=2)
    with pytest.raises(ValueError, match="ExactNumber"):
        killing_tensor_bound(partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.9), OUTSIDE)
    with pytest.raises(ValueError, match="ExactNumber"):
        killing_tensor_bound(KERR, [0, 3.1, RationalAngle(1), 0])
    with pytest.raises(ValueError, match="symmetric"):
        killing_tensor_bound(lambda x: np.array([[1, x[0]], [0, 1]], dtype=object), [1, 1])
    with pytest.raises(ValueError, match="n x n"):
        killing_tensor_bound(lambda x: np.eye(3, dtype=object), [1, 1])
    with pytest.raises(IrrationalValueError, match="singular"):
        killing_tensor_bound(lambda x: np.array([[1, 1], [1, 1]], dtype=object), [1, 1])


def test_the_order_can_be_limited():
    short = killing_tensor_bound(KERR, OUTSIDE, 2, max_order=3)
    assert short.sequence == (10, 30, 50, 50)  # still an upper bound, only a weak one
    assert short.bound == 50


# ---------------------------------------------------------------------- light


def test_what_light_conserves_in_flat_space():
    """Quantities that commute with the energy: products of E, P and L, less the relations E^2 = P^2 and P . L = 0.

    7 of the first degree; 28 - 2 of the second; 84 - 2 * 7 of the third.
    """

    def flat(x):
        return np.diag([-1, 1, 1, 1]).astype(object) + 0 * x[1]

    for valence, expected in ((1, 7), (2, 26), (3, 70)):
        found = conformal_killing_tensor_bound(flat, [0, 1, 2, 3], valence, ignorable=(0,))
        assert found.light and found.bound == expected


def _accelerating(x, spin, acceleration):
    """[KubiznakKrtous2007] Eq. (8)-(10) with M = 1, no charges and p = a cos(theta); (tau, r, theta, sigma)."""
    r, p = x[1], spin * np.cos(x[2])
    q = -((spin * acceleration) ** 2) * r**4 + r**2 - 2 * r + spin**2
    big_p = -((spin * acceleration) ** 2) * p**4 + 2 * acceleration * p**3 - p**2 + spin**2
    s, o, zero = r**2 + p**2, 1 / (1 - acceleration * p * r) ** 2, 0 * r
    return np.array(
        [
            [o * (big_p - q) / s, zero, zero, o * (q * p**2 + big_p * r**2) / s],
            [zero, o * s / q, zero, zero],
            [zero, zero, o * s / big_p * (spin * np.sin(x[2])) ** 2, zero],
            [o * (q * p**2 + big_p * r**2) / s, zero, zero, o * (big_p * r**4 - q * p**4) / s],
        ],
        dtype=object,
    )


def test_an_accelerated_black_hole_keeps_carters_constant_for_light_alone():
    """[KubiznakKrtous2007] Eq. (17): a conformal Killing tensor. For matter it is gone: a proof up to valence 6."""
    metric = partial(_accelerating, spin=ExactNumber("1/2"), acceleration=ExactNumber("1/10"))
    place = [0, 4, RationalAngle(F(1, 2)), 0]
    for valence in (2, 3, 4, 6):
        light = conformal_killing_tensor_bound(metric, place, valence, ignorable=(0, 3))
        assert light.known == valence + 1
        assert light.bound == independent_products((1, 1, 2), valence)
        assert killing_tensor_bound(metric, place, valence, ignorable=(0, 3)).excluded


def test_a_factor_of_the_metric_does_not_matter_for_light():
    kerr = partial(kerr_metric, mass_geometric_m=1, spin_a_m=ExactNumber("9/10"))
    place = [0, 3, RationalAngle(F(1, 2)), 0]

    def other(x):
        return (1 + x[1] / 7 + np.cos(x[2]) / 3) ** 2 * kerr(x)

    for valence in (1, 2, 3):
        first = conformal_killing_tensor_bound(kerr, place, valence, ignorable=(0, 3))
        second = conformal_killing_tensor_bound(other, place, valence, ignorable=(0, 3))
        assert first.sequence == second.sequence
        assert first.bound == independent_products((1, 1, 2), valence)
    assert killing_tensor_bound(kerr, place, 2, ignorable=(0, 3)).undecided == 1
    assert killing_tensor_bound(other, place, 2, ignorable=(0, 3)).excluded


@pytest.mark.parametrize("valence", [2, 3, 4, 5, 6])
def test_light_around_deformed_black_holes_conserves_nothing_else(valence):
    place = [0, 4, RationalAngle(F(1, 2)), 0]
    deformed = partial(johannsen_psaltis_metric, mass_geometric_m=1, spin_a_m=ExactNumber("1/2"), epsilon_3=0.25)
    assert conformal_killing_tensor_bound(deformed, place, valence, ignorable=(0, 3)).excluded
    assert conformal_killing_tensor_bound(zipoy_voorhees_metric, [0, F(1, 2), 2, 0], valence, ignorable=(0, 3)).excluded


def test_the_search_for_light_needs_a_cyclic_coordinate():
    with pytest.raises(ValueError, match="cyclic"):
        conformal_killing_tensor_bound(zipoy_voorhees_metric, [0, F(1, 2), 2, 0], 2, ignorable=())
