"""kozmos.mechanics.integrability against the classified integrable potentials and the search in floating point."""

from fractions import Fraction as F
from functools import partial

import numpy as np
import pytest

from kozmos.core.finite_field import ExactNumber, IrrationalValueError
from kozmos.galaxies import kuzmin_kutuzov_potential, logarithmic_potential, miyamoto_nagai_potential
from kozmos.mechanics import (
    axisymmetric_integral_bound,
    axisymmetric_integrals,
    polynomial_integral_bound,
    polynomial_integrals,
    two_centre_potential,
    vinti_potential,
    zonal_potential,
)

PLACE = [F(2, 3), F(5, 7)]


def _cubic(beta, w1=1, w2=1, gamma=0):
    """[Conte2005] Eq. (4) with alpha = 1."""
    return lambda q: (
        (w1 * q[0] ** 2 + w2 * q[1] ** 2) / 2 + q[0] * q[1] ** 2 - F(beta) * q[0] ** 3 / 3 + F(gamma, 2) / q[1] ** 2
    )


def _quartic(a, b, c, w1=1, w2=1, alpha=0, beta=0, gamma=0):
    """[Conte2005] Eq. (8)."""
    return lambda q: (
        (w1 * q[0] ** 2 + w2 * q[1] ** 2) / 2
        + c * q[0] ** 4
        + b * q[0] ** 2 * q[1] ** 2
        + a * q[1] ** 4
        + (F(alpha) / q[0] ** 2 + F(beta) / q[1] ** 2) / 2
        - gamma * q[0]
    )


@pytest.mark.parametrize(
    ("potential", "degree"),
    [
        (_cubic(-1, 3, 3, 2), 4),  # Eq. (5)
        (_cubic(-6, 3, 5, 2), 2),  # Eq. (6)
        (_cubic(-16, 16, 1, 2), 4),  # Eq. (7)
        (_quartic(1, 2, 1, 3, 5, 1, 2), 2),  # Eq. (9), four cases
        (_quartic(1, 6, 1, 3, 3, 1, 2), 4),
        (_quartic(1, 6, 8, 4, 1, 0, 2, 3), 4),
        (_quartic(1, 12, 16, 4, 1, 1, 2), 4),
    ],
)
def test_the_seven_integrable_cases_keep_one_further_integral(potential, degree):
    """[Conte2005] page 3: the second constant is quadratic or quartic in the momenta."""
    assert polynomial_integral_bound(potential, PLACE, degree).undecided == 1
    if degree == 4:
        assert polynomial_integral_bound(potential, PLACE, 2).excluded


@pytest.mark.parametrize(
    "potential",
    [
        _cubic(-1, 3, 4, 2),  # frequencies that differ
        _cubic(-16, 15, 1, 2),
        _quartic(1, 6, 1, 3, 4, 1, 2),
        _quartic(1, 6, 8, 4, 1, 1, 2, 3),  # alpha must vanish
        _quartic(1, 12, 16, 4, 1, 1, 2, 1),  # gamma must vanish
    ],
)
def test_a_wrong_parameter_destroys_the_integral(potential):
    assert polynomial_integral_bound(potential, PLACE, 4).excluded


def test_scan_of_the_cubic_family_finds_its_integrable_members():
    """alpha = 1, equal frequencies 1 or the ratio 16: of 48 potentials only the published ratios survive."""
    left = {
        (beta, w1)
        for beta in range(-20, 4)
        for w1 in (1, 16)
        if not polynomial_integral_bound(_cubic(beta, w1, 1), PLACE, 4).excluded
    }
    assert left == {(-1, 1), (-6, 1), (-6, 16), (-16, 16)}


def test_the_original_henon_heiles_system_has_no_polynomial_integral_up_to_degree_10():
    potential = _cubic(1)  # x^2 y - y^3 / 3 with the names exchanged
    for degree in (2, 4, 7, 10):
        found = polynomial_integral_bound(potential, PLACE, degree)
        assert found.excluded
        assert found.known == degree // 2 + 1  # 1, H, H^2, ...


def test_kepler_and_oscillator_agree_with_the_search_in_floating_point():
    kepler = polynomial_integral_bound(lambda q: -1 / np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2), [1, 2, 2], 2)
    rough = polynomial_integrals(lambda q: -1.0 / np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2), [1.0, 2.0, 2.0], 2)
    assert kepler.bound == rough.dimension == 14
    oscillator = polynomial_integral_bound(lambda q: q[0] ** 2 + q[1] ** 2 + q[2] ** 2, [1, 2, 2], 2)
    assert oscillator.bound == 16  # 1, L_i, the 6 p_i p_j + 2 q_i q_j, L_i L_j
    assert kepler.search.rational


def test_magnetic_fields_are_allowed():
    """A uniform field: the guiding centre (2 linear integrals), and the momentum along the field."""
    found = polynomial_integral_bound(
        lambda q: 0 * q[0], [1, 2, 3], 1, vector_potential=lambda q: np.array([-q[1], q[0], 0 * q[0]], dtype=object)
    )
    assert found.bound == 1 + 4  # 1; p_z, two components of the guiding centre, the canonical angular momentum


@pytest.mark.parametrize(
    ("potential", "place", "third"),
    [
        (partial(miyamoto_nagai_potential, gm=1, a=7, b=3), (5, 4), 0),
        (partial(logarithmic_potential, v=1, d=0.5, q=0.75), (3, 2), 0),
        (partial(zonal_potential, gm=1, reference_radius=1, coefficients={2: 0.125}), (3, 4), 0),
        (partial(kuzmin_kutuzov_potential, gm=1, a=2, c=1), (3, 2), 1),
        (partial(two_centre_potential, gm_1=1, gm_2=2, half_distance=1), (3, 2), 1),
        (partial(vinti_potential, gm=1, focal_radius=1), (3, 2), 1),
    ],
)
def test_third_integrals_of_axisymmetric_potentials(potential, place, third):
    exact = axisymmetric_integral_bound(potential, *place)
    rough = axisymmetric_integrals(potential, float(place[0]), float(place[1]))
    assert (exact.known, exact.undecided) == (4, third)
    assert rough.dimension == exact.bound
    assert rough.irreducible == third


def test_the_disc_of_miyamoto_and_nagai_has_no_third_integral_up_to_degree_10():
    potential = partial(miyamoto_nagai_potential, gm=1, a=7, b=3)  # sqrt(z^2 + b^2) = 5, sqrt(R^2 + 12^2) = 13
    found = axisymmetric_integral_bound(potential, 5, 4, 10)
    assert found.excluded
    assert found.search.rational
    # the limits have more: a sphere (a = 0) has L^2; an infinitely thin disc (b = 0) attracts what is above it like a point
    # mass below it, with L^2 and the axial component of the eccentricity vector about that point
    assert axisymmetric_integral_bound(partial(miyamoto_nagai_potential, gm=1, a=0, b=3), 12, 4).undecided == 1
    assert axisymmetric_integral_bound(partial(miyamoto_nagai_potential, gm=1, a=8, b=0), 5, 4).undecided == 2


def test_decimal_parameters_and_failures():
    decimal = partial(logarithmic_potential, v=1, d=ExactNumber("0.3"), q=ExactNumber("0.9"))
    assert axisymmetric_integral_bound(decimal, 3, 2, 4).excluded
    with pytest.raises(ValueError, match="ExactNumber"):
        axisymmetric_integral_bound(partial(logarithmic_potential, v=1, d=0.3, q=0.9), 3, 2)
    with pytest.raises(IrrationalValueError, match="singular"):
        polynomial_integral_bound(lambda q: q[0], [1, 1], 1, kinetic_metric=lambda q: np.zeros((2, 2), dtype=object))
