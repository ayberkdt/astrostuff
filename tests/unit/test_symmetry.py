"""The symmetry search and the symmetry algebra against results of analytical mechanics.

Oracles (none calls the code under test):

* the known numbers of Noether point symmetries: 5 for the free particle on a line, n (n + 3) / 2 + 3 for the free
  particle in n dimensions (12 for n = 3: the Galilei group and two conformal transformations), 4 for the Kepler
  problem, 3 for the 1/q^2 potential;
* the classification of scalar-field cosmologies printed on page 26 of [TsamparlisPaliathanasis2018];
* the Runge-Lenz vector written out by hand;
* Lie algebras known by their Killing form: so(3) is compact (all eigenvalues negative), sl(2, R) has the
  signature (2, 1); the central charge of translations and boosts is the mass, [Govaerts2008] Eq. (444).

Every symmetry that is found is also checked with ``noether.symmetry_defect``, which does not use polynomials.
"""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.mechanics import noether as nt
from kozmos.mechanics.lagrangian import integrate_lagrangian, jacobi_function
from kozmos.mechanics.symmetry import (
    SymmetryResolutionError,
    _null_space,
    generalized_symmetries,
    point_symmetries,
    symmetry_algebra,
    symmetry_boundary_term,
    symmetry_charge,
    symmetry_generator,
)

MASS = 1.7


def free(q, v, t):
    return 0.5 * MASS * np.sum(v * v)


def kepler(q, v, t):
    return 0.5 * np.sum(v * v) + 1.0 / np.sqrt(np.sum(q * q))


def kepler_polar(q, v, t):
    return 0.5 * (v[0] ** 2 + q[0] ** 2 * v[1] ** 2) + 1.0 / q[0]


def inverse_square(q, v, t):
    return 0.5 * MASS * v[0] ** 2 - 0.7 / q[0] ** 2


def uniform_force(q, v, t):
    return 0.5 * v[0] ** 2 - 0.6 * q[0]


def oscillator(q, v, t):
    return 0.5 * v[0] ** 2 - 0.5 * q[0] ** 2


def driven(q, v, t):
    return 0.5 * v[0] ** 2 - 0.5 * q[0] ** 2 - 0.3 * q[0] * np.cos(1.7 * t)


COUNTS = [
    (free, 1, 2, 5),
    (free, 2, 2, 8),
    (free, 3, 2, 12),
    (kepler, 2, 2, 2),
    (kepler, 3, 2, 4),
    (kepler_polar, 2, 2, 2),
    (inverse_square, 1, 2, 3),
    (uniform_force, 1, 2, 3),  # two of the five need t^3 and t^4
    (uniform_force, 1, 4, 5),
    (oscillator, 1, 3, 1),  # the other four contain sin t and cos t
    (driven, 1, 3, 0),
]


@pytest.mark.parametrize(("lagrangian", "n", "order", "expected"), COUNTS)
def test_number_of_symmetries_and_their_defects(lagrangian, n, order, expected):
    search = point_symmetries(lagrangian, n, order=order)
    assert len(search.symmetries) == expected
    assert search.separation > 1e8 and search.largest_defect < 1e-11
    assert np.sum(search.singular_values < 1e-10) == expected
    rng = np.random.default_rng(21)
    for symmetry in search.symmetries:
        for _ in range(3):
            q, v, a = rng.uniform(0.6, 1.4, n), rng.normal(size=n), rng.normal(size=n)
            t = float(rng.uniform(0.0, 2.0))
            defect = nt.symmetry_defect(
                lagrangian, q, v, t, symmetry_generator(symmetry), symmetry_boundary_term(lagrangian, symmetry), a
            )
            assert abs(defect) < 1e-9, str(symmetry)


def test_rounding_of_terms_that_cancel_is_not_a_kink():
    """At this point the terms of the condition cancel to 0.06, and their rounding looked like a jump of the slope. The same
    happened on Apple processors in ``test_number_of_symmetries_and_their_defects``."""
    projective = point_symmetries(free, 3).symmetries[11]
    assert str(projective).startswith("xi = t^2, eta_1 = t q1")
    q, v = [1.1513691721409272, 0.6579500680248467, 1.384845605845575], [1.03442, 1.64217, 0.04914]
    a = [-0.20419668212000805, -1.0959970457174089, 1.2232436651983958]
    for speed in (v, [1.034420799017549, 1.6421709791918642, 0.04913795013614401]):
        defect = nt.symmetry_defect(
            free,
            q,
            speed,
            0.9781803439308936,
            symmetry_generator(projective),
            symmetry_boundary_term(free, projective),
            a,
        )
        assert abs(defect) < 1e-12


def test_the_basis_is_readable():
    names = [str(s) for s in point_symmetries(free, 1).symmetries]
    assert names == ["eta_1 = 1", "xi = 1", "xi = 2 t, eta_1 = q1", "eta_1 = t, f = 1.7 q1",
                     "xi = t^2, eta_1 = t q1, f = 0.85 q1^2"]  # fmt: skip


def test_charges_are_conserved_and_are_the_known_ones():
    times = np.linspace(0.0, 9.0, 8)
    q, v = integrate_lagrangian(kepler, [1.0, 0.2, -0.1], [-0.1, 1.1, 0.3], times)
    symmetries = point_symmetries(kepler, 3).symmetries
    charges = np.array([[symmetry_charge(kepler, s, q[i], v[i], times[i]) for s in symmetries] for i in range(8)])
    assert np.max(np.ptp(charges, axis=0)) < 1e-8
    angular = np.cross(q[0], v[0])
    # xi = 1 (delta_s q = -v): I = -L xi + p.v = +energy; delta_s q = (q2, -q1, 0) = -(z x r): I = +L_z, and so on
    expected = {"xi = 1": jacobi_function(kepler, q[0], v[0]), "eta_1 = q2, eta_2 = -q1": angular[2],
                "eta_1 = q3, eta_3 = -q1": -angular[1], "eta_2 = q3, eta_3 = -q2": angular[0]}  # fmt: skip
    for s, value in zip(symmetries, charges[0], strict=True):
        assert value == pytest.approx(expected[str(s)], abs=1e-12)


# --------------------------------------------------------------------------------------
# scalar-field cosmology: the classification printed in the source
# --------------------------------------------------------------------------------------

REGION = [(1.5, 2.5), (0.2, 1.0)]  # x > |y|, [TsamparlisPaliathanasis2018] below Eq. (118)


def cosmology(potential):
    """Eq. (120)-(121) without the factor 3/8: L = (y'^2 - x'^2)/2 - (x^2 - y^2) V(theta), tanh theta = y / x."""

    def lagrangian(q, v, t):
        theta = 0.5 * np.log((q[0] + q[1]) / (q[0] - q[1]))
        return 0.5 * (v[1] ** 2 - v[0] ** 2) - (q[0] ** 2 - q[1] ** 2) * potential(theta)

    return lagrangian


def _table(symmetry):
    """Coefficients as a dictionary (part, exponents) -> value, part 0 for xi, 1.. for eta, -1 for f."""
    rows = {0: symmetry.xi, **{i + 1: r for i, r in enumerate(symmetry.eta)}, -1: symmetry.boundary}
    return {
        (part, tuple(int(k) for k in e)): float(c)
        for part, row in rows.items()
        for e, c in zip(symmetry.exponents, row, strict=True)
        if c != 0.0
    }


@pytest.mark.parametrize("potential", [lambda u: u**2, lambda u: np.exp(-(u**2)), lambda u: 1.0 / np.cosh(u)])
def test_generic_potential_has_only_the_time_translation(potential):
    search = point_symmetries(cosmology(potential), 2, order=3, q_range=REGION)
    assert [str(s) for s in search.symmetries] == ["xi = 1"]


def test_constant_potential_adds_the_boost_of_the_minisuperspace():
    search = point_symmetries(cosmology(lambda u: 0.4 + 0.0 * u), 2, q_range=REGION)
    # printed as x d_y - y d_x; the isometry of diag(-1, 1), and what the condition gives, is y d_x + x d_y
    assert [str(s) for s in search.symmetries] == ["xi = 1", "eta_1 = q2, eta_2 = q1"]


@pytest.mark.parametrize("d", [0.7, 1.0, 1.9, 2.1, 3.0, -1.0])
def test_exponential_potential_adds_the_scaling_of_the_source(d):
    search = point_symmetries(cosmology(lambda u: np.exp(-d * u)), 2, order=3, q_range=REGION)
    assert len(search.symmetries) == 2
    scaling = _table(search.symmetries[1])
    # Eq. (122): X = 2 t d_t + (x + (4/d) y) d_x + (y + (4/d) x) d_y
    factor = 2.0 / scaling[0, (1, 0, 0)]
    printed = {(0, (1, 0, 0)): 2.0, (1, (0, 1, 0)): 1.0, (1, (0, 0, 1)): 4.0 / d, (2, (0, 0, 1)): 1.0,
               (2, (0, 1, 0)): 4.0 / d}  # fmt: skip
    assert scaling.keys() == printed.keys()
    for key, value in printed.items():
        assert factor * scaling[key] == pytest.approx(value, rel=1e-9)


def test_the_special_slope_has_six_symmetries_of_which_the_source_lists_three():
    """d = 2, i.e. V ~ exp(-sqrt(3/2) kappa phi): the potential of Rubano and Scudellaro, solvable in closed form."""
    lagrangian = cosmology(lambda u: np.exp(-2.0 * u))
    search = point_symmetries(lagrangian, 2, order=3, q_range=REGION)
    assert len(search.symmetries) == 6
    # Eq. (123): d_x + d_y is among them
    vectors = np.array([np.concatenate([s.xi, s.eta.ravel(), s.boundary]) for s in search.symmetries])
    constant = int(np.flatnonzero(np.sum(search.symmetries[0].exponents, axis=1) == 0)[0])
    m = search.symmetries[0].exponents.shape[0]
    target = np.zeros(vectors.shape[1])
    target[m + constant] = target[2 * m + constant] = 1.0
    fit = np.linalg.lstsq(vectors.T, target, rcond=None)[0]
    assert np.max(np.abs(vectors.T @ fit - target)) < 1e-10
    # a higher order finds no more
    assert len(point_symmetries(lagrangian, 2, order=4, q_range=REGION).symmetries) == 6
    algebra = symmetry_algebra(lagrangian, search.symmetries, q_range=REGION)
    assert algebra.closed and algebra.signature == (1, 0, 5)


# --------------------------------------------------------------------------------------
# hidden symmetry
# --------------------------------------------------------------------------------------


def _bilinear_generators():
    generators = []
    for i in range(2):
        for j in range(2):
            for k in range(2):

                def g(q, v, t, i=i, j=j, k=k):
                    out = [0.0 * q[0], 0.0 * q[0]]
                    out[i] = q[j] * v[k]
                    return np.array(out)

                generators.append(g)
    return generators


def _boundary_terms():
    terms = []
    for i in range(2):
        terms.append(lambda q, v, t, i=i: q[i] / np.sqrt(np.sum(q * q)))
        for j, k in ((0, 0), (0, 1), (1, 1)):
            terms.append(lambda q, v, t, i=i, j=j, k=k: q[i] * v[j] * v[k])
    return terms


def test_the_runge_lenz_vector_is_found():
    search = generalized_symmetries(kepler, _bilinear_generators(), _boundary_terms(), 2)
    assert len(search.generators) == 2 and search.separation > 1e8
    times = np.linspace(0.0, 12.0, 7)
    q, v = integrate_lagrangian(kepler, [1.0, 0.1], [-0.2, 1.2], times)
    charges = np.array(
        [
            [
                nt.noether_charge(kepler, q[i], v[i], times[i], g, b)
                for g, b in zip(search.generators, search.boundary_terms, strict=True)
            ]
            for i in range(7)
        ]
    )
    assert np.max(np.ptp(charges, axis=0)) < 1e-9
    # A = v x (r x v) - r / |r|, written out for the plane
    angular = q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]
    radius = np.hypot(q[:, 0], q[:, 1])
    vector = np.stack([v[:, 1] * angular - q[:, 0] / radius, -v[:, 0] * angular - q[:, 1] / radius], axis=1)
    transform = np.linalg.lstsq(charges[:1], vector[:1], rcond=None)[0]
    assert np.max(np.abs(charges @ transform - vector)) < 1e-9
    assert np.allclose(np.sort(np.abs(charges[0])), np.sort(np.abs(vector[0])), atol=1e-10)


def test_the_hidden_symmetry_belongs_to_the_inverse_square_force_only():
    def other(q, v, t):
        return 0.5 * np.sum(v * v) + np.sum(q * q) ** -0.55

    assert generalized_symmetries(other, _bilinear_generators(), _boundary_terms(), 2).generators == ()


# --------------------------------------------------------------------------------------
# algebras
# --------------------------------------------------------------------------------------


def _jacobi(structure):
    nested = np.einsum("abd,dce->abce", structure, structure)
    return nested + np.einsum("bcae->abce", nested) + np.einsum("cabe->abce", nested)


@pytest.mark.parametrize(
    ("lagrangian", "n", "signature", "derived"),
    [
        (kepler, 3, (0, 3, 1), 3),  # so(3) and the time translation
        (inverse_square, 1, (2, 1, 0), 3),  # sl(2, R)
        (free, 1, (2, 1, 2), 5),  # sl(2, R) acting on translations and boosts
        (free, 3, (2, 4, 6), 12),  # sl(2, R) + so(3) acting on three translations and three boosts
    ],
)
def test_algebras_are_recognised_by_the_killing_form(lagrangian, n, signature, derived):
    algebra = symmetry_algebra(lagrangian, point_symmetries(lagrangian, n).symmetries)
    assert algebra.closed and algebra.closure_defect < 1e-9
    assert algebra.signature == signature
    assert algebra.derived_dimension == derived
    assert np.max(np.abs(_jacobi(algebra.structure))) < 1e-10
    assert np.max(np.abs(algebra.structure + np.swapaxes(algebra.structure, 0, 1))) == 0.0


def test_the_mass_is_the_central_charge_of_translations_and_boosts():
    symmetries = point_symmetries(free, 3).symmetries
    algebra = symmetry_algebra(free, symmetries)
    names = [str(s) for s in symmetries]
    assert algebra.central_spread < 1e-8
    for i in range(1, 4):
        a, b = names.index(f"eta_{i} = 1"), names.index(f"eta_{i} = t, f = 1.7 q{i}")
        assert algebra.central[a, b] == pytest.approx(MASS, abs=1e-8)  # [Govaerts2008] Eq. (444): {p, gamma} = m
        assert algebra.central[b, a] == pytest.approx(-MASS, abs=1e-8)
        algebra.central[a, b] = algebra.central[b, a] = 0.0
    assert np.max(np.abs(algebra.central)) == 0.0  # nothing else


def test_an_incomplete_set_is_reported_as_not_closed():
    rotations = [s for s in point_symmetries(kepler, 3).symmetries if not np.any(s.xi)]
    assert len(rotations) == 3
    algebra = symmetry_algebra(kepler, rotations[:2])
    assert not algebra.closed and algebra.closure_defect > 0.1


# --------------------------------------------------------------------------------------
# resolution
# --------------------------------------------------------------------------------------


def test_a_slightly_broken_symmetry_is_not_reported():
    def ripple(amplitude):
        return lambda q, v, t: 0.5 * v[0] ** 2 + amplitude * np.sin(3.0 * q[0])

    assert len(point_symmetries(ripple(0.0), 1).symmetries) == 5
    for amplitude in (1e-2, 1e-5, 1e-8):
        search = point_symmetries(ripple(amplitude), 1)
        assert [str(s) for s in search.symmetries] == ["xi = 1"]
        # three of the four broken ones show as singular values of the size of the breaking; the fourth, the plain
        # translation, is a single column of the matrix, which is scaled to unit length
        assert np.sum(search.singular_values < amplitude) == 4
    with pytest.raises(SymmetryResolutionError):
        point_symmetries(ripple(1e-9), 1)  # at the limit of the precision: refused, not guessed


def test_an_almost_symmetric_neighbour_does_not_spoil_the_exact_symmetries():
    """Next to the special slope four symmetries are broken by 1e-9 to 1e-7; the two exact ones are still found."""
    for offset in (1e-5, -1e-5, 1e-4):
        search = point_symmetries(cosmology(lambda u, d=2.0 + offset: np.exp(-d * u)), 2, order=3, q_range=REGION)
        assert len(search.symmetries) == 2 and search.largest_defect < 1e-8


def test_undecided_singular_values_are_refused():
    rng = np.random.default_rng(22)
    left, right = np.linalg.qr(rng.normal(size=(12, 4)))[0], np.linalg.qr(rng.normal(size=(4, 4)))[0]
    with pytest.raises(SymmetryResolutionError):
        _null_space(left @ np.diag([1.0, 0.5, 3e-10, 1e-11]) @ right, 1e-10)
    vectors, _, _, separation = _null_space(left @ np.diag([1.0, 0.5, 1e-3, 0.0]) @ right, 1e-10)
    assert vectors.shape == (1, 4) and separation > 1e9


def test_other_units_and_the_finite_method_give_the_same_count():
    for scale in (1e2, 1e3, 1e6):  # Kepler's third law: v ~ r^-1/2, t ~ r^3/2
        wide = point_symmetries(
            kepler,
            3,
            q_range=(scale, 3.0 * scale),
            v_range=(-(scale**-0.5), scale**-0.5),
            t_range=(scale**1.5, 3.0 * scale**1.5),
        )
        assert [str(s) for s in wide.symmetries] == [str(s) for s in point_symmetries(kepler, 3).symmetries]

    def not_analytic(q, v, t):
        return 0.5 * np.dot(np.abs(v), np.abs(v)) + 1.0 / np.linalg.norm(q)

    with pytest.raises(ValueError):
        point_symmetries(not_analytic, 2)
    assert len(point_symmetries(not_analytic, 2, method="finite").symmetries) == 2


def test_invalid_input():
    with pytest.raises(ValueError):
        point_symmetries(free, 0)
    with pytest.raises(ValueError):
        point_symmetries(free, 1, samples=3)
    with pytest.raises(ValueError):
        point_symmetries(free, 1, q_range=(1.0, 1.0))
    with pytest.raises(ValueError):
        generalized_symmetries(free, [], [], 1)
    with pytest.raises(ValueError):
        symmetry_algebra(free, [])
