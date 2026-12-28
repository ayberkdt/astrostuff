"""Killing vectors and Killing tensors of a metric: published counts, a printed tensor, conservation along geodesics."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

from kozmos.relativity.geodesics import integrate_geodesic, killing_equation_defect, normalize_tangent
from kozmos.relativity.killing import KillingResolutionError, killing_tensors, killing_vectors
from kozmos.relativity.metrics import (
    flrw_metric,
    kerr_eddington_finkelstein_metric,
    kerr_metric,
    kottler_metric,
    minkowski_metric,
    reissner_nordstrom_metric,
    schwarzschild_metric,
)

POINT = np.array([0.3, 5.0, 1.1, 0.4])
SPIN = 0.7
SCHWARZSCHILD = partial(schwarzschild_metric, mass_geometric_m=1.0)
KERR = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=SPIN)
DE_SITTER = partial(kottler_metric, mass_geometric_m=0.0, cosmological_constant=0.01)


def _largest_number(n, d):
    """[Houri2017] Eq. (5)."""
    return math.comb(n + d, d + 1) * math.comb(n + d - 1, d) // n


# [Houri2017] Table 1; the numbers do not depend on the parameters
TABLE_1 = {
    "flat": (minkowski_metric, 10, 50, 50),
    "de Sitter": (DE_SITTER, 10, 50, 50),
    "Schwarzschild": (SCHWARZSCHILD, 4, 11, 11),
    "Reissner-Nordstrom": (partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=0.5), 4, 11, 11),
    "Kerr": (KERR, 2, 5, 4),
}


@pytest.mark.parametrize("name", TABLE_1)
def test_the_numbers_of_killing_vectors_and_tensors_are_the_published_ones(name):
    metric, vectors, tensors, reducible = TABLE_1[name]
    first, second = killing_vectors(metric, POINT), killing_tensors(metric, POINT)
    assert (first.dimension, first.irreducible) == (vectors, vectors)
    assert (second.dimension, second.reducible) == (tensors, reducible)
    # no doubt about the ranks: conditions stand far above the rounding errors, which are small
    assert min(first.separation, second.separation) > 1e9 and max(first.resolution, second.resolution) < 1e-12
    assert second.product_defect < 1e-12


def test_the_carter_constant_is_the_only_hidden_symmetry_of_a_rotating_black_hole_in_two_charts():
    ingoing = partial(kerr_eddington_finkelstein_metric, mass_geometric_m=1.0, spin_a_m=SPIN)
    for metric in (KERR, ingoing):
        found = killing_tensors(metric, POINT)
        assert (found.dimension, found.irreducible) == (5, 1)


def test_constant_curvature_reaches_the_largest_possible_number():
    def sphere(x):
        return np.array([[1.0 + 0.0 * x[0], 0.0], [0.0, np.sin(x[0]) ** 2]])

    def hyperbolic(x):
        out = np.zeros((3, 3), dtype=np.result_type(x, float))
        out[0, 0] = out[1, 1] = out[2, 2] = 1.0 / x[2] ** 2
        return out

    for d, expected in ((1, 3), (2, 6), (3, 10), (4, 15)):
        assert killing_tensors(sphere, [0.9, 0.2], d).dimension == expected == _largest_number(2, d)
    for d in (1, 2, 3):
        found = killing_tensors(hyperbolic, [0.4, -0.2, 1.3], d)
        assert found.dimension == _largest_number(3, d)
        if d == 2:
            assert found.irreducible == 0
    assert (_largest_number(4, 1), _largest_number(4, 2)) == (10, 50)


def test_a_metric_written_as_a_factor_times_a_matrix():
    """The sphere in stereographic coordinates, 4 / (1 + x^2 + y^2 + z^2)^2 times the unit matrix."""
    metric = lambda x: 4.0 / (1.0 + np.sum(x**2)) ** 2 * np.eye(3)  # noqa: E731
    assert killing_vectors(metric, [0.3, -0.2, 0.5]).dimension == 6
    assert killing_tensors(metric, [0.3, -0.2, 0.5]).dimension == _largest_number(3, 2)


def test_an_expanding_universe_keeps_six_symmetries():
    metric = partial(flrw_metric, scale_factor=lambda t: t ** (2.0 / 3.0), spatial_curvature=0.0)
    assert killing_vectors(metric, [1.3, 0.8, 1.1, 0.4]).dimension == 6


@pytest.mark.parametrize(("n", "highest"), [(2, 4), (3, 3), (4, 2)])
def test_a_metric_without_any_symmetry_has_only_its_own_powers(n, highest):
    """Random quadratic and cubic terms leave no Killing vector; of even valence there is one tensor, a power of g."""
    rng = np.random.default_rng(n)
    linear, quadratic = rng.normal(size=(2, n, n, n)) * 0.3
    cubic = rng.normal(size=(n, n, n)) * 0.3
    signs = np.diag([-1.0] + [1.0] * (n - 1))

    def metric(x):
        waves = linear @ np.sin(x) + quadratic @ x**2 + cubic @ (x**2 * np.cos(x))
        return signs + 0.1 * (waves + waves.T)

    for d in range(1, highest + 1):
        found = killing_tensors(metric, rng.normal(size=n) * 0.2, d)
        assert (found.dimension, found.irreducible) == ((0, 0) if d % 2 else (1, 0))


def test_a_product_of_spheres_has_the_symmetries_of_both():
    def metric(x):
        out = np.zeros((4, 4), dtype=np.result_type(x, float))
        out[0, 0], out[1, 1] = 1.0, np.sin(x[0]) ** 2
        out[2, 2], out[3, 3] = 2.0, 2.0 * np.sin(x[2]) ** 2
        return out

    point = [0.9, 0.2, 1.2, 0.4]
    assert killing_vectors(metric, point).dimension == 6
    # quadratic: 6 + 6 of the two spheres (their metrics among them) and 3 x 3 mixed products, all reducible
    found = killing_tensors(metric, point)
    assert (found.dimension, found.irreducible) == (21, 0)


def _plane_wave(profile):
    """[KruglikovSteneker2022] Eq. (3.1), coordinates (x1, x2, x3, x4)."""

    def metric(x):
        out = np.zeros((4, 4), dtype=np.result_type(x, float))
        out[0, 0] = out[1, 1] = -1.0
        out[2, 3] = out[3, 2] = 1.0
        out[2, 2] = profile(x[2]) * (x[0] ** 2 + x[1] ** 2)
        return out

    return metric


WAVE_POINT = [0.7, -0.4, 1.3, 0.2]
# [KruglikovSteneker2022] Table 1: delta_k of the linear and the quadratic case, with the last two entries equal; and the
# number of irreducible quadratic tensors
WAVES = {
    "1": (lambda u: 1.0 + 0.0 * u, 7, (29, 28, 28), 1),
    "x3": (lambda u: u, 6, (24, 22, 22), 1),
    "x3^2": (lambda u: u**2, 6, (24, 22, 22), 1),
    "2/x3^2": (lambda u: 2.0 / u**2, 7, (29, 28, 28), 0),
}


@pytest.mark.parametrize("name", WAVES)
def test_plane_waves_reproduce_the_published_table(name):
    profile, vectors, tail, irreducible = WAVES[name]
    metric = _plane_wave(profile)
    assert killing_vectors(metric, WAVE_POINT).dimension == vectors
    found = killing_tensors(metric, WAVE_POINT)
    assert found.sequence[-3:] == tail
    assert found.irreducible == irreducible


@pytest.mark.slow
@pytest.mark.parametrize(
    ("profile", "valence", "tail"),
    [
        (lambda u: 1.0 + 0.0 * u, 3, (87, 84, 84)),
        (lambda u: u, 3, (63, 62, 62)),
        (lambda u: 1.0 + 0.0 * u, 4, (211, 210, 210)),
    ],
    ids=["1, cubic", "x3, cubic", "1, quartic"],
)
def test_plane_waves_reproduce_the_published_table_for_higher_valence(profile, valence, tail):
    assert killing_tensors(_plane_wave(profile), WAVE_POINT, valence).sequence[-3:] == tail


def _spinning_top(potential, inertia):
    """[Gibbons2011] Eq. (22) and (45), coordinates (t, s, theta, psi), alpha = 1."""

    def metric(x):
        out = np.zeros((4, 4), dtype=np.result_type(x, float))
        out[0, 0] = -2.0 * np.sin(x[2]) * potential(x[3])
        out[0, 1] = out[1, 0] = 1.0
        out[2, 2] = 1.0
        out[3, 3] = 1.0 / (1.0 / np.tan(x[2]) ** 2 + inertia)
        return out

    return metric


@pytest.mark.parametrize(
    ("potential", "inertia", "rank"), [(np.sin, 4.0, 3), (np.cos, 2.0, 4)], ids=["Goryachev-Chaplygin", "Kovalevskaya"]
)
def test_spacetimes_built_from_spinning_tops_have_a_hidden_symmetry_of_rank_three_and_four(potential, inertia, rank):
    """The source: the only Killing vectors are d/dt and d/ds, and there is an irreducible tensor of rank 3 (4)."""
    metric, point = _spinning_top(potential, inertia), [0.2, 0.1, 1.1, 0.6]
    vectors = killing_vectors(metric, point)
    assert vectors.dimension == 2
    span = np.array([vectors.tensor(i, point) for i in range(2)])
    assert np.allclose(span[:, 2:], 0.0, atol=1e-12) and abs(np.linalg.det(span[:, :2])) > 1e-3
    for d in range(2, rank + 1):
        found = killing_tensors(metric, point, d, ignorable=(0, 1))
        assert found.irreducible == (1 if d == rank else 0)


def _printed_kerr_tensor(x, a):
    """[Houri2017] Eq. (52), covariant components."""
    _, r, theta, _ = x
    s2, c2 = np.sin(theta) ** 2, np.cos(theta) ** 2
    sigma, delta = r**2 + a**2 * c2, r**2 - 2.0 * r + a**2
    k = np.zeros((4, 4))
    k[0, 0] = a**2 / sigma * (delta * c2 + r**2 * s2)
    k[1, 1] = -(a**2) * sigma * c2 / delta
    k[2, 2] = r**2 * sigma
    k[3, 3] = s2 / sigma * (r**2 * (a**2 + r**2) ** 2 + a**4 * delta * c2 * s2)
    k[0, 3] = k[3, 0] = -a * s2 / sigma * (r**2 * (a**2 + r**2) + a**2 * delta * c2)
    return k


def test_the_printed_killing_tensor_of_kerr_lies_in_the_space_found():
    found = killing_tensors(KERR, POINT, extra=3)
    rng = np.random.default_rng(5)
    rows, values = [], []
    for _ in range(12):
        x = POINT + rng.normal(size=4) * [1.0, 0.02, 0.01, 1.0]
        inverse = np.linalg.inv(KERR(x))
        rows.append(np.array([found.tensor(i, x).ravel() for i in range(found.dimension)]).T)
        values.append((inverse @ _printed_kerr_tensor(x, SPIN) @ inverse).ravel())
    matrix, target = np.concatenate(rows), np.concatenate(values)
    combination, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    assert np.linalg.norm(matrix @ combination - target) < 1e-10 * np.linalg.norm(target)
    # it needs the hidden symmetry: products of energy, angular momentum and the metric are not enough
    visible, *_ = np.linalg.lstsq(matrix[:, : found.reducible], target, rcond=None)
    assert np.linalg.norm(matrix[:, : found.reducible] @ visible - target) > 1e-2 * np.linalg.norm(target)


def test_the_quantities_found_are_conserved_along_an_integrated_geodesic():
    found = killing_tensors(KERR, POINT, extra=6)
    u = normalize_tangent(KERR, POINT, np.array([-0.12, 0.05, 0.06]))
    x, tangent = integrate_geodesic(KERR, POINT, u, np.linspace(0.0, 1.5, 7))
    momentum = [KERR(position) @ v for position, v in zip(x, tangent, strict=True)]
    assert np.ptp(x[:, 1]) > 0.1 and np.ptp(x[:, 2]) > 0.05
    for i in range(found.dimension):
        value = np.array([found.conserved(i, position, p) for position, p in zip(x, momentum, strict=True)])
        assert np.ptp(value) < 1e-9 * max(1.0, np.max(np.abs(value)))
        # the tensor contracted with the momentum is the same number
        contracted = momentum[3] @ found.tensor(i, x[3]) @ momentum[3]
        assert contracted == pytest.approx(value[3], rel=1e-10, abs=1e-12)


def test_the_vectors_found_satisfy_the_killing_equation():
    found = killing_vectors(SCHWARZSCHILD, POINT, extra=4)
    near = POINT + np.array([0.7, 0.01, 0.005, 0.01])
    for i in range(4):
        scale = np.max(np.abs(SCHWARZSCHILD(near))) * np.max(np.abs(found.tensor(i, near)))
        defect = killing_equation_defect(SCHWARZSCHILD, near, partial(found.tensor, i))
        assert np.max(np.abs(defect)) < 1e-9 * scale


def _zipoy_voorhees(delta):
    """Static axisymmetric vacuum in prolate spheroidal coordinates (t, x, y, phi); delta = 1 is Schwarzschild."""

    def metric(q):
        _, x, y, _ = q
        f = ((x - 1.0) / (x + 1.0)) ** delta
        factor = ((x**2 - 1.0) / (x**2 - y**2)) ** (delta**2) * (x**2 - y**2) / f
        out = np.zeros((4, 4), dtype=np.result_type(q, float))
        out[0, 0] = -f
        out[1, 1], out[2, 2] = factor / (x**2 - 1.0), factor / (1.0 - y**2)
        out[3, 3] = (x**2 - 1.0) * (1.0 - y**2) / f
        return out

    return metric


def test_a_deformed_black_hole_has_no_hidden_symmetry():
    """[Vollmer2016]: none up to valence 11 for delta = 2; [Maciejewski2013]: no further meromorphic integral at all."""
    point = [0.1, 3.1, 0.37, 0.2]
    assert killing_tensors(_zipoy_voorhees(1), point).dimension == 11
    for d in range(2, 7):
        found = killing_tensors(_zipoy_voorhees(2), point, d, ignorable=(0, 3))
        assert found.irreducible == 0
        # everything is a polynomial in the energy, the angular momentum and the metric
        assert found.dimension == sum(d - 2 * k + 1 for k in range(d // 2 + 1))


def test_ignorable_coordinates_restrict_the_search_to_what_commutes_with_them():
    full, restricted = killing_tensors(KERR, POINT), killing_tensors(KERR, POINT, ignorable=(0, 3))
    assert (restricted.dimension, restricted.irreducible) == (5, 1) == (full.dimension, full.irreducible)
    # without rotation the square of the angular momentum commutes with energy and L_z, its other components do not
    assert killing_vectors(SCHWARZSCHILD, POINT).dimension == 4
    assert killing_tensors(SCHWARZSCHILD, POINT, 1, ignorable=(0, 3)).dimension == 2
    round_one = killing_tensors(SCHWARZSCHILD, POINT, ignorable=(0, 3))
    assert (round_one.dimension, round_one.irreducible) == (5, 1)
    near = POINT + np.array([3.0, 0.01, 0.005, -2.0])
    assert np.allclose(round_one.tensor(4, near), round_one.tensor(4, near + [1.0, 0.0, 0.0, 5.0]), rtol=1e-12)


def test_the_unit_of_length_does_not_matter():
    metres = partial(kerr_metric, mass_geometric_m=1.5e3, spin_a_m=1.5e3 * SPIN)
    found = killing_tensors(metres, [3.0e4, 7.5e3, 1.1, 0.4])
    assert (found.dimension, found.irreducible, found.sequence) == (5, 1, killing_tensors(KERR, POINT).sequence)


def test_misuse_and_unclear_cases_are_refused():
    with pytest.raises(ValueError, match="valence"):
        killing_tensors(KERR, POINT, 0)
    with pytest.raises(ValueError, match="ignorable"):
        killing_tensors(KERR, POINT, ignorable=(1,))
    with pytest.raises(ValueError, match="different coordinates"):
        killing_tensors(KERR, POINT, ignorable=(0, 0))
    with pytest.raises(ValueError, match="symmetric"):
        killing_vectors(lambda x: np.array([[1.0, 0.1], [0.0, 1.0]]), [0.1, 0.2])
    with pytest.raises(ValueError, match="singular"):
        killing_vectors(lambda x: np.array([[1.0, 0.0], [0.0, 0.0]]), [0.1, 0.2])
    with pytest.raises(KillingResolutionError, match="did not settle"):
        killing_tensors(KERR, POINT, max_order=4)
    with pytest.raises(ValueError, match="complex"):
        killing_vectors(lambda x: np.array([[1.0, 0.0], [0.0, 1.0]]) * (1.0 + 1e-3j * x[0]), [0.1, 0.2])


def test_a_slowly_rotating_black_hole_is_never_given_too_few_symmetries():
    """The slower the rotation, the closer to Schwarzschild: the count is right, or refused, or shown to be unresolved."""
    right, refused, unresolved = [], [], []
    for spin in 10.0 ** -np.arange(1.0, 17.0):
        metric = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=spin)
        for d, rotating, static in ((1, 2, 4), (2, 5, 11)):
            try:
                found = killing_tensors(metric, POINT, d)
            except KillingResolutionError:
                refused.append((d, spin))
                continue
            assert found.dimension in (rotating, static)
            (right if found.dimension == rotating else unresolved).append((d, spin))
            if found.dimension == static:  # g_t,phi in an orthonormal frame is the measure of the asymmetry
                assert 2.0 * spin / POINT[1] ** 2 < found.resolution
    assert min(s for d, s in right if d == 1) < 1.5e-9 and min(s for d, s in right if d == 2) < 1.5e-4
    assert max(s for _, s in unresolved) < 2e-12
    assert len(refused) >= 5
