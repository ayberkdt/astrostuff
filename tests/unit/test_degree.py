"""Winding numbers, indices and the census of zeros against results that are known without this code.

Oracles: the winding number of z^n is n and of its conjugate -n (each turn of z turns z^n n times); the argument
principle (the winding number of a polynomial along a curve is the number of its roots inside, roots from
``numpy.roots``); the index of a non-degenerate linear field is the sign of its determinant; the source's own
example, Fig. 1 of [CunhaBertiHerdeiro2017].
"""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.topology.degree import (
    ContourError,
    find_zeros,
    jacobian_index,
    winding_number,
    zero_index,
)

SQUARE = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]


def _polynomial(coefficients):
    """The field (Re p(z), Im p(z)) with z = x + i y, written with real arithmetic so that it is complex safe."""

    def field(x):
        re, im = 0.0, 0.0
        for c in coefficients:
            re, im = re * x[0] - im * x[1] + c.real, re * x[1] + im * x[0] + c.imag
        return np.array([re, im])

    return field


def _conjugate(field):
    return lambda x: field(x) * np.array([1.0, -1.0])


def _power(n):
    return _polynomial([1.0 + 0j] + [0j] * n)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_powers_of_z_and_their_conjugates(n):
    assert winding_number(_power(n), SQUARE).number == n
    assert winding_number(_conjugate(_power(n)), SQUARE).number == -n
    assert zero_index(_power(n), (0.0, 0.0), 0.3) == n
    assert zero_index(_conjugate(_power(n)), (0.0, 0.0), 0.3) == -n


def test_reversed_contour_changes_the_sign_and_a_contour_without_zeros_gives_zero():
    assert winding_number(_power(3), SQUARE[::-1]).number == -3
    shifted = [(x + 5.0, y) for x, y in SQUARE]
    assert winding_number(_power(3), shifted).number == 0


def test_dipole_has_index_two():
    # the field of a two-dimensional dipole, (x^2 - y^2, 2 x y) / r^4: it diverges at the origin and turns twice
    def dipole(x):
        r2 = x[0] ** 2 + x[1] ** 2
        return np.array([x[0] ** 2 - x[1] ** 2, 2.0 * x[0] * x[1]]) / r2**2

    assert winding_number(dipole, SQUARE).number == 2


def test_argument_principle_for_random_polynomials_in_random_polygons():
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(60):
        degree = int(rng.integers(1, 8))
        c = rng.normal(size=degree + 1) + 1j * rng.normal(size=degree + 1)
        # a star-shaped polygon around the origin
        angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, 12))
        if np.max(np.diff(np.append(angles, angles[0] + 2.0 * np.pi))) > np.pi:
            continue
        radii = rng.uniform(0.5, 2.0, 12)
        polygon = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        roots = np.roots(c)
        inside = 0
        for z in roots:
            k = int(np.searchsorted(angles, np.angle(z) % (2.0 * np.pi))) % 12
            a, b = polygon[k - 1], polygon[k]
            side = (b[0] - a[0]) * (z.imag - a[1]) - (b[1] - a[1]) * (z.real - a[0])
            inside += side > 0.0
        assert winding_number(_polynomial(c), polygon).number == inside
        checked += 1
    assert checked > 40


def test_deformation_of_the_contour_that_crosses_no_zero_keeps_the_number():
    field = _polynomial(np.poly([0.3 + 0.2j, -0.4 + 0.1j, 0.1 - 0.5j]).astype(complex))
    numbers = set()
    for stretch in (1.0, 2.0, 10.0, 1e3):
        numbers.add(winding_number(field, [(x * stretch, y * 1.3 * stretch) for x, y in SQUARE]).number)
    assert numbers == {3}


def test_index_of_random_linear_fields_is_the_sign_of_the_determinant():
    rng = np.random.default_rng(12)
    for _ in range(50):
        m = rng.normal(size=(2, 2))
        center = rng.normal(size=2)

        def field(x, m=m, center=center):
            return m @ (x - center)

        expected = 1 if np.linalg.det(m) > 0.0 else -1
        assert jacobian_index(field, center) == expected
        assert jacobian_index(field, center, method="finite") == expected
        assert zero_index(field, center, 0.7) == expected


def test_degenerate_zero_is_refused_by_the_jacobian_and_a_second_zero_by_the_circle():
    with pytest.raises(ValueError, match="degenerate"):
        jacobian_index(_power(2), (0.0, 0.0))
    two = _polynomial(np.poly([0.0, 0.35]).astype(complex))
    with pytest.raises(ContourError, match="another zero"):
        zero_index(two, (0.0, 0.0), 0.5)
    assert zero_index(two, (0.0, 0.0), 0.3) == 1


def test_zero_on_the_contour_is_refused():
    with pytest.raises(ContourError):
        winding_number(_polynomial([1.0 + 0j, -1.0 + 0j]), SQUARE)  # zero at z = 1, on the right edge
    with pytest.raises(ContourError):
        winding_number(_polynomial([1.0 + 0j, -1.0 + 0.123j]), SQUARE)  # on the edge, between the samples


def test_the_certificate_sees_a_turn_that_sampling_misses():
    """A field that is constant except for one full turn on a stretch of 2e-3 of the lower edge."""

    def field(x):
        s = np.clip((x[0] - 0.3017) / 2e-3, 0.0, 1.0) if x[1] < -0.99 else 0.0
        return np.array([np.cos(2.0 * np.pi * s), np.sin(2.0 * np.pi * s)])

    sampled = winding_number(field, SQUARE, samples_per_edge=8)
    assert sampled.number == 0 and not sampled.certified  # wrong, and it does not claim to be proved
    proved = winding_number(field, SQUARE, samples_per_edge=8, lipschitz=2.0 * np.pi / 2e-3)
    assert proved.number == 1 and proved.certified
    assert proved.largest_turn_rad < 0.5 * np.pi


def test_census_reproduces_the_example_of_the_source():
    # Fig. 1 of [CunhaBertiHerdeiro2017]: H = x (x^2 - a) - (1 + x^2) y^2; the gradient is written out by hand
    def gradient(a):
        return lambda x: np.array([3.0 * x[0] ** 2 - a - 2.0 * x[0] * x[1] ** 2, -2.0 * (1.0 + x[0] ** 2) * x[1]])

    none = find_zeros(gradient(-2.0), (-2.1, 2.3), (-1.7, 1.6))
    assert len(none.zeros) == 0 and none.boundary.number == 0 and none.balanced
    pair = find_zeros(gradient(1.0), (-2.1, 2.3), (-1.7, 1.6))
    assert pair.balanced and pair.boundary.number == 0
    assert np.allclose(pair.zeros, [[-1.0 / np.sqrt(3.0), 0.0], [1.0 / np.sqrt(3.0), 0.0]], atol=1e-12)
    assert pair.indices == (1, -1)  # the maximum and the saddle point of the figure


def test_census_finds_the_roots_of_random_polynomials():
    rng = np.random.default_rng(13)
    for _ in range(15):
        degree = int(rng.integers(2, 7))
        roots = rng.uniform(-0.9, 0.9, degree) + 1j * rng.uniform(-0.9, 0.9, degree)
        census = find_zeros(_polynomial(np.poly(roots).astype(complex)), (-1.0, 1.0), (-1.0, 1.0))
        assert census.balanced and census.boundary.number == degree
        found = np.sort_complex(np.round(census.zeros[:, 0] + 1j * census.zeros[:, 1], 7))
        assert np.allclose(found, np.sort_complex(np.round(roots, 7)), atol=1e-6)
        assert set(census.indices) == {1}


def test_an_unbalanced_census_is_reported():
    """|x|-like valley: Newton cannot find the zeros of a field that is not differentiable there, the boundary can."""

    def field(x):
        return np.array([np.cbrt(np.real(x[0]) - 0.123), np.cbrt(np.real(x[1]) + 0.077)])

    census = find_zeros(field, (-1.0, 1.0), (-1.0, 1.0), method="finite", refinements=0)
    assert census.boundary.number == 1
    assert census.balanced == (sum(census.indices) == 1)
    if len(census.zeros) == 0:
        assert not census.balanced


def test_invalid_input():
    with pytest.raises(ValueError):
        winding_number(_power(1), [(0.0, 0.0), (1.0, 0.0)])
    with pytest.raises(ValueError):
        winding_number(lambda x: x[0], SQUARE)
    with pytest.raises(ValueError):
        winding_number(_power(1), SQUARE, lipschitz=0.0)
    with pytest.raises(ValueError):
        zero_index(_power(1), (0.0, 0.0), -1.0)
    with pytest.raises(ValueError):
        find_zeros(_power(1), (1.0, -1.0), (-1.0, 1.0))
