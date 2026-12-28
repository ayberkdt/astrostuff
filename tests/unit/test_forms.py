"""kozmos.geometry.forms: the algebra of differential forms, vector analysis and Stokes' theorem."""

import math

import numpy as np
import pytest

from kozmos.geometry import (
    DifferentialForm,
    codifferential,
    coordinate_forms,
    exterior_derivative,
    hodge_star,
    integrate_form,
    interior_product,
    lie_derivative,
    pullback,
    wedge,
)
from kozmos.relativity import kerr_metric

POINT = np.array([0.3, -0.7, 1.2, 0.4])
A = DifferentialForm(4, 1, lambda x: [x[1] * x[2], np.sin(x[0]), x[3] ** 2, np.exp(x[1]) * x[0]])
B = DifferentialForm(4, 2, lambda x: [x[0], x[1], x[2] * x[3], np.cos(x[0] * x[1]), x[1] ** 2, x[0] * x[3]])
F = DifferentialForm(4, 0, lambda x: x[0] * np.exp(x[1] * x[3]) + x[2] ** 3)


def _field(x):
    return [x[1], x[0] * x[2], 1.0, np.sin(x[3])]


def _euclid(n):
    return lambda x: np.eye(n)


def _minkowski(x):
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def _curved(x):  # positive definite, not diagonal
    h = 0.2 * np.sin(x[0] + 2.0 * x[1])
    return [
        [2.0 + x[1] ** 2, h, 0.0, 0.1],
        [h, 1.0 + x[0] ** 2, 0.3, 0.0],
        [0.0, 0.3, 1.5, 0.1 * x[3]],
        [0.1, 0.0, 0.1 * x[3], 1.0],
    ]


def _close(a, b, tolerance=1e-12):
    return np.allclose(a(POINT), b(POINT), rtol=0.0, atol=tolerance)


def test_wedge_product_and_values_on_vectors():
    dx = coordinate_forms(4)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(4, 4))
    volume = wedge(wedge(dx[0], dx[1]), wedge(dx[2], dx[3]))
    assert volume.evaluate(POINT, *v) == pytest.approx(np.linalg.det(v))
    assert wedge(dx[1], dx[3]).evaluate(POINT, v[0], v[1]) == pytest.approx(v[0, 1] * v[1, 3] - v[0, 3] * v[1, 1])
    assert _close(wedge(A, B), wedge(B, A))  # (-1)^{pq} = 1
    other = DifferentialForm(4, 1, _field)
    assert _close(wedge(A, other), -wedge(other, A))
    assert _close(wedge(wedge(A, other), dx[2]), wedge(A, wedge(other, dx[2])))
    tensor = B.tensor(POINT)
    assert np.allclose(tensor, -tensor.T)
    assert B.evaluate(POINT, v[0], v[1]) == pytest.approx(v[0] @ tensor @ v[1])
    assert _close((A + other) * 2.0 - other * 2.0, A * 2.0)
    assert _close((lambda x: x[0]) * A, A * POINT[0])
    assert ((A ^ B)(POINT)).shape == (4,)


def test_exterior_derivative_squares_to_zero_and_obeys_the_product_rule():
    for form in (F, A, B):
        assert np.max(np.abs(exterior_derivative(exterior_derivative(form))(POINT))) < 1e-13
    left = exterior_derivative(wedge(A, B))
    right = wedge(exterior_derivative(A), B) - wedge(A, exterior_derivative(B))
    assert _close(left, right)
    gradient = exterior_derivative(F)(POINT)
    x = POINT
    e = np.exp(x[1] * x[3])
    assert np.allclose(gradient, [e, x[0] * x[3] * e, 3 * x[2] ** 2, x[0] * x[1] * e])


def test_vector_analysis_in_three_dimensions():
    """curl = * d, div = * d *, and *(a ^ b) is the cross product, [Carroll1997] Eq. (1.90)."""
    point = np.array([0.4, 0.9, -0.3])
    form = DifferentialForm(3, 1, lambda x: [x[1] * x[2] ** 2, x[0] ** 2, np.sin(x[0] * x[1])])
    x, y, z = point
    curl = hodge_star(exterior_derivative(form), _euclid(3))(point)
    c = np.cos(x * y)
    assert np.allclose(curl, [x * c, 2 * y * z - y * c, 2 * x - z**2])
    assert codifferential(form, _euclid(3))(point) == pytest.approx([0.0], abs=1e-14)
    radial = DifferentialForm(3, 1, lambda x: [x[0], x[1] ** 2, 0.0])
    assert codifferential(radial, _euclid(3))(point) == pytest.approx([-(1.0 + 2.0 * y)])
    a, b = np.array([1.0, 2.0, 3.0]), np.array([-1.0, 0.5, 2.0])
    product = hodge_star(wedge(DifferentialForm(3, 1, lambda x: a), DifferentialForm(3, 1, lambda x: b)), _euclid(3))
    assert np.allclose(product(point), np.cross(a, b))


@pytest.mark.parametrize(("metric", "sign"), [(_minkowski, -1), (_curved, 1), (None, -1)])
def test_star_applied_twice(metric, sign):
    """[Carroll1997] Eq. (1.88): ** = (-1)^(s + p (n - p))."""
    point = POINT
    if metric is None:
        metric, point = (lambda x: kerr_metric(x, 1.0, 0.6)), np.array([0.0, 4.0, 1.1, 0.2])
    three = wedge(A, B)
    four = wedge(A, three - three * 0.5) if three.degree < 3 else exterior_derivative(three)
    for p, form in ((0, F), (1, A), (2, B), (3, three), (4, four)):
        twice = hodge_star(hodge_star(form, metric), metric)
        assert np.allclose(twice(point), sign * (-1) ** (p * (4 - p)) * form(point), rtol=1e-12, atol=1e-11)
    # A ^ *A = g^mn A_m A_n times the volume
    g = np.asarray(metric(point), dtype=float)
    norm = A(point) @ np.linalg.inv(g) @ A(point)
    volume = np.sqrt(abs(np.linalg.det(g)))
    assert wedge(A, hodge_star(A, metric))(point) == pytest.approx([norm * volume])
    assert np.allclose(hodge_star(A, metric, -1)(point), -hodge_star(A, metric)(point))


def test_codifferential_is_minus_the_divergence():
    point = np.array([1.3, 0.7])

    def polar(x):
        return [[1.0, 0.0], [0.0, x[0] ** 2]]

    form = DifferentialForm(2, 1, lambda x: [x[0] ** 2 * np.sin(x[1]), x[0] * np.cos(x[1])])
    r, phi = point
    # (1/r) d(r A_r)/dr + (1/r^2) d A_phi / d phi
    divergence = 3.0 * r * np.sin(phi) - np.sin(phi) / r
    assert codifferential(form, polar)(point) == pytest.approx([-divergence])
    # Minkowski space: - d^m A_m = d_t A_t - div A
    x = POINT
    expected = 0.0 - (np.cos(x[0]) * 0.0 + 0.0 + 0.0)
    assert codifferential(A, _minkowski)(x) == pytest.approx([expected], abs=1e-13)
    assert np.max(np.abs(codifferential(codifferential(B, _curved), _curved)(POINT))) < 1e-12
    # the wave operator on a function: delta d f = - box f
    wave = DifferentialForm(4, 0, lambda x: np.sin(2.0 * x[0] - 1.5 * x[1]))
    box = (4.0 - 2.25) * np.sin(2.0 * x[0] - 1.5 * x[1])
    assert codifferential(exterior_derivative(wave), _minkowski)(x) == pytest.approx([-box])


def test_contraction_and_lie_derivative():
    rng = np.random.default_rng(2)
    v = rng.normal(size=4)
    x = np.asarray(_field(POINT), dtype=float)
    assert interior_product(_field, B).evaluate(POINT, v) == pytest.approx(B.evaluate(POINT, x, v))
    assert np.max(np.abs(interior_product(_field, interior_product(_field, B))(POINT))) < 1e-14
    rule = wedge(interior_product(_field, A), B) - wedge(A, interior_product(_field, B))
    assert _close(interior_product(_field, wedge(A, B)), rule)
    # components: X^k d_k A_m + A_k d_m X^k
    h, moved = 1e-6, np.zeros(4)
    jacobian = np.array([(np.array(_field(POINT + h * e), float) - _field(POINT - h * e)) / (2 * h) for e in np.eye(4)])
    slopes = np.array([(A(POINT + h * e) - A(POINT - h * e)) / (2 * h) for e in np.eye(4)])
    moved = x @ slopes + jacobian @ A(POINT)
    assert np.allclose(lie_derivative(_field, A)(POINT), moved, atol=1e-8)
    assert _close(lie_derivative(_field, exterior_derivative(A)), exterior_derivative(lie_derivative(_field, A)))
    # [Carroll1997] Eq. (5.24): along a coordinate it is the ordinary derivative
    along = lie_derivative(lambda x: [1.0, 0.0, 0.0, 0.0], B)(POINT)
    assert np.allclose(along, (B(POINT + h * np.eye(4)[0]) - B(POINT - h * np.eye(4)[0])) / (2 * h), atol=1e-8)
    assert lie_derivative(_field, F)(POINT) == pytest.approx([x @ exterior_derivative(F)(POINT)])


def test_pullback_commutes_with_the_derivative():
    def mapping(y):
        return [y[0] * np.cos(y[1]), y[0] * np.sin(y[1]), y[2] ** 2 + y[0], y[1] * y[2]]

    y = np.array([1.1, 0.6, -0.4])
    for form in (F, A, B):
        left = exterior_derivative(pullback(form, mapping, 3))(y)
        right = pullback(exterior_derivative(form), mapping, 3)(y)
        assert np.allclose(left, right, atol=1e-12)
    area = wedge(*coordinate_forms(2))
    polar = pullback(area, lambda y: [y[0] * np.cos(y[1]), y[0] * np.sin(y[1])], 2)
    assert polar([1.7, 0.3]) == pytest.approx([1.7])
    with pytest.raises(ValueError, match="exceeds"):
        pullback(B, lambda y: [y[0], 0.0, 0.0, 0.0], 1)


def test_stokes_theorem_on_a_curved_patch():
    """[Carroll1997] Eq. (2.49) for a disc bent into four dimensions."""

    def patch(u):
        x, y = u[0] * np.cos(u[1]), u[0] * np.sin(u[1])
        return [x + 0.2 * y**2, y, x * y, 0.5 * x**2 + 0.1]

    inside = integrate_form(exterior_derivative(A), patch, [(0.0, 1.0), (0.0, 2.0 * np.pi)])
    edge = integrate_form(A, lambda u: patch([1.0 + 0.0 * u[0], u[0]]), [(0.0, 2.0 * np.pi)])
    assert inside.value == pytest.approx(edge.value, abs=1e-10)
    assert abs(edge.value) > 0.1


def test_volume_and_area_of_an_ellipsoid():
    a, b, c = 1.0, 2.0, 3.0

    def ball(u):
        return [a * u[0] * np.sin(u[1]) * np.cos(u[2]), b * u[0] * np.sin(u[1]) * np.sin(u[2]), c * u[0] * np.cos(u[1])]

    dx, dy, dz = coordinate_forms(3)
    volume = integrate_form(wedge(wedge(dx, dy), dz), ball, [(0, 1), (0, np.pi), (0, 2 * np.pi)], rtol=1e-8)
    assert volume.value == pytest.approx(4.0 / 3.0 * np.pi * a * b * c, rel=1e-8)
    flux = DifferentialForm(3, 2, lambda x: [x[2] / 3.0, -x[1] / 3.0, x[0] / 3.0])  # d of it is the volume form
    surface = integrate_form(flux, lambda u: ball([1.0, u[0], u[1]]), [(0, np.pi), (0, 2 * np.pi)])
    assert surface.value == pytest.approx(volume.value, rel=1e-8)


def test_a_closed_form_that_is_not_exact_counts_windings():
    angle = DifferentialForm(
        2, 1, lambda x: [-x[1] / (x[0] ** 2 + x[1] ** 2) / (2 * np.pi), x[0] / (x[0] ** 2 + x[1] ** 2) / (2 * np.pi)]
    )
    assert np.max(np.abs(exterior_derivative(angle)([0.3, 1.2]))) < 1e-15
    for turns, centre in ((1, 0.0), (3, 0.2), (-2, 0.0), (1, 5.0)):

        def path(u, turns=turns, centre=centre):
            r = 1.0 + 0.3 * np.cos(2.0 * u[0])
            return [centre + r * np.cos(turns * u[0]), r * np.sin(turns * u[0])]

        found = integrate_form(angle, path, [(0.0, 2.0 * np.pi)], rtol=1e-9, atol=1e-9)
        assert found.value == pytest.approx(0 if centre > 1 else turns, abs=1e-8)


def test_wrong_use_is_reported():
    dx = coordinate_forms(2)
    with pytest.raises(ValueError, match="same degree"):
        A + B
    with pytest.raises(ValueError, match="vanishes"):
        wedge(wedge(dx[0], dx[1]), dx[0])
    with pytest.raises(ValueError, match="highest degree"):
        exterior_derivative(wedge(dx[0], dx[1]))
    with pytest.raises(ValueError, match="contracted"):
        interior_product(_field, F)
    with pytest.raises(ValueError, match="zero"):
        codifferential(F, _minkowski)
    with pytest.raises(ValueError, match="components"):
        DifferentialForm(3, 1, lambda x: [x[0]])([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="coordinates"):
        A([1.0])
    with pytest.raises(ValueError, match="vectors"):
        A.evaluate(POINT)
    with pytest.raises(ValueError, match="between 0"):
        DifferentialForm(2, 3, lambda x: [])
    with pytest.raises(ValueError, match="singular"):
        hodge_star(A, lambda x: np.zeros((4, 4)))(POINT)
    with pytest.raises(ValueError, match="orientation"):
        hodge_star(A, _minkowski, 2)
    with pytest.raises(ValueError, match="different dimension"):
        wedge(A, dx[0])
    with pytest.raises(TypeError, match="wedge"):
        A * B
    with pytest.raises(ValueError, match="range"):
        integrate_form(A, lambda u: u, [])
    wild = DifferentialForm(1, 1, lambda x: [np.sin(500.0 * x[0])])
    with pytest.raises(ValueError, match="settle"):
        integrate_form(wild, lambda u: u, [(0.0, 1.0)], max_nodes=32)
    assert math.isclose(F.evaluate(POINT), F(POINT)[0])
