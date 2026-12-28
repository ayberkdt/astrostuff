"""kozmos.geometry.cartan against the Christoffel symbols and the Euler numbers of known spaces."""

import numpy as np
import pytest

from kozmos.geometry import (
    DifferentialForm,
    connection_forms,
    curvature_forms,
    euler_form,
    exterior_derivative,
    integrate_form,
    pontryagin_form,
    wedge,
)
from kozmos.relativity import riemann_tensor

PI = np.pi


def _carter_frame(x, m=1.0, a=0.7):
    """Orthonormal frame of a rotating black hole, coordinates (t, r, theta, phi)."""
    r, theta = x[1], x[2]
    s, c = np.sin(theta), np.cos(theta)
    rho = np.sqrt(r**2 + a**2 * c**2)
    delta = np.sqrt(r**2 - 2.0 * m * r + a**2)
    zero = 0.0 * r
    return [
        [delta / rho, zero, zero, -delta / rho * a * s**2],
        [zero, rho / delta, zero, zero],
        [zero, zero, rho, zero],
        [-a * s / rho, zero, zero, (r**2 + a**2) * s / rho],
    ]


SIGNS = (-1, 1, 1, 1)
PLACE = np.array([0.0, 3.4, 1.1, 0.2])


def test_cartans_first_equation_and_the_antisymmetry():
    w = connection_forms(_carter_frame, 4, SIGNS)
    frame = [DifferentialForm(4, 1, lambda x, a=a: _carter_frame(x)[a]) for a in range(4)]
    for a in range(4):
        torsion = exterior_derivative(frame[a])
        for b in range(4):
            torsion = torsion + wedge(w[a][b], frame[b])
            assert np.allclose(SIGNS[a] * w[a][b](PLACE), -SIGNS[b] * w[b][a](PLACE), atol=1e-14)
        assert np.max(np.abs(torsion(PLACE))) < 1e-14


def test_curvature_equals_the_one_from_christoffel_symbols():
    e = np.array(_carter_frame(PLACE), dtype=float)
    forms = curvature_forms(_carter_frame, 4, SIGNS)
    mixed = np.array([[forms[a][b].tensor(PLACE) for b in range(4)] for a in range(4)])
    tensor = np.einsum("ra,abmk,bs->rsmk", np.linalg.inv(e), mixed, e)

    def metric(x):
        f = np.array(_carter_frame(x))
        return np.einsum("am,a,an->mn", f, np.array(SIGNS), f)

    expected = riemann_tensor(metric, PLACE, method="taylor")
    assert np.allclose(tensor, expected, atol=1e-12 * np.max(np.abs(expected)))
    # vacuum, and the first Bianchi identity R^a_b ^ e^b = 0
    assert np.max(np.abs(np.einsum("rmrk->mk", tensor))) < 1e-13
    frame = [DifferentialForm(4, 1, lambda x, a=a: _carter_frame(x)[a]) for a in range(4)]
    for a in range(4):
        total = sum((wedge(forms[a][b], frame[b]) for b in range(1, 4)), start=wedge(forms[a][0], frame[0]))
        assert np.max(np.abs(total(PLACE))) < 1e-14


def test_second_bianchi_identity():
    """dR^a_b + w^a_c ^ R^c_b - R^a_c ^ w^c_b = 0."""
    w, r = connection_forms(_carter_frame, 4, SIGNS), curvature_forms(_carter_frame, 4, SIGNS)
    for a, b in ((0, 1), (2, 3), (1, 2)):
        total = exterior_derivative(r[a][b])
        for c in range(4):
            total = total + wedge(w[a][c], r[c][b]) - wedge(r[a][c], w[c][b])
        assert np.max(np.abs(total(PLACE))) < 1e-13


def test_euler_numbers_of_surfaces():
    def sphere(x):
        return [[1.0, 0.0], [0.0, np.sin(x[0])]]

    def pear(x):  # rotation of a curve around the axis: rho = sin(t) (1 + 0.3 cos t), z = -cos t
        rho = np.sin(x[0]) * (1.0 + 0.3 * np.cos(x[0]))
        slope = np.cos(x[0]) + 0.3 * np.cos(2.0 * x[0])
        return [[np.sqrt(slope**2 + np.sin(x[0]) ** 2), 0.0], [0.0, rho]]

    def torus(x):
        return [[0.3, 0.0], [0.0, 1.0 + 0.3 * np.cos(x[0])]]

    for frame, top, chi in ((sphere, PI, 2), (pear, PI, 2), (torus, 2.0 * PI, 0)):
        found = integrate_form(euler_form(frame, 2), lambda u: u, [(0.0, top), (0.0, 2.0 * PI)], constant=(1,))
        assert found.value == pytest.approx(chi, abs=1e-9)


@pytest.mark.parametrize("a", [0.0, 0.5, 0.99])
def test_the_horizon_of_a_rotating_black_hole_is_a_sphere(a):
    """The total curvature is that of a sphere, though for a > sqrt(3)/2 M the poles are curved like a saddle."""
    r = 1.0 + np.sqrt(1.0 - a**2)

    def horizon(x):
        rho = np.sqrt(r**2 + a**2 * np.cos(x[0]) ** 2)
        return [[rho, 0.0], [0.0, (r**2 + a**2) * np.sin(x[0]) / rho]]

    form = euler_form(horizon, 2)
    found = integrate_form(form, lambda u: u, [(0.0, PI), (0.0, 2.0 * PI)], constant=(1,))
    assert found.value == pytest.approx(2.0, abs=1e-10)
    near_pole = form([1e-3, 0.0])[0]
    assert (near_pole < 0.0) == (a > np.sqrt(3.0) / 2.0)


def _four_sphere(x):
    s0, s1, s2 = np.sin(x[0]), np.sin(x[1]), np.sin(x[2])
    zero = 0.0 * x[0]
    return [
        [1.0 + zero, zero, zero, zero],
        [zero, s0, zero, zero],
        [zero, zero, s0 * s1, zero],
        [zero] * 3 + [s0 * s1 * s2],
    ]


def _projective_plane(x):
    """Fubini-Study metric; angles of Euler 0 < theta < pi, 0 < phi < 2 pi, 0 < psi < 4 pi."""
    r, theta, psi = x[0], x[1], x[3]
    zero, w = 0.0 * r, 1.0 + r**2
    one = [zero, -0.5 * np.sin(psi), 0.5 * np.cos(psi) * np.sin(theta), zero]
    two = [zero, 0.5 * np.cos(psi), 0.5 * np.sin(psi) * np.sin(theta), zero]
    three = [zero, zero, 0.5 * np.cos(theta), 0.5 + zero]
    side = r / np.sqrt(w)
    return [[1.0 / w, zero, zero, zero], [side * v for v in one], [side * v for v in two], [r / w * v for v in three]]


def test_euler_number_and_signature_of_closed_spaces():
    """S^4: chi = 2, tau = 0. CP^2: chi = 3, tau = 1."""
    limits = [(0.0, PI), (0.0, PI), (0.0, PI), (0.0, 2.0 * PI)]
    chi = integrate_form(euler_form(_four_sphere, 4), lambda u: u, limits, constant=(3,), nodes=4, rtol=1e-6)
    assert chi.value == pytest.approx(2.0, abs=1e-6)
    assert np.max(np.abs(pontryagin_form(_four_sphere)([0.7, 1.0, 0.4, 0.1]))) < 1e-15

    def chart(u):  # phi and psi exchanged: the orientation of the frame
        return [u[0] / (1.0 - u[0]), u[1], u[3], u[2]]

    limits = [(0.0, 1.0), (0.0, PI), (0.0, 4.0 * PI), (0.0, 2.0 * PI)]
    for form in (euler_form(_projective_plane, 4), pontryagin_form(_projective_plane)):
        found = integrate_form(form, chart, limits, constant=(2, 3), rtol=1e-8)
        assert found.value == pytest.approx(3.0, abs=1e-7)


@pytest.mark.parametrize("charge", [0.0, 0.8])
def test_euclidean_black_holes(charge):
    """[GibbonsKallosh1995]: 2 for black holes with a temperature, period 2 pi / kappa of the imaginary time."""
    outer, inner = 1.0 + np.sqrt(1.0 - charge**2), 1.0 - np.sqrt(1.0 - charge**2)
    kappa = (outer - inner) / (2.0 * outer**2)

    def frame(x):
        r = x[1]
        f = np.sqrt((r - outer) * (r - inner)) / r
        zero = 0.0 * r
        return [
            [f, zero, zero, zero],
            [zero, 1.0 / f, zero, zero],
            [zero, zero, r, zero],
            [zero] * 3 + [r * np.sin(x[2])],
        ]

    limits = [(0.0, 2.0 * PI / kappa), (1.0, 0.0), (0.0, PI), (0.0, 2.0 * PI)]
    found = integrate_form(
        euler_form(frame, 4), lambda u: [u[0], outer / u[1], u[2], u[3]], limits, constant=(0, 3), rtol=1e-9
    )
    assert found.value == pytest.approx(2.0, abs=1e-8)
    assert np.max(np.abs(pontryagin_form(frame)([0.0, 3.0, 1.0, 0.0]))) < 1e-15


def test_wrong_input():
    with pytest.raises(ValueError, match="even"):
        euler_form(_four_sphere, 3)
    with pytest.raises(ValueError, match="signs"):
        connection_forms(_four_sphere, 4, (1, 1, 1))
