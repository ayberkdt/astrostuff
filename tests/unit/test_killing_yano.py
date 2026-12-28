"""Killing-Yano forms: three published tables, printed forms, the defining equation, squares, parallel transport."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

from kozmos.relativity.curvature import ricci_tensor
from kozmos.relativity.geodesics import christoffel_symbols, integrate_geodesic, normalize_tangent
from kozmos.relativity.killing import KillingResolutionError, killing_tensors, killing_vectors
from kozmos.relativity.killing_yano import killing_yano_forms
from kozmos.relativity.metrics import kerr_metric, kottler_metric, minkowski_metric, schwarzschild_metric

# --------------------------------------------------------------------------------------
# the metrics of [HouriYasui2015], as sums of squares of one-forms
# --------------------------------------------------------------------------------------


def _squares(weights, forms):
    n = len(forms)
    g = np.zeros((n, n), dtype=object)
    for w, form in zip(weights, forms, strict=True):
        for a in range(n):
            for b in range(n):
                g[a, b] = g[a, b] + w * form[a] * form[b]
    return g


def _carter(x, q_of_r, p_of_p, b=0.0):
    """Eq. (77) with the coordinates (tau, r, p, sigma); b = 0 gives Eq. (80)."""
    _, r, p, _ = x
    q, big_p, s, o = q_of_r(r), p_of_p(p), r**2 + p**2, 1.0 / (1.0 - b * p * r) ** 2
    forms = [[1.0, 0.0, 0.0, -(p**2)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, r**2]]
    return _squares([-o * q / s, o * s / q, o * s / big_p, o * big_p / s], forms)


def plebanski_demianski(x, m=1.0, n=0.3, e=0.4, g=0.2, a=0.9, b=0.07, lam=0.02):
    """Eq. (77)-(79)."""
    c = a**2 + e**2 + g**2
    return _carter(
        x,
        lambda r: -(a**2 * b**2 + lam / 3.0) * r**4 - 2.0 * b * n * r**3 + r**2 - 2.0 * m * r + c,
        lambda p: -(c * b**2 + lam / 3.0) * p**4 + 2.0 * b * m * p**3 - p**2 + 2.0 * n * p + a**2,
        b,
    )


def any_carter(x):
    """Eq. (80) with two functions that solve no field equation."""
    return _carter(x, lambda r: np.exp(0.3 * r) + r**3, lambda p: 1.0 + np.sin(p))


def wahlquist(x, m=0.8, n=0.2, a=0.9, beta=0.13, mu=0.05, printed=False):
    """Eq. (85)-(87). The source prints 1 + beta r^2 and 1 + beta p^2 where the fluid needs 1 -+ beta^2 (.)^2."""
    _, r, p, _ = x
    s, wr, wp = r**2 + p**2, np.sqrt(1.0 - beta**2 * r**2), np.sqrt(1.0 + beta**2 * p**2)
    q = a**2 - 2.0 * m * r * wr + r**2 + mu / beta**2 * (r**2 - r * np.arcsin(beta * r) * wr / beta)
    big_p = a**2 + 2.0 * n * p * wp - p**2 - mu / beta**2 * (p**2 - p * np.arcsinh(beta * p) * wp / beta)
    fr, fp = (1.0 + beta * r**2, 1.0 + beta * p**2) if printed else (wr**2, wp**2)
    forms = [[1.0, 0.0, 0.0, -(p**2)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, r**2]]
    return _squares([-q / s, s / (q * fr), s / (big_p * fp), big_p / s], forms)


def expanding_universe(x, curvature=0.3):
    """Eq. (88) with a scale factor that is not that of a maximally symmetric space."""
    t, r, theta, _ = x
    a2 = (np.exp(0.2 * t) * (1.0 + 0.1 * t**2)) ** 2
    return _squares(
        [-1.0, a2 / (1.0 - curvature * r**2), a2 * r**2, a2 * r**2 * np.sin(theta) ** 2], np.eye(4).tolist()
    )


M, A, B = 0.7, 1.9, 0.11


def _instanton_functions(r, p, b, lam):
    c = (A**2 - M**2) * b**2 - lam / 3.0
    q = c * r**4 + 2.0 * b * M * r**3 - r**2 + 2.0 * M * r + A**2 - M**2
    return q, c * p**4 - 2.0 * b * M * p**3 - p**2 - 2.0 * M * p + A**2 - M**2


def self_dual(x, b=B, lam=0.05):
    """Eq. (90), (91); b = 0 is the self-dual Kerr-bolt metric."""
    _, r, p, _ = x
    q, big_p = _instanton_functions(r, p, b, lam)
    s, o = r**2 - p**2, 1.0 / (1.0 + b * p * r) ** 2
    forms = [[1.0, 0.0, 0.0, -(p**2)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, -(r**2)]]
    return _squares([o * q / s, o * s / q, -o * s / big_p, -o * big_p / s], forms)


def taub_nut(x, lam=0.0):
    """Eq. (94)-(96) with the coordinates (psi, r, theta, phi)."""
    _, r, theta, _ = x
    if lam:
        root = np.sqrt(4.0 * M**2 + 3.0 / lam)
        f = lam / 3.0 * (r + M) / (r - M) * (M + root - r) * (r - M + root)
    else:
        f = (r - M) / (r + M)
    forms = [[1.0, 0.0, 0.0, np.cos(theta)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, np.sin(theta)]]
    return _squares([4.0 * M**2 * f, 1.0 / f, r**2 - M**2, r**2 - M**2], forms)


def de_sitter_5(x, curvature=0.05):
    s = 1.0 + 0.25 * curvature * (-(x[0] ** 2) + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 + x[4] ** 2)
    return _squares([-1.0 / s**2, *[1.0 / s**2] * 4], np.eye(5).tolist())


def myers_perry(x, a=1.4, b=0.9, m=0.8, printed=False):
    """Eq. (97), (98) with the minus sign at the function where it belongs and the last bracket's factor squared."""
    _, r, p, _, _ = x
    s, w = r**2 + p**2, a * b / (r * p)
    sign = -1.0 if printed else 1.0
    q = sign * (r**2 + a**2) * (r**2 + b**2) / r**2 - 2.0 * m
    big_p = -sign * (a**2 - p**2) * (b**2 - p**2) / p**2
    forms = [
        [1.0, 0.0, 0.0, -(p**2), 0.0], [0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, r**2, 0.0],
        [1.0, 0.0, 0.0, r**2 - p**2, -(r**2) * p**2],
    ]  # fmt: skip
    return _squares([-q / s, s / q, s / big_p, big_p / s, w if printed else w**2], forms)


def black_ring(x, radius=1.0, nu=0.3, lam=0.6):
    """Eq. (99), (100) with the first bracket squared; coordinates (t, x, y, phi, psi)."""
    _, u, y, _, _ = x
    c = math.sqrt(lam * (lam - nu) * (1.0 + lam) / (1.0 - lam))

    def f(z):
        return 1.0 + lam * z

    def g(z):
        return (1.0 - z**2) * (1.0 + nu * z)

    w = radius**2 * f(u) / (u - y) ** 2
    forms = np.eye(5).astype(object)
    forms[0, 4] = -c * radius * (1.0 + y) / f(y)
    return _squares([-f(y) / f(u), w / g(u), -w / g(y), w * g(u) / f(u), -w * g(y) / f(y)], forms.tolist())


def kerr_string(x, m=1.0, a=0.9):
    """Eq. (101)."""
    g = np.zeros((5, 5), dtype=object)
    g[:4, :4] = _carter(x[:4], lambda r: r**2 - 2.0 * m * r + a**2, lambda p: a**2 - p**2)
    g[4, 4] = 1.0
    return g


KERR = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7)
SPHERICAL, FOUR = [0.3, 5.0, 1.1, 0.4], [0.2, 3.7, 0.45, 0.6]
INSTANTON, NUT = [0.2, 2.0, 1.5, 0.5], [0.1, 2.3, 1.1, 0.3]

# Tables 1, 2 and 3 (pages 14, 16, 18): numbers of forms of rank 1, 2, ..., n - 1
PUBLISHED = {
    "flat": (minkowski_metric, SPHERICAL, (10, 10, 5)),
    "de Sitter": (partial(kottler_metric, mass_geometric_m=0.0, cosmological_constant=0.01), SPHERICAL, (10, 10, 5)),
    "Plebanski-Demianski": (plebanski_demianski, FOUR, (2, 0, 0)),
    "Carter": (any_carter, FOUR, (2, 1, 0)),
    "Kerr": (KERR, SPHERICAL, (2, 1, 0)),
    "Schwarzschild": (partial(schwarzschild_metric, mass_geometric_m=1.0), SPHERICAL, (4, 1, 0)),
    "Wahlquist": (wahlquist, FOUR, (2, 0, 0)),
    "expanding universe": (expanding_universe, [1.0, 0.7, 1.1, 0.4], (6, 4, 1)),
    "self-dual, Lambda": (self_dual, INSTANTON, (2, 1, 0)),
    "Kerr-bolt, Lambda": (partial(self_dual, b=0.0), INSTANTON, (2, 1, 0)),
    "Taub-NUT, Lambda": (partial(taub_nut, lam=0.05), NUT, (4, 1, 0)),
    "self-dual": (partial(self_dual, lam=0.0), INSTANTON, (2, 3, 0)),
    "Taub-NUT": (taub_nut, NUT, (4, 4, 0)),
    "de Sitter, n = 5": (de_sitter_5, [0.3, 0.5, -0.2, 0.7, 0.1], (15, 20, 15, 6)),
    "Myers-Perry": (myers_perry, [0.1, 2.9, 1.1, 0.4, 0.7], (3, 0, 1, 0)),
    "black ring": (black_ring, [0.1, 0.2, -1.5, 0.4, 0.7], (3, 0, 0, 0)),
    "Kerr string": (kerr_string, [*FOUR, 0.3], (3, 1, 0, 1)),
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_the_numbers_of_forms_are_the_published_ones(name):
    metric, x, numbers = PUBLISHED[name]
    found = [killing_yano_forms(metric, x, p) for p in range(1, len(x))]
    assert tuple(f.dimension for f in found) == numbers
    for f in found:
        assert f.sequence[0] == math.comb(len(x) + 1, f.rank + 1)  # Eq. (32)
        assert f.separation > 1e10 and f.resolution < 1e-9
        # the curvature and its first derivative decide in all these cases, as the source finds; the exceptions are the
        # Killing vectors of its instantons with two symmetries, which need the second derivative
        assert f.sequence[2 if f.dimension or len(f.sequence) > 2 else -1] == f.dimension or (
            f.rank == 1 and name in ("self-dual, Lambda", "Kerr-bolt, Lambda", "self-dual")
        )


def test_the_self_dual_kerr_bolt_metric_has_the_symmetries_of_taub_nut():
    """Table 2 gives two Killing vectors for Lambda = 0; there are four, by two methods.

    [Crawley2022] shows why: for equal mass and NUT charge the rotation can be removed by a change of coordinates, also in
    Euclidean signature, and the source itself gives four for Taub-NUT.
    """
    bolt = partial(self_dual, b=0.0, lam=0.0)
    for x in (INSTANTON, [0.1, 2.2, 1.3, -0.4]):
        assert np.all(np.linalg.eigvalsh(np.asarray(bolt(np.array(x)), dtype=float)) > 0.0)
        assert [killing_yano_forms(bolt, x, p).dimension for p in (1, 2, 3)] == [4, 4, 0]
        assert killing_vectors(bolt, x).dimension == 4
    here, there = killing_tensors(bolt, INSTANTON), killing_tensors(taub_nut, NUT)
    assert (here.dimension, here.irreducible) == (there.dimension, there.irreducible) == (14, 3)


def test_misprints_in_the_metrics_of_the_source():
    """Only the corrected forms solve the field equations that the source names."""

    def ricci(metric, x):
        x = np.array(x)
        return np.linalg.solve(np.asarray(metric(x), dtype=float), ricci_tensor(metric, x, method="taylor"))

    x5 = PUBLISHED["Myers-Perry"][1]
    assert np.abs(ricci(myers_perry, x5)).max() < 1e-13
    assert np.abs(ricci(partial(myers_perry, printed=True), x5)).max() > 0.1
    assert np.abs(ricci(black_ring, PUBLISHED["black ring"][1])).max() < 1e-12
    # a perfect fluid with rho + 3 p = const: three equal eigenvalues, and the fourth is -mu_0
    values = np.sort(np.linalg.eigvals(ricci(wahlquist, FOUR)).real)
    assert values[0] == pytest.approx(-0.05, abs=1e-12) and np.ptp(values[1:]) < 1e-12
    assert np.ptp(np.sort(np.linalg.eigvals(ricci(partial(wahlquist, printed=True), FOUR)).real)[1:]) > 0.1


def _wedge(u, v):
    return np.outer(u, v) - np.outer(v, u)


def _multiple(form, printed):
    """Largest deviation of the printed form from a multiple of the one found, and the factor."""
    factor = np.sum(form * printed) / np.sum(form * form)
    return np.abs(printed - factor * form).max() / np.abs(printed).max(), factor


def test_the_form_that_the_source_reports_as_new():
    """Eq. (92), (93): the form of rank 2 of the self-dual Plebanski-Demianski metric with a cosmological constant."""
    lam = 0.05

    def printed(x):
        _, r, p, _ = x
        q, big_p = _instanton_functions(r, p, B, lam)
        f = (
            3.0 * (M**2 - A**2) * ((1.0 + B * p * r) ** 2 + B * (r**2 + p**2))
            - 3.0 * M * (1.0 - B * p * r) * (r - p) + lam * p**2 * r**2 - 3.0 * p * r
        )  # fmt: skip
        dr, dp = np.eye(4)[1], np.eye(4)[2]
        first, second = np.array([1.0, 0.0, 0.0, -(p**2)]), np.array([1.0, 0.0, 0.0, -(r**2)])
        total = (
            (B * f + lam * p * (r + p)) * _wedge(dr, first) + 3.0 * B * big_p * _wedge(dr, second)
            + 3.0 * B * q * _wedge(dp, first) + (B * f + lam * r * (r + p)) * _wedge(dp, second)
        )  # fmt: skip
        return total / ((r + p) * (1.0 + B * p * r) ** 3)

    x = np.array(INSTANTON)
    found = killing_yano_forms(self_dual, x, 2, extra=4)
    results = [_multiple(found.form(0, y), printed(y)) for y in (x, x + np.array([0.0, 0.02, -0.015, 0.1]))]
    assert max(r[0] for r in results) < 1e-9
    assert results[0][1] == pytest.approx(results[1][1], rel=1e-9)


def _kerr_form(x, a=0.7):
    """a cos(theta) dr ^ (dt - a sin^2(theta) dphi) - r sin(theta) dtheta ^ (a dt - (r^2 + a^2) dphi)."""
    _, r, theta, _ = x
    s, c = np.sin(theta), np.cos(theta)
    first = np.array([1.0, 0.0, 0.0, -a * s**2])
    second = np.array([a, 0.0, 0.0, -(r**2 + a**2)])
    return a * c * _wedge(np.eye(4)[1], first) - r * s * _wedge(np.eye(4)[2], second)


def test_the_form_behind_the_carter_constant():
    x = np.array(SPHERICAL)
    found = killing_yano_forms(KERR, x, 2, extra=4)
    results = [_multiple(found.form(0, y), _kerr_form(y)) for y in (x, x + np.array([1.0, 0.3, -0.1, 2.0]))]
    assert max(r[0] for r in results) < 1e-12 and results[0][1] == pytest.approx(results[1][1], rel=1e-12)
    # its square is a Killing tensor, and not one that the visible symmetries explain; several points, because at a single
    # one the five Killing tensors span every tensor with the same principal directions
    tensors = killing_tensors(KERR, x, extra=4)
    points = [
        x,
        x + np.array([0.0, 0.1, 0.02, 0.0]),
        x + np.array([0.0, -0.08, 0.03, 0.0]),
        x - np.array([0.0, 0.0, 0.05, 0.0]),
    ]
    space = np.array(
        [np.concatenate([tensors.tensor(i, y).ravel() for y in points]) for i in range(tensors.dimension)]
    ).T
    square = np.concatenate([found.killing_tensor(0, 0, y).ravel() for y in points])

    def rest(columns):
        return np.abs(square - columns @ np.linalg.lstsq(columns, square, rcond=None)[0]).max() / np.abs(square).max()

    assert rest(space) < 1e-8 and rest(space[:, : tensors.reducible]) > 1e-3


def test_a_vector_is_carried_along_and_its_length_is_carters_constant():
    """L_b = u^a k_ab obeys DL/dlambda = 0 along a geodesic, checked with the derivative of a spline."""
    from scipy.interpolate import CubicSpline

    x0 = np.array(SPHERICAL)
    u0 = normalize_tangent(KERR, x0, [0.05, 0.03, 0.05])
    times = np.linspace(0.0, 6.0, 121)
    x, u = integrate_geodesic(KERR, x0, u0, times)
    vector = np.array([v @ _kerr_form(p) for p, v in zip(x, u, strict=True)])
    slope = CubicSpline(times, vector)(times, 1)
    gamma = [christoffel_symbols(KERR, p) for p in x]
    carried = slope - np.array([np.einsum("abc,b,a->c", g, v, w) for g, v, w in zip(gamma, u, vector, strict=True)])
    assert np.abs(slope).max() > 0.01 and np.abs(carried[4:-4]).max() < 1e-5 * np.abs(slope).max()
    length = [w @ np.linalg.solve(np.asarray(KERR(p)), w) for p, w in zip(x, vector, strict=True)]
    assert np.ptp(length) < 1e-10 * abs(length[0])


def _defect(found, metric, x, h=1e-3):
    """nabla_a k_{b...} + nabla_b k_{a...} relative to nabla k, with differences of the returned form."""
    gamma, worst = christoffel_symbols(metric, x), 0.0
    for i in range(found.dimension):
        k = found.form(i, x)
        d = np.array(
            [
                (8.0 * (found.form(i, x + h * e) - found.form(i, x - h * e)) - found.form(i, x + 2.0 * h * e) + found.form(i, x - 2.0 * h * e))
                / (12.0 * h)
                for e in np.eye(x.size)
            ]
        )  # fmt: skip
        for axis in range(found.rank):
            d = d - np.moveaxis(np.tensordot(gamma, k, axes=(0, axis)), 1, axis + 1)
        assert np.abs(d).max() > 1e-6 or i < found.parallel
        if i >= found.parallel:
            worst = max(worst, np.abs(d + np.swapaxes(d, 0, 1)).max() / np.abs(d).max())
    return worst


@pytest.mark.parametrize("name", ["Carter", "expanding universe", "Taub-NUT", "Myers-Perry", "Kerr string"])
def test_the_forms_solve_the_equation(name):
    metric, x, numbers = PUBLISHED[name]
    for p, number in enumerate(numbers, start=1):
        if number and p < 4:
            found = killing_yano_forms(metric, x, p, extra=2)
            defect = _defect(found, metric, np.array(x))
            assert defect < 1e-7, f"rank {p}: {defect:.1e}"


def test_parallel_forms_and_the_hidden_symmetries_of_taub_nut():
    """Three of its four forms are covariantly constant (page 16), and the products give its three hidden tensors."""
    assert [killing_yano_forms(minkowski_metric, SPHERICAL, p).parallel for p in (1, 2, 3)] == [4, 6, 4]
    assert [killing_yano_forms(kerr_string, PUBLISHED["Kerr string"][1], p).parallel for p in (1, 2, 3, 4)] == [
        1,
        0,
        0,
        1,
    ]
    assert killing_yano_forms(partial(self_dual, lam=0.0), INSTANTON, 2).parallel == 3
    x = np.array(NUT)
    found, tensors = killing_yano_forms(taub_nut, x, 2, extra=2), killing_tensors(taub_nut, x, extra=2)
    assert found.parallel == 3 and tensors.irreducible == 3
    points = [x, x + np.array([0.0, 0.05, 0.02, 0.01]), x + np.array([0.02, -0.04, 0.03, 0.0])]

    def at_all(function):
        return np.concatenate([function(y).ravel() for y in points])

    space = np.array([at_all(partial(tensors.tensor, i)) for i in range(tensors.dimension)]).T
    products = np.array([at_all(partial(found.killing_tensor, i, j)) for i in range(4) for j in range(i, 4)]).T
    weights = np.linalg.lstsq(space, products, rcond=None)[0]
    assert np.abs(space @ weights - products).max() < 1e-7 * np.abs(products).max()
    new = np.linalg.svd(weights[tensors.reducible :], compute_uv=False)
    assert np.sum(new > 1e-3 * new[0]) == 3
    # products of two constant forms are multiples of the metric
    flat = found.killing_tensor(0, 0, x) @ np.asarray(taub_nut(x), dtype=float)
    assert np.allclose(flat, flat[0, 0] * np.eye(4), atol=1e-12 * abs(flat[0, 0]))


def test_a_symmetry_that_is_broken_a_little_is_seen_or_the_answer_is_refused():
    """A slowly rotating black hole has two Killing vectors, one at rest four."""
    x = np.array(SPHERICAL)
    for spin in (1e-2, 1e-4, 1e-6, 1e-8):
        assert killing_yano_forms(partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=spin), x, 1).dimension == 2
    refused = 0
    for spin in np.geomspace(1e-10, 1e-18, 9):
        try:
            found = killing_yano_forms(partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=spin), x, 1)
        except KillingResolutionError:
            refused += 1
            continue
        assert found.dimension == 2 or spin < 10.0 * found.resolution
    assert refused >= 1


def test_wrong_input():
    with pytest.raises(ValueError, match="between 1 and 3"):
        killing_yano_forms(minkowski_metric, SPHERICAL, 4)
    with pytest.raises(ValueError, match="singular"):
        killing_yano_forms(KERR, [0.0, 5.0, 0.0, 0.0], 2)
    with pytest.raises(ValueError, match="shape"):
        killing_yano_forms(KERR, [SPHERICAL], 2)
    with pytest.raises(ValueError, match="symmetric"):
        killing_yano_forms(lambda x: np.array([[1.0, 0.1], [0.0, 1.0]]), [0.0, 0.0], 1)
