"""Strict limits, confidence limits and classical solutions of linear inverse problems."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
from scipy.stats import norm

from kozmos.inversion import (
    backus_gilbert,
    confidence_limit,
    linear_data,
    smallest_chi_square,
    strict_limits,
    strict_range,
    tikhonov,
    uncovered,
)

CENTRES = np.linspace(0.5, 9.5, 12)
T = np.linspace(0.0, 10.0, 61)


def kernel(t):
    return np.exp(-0.5 * ((np.asarray(t) - CENTRES[:, None]) / 0.9) ** 2)


def truth(t):
    return 3.0 * np.exp(-0.5 * ((t - 4.0) / 1.2) ** 2) + 0.2


@pytest.fixture(scope="module")
def blurred():
    rng = np.random.default_rng(1)
    empty = linear_data(T, kernel, np.zeros(12), np.full(12, 0.1))
    return linear_data(T, kernel, empty.kernel @ truth(T) + 0.1 * rng.standard_normal(12), np.full(12, 0.1))


def window(t):
    return np.where((t > 3.0) & (t < 5.0), 1.0, 0.0)


WEIGHT = window(T) * np.gradient(T)


def test_one_datum():
    # y = sum_j k_j f_j +- s: the largest f_j puts everything into one cell
    k = np.array([[1.0, 2.0, 0.5]])
    data = linear_data([0.0, 1.0, 2.0], k, [4.0], [0.5])
    low, high = strict_range(data, [0.0, 0.0, 1.0], 4.0)
    assert low.value == pytest.approx(0.0, abs=1e-9)
    assert high.value == pytest.approx(5.0 / 0.5, rel=1e-8)
    assert high.extreme == pytest.approx([0.0, 0.0, 10.0], abs=1e-7)
    assert low.extreme[2] == 0.0 and data.chi_square(low.extreme) <= 4.0
    low, high = strict_range(data, [1.0, 2.0, 0.5], 4.0)  # the measured quantity itself
    assert (low.value, high.value) == pytest.approx((3.0, 5.0), rel=1e-8)


def test_direct_measurements_of_a_monotone_function():
    # f decreasing and measured at two points: the first value cannot be below the second
    data = linear_data([0.0, 1.0], np.eye(2), [1.0, 1.0], [1.0, 1.0])
    low, high = strict_range(data, [1.0, -1.0], 2.0, "decreasing")
    assert low.value == pytest.approx(0.0, abs=1e-9)
    assert high.value == pytest.approx(2.0, rel=1e-8)  # (2, 0): one sigma up, one sigma down
    chi2, f = smallest_chi_square(linear_data([0.0, 1.0, 2.0], np.eye(3), [3.0, 1.0, 2.0], np.ones(3)), "decreasing")
    assert f == pytest.approx([3.0, 1.5, 1.5])  # adjacent violators are averaged
    assert chi2 == pytest.approx(0.5)
    chi2, f = smallest_chi_square(linear_data([0.0, 1.0, 2.0], np.eye(3), [3.0, 1.0, 2.0], np.ones(3)), "increasing")
    assert f == pytest.approx([2.0, 2.0, 2.0])


@pytest.mark.parametrize("shape", ["positive", "unimodal"])
def test_ends_are_attained_and_proved(blurred, shape):
    best = smallest_chi_square(blurred, shape)[0]
    low, high = strict_range(blurred, WEIGHT, best + 1.0, shape)
    assert low.value < WEIGHT @ truth(T) < high.value
    for end in (low, high):
        assert end.attained == pytest.approx(end.value, rel=1e-7)
        assert end.margin > -1e-9
        assert np.min(end.extreme) >= 0.0
        assert blurred.chi_square(end.extreme) == pytest.approx(best + 1.0, rel=1e-6)
    if shape == "unimodal":
        step = np.sign(np.diff(high.extreme))
        assert np.all(np.diff(step[step != 0.0]) <= 0.0)
        wide = strict_range(blurred, WEIGHT, best + 1.0, "positive")
        assert wide[0].value < low.value and high.value < wide[1].value


def test_against_a_general_solver(blurred):
    # the same convex problem for scipy, which is slower and proves nothing
    white, y = blurred.whitened(blurred.kernel), blurred.whitened(blurred.values)
    high = strict_range(blurred, WEIGHT, 3.0)[1]

    def excess(f):
        r = white @ f - y
        return r @ r

    start = smallest_chi_square(blurred)[1] + 1e-3
    found = minimize(
        lambda f: -(WEIGHT @ f), start, jac=lambda f: -WEIGHT, method="trust-constr",
        constraints=[
            NonlinearConstraint(excess, -np.inf, 3.0, jac=lambda f: 2.0 * white.T @ (white @ f - y),
                                hess=lambda f, v: 2.0 * v[0] * white.T @ white),
            LinearConstraint(np.eye(T.size), 0.0, np.inf),
        ],
        options={"maxiter": 3000, "gtol": 1e-7, "xtol": 1e-10},
    )  # fmt: skip
    assert -found.fun == pytest.approx(high.value, rel=2e-3)
    assert -found.fun <= high.value * (1.0 + 1e-6)


def test_no_random_function_beats_the_limit(blurred):
    rng = np.random.default_rng(3)
    high = strict_range(blurred, WEIGHT, 25.0)[1]
    for _ in range(200):
        f = truth(T) * np.exp(0.7 * rng.standard_normal(T.size))
        bound = high.coefficients @ (blurred.kernel @ f)
        assert WEIGHT @ f <= bound * (1.0 + 1e-9)  # the domination holds for every positive function


def test_between_the_grid_points(blurred):
    high = strict_range(blurred, WEIGHT, 3.0)[1]
    dense = np.linspace(0.0, 10.0, 6001)
    smooth = linear_data(T, kernel, blurred.values, np.full(12, 0.1))
    bell = np.exp(-0.5 * ((T - 4.0) / 1.1) ** 2)
    limit = strict_range(smooth, bell * np.gradient(T), 3.0)[1]
    assert uncovered(limit, kernel, lambda t: np.exp(-0.5 * ((t - 4.0) / 1.1) ** 2), dense) < 0.02
    assert uncovered(high, kernel, window, dense) > 0.03  # the edge of a box lies between two grid points


def test_confidence_limits_cover():
    rng = np.random.default_rng(5)
    data = linear_data(T, kernel, np.zeros(12), np.full(12, 0.1))
    upper = confidence_limit(data, WEIGHT, np.ones(T.size))
    lower = confidence_limit(data, WEIGHT, truth(T), side="lower")
    noise = 0.1 * rng.standard_normal((12, 20000))
    z = norm.ppf(0.95)
    for f in (truth(T), upper.extreme, lower.extreme, np.zeros(T.size), 20.0 * (np.abs(T - 4.0) < 0.1)):
        y = (data.kernel @ f)[:, None] + noise
        above = upper.coefficients @ y + z * 0.1 * np.linalg.norm(upper.coefficients)
        below = lower.coefficients @ y - z * 0.1 * np.linalg.norm(lower.coefficients)
        assert np.mean(above >= WEIGHT @ f) > 0.945
        assert np.mean(below <= WEIGHT @ f) > 0.945
    # exact at the least favourable function
    y = (data.kernel @ upper.extreme)[:, None] + noise
    above = upper.coefficients @ y + z * 0.1 * np.linalg.norm(upper.coefficients)
    assert np.mean(above >= WEIGHT @ upper.extreme) == pytest.approx(0.95, abs=0.006)


def test_correlated_noise_is_whitened():
    c = 0.01 * (0.5 * np.eye(12) + 0.5)
    rotation = np.linalg.qr(np.random.default_rng(0).standard_normal((12, 12)))[0]
    y = linear_data(T, kernel, np.zeros(12), c).kernel @ truth(T)
    a = strict_range(linear_data(T, kernel, y, c), WEIGHT, 2.0)[1]
    k = linear_data(T, kernel, y, c).kernel
    b = strict_range(linear_data(T, rotation @ k, rotation @ y, rotation @ c @ rotation.T), WEIGHT, 2.0)[1]
    assert a.value == pytest.approx(b.value, rel=1e-7)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_tikhonov(blurred, order):
    s = tikhonov(blurred, order)
    assert s.chi2 == pytest.approx(12.0, rel=1e-5)
    assert blurred.chi_square(s.values) == pytest.approx(12.0, rel=1e-5)
    assert np.max(np.abs(s.values - truth(T))) < 0.7
    fixed = tikhonov(blurred, order, strength=s.strength)
    assert fixed.values == pytest.approx(s.values, rel=1e-4, abs=1e-5)
    if order:
        assert s.windows.sum(axis=1) == pytest.approx(np.ones(T.size), abs=1e-6)
    softer = tikhonov(blurred, order, strength=10.0 * s.strength)
    assert softer.chi2 > s.chi2


def test_tikhonov_leaves_a_line_alone():
    line = 2.0 + 0.3 * T
    k = linear_data(T, kernel, np.zeros(12), np.ones(12)).kernel
    s = tikhonov(linear_data(T, kernel, k @ line, np.full(12, 0.1)), 2, strength=100.0)
    assert s.values == pytest.approx(line, abs=1e-5)


def test_backus_gilbert(blurred):
    exact = linear_data(T, kernel, blurred.kernel @ truth(T), np.full(12, 0.1))
    s = backus_gilbert(exact, [3.0, 5.0, 7.0])
    assert s.windows.sum(axis=1) == pytest.approx(np.ones(3), abs=1e-12)
    assert s.values == pytest.approx(s.windows @ truth(T), rel=1e-10)
    assert s.windows @ T == pytest.approx([3.0, 5.0, 7.0], abs=0.3)
    sharp, dull = backus_gilbert(exact, 5.0, 0.005), backus_gilbert(exact, 5.0, 0.5)
    width = [np.sum(q.windows[0] * (T - 5.0) ** 2) for q in (sharp, dull)]
    assert width[0] < width[1]
    assert sharp.covariance[0, 0] > dull.covariance[0, 0]


def test_guards(blurred):
    with pytest.raises(ValueError, match="increasing"):
        linear_data([1.0, 0.0], np.eye(2), [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="row of the kernel"):
        linear_data([0.0, 1.0], np.eye(3), [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive definite"):
        linear_data([0.0, 1.0], np.eye(2), [1.0, 1.0], -np.eye(2))
    with pytest.raises(ValueError, match="standard deviation"):
        linear_data([0.0, 1.0], np.eye(2), [1.0, 1.0], [1.0, -1.0])
    with pytest.raises(ValueError, match="shape"):
        strict_range(blurred, WEIGHT, 3.0, "round")
    with pytest.raises(ValueError, match="weight"):
        strict_range(blurred, WEIGHT[:-1], 3.0)
    with pytest.raises(ValueError, match="no function"):
        strict_range(linear_data([0.0, 1.0], np.eye(2), [-3.0, 1.0], [1.0, 1.0]), [1.0, 0.0], 4.0)
    blind = linear_data([0.0, 1.0], [[1.0, 0.0]], [1.0], [1.0])  # nothing is known about the second cell
    with pytest.raises(ValueError, match="do not limit"):
        confidence_limit(blind, [0.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="convex"):
        confidence_limit(blurred, WEIGHT, truth(T), shape="unimodal")
    with pytest.raises(ValueError, match="strength"):
        tikhonov(blurred, 2, strength=-1.0)
    with pytest.raises(ValueError, match="order"):
        tikhonov(blurred, 5)


@pytest.mark.parametrize("size", [(5, 12), (30, 8), (13, 61), (6, 40)])
def test_the_active_set_meets_the_conditions_of_an_optimum(size):
    """No column shortens the rest, those in use are at right angles to it; also with columns that depend on each other."""
    rng = np.random.default_rng(sum(size))
    for trial in range(40):
        columns = np.abs(rng.normal(1.0, 0.6, size)) if trial % 2 else rng.normal(0.0, 1.0, size)
        columns[:, 1] = columns[:, 0]  # twice the same
        columns[:, 3] = columns[:, 4] + 1e-9 * columns[:, 5]
        columns /= np.linalg.norm(columns, axis=0)
        inside = columns @ np.where(rng.random(size[1]) < 0.5, rng.random(size[1]), 0.0)
        target = inside if trial % 4 < 2 else rng.normal(0.0, 1.0, size[0])
        target /= np.linalg.norm(target)
        x = strict_limits._active_set(columns, target)
        rest = target - columns @ x
        gain = columns.T @ rest
        assert x.min() >= 0.0 and gain.max() < 1e-12 and np.abs(gain[x > 0.0]).max(initial=0.0) < 1e-12
        again, distance = strict_limits._positive_least_squares(columns, 60.0 * target)
        assert distance == pytest.approx(60.0 * np.linalg.norm(rest), abs=1e-7)  # columns 3 and 4 differ by 1e-9
        assert columns @ again == pytest.approx(60.0 * columns @ x, abs=1e-6)


@pytest.mark.parametrize("answer", ["no convergence", "a singular matrix", "a wrong solution"])
def test_limits_do_not_depend_on_the_solver_of_scipy(blurred, monkeypatch, answer):
    """Older releases of SciPy fail here on some processors."""
    cases = [(shape, smallest_chi_square(blurred, shape)[0] + 9.0) for shape in ("positive", "decreasing")]
    expected = [strict_range(blurred, WEIGHT, bound, shape) for shape, bound in cases]

    def failing(matrix, target, maxiter=None):
        if answer == "no convergence":
            raise RuntimeError("Maximum number of iterations reached.")
        if answer == "a singular matrix":
            raise np.linalg.LinAlgError("Matrix is singular.")
        return np.zeros(matrix.shape[1]), 1.0

    monkeypatch.setattr(strict_limits, "nnls", failing)
    for (shape, bound), both in zip(cases, expected, strict=True):
        for limit, before in zip(strict_range(blurred, WEIGHT, bound, shape), both, strict=True):
            assert limit.value == pytest.approx(before.value, abs=1e-8)
            assert limit.attained == pytest.approx(limit.value, abs=1e-6)


def test_what_no_datum_sees():
    blind = linear_data([0.0, 1.0, 2.0], [[1.0, 0.0, 0.0]], [5.0], [1.0])
    low, high = strict_range(blind, [1.0, 1.0, 0.0], 4.0)
    assert low.value == pytest.approx(3.0, abs=1e-8)  # the first cell alone; the second may be empty
    assert low.extreme == pytest.approx([3.0, 0.0, 0.0], abs=1e-8)
    assert high.value == np.inf and np.all(np.isnan(high.coefficients))
    # a function that cannot rise again is limited there too
    low, high = strict_range(blind, [1.0, 1.0, 0.0], 4.0, "decreasing")
    assert low.value == pytest.approx(3.0, abs=1e-8)
    assert high.value == pytest.approx(14.0, abs=1e-6)
    # the property may ignore what is not seen
    low, high = strict_range(blind, [1.0, 0.0, 0.0], 4.0)
    assert (low.value, high.value) == pytest.approx((3.0, 7.0), abs=1e-8)
