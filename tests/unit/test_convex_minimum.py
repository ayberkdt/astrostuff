"""Certified minima: known solutions, an independent solver, and bounds that hold for unfinished searches."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from kozmos.limits import CertifiedMinimum, DenseConditions, EmptyRegionError, minimize_convex, point_inside


class Balls:
    """Intersection of balls: r_j^2 - |x - m_j|^2 >= 0."""

    def __init__(self, centres, radii):
        self.m, self.r = np.atleast_2d(np.asarray(centres, float)), np.asarray(radii, float)
        self.reach = np.max(np.abs(self.m) + self.r[:, None], axis=0)

    def values(self, x):
        return self.r**2 - np.sum((x - self.m) ** 2, axis=1)

    def conditions(self, x):
        size = x.size
        return DenseConditions(self.values(x), -2.0 * (x - self.m), np.tile(-2.0 * np.eye(size), (len(self.r), 1, 1)))


def _quadratic(q, a):
    return lambda x, _: (float((x - a) @ q @ (x - a)), 2.0 * q @ (x - a), 2.0 * q)


def test_nearest_point_of_a_ball():
    # the point of the unit ball that is nearest to (3, 4) is (0.6, 0.8), at the distance 4
    found = minimize_convex(_quadratic(np.eye(2), np.array([3.0, 4.0])), Balls([[0, 0]], [1]), np.zeros(2), gap=1e-9)
    assert np.allclose(found.point, [0.6, 0.8], atol=1e-5)
    assert found.lower_bound <= 16.0 <= found.value + 1e-12
    assert found.value - found.lower_bound < 1e-9
    # the multiplier is the derivative of the minimum with respect to the square of the radius: (5 - R)^2, dR^2 = 2 R dR
    assert found.multipliers[0] == pytest.approx(4.0, rel=1e-5)


def test_minimum_inside_the_set():
    a = np.array([0.1, -0.2, 0.05])
    found = minimize_convex(
        _quadratic(np.diag([1.0, 5.0, 0.1]), a), Balls([[0, 0, 0]], [1]), np.full(3, 0.3), gap=1e-10
    )
    assert np.allclose(found.point, a, atol=1e-4) and found.value < 1e-10


@pytest.mark.parametrize("seed", range(6))
def test_against_a_general_solver(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    root = rng.normal(size=(n, n))
    q, a = root @ root.T + 0.1 * np.eye(n), rng.normal(size=n) * 3.0
    region = Balls(rng.normal(size=(3, n)) * 0.3, [1.2, 1.5, 1.4])
    matrix, limit = rng.normal(size=(2, n)), np.array([-0.4, -0.3])
    start = point_inside(region, np.zeros(n), (matrix, limit))
    found = minimize_convex(_quadratic(q, a), region, start, rows=(matrix, limit), gap=1e-9)
    other = minimize(
        lambda x: (x - a) @ q @ (x - a),
        np.zeros(n),
        jac=lambda x: 2.0 * q @ (x - a),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": region.values, "jac": lambda x: -2.0 * (x - region.m)},
            {"type": "ineq", "fun": lambda x: matrix @ x - limit, "jac": lambda x: matrix},
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    assert region.values(other.x).min() > -1e-7 and np.min(matrix @ other.x - limit) > -1e-7
    assert found.value == pytest.approx(other.fun, rel=1e-6, abs=1e-8)
    assert found.lower_bound <= other.fun * (1.0 + 1e-6) + 1e-8


def test_a_convex_function_below_a_limit():
    # largest x + y with x^2 + 4 y^2 <= 1: sqrt(1 + 1/4)
    flat = np.zeros((2, 2))
    found = minimize_convex(
        lambda x, _: (-float(x.sum()), -np.ones(2), flat),
        Balls([[0, 0]], [10]),
        np.zeros(2),
        ceiling=(_quadratic(np.diag([1.0, 4.0]), np.zeros(2)), 1.0),
        gap=1e-10,
    )
    assert -found.value == pytest.approx(np.sqrt(1.25), rel=1e-8)
    assert -found.lower_bound >= np.sqrt(1.25)


def test_the_bound_holds_for_an_unfinished_search():
    objective, region = _quadratic(np.eye(2), np.array([3.0, 4.0])), Balls([[0, 0]], [1])
    bounds = []
    for steps in range(8):
        found = minimize_convex(objective, region, np.array([0.1, -0.5]), gap=1e-12, maximum_steps=steps)
        assert isinstance(found, CertifiedMinimum)
        assert found.lower_bound <= 16.0 <= found.value + 1e-12
        bounds.append(found.lower_bound)
    assert bounds[-1] > 15.99 and np.all(np.diff(bounds) >= -1e-9)
    early = minimize_convex(objective, region, np.zeros(2), stop=lambda x: objective(x, False)[0] < 20.0)
    assert early.value < 20.0 and early.lower_bound <= 16.0


def test_starting_points():
    region = Balls([[0, 0]], [1])
    with pytest.raises(EmptyRegionError, match="starting point"):
        minimize_convex(_quadratic(np.eye(2), np.zeros(2)), region, np.array([2.0, 0.0]))
    rows = (np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([0.9, 0.2]))
    x = point_inside(region, np.zeros(2), rows)
    assert region.values(x).min() > 0.0 and np.all(rows[0] @ x > rows[1])
    with pytest.raises(EmptyRegionError, match="exclude"):
        point_inside(region, np.zeros(2), (np.array([[1.0, 0.0]]), np.array([1.1])))
