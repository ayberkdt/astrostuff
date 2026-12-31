"""Numerical integration that keeps Noether's theorem: discretize the action, not the equations of motion.

An ordinary integrator replaces the equations of motion by difference equations, and what symmetry had conserved is
then conserved only up to the error of the method. A variational integrator discretizes one step earlier. The action over one
time step is replaced by a function of the end points, the discrete Lagrangian

    L_d(q_0, q_1) = ext h sum_i b_i L(q(c_i h), dq/dt(c_i h)),   q(0) = q_0, q(h) = q_1,

where q is a polynomial of degree s through q_0, q_1 and s - 1 interior points at which the sum is stationary. The sum of
L_d along a discrete path is made stationary, which gives the step in the form

    p_k = -D_1 L_d(q_k, q_{k+1}),   p_{k+1} = D_2 L_d(q_k, q_{k+1}).

What follows is exact, for every step size ([LeokShingel2011] sections 1.2, 1.3):

- the map (q, p) -> (q, p) is symplectic, so that the energy has a bounded error and no drift;
- the discrete theorem of Noether: if L_d is invariant under a symmetry, p . delta q is conserved to rounding. The polynomial
  follows every linear (affine) change of q, so that translations, rotations and all other linear symmetries of L are symmetries of
  L_d;
- with s Gauss or s + 1 Lobatto nodes the error of q and p is of order h^(2 s).

Nothing but the Lagrangian is needed; its first and second derivatives come from ``kozmos.core.taylor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.taylor import TaylorSeries, _exponents, taylor_variables
from kozmos.mechanics.lagrangian import Lagrangian
from kozmos.mechanics.noether import Generator

Array = NDArray[np.float64]
Quadrature = Literal["gauss", "lobatto"]
_EPS = float(np.finfo(float).eps)


@dataclass(frozen=True)
class DiscretePath:
    """A discrete path that makes the discrete action stationary.

    Attributes
    ----------
    t : ndarray, shape (K + 1,)
    q, p : ndarray, shape (K + 1, n)
        Positions and momenta.
    action : float
        Sum of the discrete Lagrangians.
    iterations : int
        Total number of Newton iterations.
    """

    t: Array
    q: Array
    p: Array
    action: float
    iterations: int


@lru_cache(maxsize=32)
def _rule(stages: int, quadrature: str) -> tuple[Array, Array, Array, Array]:
    """Nodes c, weights b, and the values and derivatives of the Lagrange polynomials of the control points at the nodes."""
    legendre = np.polynomial.legendre
    ends = legendre.Legendre.basis(stages).deriv().roots() if stages > 1 else np.zeros(0)
    lobatto = 0.5 * (np.concatenate([[-1.0], np.sort(np.real(ends)), [1.0]]) + 1.0)
    if quadrature == "gauss":
        x, w = legendre.leggauss(stages)
        nodes, weights = 0.5 * (x + 1.0), 0.5 * w
    else:
        nodes = lobatto
        weights = 1.0 / (stages * (stages + 1.0) * legendre.Legendre.basis(stages)(2.0 * lobatto - 1.0) ** 2)
    # control points at the Lobatto points: a well-conditioned set that contains both ends
    powers = np.linalg.inv(np.vander(lobatto, stages + 1, increasing=True))
    k = np.arange(stages + 1)
    value = np.vander(nodes, stages + 1, increasing=True) @ powers
    slope = np.where(k > 0, k * nodes[:, None] ** np.maximum(k - 1, 0), 0.0) @ powers
    return nodes, weights, value, slope


@lru_cache(maxsize=64)
def _pairs(size: int) -> tuple[NDArray, NDArray, Array]:
    """Indices (i, j) of the monomials x_i x_j in the order of a Taylor series, and the factor of the second derivative."""
    exponents = _exponents(size, 2)
    first = np.argmax(exponents > 0, axis=1)
    last = size - 1 - np.argmax(exponents[:, ::-1] > 0, axis=1)
    return first, last, np.where(first == last, 2.0, 1.0)


def _derivatives(lagrangian: Lagrangian, q: Array, v: Array, t: float) -> tuple[float, Array, Array]:
    """Value, gradient and matrix of second derivatives of L in (q, v)."""
    n = q.size
    x = taylor_variables(np.concatenate([q, v]), 2)
    result = lagrangian(x[:n], x[n:], t)
    if isinstance(result, np.ndarray) and result.size == 1:
        result = result.reshape(-1)[0]
    if not isinstance(result, TaylorSeries):
        raise ValueError("the Lagrangian does not depend on the state, or loses its derivatives")
    c = np.asarray(result.coefficients, dtype=float)
    gradient = c[1 : 2 * n + 1]
    second = np.zeros((2 * n, 2 * n))
    i, j, factor = _pairs(2 * n)
    second[i, j] = second[j, i] = factor * c[2 * n + 1 :]
    return float(c[0]), gradient, second


def _action_step(
    lagrangian: Lagrangian, points: Array, t: float, h: float, rule: tuple[Array, Array, Array, Array]
) -> tuple[float, Array, Array]:
    """Action sum of one step with gradient (s + 1, n) and second derivatives in the control points."""
    nodes, weights, value, slope = rule
    s1, n = points.shape
    total, gradient = 0.0, np.zeros((s1, n))
    hessian = np.zeros((s1, n, s1, n))
    for c, b, phi, dphi in zip(nodes, weights, value, slope, strict=True):
        level, first, second = _derivatives(lagrangian, phi @ points, dphi @ points / h, t + c * h)
        # d(q, v)/d(control point a) = (phi_a, dphi_a / h)
        lift = np.stack([phi, dphi / h])
        total += h * b * level
        gradient += h * b * np.einsum("xa,xi->ai", lift, first.reshape(2, n))
        hessian += h * b * np.einsum("xa,xiyj,yb->aibj", lift, second.reshape(2, n, 2, n), lift)
    return total, gradient, hessian


@source(
    "LeokShingel2011",
    where="section 2 (Galerkin variational integrators) and section 1.3 (discrete Noether theorem, variational error analysis) "
    "(arXiv:1102.2685 pages 3-5)",
    status="read",
    note="position-momentum form; the control points of the polynomial are the Lobatto points",
)
def variational_path(
    lagrangian: Lagrangian,
    q0: ArrayLike,
    p0: ArrayLike,
    step: float,
    steps: int,
    *,
    stages: int = 1,
    quadrature: Quadrature = "gauss",
    t0: float = 0.0,
) -> DiscretePath:
    """Follow a mechanical system with a variational integrator made from its Lagrangian.

    p_k = -D_1 L_d(q_k, q_{k+1}),  p_{k+1} = D_2 L_d(q_k, q_{k+1}),  L_d = ext h sum_i b_i L(q(c_i h), q'(c_i h), t_k + c_i h)

    Parameters
    ----------
    lagrangian : callable
        ``lagrangian(q, v, t)``, written with operations that ``kozmos.core.taylor`` supports.
    q0, p0 : array_like, shape (n,)
        Initial position and momentum dL/dv (``lagrangian.generalized_momenta``).
    step : float
        Step size h, positive or negative.
    steps : int
        Number of steps.
    stages : int, optional
        Degree s of the polynomial, default 1 (the implicit midpoint rule for "gauss", the leapfrog for "lobatto" and
        L = v^2 / 2 - V(q)). The order of the method is 2 s.
    quadrature : {"gauss", "lobatto"}, optional
        s Gauss nodes (default) or s + 1 Lobatto nodes.
    t0 : float, optional
        Initial time, default 0.

    Returns
    -------
    DiscretePath

    Raises
    ------
    ValueError
        If the Newton iteration does not converge: the step is too large, or L is degenerate (no inertia).

    References
    ----------
    [LeokShingel2011] sections 1.2, 1.3 and 2, after J. E. Marsden and M. West (2001).

    Validity
    --------
    Regular Lagrangians, dL/dv solvable for v. The step must resolve the motion. For a Lagrangian that depends on time the
    scheme stays symplectic and keeps the symmetries, but the energy changes as it should.

    Verification
    ------------
    tests/unit/test_variational.py: orders 2, 4, 6 for both rules on a Kepler orbit; the leapfrog step by step; angular
    momentum to rounding for coarse steps; symplecticity of the map; motions that start from rest, against exact ones.
    """
    q, p = np.asarray(q0, dtype=float), np.asarray(p0, dtype=float)
    if q.ndim != 1 or q.shape != p.shape:
        raise ValueError("q0 and p0 must have the same shape (n,)")
    if stages < 1 or steps < 0 or step == 0.0 or not np.isfinite(step):
        raise ValueError("stages must be at least 1, steps not negative and the step a number other than zero")
    if quadrature not in ("gauss", "lobatto"):
        raise ValueError("quadrature must be 'gauss' or 'lobatto'")
    rule = _rule(stages, quadrature)
    n, s1 = q.size, stages + 1
    fractions = _rule(stages, "lobatto")[0][:, None]
    qs, ps, total, count = [q], [p], 0.0, 0
    points = np.tile(q, (s1, 1))
    for k in range(steps):
        t = t0 + k * step
        if k == 0:  # a straight line with the velocity of the start
            velocity = _velocity(lagrangian, q, p, t)
            points = q + fractions * step * velocity
        else:  # continue the last polynomial
            points = q + points - points[0]
        points[0] = q
        scale = float(np.max(np.abs(p)))
        last = np.inf
        for _ in range(50):
            action, gradient, hessian = _action_step(lagrangian, points, t, step, rule)
            residual = gradient[:-1].copy()
            residual[0] += p
            size = float(np.max(np.abs(residual)))
            matrix = hessian[:-1, :, 1:, :].reshape(stages * n, stages * n)
            try:
                change = np.linalg.solve(matrix, -residual.ravel()).reshape(stages, n)
            except np.linalg.LinAlgError as error:
                raise ValueError("the discrete Lagrangian is degenerate at this step") from error
            points[1:] += change
            count += 1
            # The iteration has done what it can when the rest no longer falls. The result counts if the rest is small against
            # the momentum or, for a body that starts from rest, if the points no longer move.
            slack = 1e-6 * np.ptp(points, axis=0) + 100.0 * _EPS * np.max(np.abs(points), axis=0)
            settled = size < 1e-11 * scale or bool(np.all(np.abs(change) <= slack))
            if size <= 1e-15 * scale or (settled and size >= 0.25 * last):
                break
            last = size
        else:
            raise ValueError(f"the step from t = {t:g} could not be solved: use a smaller step")
        if not np.all(np.isfinite(points)):
            raise ValueError(f"the step from t = {t:g} diverged: use a smaller step")
        action, gradient, _ = _action_step(lagrangian, points, t, step, rule)
        q, p = points[-1].copy(), gradient[-1]
        total += action
        qs.append(q)
        ps.append(p)
    return DiscretePath(t0 + step * np.arange(steps + 1), np.array(qs), np.array(ps), total, count)


def _velocity(lagrangian: Lagrangian, q: Array, p: Array, t: float) -> Array:
    """Solve dL/dv = p."""
    v = np.zeros_like(q)
    n = q.size
    for _ in range(50):
        _, gradient, second = _derivatives(lagrangian, q, v, t)
        try:
            change = np.linalg.solve(second[n:, n:], p - gradient[n:])
        except np.linalg.LinAlgError as error:
            raise ValueError("the Lagrangian is degenerate: the momentum does not determine the velocity") from error
        v = v + change
        # what the rounding of p and dL/dv makes of the velocity; in a magnetic field it does not vanish with v
        rounding = np.abs(np.linalg.inv(second[n:, n:])) @ (np.abs(p) + np.abs(gradient[n:]))
        if np.all(np.abs(change) <= 1e-12 * np.max(np.abs(v)) + 100.0 * _EPS * rounding):
            return v
    raise ValueError("the momentum could not be converted to a velocity")


@source(
    "LeokShingel2011",
    where="section 1.3, discrete Noether's theorem: J . xi = <-D_1 L_d, xi_Q(q_k)> (arXiv:1102.2685 page 4)",
    status="read",
)
def discrete_noether_charge(path: DiscretePath, generator: Generator) -> Array:
    """Compute the quantity that a symmetry conserves along a discrete path.

    J_k = p_k . delta q(q_k),  p_k = -D_1 L_d(q_k, q_{k+1})

    Parameters
    ----------
    path : DiscretePath
        From ``variational_path``.
    generator : callable
        ``generator(q, v, t)``, the variation delta q of the symmetry, as in ``kozmos.mechanics.noether``. It must not depend on
        v, which is passed as NaN.

    Returns
    -------
    ndarray, shape (K + 1,)
        Constant to rounding if the Lagrangian is invariant and delta q is linear (or affine) in q.

    Raises
    ------
    ValueError
        If the generator depends on the velocity: such symmetries (time translation) are not symmetries of the discrete
        Lagrangian.

    References
    ----------
    [LeokShingel2011] section 1.3.

    Validity
    --------
    Point symmetries without a boundary term.

    Verification
    ------------
    tests/unit/test_variational.py: linear and angular momentum of three bodies, the axial angular momentum in a
    galactic potential; a change that is no symmetry is seen.
    """
    nothing = np.full(path.q.shape[1], np.nan)
    charge = np.array(
        [
            np.dot(p, np.asarray(generator(q, nothing, float(t)), dtype=float))
            for t, q, p in zip(path.t, path.q, path.p, strict=True)
        ]
    )
    if not np.all(np.isfinite(charge)):
        raise ValueError("the variation depends on the velocity: it is no symmetry of the discrete Lagrangian")
    return charge


@source(
    "LeokShingel2011",
    where="section 1.2: the map is symplectic (arXiv:1102.2685 page 3)",
    status="read",
    note="the matrix follows from the second derivatives of the discrete Lagrangian by the theorem on implicit functions",
)
def variational_step_matrix(
    lagrangian: Lagrangian, path: DiscretePath, index: int, *, stages: int = 1, quadrature: Quadrature = "gauss"
) -> Array:
    """Compute the derivative of one step of a variational integrator with respect to its initial state.

    M = d(q_{k+1}, p_{k+1}) / d(q_k, p_k),  M^T Omega M = Omega

    Parameters
    ----------
    lagrangian, stages, quadrature
        As in ``variational_path``.
    path : DiscretePath
        A path made with these arguments.
    index : int
        k.

    Returns
    -------
    ndarray, shape (2 n, 2 n)
        Products of these matrices give the linear stability of an orbit.

    References
    ----------
    [LeokShingel2011] section 1.2.

    Validity
    --------
    As ``variational_path``.

    Verification
    ------------
    tests/unit/test_variational.py: M^T Omega M = Omega to rounding; difference quotients of ``variational_path``.
    """
    steps = len(path.t) - 1
    if not 0 <= index < steps:
        raise ValueError("the index must name a step of the path")
    h = float(path.t[index + 1] - path.t[index])
    n = path.q.shape[1]
    rule = _rule(stages, quadrature)
    q, p, t = path.q[index], path.p[index], float(path.t[index])
    points = q + _rule(stages, "lobatto")[0][:, None] * (path.q[index + 1] - q)
    for _ in range(50):
        _, gradient, hessian = _action_step(lagrangian, points, t, h, rule)
        residual = gradient[:-1].copy()
        residual[0] += p
        matrix = hessian[:-1, :, 1:, :].reshape(stages * n, stages * n)
        change = np.linalg.solve(matrix, -residual.ravel()).reshape(stages, n)
        points[1:] += change
        if np.max(np.abs(change)) <= 1e-13 * (np.max(np.abs(points)) + 1e-300):
            break
    _, _, hessian = _action_step(lagrangian, points, t, h, rule)
    # H_{0..s-1, 1..s} dX + H_{0..s-1, 0} dq + (dp, 0, ...) = 0;  dp' = H_{s, 1..s} dX + H_{s, 0} dq
    right = np.zeros((stages * n, 2 * n))
    right[:, :n] = hessian[:-1, :, 0, :].reshape(stages * n, n)
    right[:n, n:] = np.eye(n)
    inner = -np.linalg.solve(hessian[:-1, :, 1:, :].reshape(stages * n, stages * n), right)
    out = np.zeros((2 * n, 2 * n))
    out[:n] = inner[-n:]
    out[n:] = hessian[-1, :, 1:, :].reshape(n, stages * n) @ inner
    out[n:, :n] += hessian[-1, :, 0, :]
    return out
