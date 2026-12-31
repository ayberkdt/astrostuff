"""kozmos.mechanics.variational: order of accuracy, the discrete Noether theorem, symplecticity."""

import numpy as np
import pytest
from scipy.special import ellipj, ellipk

from kozmos.galaxies import miyamoto_nagai_potential
from kozmos.mechanics import (
    discrete_noether_charge,
    leapfrog_dkd_step,
    leapfrog_kdk_step,
    planar_rotation_generator,
    translation_generator,
    variational_path,
    variational_step_matrix,
)

ECCENTRICITY = 0.6
START = np.array([1.0 - ECCENTRICITY, 0.0])
MOMENTUM = np.array([0.0, np.sqrt((1.0 + ECCENTRICITY) / (1.0 - ECCENTRICITY))])


def kepler(q, v, t):
    return 0.5 * (v[0] ** 2 + v[1] ** 2) + 1.0 / np.sqrt(q[0] ** 2 + q[1] ** 2)


@pytest.mark.parametrize("quadrature", ["gauss", "lobatto"])
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_order_is_twice_the_number_of_stages(stages, quadrature):
    """Error after one period of an orbit with e = 0.6, for 200 and 400 steps."""
    errors = []
    for steps in (200, 400):
        path = variational_path(
            kepler, START, MOMENTUM, 2.0 * np.pi / steps, steps, stages=stages, quadrature=quadrature
        )
        errors.append(np.hypot(np.linalg.norm(path.q[-1] - START), np.linalg.norm(path.p[-1] - MOMENTUM)))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2 * stages, abs=0.12)


def test_lowest_members_are_the_leapfrog_and_the_midpoint_rule():
    def force(q, t):
        return -np.sin(q)

    def pendulum(q, v, t):
        return 0.5 * v[0] ** 2 + np.cos(q[0])

    h, q, v = 0.3, np.array([1.1]), np.array([0.2])
    lobatto = variational_path(pendulum, q, v, h, 40, quadrature="lobatto")
    gauss = variational_path(pendulum, q, v, h, 40)
    x, u = q.copy(), v.copy()
    y, w = q.copy(), v.copy()
    for k in range(40):
        x, u = leapfrog_kdk_step(x, u, 0.0, h, force)[:2]
        middle = y + 0.5 * h * w
        for _ in range(60):  # implicit midpoint rule by iteration
            middle = y + 0.5 * h * (w + 0.5 * h * force(middle, 0.0))
        y, w = y + h * (w + 0.5 * h * force(middle, 0.0)), w + h * force(middle, 0.0)
        assert np.allclose([lobatto.q[k + 1], lobatto.p[k + 1]], [x, u], atol=1e-12)
        assert np.allclose([gauss.q[k + 1], gauss.p[k + 1]], [y, w], atol=1e-12)
    assert not np.allclose(leapfrog_dkd_step(q, v, 0.0, h, force)[0], lobatto.q[1], atol=1e-6)


def _three_bodies(masses):
    pairs = [(0, 1), (0, 2), (1, 2)]

    def lagrangian(q, v, t):
        x, u = q.reshape(3, 2), v.reshape(3, 2)
        kinetic = sum(0.5 * masses[i] * (u[i, 0] ** 2 + u[i, 1] ** 2) for i in range(3))
        return kinetic + sum(
            masses[i] * masses[j] / np.sqrt((x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2 + 0.01)
            for i, j in pairs
        )

    return lagrangian


def _turn_all(q, v, t):
    x = q.reshape(3, 2)
    return np.stack([-x[:, 1], x[:, 0]], axis=1).ravel()


def test_discrete_noether_theorem_for_three_bodies():
    """Momentum and angular momentum stay constant to rounding for steps so coarse that the orbits are wrong."""
    masses = np.array([1.0, 0.7, 0.3])
    q0 = np.array([0.0, 0.1, 1.0, 0.0, -0.4, 0.9])
    v0 = np.array([0.1, -0.2, 0.0, 0.8, -0.9, -0.1])
    p0 = np.repeat(masses, 2) * v0
    lagrangian = _three_bodies(masses)
    path = variational_path(lagrangian, q0, p0, 0.1, 40, stages=2)
    better = variational_path(lagrangian, q0, p0, 0.05, 80, stages=3)
    assert np.max(np.abs(path.q[-1] - better.q[-1])) > 1e-5  # not an accurate path
    for generator in (translation_generator([1, 0] * 3), translation_generator([0, 1] * 3), _turn_all):
        charge = discrete_noether_charge(path, generator)
        assert np.ptp(charge) < 5e-13
    # a rotation of one body alone is no symmetry
    charge = discrete_noether_charge(path, lambda q, v, t: np.concatenate([_turn_all(q, v, t)[:2], np.zeros(4)]))
    assert np.ptp(charge) > 1e-2


def test_energy_is_not_conserved_but_does_not_drift():
    path = variational_path(kepler, START, MOMENTUM, 2.0 * np.pi / 100, 3000)  # 30 periods
    energy = 0.5 * np.sum(path.p**2, axis=1) - 1.0 / np.linalg.norm(path.q, axis=1)
    error = np.abs(energy + 0.5)
    assert 1e-3 < error.max() < 5e-2
    assert error[-1000:].max() < 1.02 * error[:1000].max()
    momentum = discrete_noether_charge(path, planar_rotation_generator())
    assert np.ptp(momentum) < 1e-11


def test_axial_angular_momentum_in_a_galaxy():
    """The disc of Miyamoto and Nagai: only the rotation about its axis is a symmetry."""

    def lagrangian(q, v, t):
        radius = np.sqrt(q[0] ** 2 + q[1] ** 2)
        return 0.5 * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) - miyamoto_nagai_potential(radius, q[2], 1.0, 1.0, 0.2)

    path = variational_path(lagrangian, [2.0, 0.0, 0.3], [0.1, 0.5, 0.2], 0.2, 150, stages=2, quadrature="lobatto")
    about_z = discrete_noether_charge(path, lambda q, v, t: np.array([-q[1], q[0], 0.0]))
    about_x = discrete_noether_charge(path, lambda q, v, t: np.array([0.0, -q[2], q[1]]))
    assert np.ptp(about_z) < 1e-13
    assert np.ptp(about_x) > 0.1


@pytest.mark.parametrize(("stages", "quadrature"), [(1, "gauss"), (2, "lobatto"), (3, "gauss")])
def test_the_step_is_symplectic(stages, quadrature):
    def lagrangian(q, v, t):  # a mass matrix that depends on the position, a magnetic term and an explicit time
        kinetic = 0.5 * (1.0 + 0.3 * q[1] ** 2) * v[0] ** 2 + 0.5 * v[1] ** 2 + 0.2 * v[0] * v[1]
        return kinetic + 0.4 * (q[0] * v[1] - q[1] * v[0]) - (0.5 + 0.1 * np.sin(t)) * (q[0] ** 2 + q[1] ** 4)

    q0, p0, h = np.array([0.7, -0.4]), np.array([0.3, 0.8]), 0.25
    options = {"stages": stages, "quadrature": quadrature}
    path = variational_path(lagrangian, q0, p0, h, 3, t0=0.6, **options)
    omega = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    product = np.eye(4)
    for k in range(3):
        m = variational_step_matrix(lagrangian, path, k, **options)
        assert np.max(np.abs(m.T @ omega @ m - omega)) < 1e-13
        product = m @ product
    small = 1e-6
    for i in range(4):
        shift = small * np.eye(4)[i]
        ends = []
        for sign in (1.0, -1.0):
            x = variational_path(lagrangian, q0 + sign * shift[:2], p0 + sign * shift[2:], h, 3, t0=0.6, **options)
            ends.append(np.concatenate([x.q[-1], x.p[-1]]))
        assert np.allclose((ends[0] - ends[1]) / (2.0 * small), product[:, i], atol=1e-8)
    with pytest.raises(ValueError, match="index"):
        variational_step_matrix(lagrangian, path, 3)


@pytest.mark.parametrize(
    ("stages", "quadrature", "error"), [(1, "gauss", 2e-3), (2, "lobatto", 2e-6), (3, "gauss", 1e-9)]
)
def test_a_pendulum_that_is_released_from_rest(stages, quadrature, error):
    """Its momentum is zero at the start and at every turning point, so nothing there may be measured in units of it."""
    modulus = np.sin(1.0)  # released at 2 rad: sin(theta / 2) = k sn(K - t, k)
    quarter = float(ellipk(modulus**2))
    path = variational_path(
        lambda q, v, t: 0.5 * v[0] ** 2 + np.cos(q[0]),
        [2.0],
        [0.0],
        quarter / 20,
        200,
        stages=stages,
        quadrature=quadrature,
    )
    exact = 2.0 * np.arcsin(modulus * ellipj(quarter - path.t, modulus**2)[0])
    assert np.max(np.abs(path.q[:, 0] - exact)) < error
    assert np.max(np.abs(path.p[::40, 0])) < 3.0 * error  # the turning points


def test_bodies_at_rest():
    """Free fall over a short time far from the origin, and a charge at rest in a magnetic field, where p is not zero."""
    drop = variational_path(lambda q, v, t: v @ v - 2.0 * 9.81 * q[1], [6.4e6, 100.0], [0.0, 0.0], 0.01, 100)
    assert drop.q[-1] == pytest.approx([6.4e6, 100.0 - 0.5 * 9.81], abs=1e-9)

    def charge(q, v, t):
        return 0.5 * (v @ v) + 1.5 * (q[0] * v[1] - q[1] * v[0])

    q0 = np.array([0.7, -0.3])
    still = variational_path(charge, q0, 1.5 * np.array([-q0[1], q0[0]]), 0.1, 50, stages=2)
    assert np.max(np.abs(still.q - q0)) < 1e-13


def test_the_matrix_of_a_long_step():
    """Three Newton iterations and more are needed; the derivative must be that of the step itself."""
    options = {"stages": 3, "quadrature": "gauss"}

    def lagrangian(q, v, t):
        return 0.5 * v[0] ** 2 + np.cos(q[0])

    path = variational_path(lagrangian, [1.0], [0.8], 1.5, 1, **options)
    matrix, small = variational_step_matrix(lagrangian, path, 0, **options), 1e-5
    for i in range(2):
        ends = [
            variational_path(lagrangian, [1.0 + s * (i == 0)], [0.8 + s * (i == 1)], 1.5, 1, **options)
            for s in (small, -small)
        ]
        slope = [
            (ends[0].q[-1, 0] - ends[1].q[-1, 0]) / (2.0 * small),
            (ends[0].p[-1, 0] - ends[1].p[-1, 0]) / (2.0 * small),
        ]
        assert matrix[:, i] == pytest.approx(slope, abs=1e-8)


def test_running_back_returns_to_the_start():
    there = variational_path(kepler, START, MOMENTUM, 0.05, 100, stages=2)
    back = variational_path(kepler, there.q[-1], there.p[-1], -0.05, 100, stages=2, t0=5.0)
    assert np.allclose(back.q[-1], START, atol=1e-11)
    assert back.t[-1] == pytest.approx(0.0, abs=1e-12)
    assert back.action == pytest.approx(-there.action, rel=1e-11)


def test_what_cannot_be_integrated_is_reported():
    with pytest.raises(ValueError, match="degenerate"):
        variational_path(lambda q, v, t: v[0] * q[0] ** 2 - q[0] ** 3, [1.0], [0.0], 0.1, 1)
    with pytest.raises(ValueError, match="negative number"):  # the step leaves the domain of the potential
        variational_path(lambda q, v, t: 0.5 * v[0] ** 2 - q[0] ** 1.5, [0.1], [0.0], 3.0, 5)
    with pytest.raises(ValueError, match="stages"):
        variational_path(kepler, START, MOMENTUM, 0.1, 1, stages=0)
    with pytest.raises(ValueError, match="quadrature"):
        variational_path(kepler, START, MOMENTUM, 0.1, 1, quadrature="simpson")
    with pytest.raises(ValueError, match="same shape"):
        variational_path(kepler, START, [1.0], 0.1, 1)
    path = variational_path(kepler, START, MOMENTUM, 0.1, 2)
    with pytest.raises(ValueError, match="velocity"):
        discrete_noether_charge(path, lambda q, v, t: v)
