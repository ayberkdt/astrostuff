"""Polynomial integrals of motion of mechanical systems, against systems whose integrals are published."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.mechanics.hidden_symmetry import lifted_metric, polynomial_integrals

RNG = np.random.default_rng(11)


def _cylindrical(q):
    out = np.zeros((3, 3), dtype=np.result_type(q, float))
    out[0, 0] = out[1, 1] = 1.0
    out[2, 2] = q[0] ** 2
    return out


def test_the_geodesics_of_the_lifted_metric_have_the_hamiltonian_of_the_system():
    def potential(q):
        return q[0] ** 2 * q[1] - np.cos(q[1])

    def kinetic(q):
        return np.array([[1.0 + q[1] ** 2, 0.3 * q[0]], [0.3 * q[0], 2.0]])

    def vector(q):
        return np.array([q[0] * q[1], np.sin(q[0])])

    metric = lifted_metric(potential, kinetic_metric=kinetic, vector_potential=vector, offset=3.0)
    for _ in range(5):
        q, p = RNG.normal(size=2) * 0.5, RNG.normal(size=2)
        lifted = np.append(p, 1.0)
        hamiltonian = 0.5 * lifted @ np.linalg.solve(metric(np.append(q, 0.7)), lifted)
        pi = p - vector(q)
        assert hamiltonian == pytest.approx(
            0.5 * pi @ np.linalg.solve(kinetic(q), pi) + potential(q) + 3.0, rel=1e-13, abs=0.0
        )


def _count(potential, q0, degrees, **options):
    """Irreducible integrals of every degree."""
    return [polynomial_integrals(potential, q0, d, **options).irreducible for d in degrees]


def test_free_particle_oscillators_and_the_kepler_problem():
    assert polynomial_integrals(lambda q: 0.0 * q[0], [0.3, -0.2], 1).dimension == 4  # 1, p_x, p_y, x p_y - y p_x
    assert _count(lambda q: q @ q, [0.3, -0.2], (1, 2)) == [1, 2]  # angular momentum; two more of Fradkin's tensor
    # frequencies 1 : 2, 1 : 3 and 1 : sqrt(2): the energies of the two motions, and one more if the ratio is rational
    assert _count(lambda q: q[0] ** 2 + 4.0 * q[1] ** 2, [0.3, -0.2], (1, 2, 3)) == [0, 2, 1]
    assert _count(lambda q: q[0] ** 2 + 2.0 * q[1] ** 2, [0.3, -0.2], (1, 2, 3, 4)) == [0, 1, 0, 0]
    # [Cariglia2014] Eq. (71), (72): angular momentum, Runge-Lenz vector
    kepler = polynomial_integrals(lambda q: -1.0 / np.sqrt(q @ q), [0.9, -0.5, 0.6], 2)
    assert _count(lambda q: -1.0 / np.sqrt(q @ q), [0.9, -0.5, 0.6], (1,)) == [3]
    assert kepler.irreducible == 3
    # 1, H, 3 components of L, their 6 products, 3 components of A
    assert kepler.dimension == 14


def test_the_runge_lenz_vector_is_in_the_space_found():
    found = polynomial_integrals(lambda q: -1.0 / np.sqrt(q @ q), [0.9, -0.5, 0.6], 2, extra=4)
    rows, target = [], []
    for _ in range(60):
        q, p = np.array([0.9, -0.5, 0.6]) + 0.02 * RNG.normal(size=3), RNG.normal(size=3)
        rows.append([found.value(i, q, p) for i in range(found.dimension)])
        target.append(np.cross(p, np.cross(q, p)) - q / np.linalg.norm(q))
    rows, target = np.array(rows), np.array(target)
    combination = np.linalg.lstsq(rows, target, rcond=None)[0]
    assert np.max(np.abs(rows @ combination - target)) < 1e-9
    known = np.linalg.lstsq(rows[:, : found.reducible], target, rcond=None)[0]
    assert np.max(np.abs(rows[:, : found.reducible] @ known - target)) > 1e-2


@pytest.mark.parametrize("n", [3, pytest.param(4, marks=pytest.mark.slow)])
def test_the_toda_chain_has_one_integral_of_every_degree(n):
    """[Cariglia2014] Eq. (333)-(337): traces of the powers 1 to n of the Lax matrix, for all coupling constants."""

    def potential(q):
        return sum(0.7**i * np.exp(2.0 * (q[i] - q[i + 1])) for i in range(n - 1))

    q0 = np.array([0.2, -0.3, 0.4, 0.1])[:n]
    # degree 2 is the energy itself, which counts as known
    assert _count(potential, q0, range(1, n + 1)) == [1, 0, 1, 1][:n]


def _cubic(alpha, beta, w1, w2, gamma):
    """[Conte2005] Eq. (4)."""

    def potential(q):
        singular = 0.5 * gamma / q[1] ** 2 if gamma else 0.0
        return 0.5 * (w1 * q[0] ** 2 + w2 * q[1] ** 2) + alpha * q[0] * q[1] ** 2 - beta / 3.0 * q[0] ** 3 + singular

    return potential


def _quartic(ratio, alpha, beta, gamma, w1, w2):
    """[Conte2005] Eq. (8), with A : B : C = ratio."""
    a, b, c = ratio

    def potential(q):
        singular = (0.5 * alpha / q[0] ** 2 if alpha else 0.0) + (0.5 * beta / q[1] ** 2 if beta else 0.0)
        quartic = c * q[0] ** 4 + b * q[0] ** 2 * q[1] ** 2 + a * q[1] ** 4
        return 0.5 * (w1 * q[0] ** 2 + w2 * q[1] ** 2) + quartic + singular - gamma * q[0]

    return potential


# [Conte2005] Eq. (5)-(7) and (9): "all seven cases are integrable ... with a second constant of the motion either
# quadratic or quartic in the momenta"; the degree in the last column
INTEGRABLE = {
    "SK": (_cubic(1.0, -1.0, 1.3, 1.3, 0.0), 2),
    "SK, singular term": (_cubic(1.0, -1.0, 1.3, 1.3, 0.4), 4),
    "KdV5": (_cubic(1.0, -6.0, 1.3, 0.7, 0.4), 2),
    "KK": (_cubic(1.0, -16.0, 11.2, 0.7, 0.4), 4),
    "1:2:1": (_quartic((1.0, 2.0, 1.0), 0.3, 0.4, 0.0, 1.3, 0.7), 2),
    "1:6:1": (_quartic((1.0, 6.0, 1.0), 0.3, 0.4, 0.0, 1.3, 1.3), 4),
    "1:6:8": (_quartic((1.0, 6.0, 8.0), 0.0, 0.4, 0.5, 2.8, 0.7), 4),
    "1:12:16": (_quartic((1.0, 12.0, 16.0), 0.3, 0.4, 0.0, 2.8, 0.7), 4),
}


@pytest.mark.parametrize("name", INTEGRABLE)
def test_all_integrable_henon_heiles_systems(name):
    potential, degree = INTEGRABLE[name]
    expected = [int(d == degree) for d in (1, 2, 3, 4)]
    assert _count(potential, [0.31, 0.63], (1, 2, 3, 4)) == expected


@pytest.mark.parametrize(
    "potential",
    [
        _cubic(1.0, 1.0, 1.0, 1.0, 0.0),
        _cubic(1.0, -1.0, 1.3, 0.9, 0.0),
        _cubic(1.0, -16.0, 3.0, 0.7, 0.0),
        _cubic(1.0, -3.0, 1.0, 1.0, 0.0),
        _quartic((1.0, 6.0, 1.0), 0.3, 0.4, 0.0, 1.3, 0.7),
        _quartic((1.0, 3.0, 1.0), 0.0, 0.0, 0.0, 1.0, 1.0),
    ],
    ids=["original", "SK detuned", "KK detuned", "ratio -3", "1:6:1 detuned", "1:3:1"],
)
def test_other_henon_heiles_systems_have_no_second_integral(potential):
    assert _count(potential, [0.31, 0.63], (1, 2, 3, 4)) == [0, 0, 0, 0]


W0, LARMOR, CHARGE = 0.8, 0.5, 1.0


def _trap(tau):
    """[Cariglia2014] Eq. (97)-(99): Coulomb attraction, oscillator and magnetic field; tau fixes the axial frequency."""
    wz = tau * np.hypot(W0, LARMOR)

    def potential(q):
        return 0.5 * (W0**2 * q[0] ** 2 + wz**2 * q[1] ** 2) - CHARGE / np.sqrt(q[0] ** 2 + q[1] ** 2)

    def vector(q):
        out = np.zeros(3, dtype=np.result_type(q, float))
        out[2] = LARMOR * q[0] ** 2
        return out

    return potential, {"kinetic_metric": _cylindrical, "vector_potential": vector, "ignorable": (2,)}, wz


@pytest.mark.parametrize(
    ("tau", "expected"), [(2.0, [0, 1, 0, 0]), (1.0, [0, 1, 0, 0]), (0.5, [0, 0, 0, 1]), (1.5, [0, 0, 0, 0])]
)
def test_a_charge_in_a_trap_has_a_third_integral_only_for_special_frequencies(tau, expected):
    potential, options, _ = _trap(tau)
    assert _count(potential, [0.9, 0.5, 0.2], (1, 2, 3, 4), **options) == expected


def _printed_quadratic(q, p, wz):
    """[Cariglia2014] Eq. (100)."""
    r, z = q[0], q[1]
    pr, pz, pf = p[0], p[1], p[2] - LARMOR * r**2
    distance = np.hypot(r, z)
    return z * pr**2 - r * pr * pz + z / r**2 * pf**2 + 2.0 * LARMOR * z * pf - W0**2 * r**2 * z - CHARGE * z / distance


def _printed_quartic(q, p, wz):
    """[Cariglia2014] Eq. (101)-(104)."""
    r, z, w0, wl, a = q[0], q[1], W0, LARMOR, CHARGE
    pr, pz, pf = p[0], p[1], p[2] - wl * r**2
    d = np.hypot(r, z)
    detuning = (w0**2 - 4.0 * wz**2 + wl**2) / 3.0
    out = r**2 * pz**4 - 2.0 * r * z * pr * pz**3 + z**2 * pr**2 * pz**2 + pf**4 / r**2 + pr**2 * pf**2
    out += (2.0 + z**2 / r**2) * pz**2 * pf**2 + 2.0 * wl * pf * (r**2 * pr**2 + (2.0 * r**2 + z**2) * pz**2)
    out += ((2.0 * wz**2 - w0**2) * z**2 * r**2 + 2.0 * wl**2 * r**4 - 2.0 * a * r**2 / d) * pz**2
    out += (2.0 / 3.0 * (2.0 * w0**2 - 5.0 * wz**2 + 2.0 * wl**2) * z**3 * r + 2.0 * a * z * r / d) * pz * pr
    out += (wl**2 * r**4 - detuning * z**4) * pr**2
    out += (2.0 * wz**2 * z**2 + (w0**2 - 5.0 * wl**2) * r**2 - detuning * z**4 / r**2 - 2.0 * a / d) * pf**2
    out -= (
        2.0 * wl * pf
        * (detuning * z**4 - 2.0 * wz**2 * z**2 * r**2 + (3.0 * wl**2 - w0**2) * r**4 + 2.0 * a * r**2 / d)
    )  # fmt: skip
    out += wz**4 * z**4 * r**2 + 2.0 * wz**2 * wl**2 * z**2 * r**4 - wl**2 * (3.0 * wl**2 - 4.0 * wz**2) * r**6
    out += 2.0 * a / d * (wz**2 * z**2 * r**2 - wl**2 * r**4) - a**2 / 2.0 * (z**2 - r**2) / (z**2 + r**2)
    return out


@pytest.mark.parametrize(
    ("tau", "degree", "printed"),
    [(2.0, 2, _printed_quadratic), (0.5, 4, _printed_quartic)],
    ids=["quadratic", "quartic"],
)
def test_the_printed_integrals_of_the_trap_are_in_the_space_found(tau, degree, printed):
    potential, options, wz = _trap(tau)
    q0 = np.array([0.9, 0.5, 0.2])
    found = polynomial_integrals(potential, q0, degree, extra=4, **options)
    rows, target = [], []
    for _ in range(80):
        q, p = q0 + RNG.normal(size=3) * [0.01, 0.01, 1.0], RNG.normal(size=3)
        rows.append([found.value(i, q, p) for i in range(found.dimension)])
        target.append(printed(q, p, wz))
    rows, target = np.array(rows), np.array(target)
    combination = np.linalg.lstsq(rows, target, rcond=None)[0]
    assert np.linalg.norm(rows @ combination - target) < 1e-11 * np.linalg.norm(target - target.mean())
    known = np.linalg.lstsq(rows[:, : found.reducible], target, rcond=None)[0]
    assert np.linalg.norm(rows[:, : found.reducible] @ known - target) > 1e-2 * np.linalg.norm(target - target.mean())


def test_the_zero_of_the_potential_does_not_matter():
    base = _cubic(1.0, -6.0, 1.3, 0.7, 0.0)
    for shift in (-50.0, 0.0, 1e4):
        found = polynomial_integrals(lambda q, s=shift: base(q) + s, [0.31, 0.63], 2)
        assert (found.dimension, found.irreducible) == (3, 1)


def test_misuse_is_refused():
    with pytest.raises(ValueError, match="shape"):
        polynomial_integrals(lambda q: q[0], 0.3)
    with pytest.raises(ValueError, match="degree"):
        polynomial_integrals(lambda q: q[0], [0.3, 0.1], 0)
    with pytest.raises(ValueError, match="ignorable"):
        polynomial_integrals(lambda q: q[0] ** 2 + q[1], [0.3, 0.1], 1, ignorable=(1,))
