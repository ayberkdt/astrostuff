"""Friends of friends, angular momenta in a periodic box, the expected number of haloes."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.power_spectrum import linear_power, top_hat_sigma
from kozmos.galaxies.halo_finder import (
    bound_members,
    corrected_halo_size,
    friends_of_friends,
    halo_angular_momentum,
    halo_multiplicity,
)


def _brute_force(x, length, box):
    """Labels by repeated merging, for comparison."""
    d = x[:, :, None] - x[:, None, :]
    d -= box * np.round(d / box)
    linked = np.sum(d**2, axis=0) <= length**2
    label = np.arange(x.shape[1])
    while True:
        new = np.array([label[row].min() for row in linked])
        if np.array_equal(new, label):
            return label
        label = new


def test_groups_agree_with_brute_force():
    rng = np.random.default_rng(1)
    for box in (1.0, 50.0):
        x = np.concatenate(
            [rng.uniform(size=(3, 250)), np.mod(rng.normal(size=(3, 60)) * 0.03 + 0.98, 1.0)], axis=1
        ) * box  # fmt: skip
        found = friends_of_friends(x, 0.05 * box, box, minimum=2)
        label = _brute_force(x, 0.05 * box, box)
        expected = {frozenset(np.flatnonzero(label == v)) for v in np.unique(label) if np.sum(label == v) >= 2}
        assert {frozenset(found.members(i)) for i in range(len(found))} == expected
        assert np.all(np.diff(found.sizes) <= 0) and found.sizes.sum() == found.order.size
    assert found.sizes[0] >= 40  # the cluster across the corner of the box is one group
    assert len(friends_of_friends(x, 0.05 * box, box, minimum=1000)) == 0


def test_a_chain_is_one_group_and_a_gap_separates():
    x = np.zeros((3, 30))
    x[0] = np.arange(30) * 0.02
    assert friends_of_friends(x, 0.0201, 1.0).sizes.tolist() == [30]
    x[0, 22:] += 0.01
    assert friends_of_friends(x, 0.0201, 1.0, minimum=5).sizes.tolist() == [22, 8]
    with pytest.raises(ValueError, match="linking length"):
        friends_of_friends(x, 0.6, 1.0)
    with pytest.raises(ValueError, match="shape"):
        friends_of_friends(x.T, 0.1, 1.0)


def test_a_rotating_sphere_across_the_border():
    rng = np.random.default_rng(2)
    box, radius = 10.0, 0.8
    d = rng.normal(size=(3, 4000))
    d *= radius * rng.uniform(size=4000) ** (1.0 / 3.0) / np.linalg.norm(d, axis=0)
    omega = np.array([0.3, -0.2, 0.9])
    momentum = np.cross(omega, d, axis=0) + np.array([5.0, -3.0, 1.0])[:, None]
    centre = np.array([0.1, 9.9, 5.0])
    found, spin = halo_angular_momentum(np.mod(centre[:, None] + d, box), momentum, box)
    distance = found - centre - d.mean(axis=1)
    assert np.max(np.abs(distance - box * np.round(distance / box))) < 1e-12
    # (r^2 - r r) averaged over the sphere: 2/5 radius^2 omega
    assert np.allclose(spin, 0.4 * radius**2 * omega, atol=0.02 * radius**2)
    q = d - d.mean(axis=1)[:, None]
    assert np.allclose(spin, (np.sum(q**2) * np.eye(3) - q @ q.T) @ omega / 4000, atol=1e-13)
    with pytest.raises(ValueError, match="same shape"):
        halo_angular_momentum(d, momentum[:, 1:], box)


def test_the_multiplicity_function():
    """[Jenkins2001] Eq. (9): largest value 0.315 at ln(1 / sigma) = -0.61, Fig. 7: ln f = -8 near 0.98."""
    assert halo_multiplicity(np.exp(0.61)) == pytest.approx(0.315, rel=1e-15, abs=0.0)
    x = np.linspace(-1.2, 1.05, 200)
    f = halo_multiplicity(np.exp(-x))
    assert np.max(f) <= 0.315 and np.all(np.diff(f[x > -0.6]) < 0.0)
    assert np.log(halo_multiplicity(np.exp(-0.98))) == pytest.approx(-7.0, abs=0.3)


def test_two_multiplicity_functions():
    """[Warren2006] Fig. 2, cosmology of Eq. (1): the fit of Jenkins et al. lies 0.23 below at 1e10 solar masses / h, at most
    0.11 above, at 3e11, and crosses between 3e12 and 6e12."""
    power = linear_power(0.3, 0.7, 0.04 * 0.7**2, 1.0, 0.9)
    mass = np.geomspace(1e10, 1e14, 81)
    sigma = top_hat_sigma((3.0 * mass / (4.0 * np.pi * 0.3 * 2.7754e11)) ** (1.0 / 3.0) / 0.7, power)
    ratio = halo_multiplicity(sigma) / halo_multiplicity(sigma, fit="warren") - 1.0
    assert ratio[0] == pytest.approx(-0.23, abs=0.02)
    assert np.max(ratio) == pytest.approx(0.11, abs=0.01)
    assert mass[np.argmax(ratio)] == pytest.approx(3e11, rel=0.2)
    assert np.all(ratio[(mass > 1e11) & (mass < 3e12)] > 0.0) and np.all(ratio[mass > 6e12] < 0.0)
    assert halo_multiplicity(1.0, fit="warren") == pytest.approx(0.7234 * 1.2538 * np.exp(-1.1982), rel=1e-15, abs=0.0)
    with pytest.raises(ValueError, match="jenkins"):
        halo_multiplicity(1.0, fit="press")


def test_size_of_a_halo_of_few_particles():
    assert corrected_halo_size(32) == 28.0  # 32^0.6 = 8
    assert corrected_halo_size(np.array([1, 1024])).tolist() == [0.0, 1008.0]  # 1024^0.6 = 64
    assert corrected_halo_size(400) == pytest.approx(389.0, abs=0.1)
    with pytest.raises(ValueError, match="at least one"):
        corrected_halo_size(0)


# --------------------------------------------------------------------------------------
# Particles that only pass by
# --------------------------------------------------------------------------------------


def _energies(x, p, inside, box, a, hubble, strength, soft):
    """Energy of every particle relative to the group of the chosen ones: the formula written out, particle by particle."""
    centre = x[:, inside].mean(axis=1)
    velocity = p / a + a * hubble * x  # physical; the origin drops out below
    mean = velocity[:, inside].mean(axis=1)
    out = []
    for i in range(x.shape[1]):
        others = np.flatnonzero(inside & (np.arange(x.shape[1]) != i))
        r = np.sqrt(np.sum((x[:, others] - x[:, [i]]) ** 2, axis=0) + soft**2)
        out.append(0.5 * np.sum((velocity[:, i] - mean) ** 2) - strength / a * np.sum(1.0 / r))
    assert np.all(np.abs(x - centre[:, None]) < 0.5 * box)
    return np.array(out)


def _plummer(rng, n, scale, strength, a):
    """Plummer sphere of n particles in equilibrium: comoving positions and a^2 dx/dt (no expansion)."""
    r = scale / np.sqrt(rng.uniform(size=n) ** (-2.0 / 3.0) - 1.0)
    keep = r < 5.0 * scale
    r[~keep] = scale
    d = rng.normal(size=(3, n))
    d *= r / np.linalg.norm(d, axis=0)
    # speed in units of the escape speed: density g(q) = q^2 (1 - q^2)^(7/2)
    q = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        trial, height = rng.uniform(size=todo.size), 0.1 * rng.uniform(size=todo.size)
        good = height < trial**2 * (1.0 - trial**2) ** 3.5
        q[todo[good]] = trial[good]
        todo = todo[~good]
    escape = np.sqrt(2.0 * strength * n / (a * np.sqrt(r**2 + scale**2)))
    v = rng.normal(size=(3, n))
    v *= q * escape / np.linalg.norm(v, axis=0)
    return d, a * v


def test_fast_particles_are_removed_from_a_cluster_in_equilibrium():
    rng = np.random.default_rng(3)
    box, a, strength, n = 100.0, 0.5, 2e-3, 1500
    d, p = _plummer(rng, n, 1.0, strength, a)
    p -= p.mean(axis=1)[:, None]
    escape = np.sqrt(2.0 * strength * n / (a * np.sqrt(1.0 + np.sum(d[:, :100] ** 2, axis=0))))
    fast = rng.normal(size=(3, 100))
    fast *= (
        1.5 * escape / np.linalg.norm(fast, axis=0) * a
    )  # at the places of the first 100, 1.5 times the escape speed
    x = np.concatenate([d, d[:, :100] + 0.01], axis=1)
    momentum = np.concatenate([p, fast], axis=1)
    where = np.array([99.7, 0.2, 50.0])[:, None]  # across the border of the box
    kwargs = {"a": a, "hubble_ratio": 0.0, "mass_strength": strength, "softening_length": 0.05}
    found = bound_members(np.mod(where + x, box), momentum + 3.0, box, **kwargs)
    assert not np.any(found[n:])
    assert found[:n].sum() >= n - 8  # sampling noise: some particles near the escape speed are lost with the fast ones
    energy = _energies(x, momentum, found, box, a, 0.0, strength, 0.05)
    assert np.all(energy[found] <= 1e-12) and np.all(energy[~found] >= -1e-12)


def test_the_expansion_of_the_box_counts():
    """Particles at rest in comoving coordinates recede from each other: bound only if the group is dense enough.

    In a uniform sphere that expands with the box a particle at the radius r has the energy
    H^2 r^2 / 2 - g N (3 R^2 - r^2) / (2 R^3) (a = 1), which is zero at the edge if H^2 = 2 g N / R^3. A faster expansion
    removes the outer shell; the rest has the same density and loses its own outer shell, until only a chance clump of the
    random points is left, whose density exceeds the mean by the square of the factor.
    """
    rng = np.random.default_rng(4)
    n, radius, strength = 3000, 2.0, 1e-3
    d = rng.normal(size=(3, n))
    d *= radius * rng.uniform(size=n) ** (1.0 / 3.0) / np.linalg.norm(d, axis=0)
    critical = np.sqrt(2.0 * strength * n / radius**3)
    rest = np.zeros((3, n))

    def bound(hubble):
        return bound_members(
            d + 50.0, rest, 100.0, a=1.0, hubble_ratio=hubble, mass_strength=strength, softening_length=1e-3
        )

    assert bound(0.9 * critical).all()
    left = [bound(factor * critical).sum() for factor in (1.2, 1.5, 2.0)]
    assert left[0] < 0.05 * n and left[1] < 0.01 * n and left[2] < 0.003 * n
    r = np.linalg.norm(d, axis=0)
    inside = np.ones(n, dtype=bool)
    exact = 0.5 * (critical * r) ** 2 - strength * n * (3.0 * radius**2 - r**2) / (2.0 * radius**3)
    assert np.allclose(
        _energies(d, rest, inside, 100.0, 1.0, critical, strength, 1e-3), exact, atol=0.06 * np.ptp(exact)
    )


def test_the_result_is_consistent_and_lowers_the_energy():
    """Random groups: members bound, others not, and the total energy is below that of the whole group."""
    rng = np.random.default_rng(5)
    changed = 0
    for _ in range(30):
        n, a, hubble = int(rng.integers(3, 40)), rng.uniform(0.2, 1.0), rng.uniform(0.0, 2.0)
        x, p = rng.normal(size=(3, n)) + 10.0, rng.normal(size=(3, n)) * rng.uniform(0.2, 2.0)
        strength, soft = rng.uniform(0.02, 0.4), 0.05
        found = bound_members(x, p, 40.0, a=a, hubble_ratio=hubble, mass_strength=strength, softening_length=soft)
        if not found.any():
            continue
        changed += 0 < found.sum() < n
        energy = _energies(x, p, found, 40.0, a, hubble, strength, soft)
        assert np.all(energy[found] <= 1e-10) and np.all(energy[~found] >= -1e-10)

        def total(inside, x=x, p=p, a=a, hubble=hubble, strength=strength):
            v = p[:, inside] / a + a * hubble * x[:, inside]
            r = np.sqrt(np.sum((x[:, inside, None] - x[:, None, inside]) ** 2, axis=0) + 0.05**2)
            pairs = np.sum(1.0 / r[np.triu_indices(r.shape[0], 1)])
            return 0.5 * np.sum((v - v.mean(axis=1)[:, None]) ** 2) - strength / a * pairs

        assert total(found) <= total(np.ones(n, dtype=bool)) + 1e-10
    assert changed >= 8


def test_two_particles():
    """Relative speed v at the distance r: each moves with v / 2, so they are kept if v^2 / 8 < g / (a r)."""
    x = np.array([[1.0, 1.5], [0.0, 0.0], [0.0, 0.0]])
    kwargs = {"a": 1.0, "hubble_ratio": 0.0, "mass_strength": 1.0, "softening_length": 1e-6}
    for factor, kept in ((0.999, True), (1.001, False)):
        v = factor * np.sqrt(8.0 / 0.5)
        p = np.array([[0.0, 0.0], [0.0, v], [0.0, 0.0]])
        assert bound_members(x, p, 10.0, **kwargs).tolist() == [kept, kept]
    assert bound_members(x[:, :1], p[:, :1], 10.0, **kwargs).tolist() == [False]
    with pytest.raises(ValueError, match="same shape"):
        bound_members(x, p[:, :1], 10.0, **kwargs)
