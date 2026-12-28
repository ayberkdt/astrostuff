"""Spherical haloes and their spin: spheres of known size and rotation, and the statistics of many realizations."""

import numpy as np
import pytest

from kozmos.galaxies import SphericalHalo, friends_of_friends, halo_spin, spherical_haloes

BOX = 10.0


def _sphere(rng, n, radius):
    """Uniform sphere around the origin."""
    direction = rng.normal(size=(3, n))
    return direction / np.linalg.norm(direction, axis=0) * radius * rng.random(n) ** (1.0 / 3.0)


def _find(x, overdensity=200.0, minimum=500):
    groups = friends_of_friends(x, 0.2 * BOX / x.shape[1] ** (1.0 / 3.0), BOX, minimum=100)
    return spherical_haloes(x, BOX, overdensity, groups, minimum=minimum)


def test_a_sphere_at_the_corner_of_the_box():
    rng = np.random.default_rng(1)
    place = np.array([0.1, 9.95, 5.0])
    x = np.concatenate([_sphere(rng, 3000, 0.3) + place[:, None], rng.uniform(0.0, BOX, (3, 1000))], axis=1) % BOX
    (halo,) = _find(x)
    expected = (3.0 * 3000 / (4.0 * np.pi * 200.0 * 4.0)) ** (1.0 / 3.0)  # 4 particles per unit of volume on average
    assert halo.radius == pytest.approx(expected, rel=0.02)  # the outermost particle, a little inside
    assert np.sum(halo.members < 3000) == 3000
    gap = halo.centre - place
    assert np.linalg.norm(gap - BOX * np.round(gap / BOX)) < 0.3
    d = x[:, halo.members] - halo.centre[:, None]
    r = np.linalg.norm(d - BOX * np.round(d / BOX), axis=0)
    assert np.all(np.diff(r) >= 0) and r[-1] == pytest.approx(halo.radius, rel=1e-6)
    outside = np.setdiff1d(np.arange(x.shape[1]), halo.members)
    d = x[:, outside] - halo.centre[:, None]
    assert np.linalg.norm(d - BOX * np.round(d / BOX), axis=0).min() >= halo.radius * (1 - 1e-6)


def test_two_haloes_in_one_group_and_a_small_one_inside_a_large_one():
    rng = np.random.default_rng(2)

    # power law 1 / r^2 out to 0.9 and 0.7, centres 1.5 apart: the spheres of 200 times the mean density touch
    def halo(n, radius, centre):
        direction = rng.normal(size=(3, n))
        return direction / np.linalg.norm(direction, axis=0) * radius * rng.random(n) + np.array(centre)[:, None]

    x = np.concatenate([halo(6000, 0.9, [4.0, 5.0, 5.0]), halo(3000, 0.7, [5.5, 5.0, 5.0]), halo(300, 0.1, [4.0, 5.4, 5.0]),
                        rng.uniform(0.0, BOX, (3, 1000))], axis=1)  # fmt: skip
    found = _find(x, 100.0, minimum=200)
    assert len(found) == 2  # the third lies inside the first
    assert np.linalg.norm(found[0].centre - [4.0, 5.0, 5.0]) < 0.1
    assert np.linalg.norm(found[1].centre - [5.5, 5.0, 5.0]) < 0.1
    assert found[0].members.size > found[1].members.size


def _rotating(rng, n, rotation, dispersion):
    """Uniform sphere of radius 1 that turns around the z axis like a rigid body, with random velocities."""
    x = _sphere(rng, n, 1.0)
    x = x[:, np.argsort(np.linalg.norm(x, axis=0))]
    p = dispersion * rng.normal(size=(3, n)) + rotation * np.array([-x[1], x[0], np.zeros(n)])
    halo = SphericalHalo(np.full(3, 5.0), float(np.linalg.norm(x[:, -1])), np.arange(n))
    return x + 5.0, p, halo


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_spin_of_a_rigid_sphere(a):
    """J / M = 2 / 5 W R^2 with R = 1, and lambda' = J / (M sqrt(2 G M R)); G M = n mass_strength, lengths times a."""
    n, strength, rotation = 20_000, 1e-3, 1.5
    x, p, halo = _rotating(np.random.default_rng(3), n, rotation, 0.8)
    found = halo_spin(
        x, p, halo, BOX, a=a, hubble_ratio=1.0, mass_strength=strength, softening_length=0.01, bound=False
    )
    expected = 0.4 * rotation / np.sqrt(2.0 * n * strength * a)
    assert found.spin == pytest.approx(expected, abs=3.0 * found.error)
    assert found.error < 0.02 * expected
    assert found.offset < 0.02


def test_error_and_noise_against_many_realizations():
    rng = np.random.default_rng(4)
    keys = {"a": 1.0, "hubble_ratio": 0.0, "mass_strength": 5e-3, "softening_length": 0.01, "bound": False}
    for rotation in (0.0, 0.6):
        found = [halo_spin(*_rotating(rng, 1000, rotation, 0.9), BOX, **keys) for _ in range(300)]
        spin = np.array([f.spin for f in found])
        if rotation:
            assert np.std(spin) == pytest.approx(np.mean([f.error for f in found]), rel=0.15)
        else:  # nothing but noise: the root mean square is the noise
            assert np.sqrt(np.mean(spin**2)) == pytest.approx(np.mean([f.noise for f in found]), rel=0.08)


def test_particles_that_only_pass_by_are_left_out():
    rng = np.random.default_rng(5)
    keys = {"a": 1.0, "hubble_ratio": 0.0, "mass_strength": 5e-3, "softening_length": 0.01}
    x, p, halo = _rotating(rng, 4000, 0.5, 0.6)
    alone = halo_spin(x, p, halo, BOX, **keys)
    assert alone.bound_share == 1.0
    # escape velocity at the surface: sqrt(2 * 4000 * 5e-3) = 6.3
    fast = _sphere(rng, 200, 1.0)
    stream = np.array([1.0, 0.0, 0.0])[:, None] * 12.0 + rng.normal(size=(3, 200))
    y, q = np.concatenate([x, fast + 5.0], axis=1), np.concatenate([p, stream], axis=1)
    r = np.linalg.norm(y - 5.0, axis=0)
    order = np.argsort(r)
    mixed = SphericalHalo(halo.centre, float(r.max()), order)
    found = halo_spin(y, q, mixed, BOX, **keys)
    assert found.bound_share == pytest.approx(4000 / 4200)
    # the same angular momentum per bound particle, in units of the circular velocity of the larger mass
    assert found.spin == pytest.approx(alone.spin * np.sqrt(4000 / 4200), rel=1e-3)
    assert halo_spin(y, q, mixed, BOX, bound=False, **keys).spin != pytest.approx(found.spin, rel=0.05)


def test_input():
    x = np.random.default_rng(0).uniform(0.0, BOX, (3, 200))
    groups = friends_of_friends(x, 0.3, BOX)
    with pytest.raises(ValueError, match="shape"):
        spherical_haloes(x.T, BOX, 200.0, groups)
    with pytest.raises(ValueError, match="overdensity"):
        spherical_haloes(x, BOX, 1.0, groups)
    assert spherical_haloes(x, BOX, 200.0, groups) == []
    few = SphericalHalo(np.full(3, 5.0), 1.0, np.arange(5))
    with pytest.raises(ValueError, match="ten"):
        halo_spin(x, x, few, BOX, a=1.0, hubble_ratio=1.0, mass_strength=1.0, softening_length=0.01)
