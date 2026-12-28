"""Friends of friends, angular momenta in a periodic box, the expected number of haloes."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.galaxies.halo_finder import friends_of_friends, halo_angular_momentum, halo_multiplicity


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
    assert halo_multiplicity(np.exp(0.61)) == pytest.approx(0.315, rel=1e-15)
    x = np.linspace(-1.2, 1.05, 200)
    f = halo_multiplicity(np.exp(-x))
    assert np.max(f) <= 0.315 and np.all(np.diff(f[x > -0.6]) < 0.0)
    assert np.log(halo_multiplicity(np.exp(-0.98))) == pytest.approx(-7.0, abs=0.3)
