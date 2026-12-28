"""Persistent homology against bodies with known features, the other counts of this package, and Gaussian statistics."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from kozmos.cosmology import gaussian_random_field
from kozmos.topology import (
    betti_curves,
    betti_numbers,
    bottleneck_distance,
    component_persistence,
    gaussian_critical_points,
    persistence_diagram,
    wasserstein_distance,
    wrapping_rank,
)


def _grid(n=20):
    return np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2] * 3, indexing="ij"))


def _random(shape, seed, smoothing=0.0):
    field = np.random.default_rng(seed).normal(size=shape)
    return gaussian_filter(field, smoothing, mode="wrap") if smoothing else field


def test_a_ball_a_ring_and_a_shell():
    """Bodies of density 3 in space of density 1: one feature of life 2 each, beside the whole."""
    x, y, z = _grid()
    r = np.sqrt(x**2 + y**2 + z**2)
    bodies = {
        0: (r < 3) | ((x - 7) ** 2 + y**2 + z**2 < 4),  # a second ball
        1: (np.sqrt(x**2 + y**2) - 6) ** 2 + z**2 < 5,
        2: (r > 4) & (r < 7),
    }
    for dimension, body in bodies.items():
        found = persistence_diagram(np.where(body, 3.0, 1.0))
        assert len(found) == 2
        assert found.of_dimension(dimension, least=1.0)[-1].tolist() == [3.0, 1.0]
        assert found.of_dimension(0)[0].tolist() == [3.0, -np.inf]
        assert field_values(np.where(body, 3.0, 1.0), found)


def field_values(field, found):
    """The voxels of the diagram have the values that it gives."""
    flat = np.append(np.asarray(field).ravel(), found.death[found.death_cell == -1][:1])
    return np.array_equal(flat[found.birth_cell], found.birth) and np.array_equal(flat[found.death_cell], found.death)


def test_features_that_never_end_are_those_of_the_box():
    for shape, numbers in (((7, 8), [1, 2, 1]), ((5, 6, 7), [1, 3, 3, 1])):
        for corners in (True, False):
            field = _random(shape, 3)
            box = persistence_diagram(field, corners=corners)
            assert np.sum(~np.isfinite(box.death)) == 1 and box.winding_levels.size == 0
            torus = persistence_diagram(field, periodic=True, corners=corners)
            endless = torus.dimension[~np.isfinite(torus.death)]
            assert np.bincount(endless).tolist() == numbers


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("shape", "smoothing"), [((15, 17), 0.0), ((9, 11, 10), 0.0), ((16, 15, 17), 1.2)])
def test_betti_numbers_at_every_level(shape, smoothing, periodic):
    """Counting the living features gives the Betti numbers, which are computed without persistence."""
    field = _random(shape, 1, smoothing)
    levels = np.quantile(field, np.linspace(0.02, 0.98, 17))
    found = persistence_diagram(field, periodic=periodic).betti_numbers(levels)
    assert np.array_equal(found[:, : field.ndim + 1], betti_curves(field, levels, periodic=periodic))


def test_components_alone():
    for corners in (True, False):
        field = _random((14, 13, 12), 5, 0.8)
        reference = component_persistence(field, periodic=True, corners=corners)
        found = persistence_diagram(field, periodic=True, corners=corners).of_dimension(0)
        assert np.array_equal(np.sort(found[:, 0]), np.sort(reference.birth))
        assert np.array_equal(np.sort(found[:, 1]), np.sort(reference.death))


def test_rising_and_falling_levels():
    field = _random((9, 8, 10), 2)
    up, down = persistence_diagram(field, falling=False), persistence_diagram(-field)
    assert np.array_equal(up.birth, -down.birth) and np.array_equal(up.death, -down.death)
    levels = np.linspace(-1.0, 1.0, 5)
    assert np.array_equal(up.betti_numbers(levels), down.betti_numbers(-levels))


def test_the_levels_at_which_a_region_winds():
    """[a bisection with wrapping_rank]: the region winds in at least k directions above the k-th level, not below."""
    for corners in (True, False):
        field = _random((18, 18, 18), 7, 1.5)
        levels = persistence_diagram(field, periodic=True, corners=corners).winding_levels
        assert levels.size == 3 and np.all(np.diff(levels) <= 0)
        for k, level in enumerate(levels, 1):
            assert wrapping_rank(field >= level, corners=corners) >= k
            assert wrapping_rank(field > level, corners=corners) < k


def test_a_tube_that_winds_twice():
    """Its surroundings have torsion: homology modulo two differs from rational homology.

    By Lefschetz duality the number of cavities is 3 minus the rank of the windings of the tube, here (2, 0, 0): rank one
    over the rational numbers, zero modulo two. The Euler characteristic is the same.
    """
    corners = [(0, 2, 2), (6, 2, 2), (6, 4, 2), (12, 4, 2), (12, 4, 5), (14, 4, 5), (14, 2, 5), (16, 2, 5), (16, 2, 2)]
    tube = np.zeros((8, 8, 8), dtype=bool)
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        steps = max(abs(p - q) for p, q in zip(a, b, strict=True))
        for t in range(steps):
            tube[tuple((p + (q - p) * t // steps) % 8 for p, q in zip(a, b, strict=True))] = True
    assert wrapping_rank(tube, corners=False) == 1
    outside = np.where(tube, 0.0, 1.0)
    assert betti_numbers(outside > 0.5, periodic=True) == (1, 3, 2, 0)
    assert persistence_diagram(outside, periodic=True).betti_numbers([0.5]).tolist() == [[1, 4, 3, 0]]


def test_equal_values():
    field = np.round(2.0 * _random((10, 11, 9), 4))
    levels = np.unique(field)
    found = persistence_diagram(field, periodic=True)
    assert np.all(found.persistence > 0)
    assert np.array_equal(found.betti_numbers(levels), betti_curves(field, levels, periodic=True))
    flat = persistence_diagram(np.ones((4, 4, 4)))
    assert len(flat) == 1 and flat.birth[0] == 1.0


def test_extrema_of_gaussian_fields():
    """Numbers of maxima and minima: [GayPichonPogosyan2012] Eq. (42), (44), (76), first terms."""
    ell = 3.0
    for shape, error in (((400, 400), 0.05), ((90, 90, 90), 0.06)):
        k2 = sum(np.meshgrid(*[(2.0 * np.pi * np.fft.fftfreq(n)) ** 2 for n in shape], indexing="ij"))
        noise = np.fft.fftn(np.random.default_rng(len(shape)).normal(size=shape)) * np.exp(-0.5 * k2 * ell**2)
        field = np.fft.ifftn(noise).real
        power = np.exp(-k2 * ell**2)
        scale = np.sqrt(np.sum(power * k2) / np.sum(power * k2**2))
        expected = gaussian_critical_points(scale, len(shape)) * field.size
        maxima = persistence_diagram(field, periodic=True).of_dimension(0)
        minima = persistence_diagram(field, periodic=True, falling=False).of_dimension(0)
        assert 0.5 * (len(maxima) + len(minima)) == pytest.approx(expected[0], rel=error)
        assert maxima[0, 0] == field.max() and minima[0, 0] == field.min()


def test_density_of_critical_points_from_random_matrices():
    """Kac and Rice: n = <|det H|> p(gradient = 0), with the covariance of the second derivatives of an isotropic field."""
    rng = np.random.default_rng(11)
    n = 400_000
    for d in (2, 3):
        # variances for sigma_2 = 1: <h_11^2> = 3 / (d (d + 2)), <h_11 h_22> = <h_12^2> = 1 / (d (d + 2))
        unit = 1.0 / (d * (d + 2))
        h = np.zeros((n, d, d))
        common = np.sqrt(unit) * rng.normal(size=n)
        for i in range(d):
            h[:, i, i] = common + np.sqrt(2.0 * unit) * rng.normal(size=n)
            for j in range(i):
                h[:, i, j] = h[:, j, i] = np.sqrt(unit) * rng.normal(size=n)
        values = np.linalg.eigvalsh(h)
        weight = np.abs(np.prod(values, axis=1)) * (d / (2.0 * np.pi)) ** (0.5 * d)
        rising = np.sum(values > 0, axis=1)
        found = [np.mean(weight * (rising == k)) for k in range(d + 1)]
        assert found == pytest.approx(gaussian_critical_points(1.0, d), rel=0.02)


def test_distances_by_hand():
    a = [[3.0, 1.0], [2.0, 1.8], [5.0, -np.inf]]
    b = [[3.5, 1.2], [5.25, -np.inf]]
    assert bottleneck_distance(a, b) == pytest.approx(0.5)
    assert wasserstein_distance(a, b, 1.0) == pytest.approx(0.5 + 0.1 + 0.25)
    assert wasserstein_distance(a, b) == pytest.approx(np.sqrt(0.5**2 + 0.1**2 + 0.25**2))
    assert bottleneck_distance(a, a) == wasserstein_distance(a, a) == 0.0
    assert bottleneck_distance(a[:2], np.empty((0, 2))) == pytest.approx(1.0)
    assert bottleneck_distance(a[2:], b[1:]) == pytest.approx(0.25)
    assert bottleneck_distance(a, a[:2]) == wasserstein_distance(a, a[:2]) == np.inf
    # two points far apart must both use the diagonal
    assert bottleneck_distance([[1.0, 0.0]], [[9.0, 8.0]]) == pytest.approx(0.5)


def test_stability():
    """The diagrams of two fields differ by no more than the fields (Cohen-Steiner, Edelsbrunner, Harer)."""
    field = _random((14, 14, 14), 8, 1.0)
    rng = np.random.default_rng(9)
    for size in (1e-3, 0.03, 0.1):
        other = field + size * rng.uniform(-1.0, 1.0, field.shape)
        largest = np.max(np.abs(other - field))
        first, second = persistence_diagram(field, periodic=True), persistence_diagram(other, periodic=True)
        for k in range(4):
            assert bottleneck_distance(first.of_dimension(k), second.of_dimension(k)) <= largest * (1 + 1e-12)


def test_percolation_of_the_two_sides():
    """In a Gaussian field dense and empty regions behave alike; the levels differ by the scatter of one field."""
    field = gaussian_random_field(lambda k: np.exp(-((2.0 * k) ** 2)), 48, 48.0, rng=np.random.default_rng(1))
    dense = persistence_diagram(field, periodic=True, corners=False).winding_levels / field.std()
    empty = persistence_diagram(field, periodic=True, corners=False, falling=False).winding_levels / field.std()
    assert np.all(dense > 0.8) and np.all(empty < -0.8)
    assert dense[0] == pytest.approx(-empty[0], abs=0.3)


def test_input():
    with pytest.raises(ValueError, match="dimensions"):
        persistence_diagram(np.zeros(5))
    with pytest.raises(ValueError, match="too small"):
        persistence_diagram(np.zeros((2, 5)), periodic=True)
    with pytest.raises(ValueError, match="finite"):
        persistence_diagram(np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="scale"):
        gaussian_critical_points(0.0, 3)
    with pytest.raises(ValueError, match="dimension"):
        gaussian_critical_points(1.0, 4)
    with pytest.raises(ValueError, match="power"):
        wasserstein_distance([[1.0, 0.0]], [[1.0, 0.0]], 0.5)
    with pytest.raises(ValueError, match="births"):
        bottleneck_distance([[np.nan, 0.0]], [[1.0, 0.0]])
