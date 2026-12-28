"""Euler characteristic, Betti numbers and windings of regions of a grid."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from kozmos.topology.cubical import (
    betti_curves,
    betti_numbers,
    cell_counts,
    component_lengths,
    component_persistence,
    euler_characteristic,
    wrapping_rank,
)


def _ball(n, radius, centre=None):
    x = np.arange(n) - (n - 1) / 2 if centre is None else np.arange(n) - centre
    return x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2 <= radius**2


def _ring(n=15, radius=4.5, thickness=1.6):
    x = np.arange(n) - (n - 1) / 2
    rho = np.hypot(x[:, None], x[None, :])
    return (rho[:, :, None] - radius) ** 2 + x[None, None, :] ** 2 <= thickness**2


# ------------------------------------------------------------------ bodies with known numbers


def test_cells_of_one_cube_and_of_the_torus():
    one = np.zeros((3, 4, 5), dtype=bool)
    one[1, 1, 1] = True
    assert cell_counts(one) == cell_counts(one, periodic=True) == (8, 12, 6, 1)
    assert cell_counts(one[1]) == (4, 4, 1)
    full = np.ones((3, 4, 5), dtype=bool)
    assert cell_counts(full, periodic=True) == (60, 180, 180, 60)
    assert cell_counts(full) == (4 * 5 * 6, 3 * 5 * 6 + 4 * 4 * 6 + 4 * 5 * 5, 4 * 4 * 5 + 3 * 5 * 5 + 3 * 4 * 6, 60)


@pytest.mark.parametrize("periodic", [False, True])
def test_known_bodies(periodic):
    n = 15
    empty = np.zeros((n, n, n), dtype=bool)
    ball, shell = _ball(n, 5.0), _ball(n, 5.0) & ~_ball(n, 2.5)
    ring = _ring()
    two = _ball(n, 2.0, 3.0) | _ball(n, 2.0, 11.0)
    expected = [
        (empty, (0, 0, 0, 0)),
        (ball, (1, 0, 0, 0)),
        (shell, (1, 0, 1, 0)),
        (ring, (1, 1, 0, 0)),
        (two, (2, 0, 0, 0)),
    ]
    for body, betti in expected:
        assert betti_numbers(body, periodic=periodic) == betti
        assert euler_characteristic(body, periodic=periodic) == betti[0] - betti[1] + betti[2]
    assert betti_numbers(~empty, periodic=periodic) == ((1, 3, 3, 1) if periodic else (1, 0, 0, 0))


def test_rod_sheet_and_network_of_a_periodic_box():
    n = 8
    rod, sheet = np.zeros((2, n, n, n), dtype=bool)
    rod[3:5, 3:5, :] = True
    sheet[3:5] = True
    grid = np.zeros((n, n, n), dtype=bool)
    grid[0, 0, :] = grid[0, :, 0] = grid[:, 0, 0] = True
    assert (betti_numbers(rod, periodic=True), wrapping_rank(rod)) == ((1, 1, 0, 0), 1)
    assert (betti_numbers(sheet, periodic=True), wrapping_rank(sheet)) == ((1, 2, 1, 0), 2)
    assert (betti_numbers(grid, periodic=True), wrapping_rank(grid)) == ((1, 3, 0, 0), 3)
    # the space around them
    assert betti_numbers(~rod, periodic=True) == (1, 3, 2, 0)  # a circle times a torus with a hole
    assert betti_numbers(~sheet, periodic=True) == (1, 2, 1, 0)
    # without identified sides they are balls
    assert betti_numbers(rod) == betti_numbers(sheet) == betti_numbers(grid) == (1, 0, 0, 0)


def test_a_spiral_closes_only_after_two_turns():
    """A diagonal filament of slope 1/2 returns to itself after going around one axis twice: one direction, (2, 1)."""
    n = 8
    spiral = np.zeros((n, n), dtype=bool)
    for k in range(4 * n):
        spiral[k % n, (k // 2) % n] = True
    assert betti_numbers(spiral, periodic=True)[0] == 1
    assert wrapping_rank(spiral) == 1


def test_corners_connect_the_region_and_not_the_empty_space():
    chain = np.zeros((6, 6), dtype=bool)
    chain[1, 1] = chain[2, 2] = chain[3, 1] = chain[2, 0] = True
    assert betti_numbers(chain) == (1, 1, 0)  # a ring of four pixels around one empty pixel
    assert wrapping_rank(np.eye(5, dtype=bool)) == 1 and wrapping_rank(np.eye(5, dtype=bool), corners=False) == 0


# ------------------------------------------------------------------ exact results of percolation theory


def test_windings_of_a_region_and_of_the_space_around_it_are_dual():
    """In two dimensions the two ranks add up to 2 for every region."""
    rng = np.random.default_rng(4)
    for _ in range(200):
        region = rng.random((9, 7)) < rng.uniform(0.2, 0.8)
        assert wrapping_rank(region) + wrapping_rank(~region, corners=False) == 2


def test_wrapping_probability_at_the_percolation_threshold():
    """[NewmanZiff2001] Eq. (15): 0.690473725 for either axis; page 12: threshold 0.59274621 of the square lattice."""
    rng = np.random.default_rng(21)
    runs = 2500
    ranks = np.array([wrapping_rank(rng.random((40, 40)) < 0.59274621, corners=False) for _ in range(runs)])
    error = np.sqrt(0.69 * 0.31 / runs)
    assert np.mean(ranks >= 1) == pytest.approx(0.690473725, abs=4 * error)
    assert np.mean(ranks == 2) == pytest.approx(1.0 - 0.690473725, abs=4 * error)  # the "cross", by duality


# ------------------------------------------------------------------ functions of a threshold


def test_betti_curves_of_a_field_with_two_peaks():
    x = np.arange(20.0)
    peaks = np.maximum(3.0 - np.hypot(x[:, None] - 5, x[None, :] - 5), 2.0 - np.hypot(x[:, None] - 5, x[None, :] - 14))
    assert betti_curves(peaks, [3.5, 2.5, 1.5]).tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    with pytest.raises(ValueError, match="finite"):
        betti_curves(np.full((4, 4), np.nan), [0.0])


def test_persistence_of_a_line():
    f = np.array([0.0, 5.0, 1.0, 3.0, 2.5, 4.0, -1.0])
    p = component_persistence(f)
    assert p.birth.tolist() == [5.0, 4.0, 3.0] and p.death.tolist() == [-np.inf, 1.0, 2.5]
    assert p.peak.ravel().tolist() == [1, 5, 3] and p.persistence[1] == 3.0
    assert component_persistence(f, smallest=1.0).birth.tolist() == [5.0, 4.0]
    # on a circle the two ends touch: nothing changes for the peaks, and the path over the ends is the lower one
    assert component_persistence(f, periodic=True).death.tolist() == [-np.inf, 1.0, 2.5]


def test_persistence_counts_the_components():
    rng = np.random.default_rng(9)
    f = gaussian_filter(rng.normal(size=(20, 22, 18)), 1.2, mode="wrap")
    for periodic in (False, True):
        p = component_persistence(f, periodic=periodic)
        for t in np.quantile(f, [0.5, 0.8, 0.95, 0.99]):
            assert np.count_nonzero((p.birth >= t) & (p.death < t)) == betti_numbers(f >= t, periodic=periodic)[0]
        assert np.array_equal(f[tuple(p.peak.T)], p.birth)


def test_bad_input_is_rejected():
    with pytest.raises(TypeError, match="boolean"):
        betti_numbers(np.ones((3, 3)))
    with pytest.raises(ValueError, match="two or three"):
        betti_numbers(np.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="too small"):
        betti_numbers(np.ones((2, 5), dtype=bool), periodic=True)
    with pytest.raises(ValueError, match="too small"):
        component_persistence(np.ones((2, 5)), periodic=True)
    with pytest.raises(ValueError, match="finite"):
        component_persistence(np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="one to three"):
        component_persistence(np.ones((2, 2, 2, 2)))


def test_lengths_of_components():
    m = np.zeros((12, 9, 7), dtype=bool)
    m[2:5, 3, 3] = m[8, 1:8, 5] = True
    assert component_lengths(m).tolist() == [[3, 1, 1], [1, 7, 1]]
    # through the side of the box: 4 + 3 cells along the first axis
    m[:] = False
    m[[8, 9, 10, 11, 0, 1, 2], 4, 4] = True
    assert component_lengths(m, periodic=True).tolist() == [[7, 1, 1]]
    assert sorted(component_lengths(m).tolist()) == [[3, 1, 1], [4, 1, 1]]
    # a staircase that is longer than the box and closes nowhere: 12 cells, then 5 more beside them
    m[:] = False
    m[:, 2, 2] = True
    m[11, 2, 2] = False
    m[10, 2:5, 2] = m[10:, 4, 2] = m[:5, 4, 2] = True
    assert component_lengths(m, periodic=True, corners=False).tolist() == [[17, 3, 1]]
    assert wrapping_rank(m, corners=False) == 0
    # closed: no end along the first axis, and as wide as it is along the second
    m[:, 2, 2] = True
    assert component_lengths(m, periodic=True, corners=False).tolist() == [[np.inf, 3, 1]]
    assert component_lengths(np.zeros((4, 5), dtype=bool)).shape == (0, 2)


@pytest.mark.parametrize("corners", [False, True])
def test_a_long_component_before_one_that_winds(corners):
    """While a region grows, a component is as long as the box no later than one winds around it."""
    rng = np.random.default_rng(4)
    for _ in range(10):
        field = rng.normal(size=(12, 12, 12))
        levels = np.sort(field, axis=None)[::-1]
        winds = next(t for t in levels[200:] if wrapping_rank(field >= t, corners=corners))
        long = next(
            t for t in levels[100:] if component_lengths(field >= t, periodic=True, corners=corners).max() >= 12
        )
        assert long >= winds
        assert np.isinf(component_lengths(field >= winds, periodic=True, corners=corners)).any()
