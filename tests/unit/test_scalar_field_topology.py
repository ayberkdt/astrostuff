"""Is the table of fixed points of the exponential potential complete? A topological test.

``exponential_fixed_points`` returns the entries of TABLE I of [Copeland2006]. That each entry is a fixed point is
tested in ``test_scalar_field.py``; that there are no others is a different question. The vector field of the
autonomous system is evaluated on the boundary of a square around the unit disk, its winding number is counted, and
the indices of all zeros inside must add up to it. The zeros are searched without the table.

The system is written for y >= 0; its mirror image y -> -y is part of the same polynomial field, so every fixed
point with y > 0 appears twice.
"""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.scalar_field import exponential_fixed_points, exponential_quintessence_rhs
from kozmos.topology.degree import ContourError, find_zeros

SIDE = 1.37


def _census(lam, w_background):
    return find_zeros(
        lambda s: exponential_quintessence_rhs(0.0, s, lam, w_background),
        (-SIDE, SIDE),
        (-0.99 * SIDE, 0.99 * SIDE),
        method="finite",
    )


def _physical(zeros):
    return [z for z in zeros if z[1] > -1e-9 and np.hypot(*z) < 1.0 + 1e-9]


def test_the_table_is_complete_for_random_slopes_and_fluids():
    rng = np.random.default_rng(31)
    checked = 0
    while checked < 25:
        lam, w = float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-0.6, 0.8))
        gamma = 1.0 + w
        if min(abs(lam**2 - 6.0), abs(lam**2 - 3.0 * gamma), abs(lam)) < 0.15:
            continue  # two fixed points close together
        try:
            census = _census(lam, w)
        except ContourError:
            continue  # the scaling point, outside the physical region, lies on the square
        assert census.balanced, (lam, w)
        table = sorted((p.x, p.y) for p in exponential_fixed_points(lam, w))
        found = sorted((float(z[0]), float(z[1])) for z in _physical(census.zeros))
        assert len(found) == len(table), (lam, w)
        assert np.allclose(np.sort(found, axis=0), np.sort(table, axis=0), atol=1e-7)
        checked += 1


@pytest.mark.parametrize("w_background", [0.0, 1.0 / 3.0])
def test_the_attractor_hands_over_its_index(w_background):
    """At lambda^2 = 3 gamma the stable point changes from (c) to (d); the points pass through each other.

    Below the threshold (d) lies outside the unit disk, is no physical state and has the index -1. Above it (d) is
    the attractor with +1 and (c) a saddle with -1. The sum over the square is the same on both sides.
    """
    threshold = np.sqrt(3.0 * (1.0 + w_background))
    below, above = _census(0.93 * threshold, w_background), _census(1.07 * threshold, w_background)
    assert below.balanced and above.balanced
    assert below.boundary.number == above.boundary.number == 1

    def index_near(census, x, y):
        distance = np.hypot(*(census.zeros - np.array([x, y])).T)
        assert distance.min() < 1e-6
        return census.indices[int(np.argmin(distance))]

    for lam, census, expected in ((0.93 * threshold, below, (1, -1)), (1.07 * threshold, above, (-1, 1))):
        gamma = 1.0 + w_background
        c = (lam / np.sqrt(6.0), np.sqrt(1.0 - lam**2 / 6.0))
        d = (np.sqrt(1.5) * gamma / lam, np.sqrt(1.5 * (2.0 - gamma) * gamma) / lam)
        assert (index_near(census, *c), index_near(census, *d)) == expected
        assert (np.hypot(*d) < 1.0) == (lam > threshold)
