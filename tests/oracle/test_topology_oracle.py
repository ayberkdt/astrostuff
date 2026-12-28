"""Topology of random regions against GUDHI (persistent homology by matrix reduction) and scikit-image."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from kozmos.topology.cubical import betti_curves, betti_numbers, component_persistence, euler_characteristic

pytestmark = pytest.mark.oracle_heavy


def _complex(field, periodic):
    gudhi = pytest.importorskip("gudhi", reason="GUDHI is not installed (extra: oracles)")
    if periodic:
        return gudhi.PeriodicCubicalComplex(top_dimensional_cells=-field, periodic_dimensions=[True] * field.ndim)
    return gudhi.CubicalComplex(top_dimensional_cells=-field)


def _reference(field, thresholds, periodic):
    c = _complex(field, periodic)
    c.compute_persistence(homology_coeff_field=2, min_persistence=-1.0)
    rows = [list(c.persistent_betti_numbers(-t, -t)) for t in thresholds]
    return [r + [0] * (field.ndim + 1 - len(r)) for r in rows]


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("shape", [(9, 11), (4, 4, 3), (6, 7, 5)])
def test_random_fields(shape, periodic):
    rng = np.random.default_rng(sum(shape) + periodic)
    for k in range(40):
        field = rng.normal(size=shape)
        if k % 2:
            field = gaussian_filter(field, 0.8, mode="wrap")
        t = np.quantile(field, [0.05, 0.3, 0.5, 0.7, 0.95])
        assert betti_curves(field, t, periodic=periodic).tolist() == _reference(field, t, periodic)


@pytest.mark.parametrize("periodic", [False, True])
def test_persistence(periodic):
    field = gaussian_filter(np.random.default_rng(5).normal(size=(18, 20, 16)), 1.0, mode="wrap")
    c = _complex(field, periodic)
    c.compute_persistence(min_persistence=0.0)
    reference = c.persistence_intervals_in_dimension(0)
    ours = component_persistence(field, periodic=periodic)
    assert len(ours.birth) == len(reference)
    pairs = sorted(zip((-reference[:, 0]).tolist(), (-reference[:, 1]).tolist(), strict=True), reverse=True)
    assert np.allclose(ours.birth, [p[0] for p in pairs]) and np.allclose(ours.death[1:], [p[1] for p in pairs][1:])


def test_euler_characteristic():
    measure = pytest.importorskip("skimage.measure", reason="scikit-image is not installed (extra: oracles)")
    rng = np.random.default_rng(6)
    for _ in range(30):
        region = np.pad(rng.random((7, 8, 6)) < rng.uniform(0.1, 0.9), 1)
        assert euler_characteristic(region) == measure.euler_number(region, connectivity=3)
        flat = region[3]
        assert betti_numbers(flat)[0] - betti_numbers(flat)[1] == measure.euler_number(flat, connectivity=2)
