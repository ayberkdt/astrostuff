"""The distance ladder as linear equations: synthetic ladders with a known Hubble constant, and the published one."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kozmos.cosmology.distance_ladder import (
    CEPHEIDS,
    HUBBLE,
    SLOPE,
    DistanceLadder,
    hubble_constant_range,
    solve_ladder,
)

H0, LUMINOSITY = 70.0, -19.25


def _ladder(rng=None, relation=lambda x: -5.9 - 3.3 * x, removed=-3.285, error=0.25):
    """Six galaxies with Cepheids and supernovae, one anchor, one parallax, forty supernovae in the Hubble flow."""
    g = np.random.default_rng(11)
    names = (*(f"host {i}" for i in range(6)), "anchor", CEPHEIDS, SLOPE, "supernova", HUBBLE)
    rows, y, sigma = [], [], []

    def add(value, error, **entries):
        row = np.zeros(len(names))
        for name, factor in entries.items():
            row[names.index({"m": CEPHEIDS, "b": SLOPE, "h": HUBBLE}.get(name, name.replace("_", " ")))] = factor
        rows.append(row)
        y.append(value)
        sigma.append(error)

    distances = g.uniform(29.0, 32.0, 6)
    for i, mu in enumerate(distances):
        low = 0.0 + 0.12 * i  # distant galaxies show long periods only
        for x in g.uniform(low, 1.0, 60):
            add(mu + relation(x) - removed * x, error, **{f"host_{i}": 1.0, "m": 1.0, "b": x})
        add(mu + LUMINOSITY, 0.1, **{f"host_{i}": 1.0, "supernova": 1.0})
    for x in g.uniform(-0.3, 1.0, 200):
        add(relation(x) - removed * x, error, anchor=1.0, m=1.0, b=x)  # its distance is already subtracted
    add(0.0, 0.03, anchor=1.0)
    add(float(relation(0.0)), 0.03, m=1.0)
    for _ in range(40):
        add(LUMINOSITY - 5.0 * np.log10(H0), 0.13, supernova=1.0, h=-1.0)
    data, sigma = np.array(y), np.array(sigma)
    covariance = np.diag(sigma**2) + 1e-4 * np.outer(sigma > 0.2, sigma > 0.2)
    if rng is not None:
        data = data + np.linalg.cholesky(covariance) @ rng.standard_normal(data.size)
    return DistanceLadder(data, np.array(rows), covariance, names, removed)


def test_a_ladder_without_errors():
    fit = solve_ladder(_ladder())
    assert fit.hubble_constant == pytest.approx(H0, rel=1e-9)
    assert fit.chi2 == pytest.approx(0.0, abs=1e-9)
    assert fit.value("supernova")[0] == pytest.approx(LUMINOSITY, abs=1e-9)
    assert fit.value(SLOPE)[0] == pytest.approx(-0.015, abs=1e-9)


def test_errors_are_those_of_repeated_measurements():
    rng = np.random.default_rng(3)
    found = [solve_ladder(_ladder(rng)) for _ in range(150)]
    h = np.array([f.hubble_constant for f in found])
    assert h.mean() == pytest.approx(H0, abs=4.0 * found[0].hubble_error / 150**0.5)
    assert h.std() == pytest.approx(found[0].hubble_error, rel=0.25)
    chi2 = np.array([f.chi2 for f in found])
    assert chi2.mean() == pytest.approx(found[0].degrees_of_freedom, rel=0.02)


def test_an_anchor_can_be_left_out():
    ladder = _ladder(np.random.default_rng(4))
    assert ladder.measured_directly("anchor").size == ladder.measured_directly(CEPHEIDS).size == 1
    all_of_it, part = solve_ladder(ladder), solve_ladder(ladder, ["anchor"])
    assert part.hubble_error > all_of_it.hubble_error
    assert abs(part.value("anchor")[0]) < 4.0 * part.value("anchor")[1]
    with pytest.raises(ValueError, match="determine"):
        solve_ladder(ladder, ["anchor", CEPHEIDS])
    with pytest.raises(ValueError, match="unknown"):
        ladder.without(["host 9"])


def test_straight_relation_gives_the_direct_solution():
    ladder = _ladder(np.random.default_rng(5))
    fit, found = solve_ladder(ladder), hubble_constant_range(ladder, relation="straight")
    assert found.best == pytest.approx(fit.hubble_constant, rel=1e-7)
    assert found.chi2 == pytest.approx(fit.chi2, rel=1e-9)
    assert 0.5 * (found.highest - found.lowest) == pytest.approx(fit.hubble_error, rel=2e-3)
    slope = np.diff(found.luminosity)[0] / np.diff(found.log_period)[0]
    assert slope == pytest.approx(fit.value(SLOPE)[0] - 3.285, abs=1e-6)


def test_wider_classes_give_wider_ranges():
    ladder = _ladder(np.random.default_rng(6))
    ranges = [hubble_constant_range(ladder, relation=r, nodes=9) for r in ("straight", "decreasing", "any")]
    assert ranges[0].chi2 >= ranges[1].chi2 >= ranges[2].chi2
    low = [hubble_constant_range(ladder, ranges[0].chi2 + 1.0 - r.chi2, relation=k, nodes=9) for r, k in
           zip(ranges, ("straight", "decreasing", "any"), strict=True)]  # fmt: skip
    assert low[0].lowest >= low[1].lowest - 1e-6 and low[1].lowest >= low[2].lowest - 1e-6
    assert low[0].highest <= low[1].highest + 1e-6 and low[1].highest <= low[2].highest + 1e-6


def test_a_bent_relation_no_longer_biases():
    def bent(x):
        return -5.9 - 3.3 * x - 0.9 * np.maximum(np.asarray(x) - 0.5, 0.0)

    ladder = _ladder(None, bent)
    straight, free = solve_ladder(ladder), hubble_constant_range(ladder, nodes=14)
    assert abs(straight.hubble_constant - H0) > 0.8
    assert free.best == pytest.approx(H0, abs=0.25)  # the bend lies between two nodes
    assert free.chi2 < 0.05 * straight.chi2
    assert free.luminosity == pytest.approx(bent(free.log_period - 1.0), abs=0.03)
    assert np.all(np.diff(free.luminosity) <= 0.0)


def test_a_relation_that_rises_is_not_allowed():
    # brightness that falls with period in the middle: the condition costs chi-square
    def hump(x):
        return -5.9 - 1.2 * x + 0.8 * np.exp(-(((np.asarray(x) - 0.5) / 0.12) ** 2))

    ladder = _ladder(None, hump)
    assert (
        hubble_constant_range(ladder, relation="decreasing").chi2
        > hubble_constant_range(ladder, relation="any").chi2 + 1.0
    )
    with pytest.raises(ValueError, match="relation"):
        hubble_constant_range(ladder, relation="round")
    with pytest.raises(ValueError, match="three nodes"):
        hubble_constant_range(ladder, nodes=2)


@pytest.mark.network
def test_the_published_ladder(tmp_path):
    from kozmos.archives.sh0es import load_sh0es_ladder

    kept = Path(__file__).parents[2] / "data" / "raw" / "sh0es"
    ladder = load_sh0es_ladder(kept if kept.exists() else tmp_path)
    assert ladder.design.shape == (3492, 47)
    fit = solve_ladder(ladder)
    assert fit.hubble_constant == pytest.approx(73.04, abs=0.01)  # [Riess2022] page 36
    assert fit.hubble_error == pytest.approx(1.01, abs=0.01)
    assert fit.value("metallicity")[0] == pytest.approx(-0.217, abs=0.002)
    # the parallaxes predicted by the other two anchors, Fig. 19: -5.886 +- 0.028
    value, error = solve_ladder(ladder, [CEPHEIDS]).value(CEPHEIDS)
    assert value == pytest.approx(-5.886, abs=0.01)
    assert error == pytest.approx(0.028, abs=0.001)
    # five standard deviations below, Fig. 15: 68.14
    assert hubble_constant_range(ladder, 25.0, "straight").lowest == pytest.approx(68.14, abs=0.06)
    assert 72.0 < hubble_constant_range(ladder).best < 73.0
