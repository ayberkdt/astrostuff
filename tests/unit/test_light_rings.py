"""Light rings and their topological charge against closed forms and the two theorems of the sources.

Oracles, written out here: r = 3 M and b = sqrt(27) M (Schwarzschild); r = 2 M {1 + cos[(2/3) arccos(-a/M)]} and
b = r^(3/2) / sqrt(M) + a (Kerr, equatorial; a circular null orbit has E = Omega L with the angular velocity Omega of the
circular orbit); r = (3 M pm sqrt(9 M^2 - 8 Q^2)) / 2 (Reissner-Nordstrom); r = 3 m and 1/b^2 = 1/(27 m^2) - Lambda / 3
(Kottler, [Perlick2018] Eq. (9)); a sphere of constant density, whose interior solution is written below. The theorems:
total charge -1 outside a black hole [CunhaHerdeiro2020], 0 for a horizonless object [CunhaBertiHerdeiro2017].
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kozmos.relativity.light_rings import (
    find_light_rings,
    light_ring_charge,
    light_ring_field,
    light_ring_potential,
)
from kozmos.relativity.metrics import (
    kerr_metric,
    kottler_metric,
    reissner_nordstrom_metric,
    schwarzschild_metric,
)
from kozmos.topology.degree import ContourError

SCHWARZSCHILD = partial(schwarzschild_metric, mass_geometric_m=1.0)


def star(x, radius=2.5):
    """A sphere of constant density and mass 1 (interior Schwarzschild solution), regular for radius > 9/4."""
    x = np.asarray(x)
    r, theta = x[1], x[2]
    g = np.zeros((4, 4), dtype=np.result_type(x, float))
    if np.real(r) >= radius:
        g[0, 0], g[1, 1] = -(1.0 - 2.0 / r), 1.0 / (1.0 - 2.0 / r)
    else:
        inside = 1.0 - 2.0 * r**2 / radius**3
        g[0, 0] = -0.25 * (3.0 * np.sqrt(1.0 - 2.0 / radius) - np.sqrt(inside)) ** 2
        g[1, 1] = 1.0 / inside
    g[2, 2] = r**2
    g[3, 3] = r**2 * np.sin(theta) ** 2
    return g


def test_potential_and_field_of_schwarzschild():
    r, theta = 7.3, 1.1
    root = np.sqrt(1.0 - 2.0 / r)
    for sense in (1, -1):
        value = light_ring_potential(SCHWARZSCHILD, r, theta, sense)
        assert value == pytest.approx(sense * root / (r * np.sin(theta)), rel=1e-14, abs=0.0)
        by_r = sense * (1.0 / (r**2 * root) - root / r) / (r * np.sin(theta))
        by_theta = -sense * root * np.cos(theta) / (r * np.sin(theta) ** 2)
        assert np.allclose(
            light_ring_field(SCHWARZSCHILD, r, theta, sense), [by_r * root, by_theta / r], rtol=1e-12, atol=0.0
        )


@pytest.mark.parametrize("sense", [1, -1])
@pytest.mark.parametrize("spin", [0.0, 0.3, 0.9, 0.99])
def test_kerr(spin, sense):
    metric = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=spin)
    horizon = 1.0 + np.sqrt(1.0 - spin**2)
    census = find_light_rings(metric, (1.005 * horizon, 60.0), sense)
    assert census.balanced and census.total.number == -1
    (ring,) = census.rings
    expected = 2.0 * (1.0 + np.cos(2.0 / 3.0 * np.arccos(-sense * spin)))
    assert ring.r == pytest.approx(expected, rel=1e-11)
    assert ring.theta == pytest.approx(0.5 * np.pi, abs=1e-11)
    assert ring.impact_parameter == pytest.approx(sense * expected**1.5 + spin, rel=1e-11)
    assert ring.charge == -1 and not ring.stable


@pytest.mark.parametrize("cosmological_constant", [-0.3, 0.02, 0.06, 0.1])
def test_dark_energy_does_not_move_the_light_ring_of_a_black_hole(cosmological_constant):
    metric = partial(kottler_metric, mass_geometric_m=1.0, cosmological_constant=cosmological_constant)
    f = np.poly1d([-cosmological_constant / 3.0, 0.0, 1.0, -2.0])  # r f(r)
    horizons = sorted(float(r.real) for r in f.roots if abs(r.imag) < 1e-12 and r.real > 0.0)
    outer = 0.99 * horizons[1] if len(horizons) == 2 else 60.0
    census = find_light_rings(metric, (1.01 * horizons[0], outer))
    assert census.balanced and census.total.number == -1  # also between two horizons, outside the theorem of the source
    (ring,) = census.rings
    assert ring.r == pytest.approx(3.0, rel=1e-11)
    assert ring.impact_parameter**-2 == pytest.approx(1.0 / 27.0 - cosmological_constant / 3.0, rel=1e-11, abs=0.0)


def test_reissner_nordstrom_from_black_hole_to_naked_singularity():
    def census(charge, inner):
        return find_light_rings(
            partial(reissner_nordstrom_metric, mass_geometric_m=1.0, charge_m=charge), (inner, 60.0)
        )

    hole = census(0.8, 1.61)  # horizon at 1.6
    assert hole.balanced and hole.total.number == -1
    assert [r.r for r in hole.rings] == pytest.approx([1.5 + 0.5 * np.sqrt(9.0 - 8.0 * 0.64)], rel=1e-11)
    naked = census(1.03, 0.3)
    assert naked.balanced and naked.total.number == 0
    root = 0.5 * np.sqrt(9.0 - 8.0 * 1.03**2)
    assert [r.r for r in naked.rings] == pytest.approx([1.5 - root, 1.5 + root], rel=1e-11)
    assert [(r.charge, r.stable) for r in naked.rings] == [(1, True), (-1, False)]
    none = census(1.07, 0.3)  # Q^2 / M^2 > 9/8: the pair has annihilated, the total has not changed
    assert none.balanced and none.total.number == 0 and none.rings == ()


@pytest.mark.parametrize("sense", [1, -1])
def test_horizonless_star_has_a_pair_of_rings_one_of_them_stable(sense):
    compact = find_light_rings(star, (0.2, 60.0), sense)  # 9/4 < R/M < 3
    assert compact.balanced and compact.total.number == 0
    inner, outer = compact.rings
    assert (inner.charge, inner.stable, outer.charge, outer.stable) == (1, True, -1, False)
    assert inner.r < 2.5 and outer.r == pytest.approx(3.0, rel=1e-11)
    ordinary = find_light_rings(partial(star, radius=4.0), (0.2, 60.0), sense)
    assert ordinary.balanced and ordinary.total.number == 0 and ordinary.rings == ()


def test_a_deformation_creates_rings_in_pairs_and_leaves_the_total():
    """Schwarzschild with a dent in g_tt at r = 8 M: no field equation is satisfied, the charge does not mind."""

    def dented(depth):
        def metric(x):
            g = schwarzschild_metric(x, 1.0)
            g[0, 0] = g[0, 0] * (1.0 + depth * np.exp(-(((x[1] - 8.0) / 0.7) ** 2)))
            return g

        return metric

    counts = []
    for depth in (0.0, 0.05, 0.4, 1.0):
        census = find_light_rings(dented(depth), (2.02, 60.0))
        assert census.balanced and census.total.number == -1
        assert sum(r.charge for r in census.rings) == -1
        counts.append(len(census.rings))
    assert counts[0] == 1 and counts[-1] == 3


def test_the_total_does_not_depend_on_the_contour_and_flat_space_has_none():
    for region in ((2.001, 10.0), (2.5, 3.5), (2.9, 500.0)):
        assert light_ring_charge(SCHWARZSCHILD, region).number == -1
    for region in ((3.1, 50.0), (2.01, 2.9)):
        assert light_ring_charge(SCHWARZSCHILD, region).number == 0
    assert light_ring_charge(partial(schwarzschild_metric, mass_geometric_m=0.0), (0.1, 50.0)).number == 0


def test_invalid_input():
    with pytest.raises(ContourError):
        light_ring_charge(SCHWARZSCHILD, (3.0, 10.0))  # a ring on the boundary
    with pytest.raises(ValueError):
        light_ring_potential(SCHWARZSCHILD, 1.5, 1.0)  # inside the horizon
    with pytest.raises(ValueError):
        light_ring_potential(SCHWARZSCHILD, 4.0, 1.0, sense=2)
    with pytest.raises(ValueError):
        find_light_rings(SCHWARZSCHILD, (5.0, 4.0))
    with pytest.raises(ValueError):
        find_light_rings(SCHWARZSCHILD, (2.1, 4.0), axis_margin=2.0)

    def with_modulus(x):
        g = schwarzschild_metric(x, 1.0)
        g[0, 0] = -np.abs(g[0, 0])
        return g

    with pytest.raises(ValueError):
        light_ring_charge(with_modulus, (2.1, 20.0))
