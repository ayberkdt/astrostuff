"""kozmos.relativity.prolate_metrics: solutions of the vacuum equations with the right limits."""

from functools import partial

import numpy as np
import pytest

from kozmos.relativity import (
    kretschmann_scalar,
    riemann_tensor,
    tomimatsu_sato_metric,
    zipoy_voorhees_metric,
)

EVENTS = ([0.0, 2.3, 0.4, 0.0], [1.0, 1.4, -0.7, 2.0], [0.0, 6.0, 0.1, 1.0])


@pytest.mark.parametrize("event", EVENTS)
@pytest.mark.parametrize(
    "metric",
    [
        partial(zipoy_voorhees_metric, delta=0.5),
        partial(zipoy_voorhees_metric, delta=1),
        zipoy_voorhees_metric,
        partial(zipoy_voorhees_metric, delta=3),
        partial(tomimatsu_sato_metric, p=0.6, q=0.8),
        partial(tomimatsu_sato_metric, p=0.8, q=-0.6, kappa=1.0),
    ],
)
def test_the_ricci_tensor_vanishes(metric, event):
    riemann = riemann_tensor(metric, np.array(event), method="taylor")
    assert np.max(np.abs(np.einsum("lmln->mn", riemann))) < 1e-11 * np.max(np.abs(riemann))


def test_limits():
    for event in EVENTS:
        x = event[1]
        k = kretschmann_scalar(partial(zipoy_voorhees_metric, delta=1), np.array(event), method="taylor")
        assert k == pytest.approx(48.0 / (x + 1.0) ** 6, rel=1e-10, abs=0.0)  # Schwarzschild, r = M (x + 1)
        flat = riemann_tensor(partial(zipoy_voorhees_metric, delta=0), np.array(event), method="taylor")
        assert np.max(np.abs(flat)) < 1e-12
        still = tomimatsu_sato_metric(event, 1.0, 0.0, 1.0)
        assert np.allclose(still, zipoy_voorhees_metric(event), rtol=1e-13)


def test_far_away_the_field_is_that_of_a_rotating_mass():
    """g_tt = -(1 - 2 M / r + ...), g_tphi = -2 J sin^2(theta) / r with J = q M^2 and M = kappa delta / (2 p) ... in units."""
    p, q, kappa = 0.6, 0.8, 2.0
    r = 1e5
    x = r / kappa
    g = tomimatsu_sato_metric([0.0, x, 0.3, 0.0], p, q, kappa)
    mass = 0.5 * r * (1.0 + g[0, 0])
    assert mass == pytest.approx(2.0 * kappa / p, rel=1e-3)
    momentum = -0.5 * r * g[0, 3] / (1.0 - 0.3**2)
    assert abs(momentum) == pytest.approx(q * mass**2, rel=1e-3)


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="p\\^2"):
        tomimatsu_sato_metric(EVENTS[0], 0.6, 0.7)
