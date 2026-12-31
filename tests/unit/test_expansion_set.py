"""The set of expansion histories: exactness of the reduction, convexity and its limits, derivatives."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kozmos.limits import ExpansionSet, later_hubble_distances, ramp_history

NODES = np.array([0.0, 0.3, 0.5, 0.9, 1.4, 2.3])
LAST = 1090.0


def known(z):
    return 0.3 * (1.0 + z) ** 3 + 1e-4 * (1.0 + z) ** 4


class RandomHistory:
    """A dark energy whose w jumps between random values within limits, with exact distances from dense quadrature."""

    def __init__(self, rng, low, high, today=None, known=known):
        self.corner = np.concatenate([[0.0], np.sort(rng.uniform(0.0, np.log1p(NODES[-1]), 12))])
        choice = rng.uniform(low, high, 13)
        pick = rng.integers(0, 3, 13)
        self.w = np.where(pick == 0, low, np.where(pick == 1, high, choice))
        rise = 3.0 * (1.0 + self.w)
        start = np.log(rng.uniform(0.2, 1.5) if today is None else today)
        self.level = start + np.concatenate([[0.0], np.cumsum(rise[:-1] * np.diff(self.corner))])
        self.rise, self.known = rise, known

    def hubble_distance(self, z):
        x = np.log1p(np.asarray(z, dtype=float))
        k = np.clip(np.searchsorted(self.corner, x, side="right") - 1, 0, None)
        return (self.known(np.expm1(x)) + np.exp(self.level[k] + self.rise[k] * (x - self.corner[k]))) ** -0.5

    def path(self, a, b):
        """Integral of 1 / H between two redshifts, split at the corners."""
        x, w = np.polynomial.legendre.leggauss(12)
        inner = np.expm1(self.corner[(self.corner > np.log1p(a)) & (self.corner < np.log1p(b))])
        edges = np.unique(np.concatenate([[a], inner, [b]]))
        edges = np.unique(np.concatenate([np.linspace(p, q, 6) for p, q in zip(edges[:-1], edges[1:], strict=True)]))
        t = edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (x + 1.0)
        return float(np.sum(np.diff(edges)[:, None] * 0.5 * w * self.hubble_distance(t)))

    def point(self, last=None):
        parts = [self.hubble_distance(NODES), [self.path(a, b) for a, b in zip(NODES[:-1], NODES[1:], strict=True)]]
        if last is not None:
            y = np.expm1(np.linspace(np.log1p(NODES[-1]), np.log1p(last), 60))
            parts.append([sum(parts[1]) + sum(self.path(a, b) for a, b in zip(y[:-1], y[1:], strict=True))])
        return np.concatenate(parts)


LIMITS = [(-1.0, 1.0), (-1.0, None), (-1.5, 1.0), (-3.0, None), (-0.4, 0.5)]


@pytest.mark.parametrize("low, high", LIMITS)
def test_every_allowed_history_is_a_point_of_the_set(low, high):
    rng = np.random.default_rng(5)
    region = ExpansionSet(NODES, known, low, high, last_redshift=LAST)
    for _ in range(40):
        x = RandomHistory(rng, low, 4.0 if high is None else high).point(LAST)
        assert region.values(x).min() > -1e-9
        assert np.all(x <= region.reach * (1.0 + 1e-12))


@pytest.mark.parametrize(
    "low, high, outside", [(-1.0, 1.0, (-1.3, 1.0)), (-1.0, 1.0, (-1.0, 1.4)), (-1.5, None, (-2, 0))]
)
def test_histories_beyond_the_limits_leave_the_set(low, high, outside):
    rng = np.random.default_rng(6)
    region = ExpansionSet(NODES, known, low, high)
    left = [region.values(RandomHistory(rng, *outside).point()).min() < -1e-6 for _ in range(30)]
    assert np.mean(left) > 0.8


@pytest.mark.parametrize("low, high", LIMITS)
def test_every_point_of_the_set_belongs_to_a_history(low, high):
    rng = np.random.default_rng(7)
    region = ExpansionSet(NODES, known, low, high)
    n = region.n
    for _ in range(15):
        # random densities within the limits, then distances anywhere between the two extreme ones
        top = 3.0 if high is None else high
        rise = 3.0 * (1.0 + rng.uniform(low, top, n)) * np.diff(np.log1p(NODES))
        density = np.exp(np.log(rng.uniform(0.2, 1.5)) + np.concatenate([[0.0], np.cumsum(rise)]))
        d = (known(NODES) + density) ** -0.5
        ends = [region.values(np.concatenate([d, np.full(n, s)])) for s in (0.0, 1.0)]
        longest, shortest = ends[0][n : 2 * n], 1.0 - ends[1][2 * n : 3 * n]
        assert np.all(longest >= shortest)
        x = np.concatenate([d, shortest + rng.uniform(0.0, 1.0, n) * (longest - shortest)])
        history = ramp_history(region, x)
        assert np.allclose(history.comoving_distance(NODES), region.comoving_distances(x), rtol=0, atol=1e-11)
        assert np.allclose(history.hubble_distance(NODES), d, rtol=1e-11)
        w = history.equation_of_state(np.linspace(0.0, 2.299, 4000))
        assert w.min() > low - 1e-6 and (high is None or w.max() < high + 1e-6)


@pytest.mark.parametrize(("low", "high"), [(-1.0, 1.0), (-1.0, None), (-3.0, 1.0), (-1.5, 0.5)])
def test_the_explicit_history_reaches_the_last_redshift(low, high):
    rng = np.random.default_rng(3)
    region = ExpansionSet(NODES, known, low, high, last_redshift=LAST)
    for share in (0.0, 1e-4, 0.03, 0.4, 0.97):
        density = 0.7 * np.exp(3.0 * (1.0 + rng.uniform(low, 0.4)) * np.log1p(NODES))
        d = (known(NODES) + density) ** -0.5
        long, short = region._integrals(d, False)
        s = 0.5 * (long.value + short.value)
        ends = [region._beyond(float(d[-1]), side)[0] for side in (0, 1)]
        far = ends[0] + share * (ends[1] - ends[0])
        history = ramp_history(region, np.concatenate([d, s, [np.sum(s) + far]]))
        assert history.comoving_distance(LAST) == pytest.approx(np.sum(s) + far, rel=1e-9)
        assert np.allclose(history.comoving_distance(NODES), np.concatenate([[0.0], np.cumsum(s)]), rtol=0, atol=1e-11)
        w = history.equation_of_state(np.geomspace(1e-3, 1080.0, 4000))
        assert w.min() > low - 1e-6 and (high is None or w.max() < high + 1e-6)
    for wrong in (1.01 * ends[0], 0.99 * ends[1] - 1e-3):
        with pytest.raises(ValueError, match="not in the set"):
            ramp_history(region, np.concatenate([d, s, [np.sum(s) + wrong]]))


@pytest.mark.parametrize(("low", "high"), [(-1.0, 1.0), (-1.0, None), (-1.5, None)])
def test_a_step_at_a_node_does_not_change_the_density_there(low, high):
    """The longest and the shortest distances put the ramps at the ends of the intervals. Without an upper limit on w they are
    steps, and a last bit in the redshift of a node must not decide on which side of the step it lies."""
    rng = np.random.default_rng(9)
    region = ExpansionSet(NODES, known, low, high, last_redshift=LAST)
    for _ in range(20):
        rise = 3.0 * (1.0 + rng.uniform(low, 1.0, region.n)) * np.diff(np.log1p(NODES))
        d = (known(NODES) + 0.7 * np.exp(np.concatenate([[0.0], np.cumsum(rise)]))) ** -0.5
        ends = region._integrals(d, False)
        far = [region._beyond(float(d[-1]), side)[0] for side in (0, 1)]
        for share, beyond in ((0.0, 0.0), (1.0, 0.5), (rng.integers(0, 2, region.n), rng.uniform(0.01, 0.9))):
            s = ends[0].value + share * (ends[1].value - ends[0].value)
            history = ramp_history(region, np.concatenate([d, s, [np.sum(s) + far[0] + beyond * (far[1] - far[0])]]))
            for z in (NODES, np.nextafter(NODES, 0.0), np.nextafter(NODES, 9.0), NODES * (1.0 + 4e-16)):
                assert np.allclose(history.hubble_distance(z), d, rtol=1e-11, atol=0)
            assert np.allclose(history.comoving_distance(NODES)[1:], np.cumsum(s), rtol=0, atol=1e-10)


def _average(rng, low, high, terms):
    """Average D and the scales k_j^(-1/2) of two allowed histories; return the range of w of the average."""
    x = np.linspace(0.0, np.log1p(NODES[-1]), 3001)
    z = np.expm1(x)
    amounts = [rng.uniform(0.1, 1.0, len(terms)) for _ in range(2)]
    parts = [lambda t, a=a: sum(q * (1.0 + t) ** p for q, p in zip(a, terms, strict=True)) for a in amounts]
    d = [RandomHistory(rng, low, high, known=k).hubble_distance(z) for k in parts]
    share = rng.uniform(0.1, 0.9)
    mean = share * d[0] + (1.0 - share) * d[1]
    scale = (share * amounts[0] ** -0.5 + (1.0 - share) * amounts[1] ** -0.5) ** -2
    density = mean**-2 - sum(q * (1.0 + z) ** p for q, p in zip(scale, terms, strict=True))
    w = np.diff(np.log(density)) / np.diff(x) / 3.0 - 1.0
    return w.min(), w.max()


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**32 - 1), st.sampled_from([(-1.0, 1.0), (-1.0, 1.0 / 3.0), (-2.0, 1.5), (-1.0 / 3.0, 0.5)]))
def test_averages_of_allowed_histories_are_allowed(seed, limits):
    low, high = limits
    w = _average(
        np.random.default_rng(seed), low, high, (3, 4, 2)
    )  # matter, radiation, open curvature: w = 0, 1/3, -1/3
    assert w[0] > low - 1e-6 and w[1] < high + 1e-6


@pytest.mark.parametrize("low, high, terms", [(-1.0, -0.2, (3,)), (-1.0, 0.0, (3, 4)), (0.1, 1.0, (3,))])
def test_limits_that_exclude_a_known_component_are_not_convex(low, high, terms):
    rng = np.random.default_rng(8)
    found = np.array([_average(rng, low, high, terms) for _ in range(200)])
    assert found[:, 0].min() < low - 1e-3 or found[:, 1].max() > high + 1e-3
    with pytest.raises(ValueError, match="not convex"):
        ExpansionSet(NODES, lambda z: sum(0.3 * (1.0 + z) ** p for p in terms), low, high)


@pytest.mark.parametrize("low, high", LIMITS)
def test_derivatives_and_concavity(low, high):
    region = ExpansionSet(NODES, known, low, high, last_redshift=LAST, mean_w=[(1, 3, low + 0.02)])
    rng = np.random.default_rng(9)
    x = region.inside(0.7, low + 0.3)
    x = x * (1.0 + 3e-5 * rng.normal(size=x.size))
    c = region.conditions(x)
    assert c.values.min() > 0.0 and np.array_equal(c.values, region.values(x))
    h = 1e-6 * x
    steps = np.eye(x.size) * h
    jacobian = np.array(
        [(region.values(x + s) - region.values(x - s)) / (2.0 * d) for s, d in zip(steps, h, strict=True)]
    ).T
    weights, step = rng.uniform(size=c.values.size), rng.normal(size=x.size)
    size = np.abs(jacobian).max()
    assert np.allclose(c.pull(weights), weights @ jacobian, atol=2e-5 * size)
    assert np.allclose(c.push(step), jacobian @ step, atol=2e-5 * size)
    assert np.allclose(c.square(weights), jacobian.T @ (jacobian * weights[:, None]), atol=1e-4 * size**2)
    slope = [region.conditions(x + s).pull(weights) - region.conditions(x - s).pull(weights) for s in steps]
    hessian = np.array(slope) / (2.0 * h[:, None])
    assert np.allclose(c.curvature(weights), hessian, atol=1e-4 * np.abs(hessian).max())
    for k in range(c.values.size):
        assert np.linalg.eigvalsh(c.curvature(np.eye(c.values.size)[k])).max() < 1e-12


def test_bounds_from_one_redshift_to_the_next():
    z = (0.4, 1.1)
    k = tuple(known(np.array(z)))
    for w in (-1.0, -0.6, 0.0, 0.7, 1.0):
        density = 0.8 * ((1.0 + z[1]) / (1.0 + z[0])) ** (3.0 * (1.0 + w))
        d1, d2 = (k[0] + 0.8) ** -0.5, (k[1] + density) ** -0.5
        smallest, largest = later_hubble_distances(d1, z, k)
        assert smallest <= d2 * (1.0 + 1e-12) and d2 <= largest * (1.0 + 1e-12)
        assert np.allclose(later_hubble_distances(d1, z, k, w, w), d2)
    assert later_hubble_distances(d1, z, k, -1.0, None)[0] == 0.0
    with pytest.raises(ValueError, match="rising"):
        later_hubble_distances(d1, (1.0, 0.5), k)


def test_om_diagnostic():
    # without a cosmological constant replaced by anything, (H2^2 - H1^2) / ((1 + z2)^3 - (1 + z1)^3) is the matter density
    z, matter = (0.3, 1.0), 0.3
    k = tuple(matter * (1.0 + np.array(z)) ** 3)
    largest = later_hubble_distances((k[0] + 0.7) ** -0.5, z, k)[1]
    om = (largest**-2 - (k[0] + 0.7)) / ((1.0 + z[1]) ** 3 - (1.0 + z[0]) ** 3)
    assert om == pytest.approx(matter, rel=1e-12, abs=0.0)


def test_input_is_checked():
    with pytest.raises(ValueError, match="start at 0"):
        ExpansionSet([0.1, 0.5], known)
    with pytest.raises(ValueError, match="beyond the nodes"):
        ExpansionSet(NODES, known, last_redshift=2.0)
    with pytest.raises(ValueError, match="longest_hubble_distance"):
        ExpansionSet(NODES)
    with pytest.raises(ValueError, match="positive density"):
        ExpansionSet(NODES, known, -1.0, 1.0, positive=False, longest_hubble_distance=5.0)
    with pytest.raises(ValueError, match="two nodes"):
        ExpansionSet(NODES, known, mean_w=[(2, 2, -1.0)])
    with pytest.raises(ValueError, match="not a convex condition"):
        ExpansionSet(NODES, known, mean_w=[(1, 3, 0.4)])
    region = ExpansionSet(NODES, known, -1.0, 1.0)
    x = region.inside(0.7)
    x[2] *= 1.2
    with pytest.raises(ValueError, match="not in the set|positive density"):
        ramp_history(region, x)
