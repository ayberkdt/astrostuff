"""Evidence for the claims about limits over all expansion histories (``claims/``)."""

import numpy as np
import pytest
from scipy.stats import norm
from ykn_case import observe_scenario

from kozmos.limits import (
    DenseConditions,
    ExpansionSet,
    largest_power,
    later_hubble_distances,
    minimize_convex,
    ramp_history,
    smallest_expected_length,
)


@pytest.mark.ykn_claim("limits.expansion_set.later_hubble_distances#constant_w")
@pytest.mark.parametrize("matter", [0.2, 0.3, 0.4])
@pytest.mark.parametrize("redshift", [0.5, 2.33])
def test_constant_equation_of_state(matter, redshift):
    observe_scenario(matter=matter, redshift=redshift)
    known = matter, matter * (1.0 + redshift) ** 3
    shortest, longest = later_hubble_distances(1.0, (0.0, redshift), known, -1.0, 1.0)
    # Om = (H^2 / H0^2 - 1) / ((1 + z)^3 - 1)
    assert (longest**-2 - 1.0) / ((1.0 + redshift) ** 3 - 1.0) == pytest.approx(matter, rel=1e-12, abs=0.0)
    for w in np.linspace(-0.98, 0.98, 9):
        distance = (known[1] + (1.0 - matter) * (1.0 + redshift) ** (3.0 * (1.0 + w))) ** -0.5
        assert shortest < distance < longest


@pytest.mark.ykn_claim("limits.expansion_set.ramp_history#exists")
@pytest.mark.parametrize("limits", ["scalar_field", "null_energy_condition", "phantom_allowed"])
def test_the_history_exists(limits):
    observe_scenario(limits=limits)
    low, high = {"scalar_field": (-1.0, 1.0), "null_energy_condition": (-1.0, None), "phantom_allowed": (-3.0, 1.0)}[
        limits
    ]
    z = np.array([0.0, 0.3, 0.7, 1.3, 2.33])

    def known(t):
        return 0.3 * (1.0 + t) ** 3 + 1e-4 * (1.0 + t) ** 4

    region, rng = ExpansionSet(z, known, low, high), np.random.default_rng(12)
    whole = ExpansionSet(z, known, low, high, last_redshift=1090.0)
    n = region.n
    for _ in range(10):
        rise = 3.0 * (1.0 + rng.uniform(low, 1.0, n)) * np.diff(np.log1p(z))
        d = (known(z) + 0.7 * np.exp(np.concatenate([[0.0], np.cumsum(rise)]))) ** -0.5
        ends = [region.values(np.concatenate([d, np.full(n, s)])) for s in (0.0, 1.0)]
        longest, shortest = ends[0][n : 2 * n], 1.0 - ends[1][2 * n : 3 * n]
        x = np.concatenate([d, shortest + rng.uniform(0.0, 1.0, n) * (longest - shortest)])
        nodes = region.comoving_distances(x)
        # the conditions on the distance beyond the last node, for the distance zero
        most, least = whole.values(np.concatenate([x, nodes[-1:]]))[3 * n + 1 : 3 * n + 3] * [1.0, -1.0]
        last = nodes[-1] + least + rng.uniform(0.0, 1.0) * (most - least)
        history = ramp_history(whole, np.append(x, last))
        assert history.hubble_distance(z) == pytest.approx(d, rel=1e-10)
        assert history.comoving_distance(z) == pytest.approx(nodes, abs=1e-10)
        assert history.comoving_distance(1090.0) == pytest.approx(last, rel=1e-9)
        w = history.equation_of_state(np.concatenate([np.linspace(0.0, 2.329, 5000), np.geomspace(2.34, 1089.0, 1000)]))
        assert w.min() > low - 1e-6 and (high is None or w.max() < high + 1e-6)


class _Ball:
    """1 - |x|^2 >= 0."""

    def __init__(self, size):
        self.reach = np.ones(size)

    def values(self, x):
        return np.array([1.0 - x @ x])

    def conditions(self, x):
        return DenseConditions(self.values(x), -2.0 * x[None, :], -2.0 * np.eye(x.size)[None])


@pytest.mark.ykn_claim("limits.convex_minimum.minimize_convex#enclosed")
@pytest.mark.parametrize("dimension", [2, 20, 80])
def test_the_minimum_is_enclosed(dimension):
    observe_scenario(dimension=dimension)
    rng = np.random.default_rng(dimension)
    for distance in (1.5, 3.0, 20.0):
        a = rng.normal(size=dimension)
        a *= distance / np.linalg.norm(a)
        exact, eye = (distance - 1.0) ** 2, np.eye(dimension)
        found = minimize_convex(
            lambda x, _, a=a, eye=eye: (float((x - a) @ (x - a)), 2.0 * (x - a), 2.0 * eye),
            _Ball(dimension),
            np.zeros(dimension),
            gap=1e-9 * exact,
        )
        assert found.lower_bound <= exact * (1.0 + 1e-13) and exact <= found.value * (1.0 + 1e-13)
        assert found.value - found.lower_bound < 1e-9 * exact


@pytest.mark.ykn_claim("limits.information_limits.largest_power#simulated")
@pytest.mark.parametrize("distance", [1, 1.6, 2.5])
@pytest.mark.parametrize("false_alarm", [0.0027, 0.05])
def test_power_of_the_likelihood_ratio(distance, false_alarm):
    observe_scenario(distance=distance, false_alarm=false_alarm)
    rng = np.random.default_rng(4)
    a = rng.normal(size=6)
    a *= distance / np.linalg.norm(a)
    ratio = (rng.normal(size=(200_000, 6)) + a) @ a / distance  # the logarithm of the ratio grows with it
    assert np.mean(ratio > norm.isf(false_alarm)) == pytest.approx(largest_power(distance, false_alarm), abs=0.005)


@pytest.mark.ykn_claim("limits.information_limits.smallest_expected_length#direct")
@pytest.mark.parametrize("coverage", [0.68, 0.95, 0.99])
def test_a_number_measured_directly(coverage):
    observe_scenario(coverage=coverage)
    z, distance = norm.ppf(coverage), np.linspace(0.01, 9.0, 4000)
    length = smallest_expected_length(distance, 2.0 * distance, coverage)
    assert length == pytest.approx(2.0 * (z * coverage + norm.pdf(z)), rel=1e-4)
    assert length < 2.0 * norm.ppf(0.5 + 0.5 * coverage)
    if coverage == 0.95:
        assert length == pytest.approx(3.33, abs=0.005)
