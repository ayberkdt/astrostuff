"""Limits for any analysis: closed forms and simulated tests and intervals."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from kozmos.limits import largest_power, smallest_expected_length


@pytest.mark.parametrize("delta", [0.5, 1.3, 2.5])
def test_power_of_the_best_test(delta):
    # data y ~ N(m, 1) in four dimensions; the likelihood ratio of m = 0 and m = a depends on y . a only
    rng = np.random.default_rng(1)
    a = rng.normal(size=4)
    a *= delta / np.linalg.norm(a)
    null, other = rng.normal(size=(200_000, 4)) @ a, (rng.normal(size=(200_000, 4)) + a) @ a
    threshold = np.quantile(null, 0.95)
    assert np.mean(other > threshold) == pytest.approx(largest_power(delta), abs=0.005)


def test_power_without_a_difference_is_the_false_alarm_rate():
    assert largest_power(0.0, 0.01) == pytest.approx(0.01)
    assert np.all(np.diff(largest_power(np.linspace(0, 5, 20))) > 0)
    with pytest.raises(ValueError, match="negative"):
        largest_power(-1.0)


def test_a_property_that_data_measure_directly():
    # W = 2 sigma delta gives 2 sigma (z Phi(z) + phi(z)), the bound of Pratt for a normal mean
    delta, sigma = np.linspace(0.05, 8.0, 60), 0.3
    for coverage in (0.68, 0.95):
        z = norm.ppf(coverage)
        expected = 2.0 * sigma * (z * coverage + norm.pdf(z))
        assert smallest_expected_length(delta, 2.0 * sigma * delta, coverage) == pytest.approx(expected, rel=1e-6)
    assert smallest_expected_length(delta, 2.0 * delta) == pytest.approx(3.33, abs=0.01)
    assert smallest_expected_length(delta, 2.0 * delta) < 2.0 * norm.ppf(0.975)  # the usual interval is longer


def test_a_property_with_a_limit():
    # the property can move by at most 1 to either side: the shortest set that is always right has at least this length
    delta = np.linspace(0.02, 10.0, 400)
    width = 2.0 * np.minimum(delta, 1.0)
    z = norm.ppf(0.95)
    t = np.linspace(0.0, 12.0, 200_001)
    f = norm.pdf(z - t) * 2.0 * np.minimum(t, 1.0)
    exact = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))
    assert smallest_expected_length(delta, width) == pytest.approx(exact, rel=1e-4)
    # a table that ends early can only lower the bound
    assert smallest_expected_length(delta[:120], 2.0 * delta[:120]) <= smallest_expected_length(delta, 2.0 * delta)


def test_input_is_checked():
    delta = np.linspace(0.1, 4.0, 10)
    with pytest.raises(ValueError, match="rising arrays"):
        smallest_expected_length(delta[::-1], delta)
    with pytest.raises(ValueError, match="cannot fall"):
        smallest_expected_length(delta, -delta)
    with pytest.raises(ValueError, match="reach"):
        smallest_expected_length(delta[:4], delta[:4])
    with pytest.raises(ValueError, match="between 0 and 1"):
        smallest_expected_length(delta, delta, 1.2)
