"""Intrinsic scatter of samples whose values have errors."""

import numpy as np
import pytest

from kozmos.statistics import intrinsic_scatter


def test_known_scatter_with_errors_of_different_size():
    rng = np.random.default_rng(3)
    results = []
    for _ in range(200):
        errors = rng.uniform(0.1, 0.9, 300)
        values = 2.0 + 0.5 * rng.normal(size=300) + errors * rng.normal(size=300)
        results.append(intrinsic_scatter(values, errors))
    scatter = np.array([r.scatter for r in results])
    mean = np.array([r.mean for r in results])
    assert np.mean(scatter) == pytest.approx(0.5, abs=0.01)
    assert np.mean(mean) == pytest.approx(2.0, abs=0.01)
    # the stated errors are those of the estimates; this estimator has not quite the smallest one that is possible
    assert np.std(mean) == pytest.approx(np.mean([r.error_of_mean for r in results]), rel=0.15)
    assert 0.9 < np.std(scatter) / np.mean([r.error_of_scatter for r in results]) < 1.5


def test_without_errors_it_is_the_standard_deviation():
    y = np.random.default_rng(1).normal(size=50)
    found = intrinsic_scatter(y, np.zeros(50))
    assert found.mean == pytest.approx(y.mean()) and found.scatter == pytest.approx(y.std())
    assert found.error_of_mean == pytest.approx(y.std() / np.sqrt(50))
    assert found.error_of_scatter == pytest.approx(y.std() / np.sqrt(100))


def test_errors_that_explain_everything():
    found = intrinsic_scatter([1.0, 1.1, 0.9, 1.05], [0.5, 0.5, 0.5, 0.5])
    assert found.scatter == 0.0 and found.error_of_scatter == np.inf
    assert found.error_of_mean == pytest.approx(0.25)
    same = intrinsic_scatter([2.0, 2.0], [0.0, 0.0])
    assert (same.mean, same.scatter) == (2.0, 0.0)


def test_input():
    for values, errors in (([1.0], [0.1]), ([1.0, 2.0], [0.1]), ([1.0, 2.0], [0.1, -0.1]), ([1.0, np.nan], [0.1, 0.1])):
        with pytest.raises(ValueError, match="values"):
            intrinsic_scatter(values, errors)
