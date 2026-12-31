"""Singular values where the first LAPACK driver gives up."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kozmos.core._linalg import svd
from kozmos.relativity.killing import killing_tensors
from kozmos.relativity.metrics import kerr_metric


@pytest.fixture
def no_divide_and_conquer(monkeypatch):
    """numpy fails as it does with OpenBLAS on one thread for the order 6 of tests/unit/test_killing.py (Zipoy-Voorhees)."""
    calls = []

    def fail(a, *args, **kwargs):
        calls.append(np.shape(a))
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail)
    return calls


@pytest.mark.parametrize("shape", [(7, 4), (4, 7), (5, 5)])
@pytest.mark.parametrize("full_matrices", [True, False])
def test_the_second_driver_gives_the_same_decomposition(shape, full_matrices, no_divide_and_conquer):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(shape[0], 2)) @ rng.normal(size=(2, shape[1]))  # rank 2
    u, s, vt = svd(a, full_matrices=full_matrices)
    k = min(shape)
    assert no_divide_and_conquer == [shape]
    assert u.shape == (shape[0], shape[0] if full_matrices else k)
    assert vt.shape == (shape[1] if full_matrices else k, shape[1])
    np.testing.assert_allclose((u[:, :k] * s) @ vt[:k], a, rtol=0, atol=1e-13)
    np.testing.assert_allclose(vt @ vt.T, np.eye(len(vt)), rtol=0, atol=1e-13)
    assert np.all(np.diff(s) <= 0.0) and np.sum(s > 1e-12 * s[0]) == 2
    np.testing.assert_allclose(svd(a, compute_uv=False), s, rtol=0, atol=1e-13 * s[0])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_number_that_is_not_finite_is_still_an_error(bad, no_divide_and_conquer):
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        svd(np.array([[1.0, bad], [0.0, 1.0]]))


def test_killing_tensors_are_counted_with_the_second_driver(no_divide_and_conquer):
    kerr = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7)
    found = killing_tensors(kerr, [0.3, 5.0, 1.1, 0.4], ignorable=(0, 3))
    assert no_divide_and_conquer
    assert (found.dimension, found.irreducible) == (5, 1)
