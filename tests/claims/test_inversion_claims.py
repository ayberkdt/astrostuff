"""Claims about functions with one maximum, against a solver that knows nothing of the method."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from ykn_case import observe_scenario

from kozmos.inversion import linear_data, smallest_chi_square, strict_range

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.mark.ykn_claim("inversion.strict_limits.strict_range#one_maximum")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_range_for_functions_with_one_maximum(seed):
    observe_scenario(seed=seed)
    n, rng = 9, np.random.default_rng(seed)
    t = np.arange(float(n))
    truth = np.array([0.5, 1.0, 2.0, 3.0, 3.0, 2.5, 1.0, 0.5, 0.2])
    kernel = np.exp(-0.5 * (t - np.array([[1.0], [3.0], [4.0], [6.0], [7.0]])) ** 2)
    data = linear_data(t, kernel, kernel @ truth + 0.1 * rng.normal(size=5), np.full(5, 0.2))
    assert smallest_chi_square(linear_data(t, np.eye(n), truth, np.ones(n)), "unimodal")[0] < 1e-20
    weight, level = rng.uniform(0.0, 1.0, n), smallest_chi_square(data, "unimodal")[0] + 3.0
    low, high = strict_range(data, weight, level, "unimodal")
    for limit, sign in ((low, 1.0), (high, -1.0)):
        ends = []
        for mode in range(n):  # an independent search over all functions that rise until here and fall afterwards
            steps = np.diff(np.eye(n), axis=0) * np.where(np.arange(n - 1) < mode, 1.0, -1.0)[:, None]
            found = minimize(
                lambda f, s=sign: s * float(weight @ f), truth, jac=lambda f, s=sign: s * weight, method="SLSQP",
                bounds=[(0.0, None)] * n, options={"maxiter": 500, "ftol": 1e-12},
                constraints=[{"type": "ineq", "fun": lambda f, a=steps: a @ f, "jac": lambda f, a=steps: a},
                             {"type": "ineq", "fun": lambda f: level - data.chi_square(f)}],
            )  # fmt: skip
            if found.success:
                ends.append(found.fun)
        assert limit.value == pytest.approx(sign * min(ends), rel=1e-5)
