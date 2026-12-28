"""Linear power spectrum against the Boltzmann code CAMB."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.power_spectrum import linear_power

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy


@pytest.mark.parametrize(("omega_m", "h"), [(0.31, 0.68), (0.25, 0.72)])
def test_smooth_shape(omega_m, h):
    p = camb.set_params(H0=100 * h, ombh2=0.0224, omch2=omega_m * h**2 - 0.0224, mnu=0.0, omk=0.0, ns=0.966, As=2.1e-9)
    p.set_matter_power(redshifts=[0.0], kmax=20.0)
    p.NonLinear = camb.model.NonLinear_none
    results = camb.get_results(p)
    k, _, reference = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10.0, npoints=400)
    ours = linear_power(omega_m, h, 0.0224, 0.966, results.get_sigma8()[0])(k * h) * h**3
    ratio = ours / reference[0] - 1.0
    assert np.max(np.abs(ratio)) < 0.10  # with the acoustic oscillations that the fit leaves out
    assert abs(np.mean(ratio[(k > 0.05) & (k < 0.3)])) < 0.01  # averaged over them
    assert np.max(np.abs(ratio[k > 1.0])) < 0.05
