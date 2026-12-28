"""The compressed Planck likelihood with theoretical spectra from CAMB, and the stored fit of ``spectra_analysis.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cosmology.cmb_likelihood import bandpower_residuals

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = [pytest.mark.oracle_heavy, pytest.mark.network]
ROOT = Path(__file__).resolve().parents[2]


def _spectra(h, wb, wc, tau, ln_amplitude, n_s):
    p = camb.CAMBparams()
    p.set_cosmology(H0=100.0 * h, ombh2=wb, omch2=wc, mnu=0.06, omk=0.0, tau=tau)
    p.InitPower.set_params(As=np.exp(ln_amplitude) * 1e-10, ns=n_s)
    p.set_for_lmax(2600, lens_potential_accuracy=1.0)
    c = camb.get_results(p).get_cmb_power_spectra(p, CMB_unit="muK", spectra=("total",))["total"]
    return c[:, 0], c[:, 3], c[:, 1]


def test_the_planck_parameters_fit_the_planck_spectra():
    """[Planck2020] Table 2, TT,TE,EE+lowE: chi-square per number close to 1; other parameters fit much worse."""
    data = load_planck_lite(ROOT / "data" / "raw" / "planck_lite")
    parameters = [0.6727, 0.02236, 0.1202, 0.0544, 3.045, 0.9649]
    residual = bandpower_residuals(data, *_spectra(*parameters))
    assert residual.size == 615
    assert residual @ residual == pytest.approx(588.6, abs=0.5)
    for i, step in ((0, 0.02), (1, 0.0006), (2, 0.006), (5, 0.02)):  # about four times the published errors
        moved = list(parameters)
        moved[i] += step
        other = bandpower_residuals(data, *_spectra(*moved))
        assert other @ other > residual @ residual + 10.0


def test_the_stored_fit_is_reproduced():
    record = json.loads((ROOT / "projects" / "dark_energy" / "spectra_result.json").read_text(encoding="utf-8"))
    fit = record["results"]["cmb"]["lcdm"]
    data = load_planck_lite(ROOT / "data" / "raw" / "planck_lite")
    theory = _spectra(*(fit[k] for k in ("h", "omega_b_h2", "omega_c_h2", "tau", "ln_amplitude", "n_s")))
    residual = bandpower_residuals(data, *theory, calibration=fit["calibration"])
    assert residual @ residual == pytest.approx(fit["chi2_parts"]["cmb"], abs=0.05)
