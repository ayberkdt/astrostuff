"""The halofit formula and the lensing by nonlinear structure against CAMB."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cmb import Universe, lensing_potential, primordial_power, transfer_functions
from kozmos.cosmology.nonlinear_power import nonlinear_power

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy

H = 0.674


def parameters(nonlinear):
    # massless neutrinos, because CAMB adds terms for massive ones that are not part of the formula
    p = camb.set_params(H0=100 * H, ombh2=0.0224, omch2=0.12, mnu=0.0, num_massive_neutrinos=0, nnu=3.044, omk=0, tau=0.054,
                        As=2.1e-9, ns=0.965, YHe=0.2454)  # fmt: skip
    p.set_for_lmax(3800, lens_potential_accuracy=4, k_eta_fac=5)
    p.set_matter_power(redshifts=[3.0, 1.0, 0.0], kmax=60.0)
    p.NonLinear = nonlinear
    p.NonLinearModel.set_params(halofit_version="takahashi")
    return p


def test_the_formula():
    spectra = []
    for nonlinear in (camb.model.NonLinear_none, camb.model.NonLinear_both):
        k, z, power = camb.get_results(parameters(nonlinear)).get_matter_power_spectrum(1e-4, 60.0, 900)
        spectra.append(power)
    matter, radiation = 0.1424 / H**2, 4.18e-5 / H**2
    grow = 1.0 + np.asarray(z)
    share = matter * grow**3 / (matter * grow**3 + radiation * grow**4 + 1.0 - matter - radiation)
    mine = nonlinear_power(k * H, spectra[0] / H**3, share) * H**3
    small = (k > 0.1) & (k < 30.0)
    assert mine[:, small] == pytest.approx(spectra[1][:, small], rel=1e-3)
    assert mine[:, k < 0.1] == pytest.approx(spectra[1][:, k < 0.1], rel=5e-3)  # CAMB leaves the longest waves alone


def test_lensing_by_nonlinear_structure():
    results = camb.get_results(parameters(camb.model.NonLinear_lens))
    theirs = results.get_cmb_power_spectra(CMB_unit="muK", spectra=("lens_potential",))["lens_potential"][:, 0]
    universe = Universe(h=H, omega_b=0.0224, omega_c=0.12, optical_depth=0.054, neutrino_masses_ev=(0.0, 0.0, 0.0))
    transfer = transfer_functions(universe, 2510)

    def power(k):
        return primordial_power(k, np.log(21.0), 0.965)

    ell = np.arange(20, 2001)
    factor = (ell * (ell + 1.0)) ** 2 / (2.0 * np.pi)
    mine = lensing_potential(transfer, power, nonlinear=True)[ell] * factor
    assert mine[ell <= 800] == pytest.approx(theirs[ell][ell <= 800], rel=2e-3)
    assert mine == pytest.approx(theirs[ell], rel=7e-3)
    plain = lensing_potential(transfer, power)[ell] * factor
    assert mine[ell == 500] / plain[ell == 500] == pytest.approx(1.073, abs=2e-3)
