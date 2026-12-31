"""The light elements against the tables of the code PRIMAT that come with CAMB."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.nucleosynthesis import light_elements

bbn = pytest.importorskip("camb.bbn", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy


@pytest.mark.parametrize("omega_b", [0.018, 0.0224, 0.027])
@pytest.mark.parametrize("extra", [-1.0, 0.0, 1.0])
def test_tables_of_primat(omega_b, extra):
    made = light_elements(omega_b, n_eff=3.044 + extra, lifetime_s=879.4)
    table = bbn.get_predictor("PRIMAT_Yp_DH_ErrorMC_2021.dat")
    assert made.helium_fraction == pytest.approx(float(table.Y_p(omega_b, extra)), rel=1e-3)
    assert made.deuterium == pytest.approx(float(table.DH(omega_b, extra)), rel=4e-3)
    # the fraction by mass is what CAMB calls Y_He
    assert made.helium_mass_fraction == pytest.approx(float(bbn.ypBBN_to_yhe(made.helium_fraction)), rel=2e-4)


def test_other_codes_choose_other_reaction_rates():
    # PArthENoPE finds more deuterium than PRIMAT from the same equations; the difference is a systematic error of theory
    made = light_elements(0.0224)
    other = bbn.BBN_table_interpolator("PArthENoPE_880.2_standard.dat")
    assert float(other.DH(0.0224)) / made.deuterium == pytest.approx(1.056, abs=0.01)
    assert float(other.Y_p(0.0224)) == pytest.approx(made.helium_fraction, rel=3e-3)
    assert np.isfinite(made.lithium7)
