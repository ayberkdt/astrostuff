"""Sound horizon, recombination and the distance to it, against the Boltzmann code CAMB."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology import early_universe as eu
from kozmos.cosmology.history import comoving_distance_hubble_units

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy


@pytest.fixture(scope="module")
def universes():
    rng = np.random.default_rng(1)
    out = []
    for _ in range(12):
        h, wb, wbc = rng.uniform(0.6, 0.75), rng.uniform(0.0215, 0.0233), rng.uniform(0.130, 0.149)
        p = camb.set_params(
            H0=100 * h, ombh2=wb, omch2=wbc - wb, mnu=0.06, omk=0.0, tau=0.055, nnu=eu.N_EFF, num_massive_neutrinos=1
        )
        out.append((h, wb, wbc, p.omnuh2, camb.get_background(p).get_derived_params()))
    return out


def test_redshifts(universes):
    for _, wb, wbc, wnu, d in universes:
        assert eu.drag_redshift(wb, wbc + wnu) == pytest.approx(d["zdrag"], abs=0.1)
        assert eu.decoupling_redshift(wb, wbc + wnu) == pytest.approx(d["zstar"], abs=0.06)
        # the fit of the source is for another definition
        assert 0.6 < d["zstar"] - eu.decoupling_redshift(wb, wbc + wnu, optical_depth_one=False) < 1.8


def test_sound_horizons(universes):
    for _, wb, wbc, _, d in universes:
        assert eu.sound_horizon_mpc(d["zdrag"], wb, wbc) == pytest.approx(d["rdrag"], rel=1e-5)
        assert eu.sound_horizon_mpc(d["zstar"], wb, wbc) == pytest.approx(d["rstar"], rel=1e-5)


def test_acoustic_angle(universes):
    """The error is a tenth of the uncertainty of the measured angle (2.5e-4)."""
    for h, wb, wbc, wnu, d in universes:
        omega_m = (wbc + wnu) / h**2
        e = eu.with_radiation(lambda z, om=omega_m: np.sqrt(om * (1 + z) ** 3 + 1 - om), h)
        z_star = eu.decoupling_redshift(wb, wbc + wnu)
        distance = 2997.92458 / h * comoving_distance_hubble_units(z_star, e)
        assert 100 * eu.sound_horizon_mpc(z_star, wb, wbc) / distance == pytest.approx(d["thetastar"], rel=4e-5)


def test_neutrino_density(universes):
    massive = eu.neutrino_density_h2(0.0) - 2.0 / 3.0 * eu.neutrino_density_h2(0.0, (0.0, 0.0, 0.0))
    assert massive == pytest.approx(universes[0][3], rel=2e-3)
