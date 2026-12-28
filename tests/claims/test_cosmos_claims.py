"""Evidence for the claims about the early universe and dark matter haloes (``claims/``)."""

import numpy as np
import pytest
from ykn_case import observe_scenario

from kozmos.cosmology import drag_redshift, sound_horizon_mpc
from kozmos.galaxies import friends_of_friends


@pytest.mark.ykn_claim("cosmology.early_universe.sound_horizon_mpc#scaling")
@pytest.mark.parametrize("omega_bc_h2", [0.136, 0.1432, 0.15])
@pytest.mark.parametrize("omega_b_h2", [0.0215, 0.02236, 0.0232])
def test_sound_horizon(omega_b_h2, omega_bc_h2):
    """[DESI2025DR2] Eq. (2): r_d = 147.05 Mpc (omega_b h^2 / 0.02236)^-0.13 (omega_bc h^2 / 0.1432)^-0.23."""
    observe_scenario(omega_b_h2=omega_b_h2, omega_bc_h2=omega_bc_h2)
    published = 147.05 * (omega_b_h2 / 0.02236) ** -0.13 * (omega_bc_h2 / 0.1432) ** -0.23
    z = float(drag_redshift(omega_b_h2, omega_bc_h2 + 0.06 / 93.14))  # with neutrinos of 0.06 eV
    assert sound_horizon_mpc(z, omega_b_h2, omega_bc_h2) == pytest.approx(published, rel=5e-3)


@pytest.mark.ykn_claim("galaxies.halo_finder.friends_of_friends#chains")
@pytest.mark.parametrize(("spacing_over_link", "groups"), [(0.99, 1), (1.01, 40)])
def test_chains(spacing_over_link, groups):
    observe_scenario(spacing_over_link=spacing_over_link)
    link, box = 0.1, 20.0
    x = np.zeros((3, 40))
    x[0] = np.mod(18.5 + spacing_over_link * link * np.arange(40), box)  # crosses the border of the box
    x[1:] = 5.0
    found = friends_of_friends(x, link, box, minimum=1)
    assert len(found) == groups
