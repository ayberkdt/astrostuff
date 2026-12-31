"""Numbers that were copied from a source, entered a second time.

A digit that was typed wrongly in a table of the library changes a result by a per cent or less, which many tests allow. Double
entry finds it. The numbers here were written down for this test, not copied from the library.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from kozmos.cmb import perturbations, recombination
from kozmos.core import HOUR_RAD
from kozmos.cosmology import early_universe
from kozmos.galaxies import abundance
from kozmos.nucleosynthesis import light_elements as _function
from kozmos.nucleosynthesis import weak_rates
from kozmos.reduction import cosmic_rays
from kozmos.star_formation import cosmic_history

light_elements_module = sys.modules[_function.__module__]  # the function has the name of its module


def test_angles():
    assert np.pi / 12.0 == HOUR_RAD


def test_atoms_of_recfast():
    """The constants of recfast.for, version 1.5.2, by the names that they have there."""
    r = recombination
    levels = {
        "L_H_ion": (r._H_ION, 1.096787737e7),
        "L_H_alpha": (r._H_ALPHA, 8.225916453e6),
        "L_He1_ion": (r._HE1_ION, 1.98310772e7),
        "L_He2_ion": (r._HE2_ION, 4.389088863e7),
        "L_He_2s": (r._HE_2S, 1.66277434e7),
        "L_He_2p": (r._HE_2P, 1.71134891e7),
        "L_He_2Pt": (r._HE_2PT, 1.690871466e7),
        "L_He_2St": (r._HE_2ST, 1.5985597526e7),
        "L_He2St_ion": (r._HE_2ST_ION, 3.8454693845e6),
        "Lambda": (r._TWO_PHOTON_H, 8.2245809),
        "Lambda_He": (r._TWO_PHOTON_HE, 51.3),
        "A2P_s": (r._A_SINGLET, 1.798287e9),
        "A2P_t": (r._A_TRIPLET, 177.58),
        "sigma_He_2Ps": (r._SIGMA_SINGLET, 1.436289e-22),
        "sigma_He_2Pt": (r._SIGMA_TRIPLET, 1.484872e-22),
        "m_H": (r.HYDROGEN_ATOM_KG, 1.673575e-27),
        "not4": (r.HELIUM_TO_HYDROGEN_MASS, 3.9715),
    }
    assert {name: used for name, (used, _) in levels.items()} == {name: known for name, (_, known) in levels.items()}
    # two of them follow from others: the 2p level of hydrogen lies at 3/4 of the ionization energy, and helium from the
    # triplet needs what is left to the ionization energy
    assert r._H_ALPHA == pytest.approx(0.75 * r._H_ION, rel=3e-5)
    assert r._HE_2ST + r._HE_2ST_ION == pytest.approx(r._HE1_ION, rel=1e-6)
    assert r.HYDROGEN_FUDGE == 1.125


def test_mass_functions_of_haloes():
    """[Tinker2008] Table 2, column by column; the collapse of a sphere; [ShethTormen1999]."""
    columns = (
        (200, 300, 400, 600, 800, 1200, 1600, 2400, 3200),
        (0.186, 0.2, 0.212, 0.218, 0.248, 0.255, 0.26, 0.26, 0.26),
        (1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.3, 2.53, 2.66),
        (2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41),
        (1.19, 1.27, 1.34, 1.45, 1.58, 1.8, 1.97, 2.24, 2.44),
    )
    assert np.array_equal(abundance._TINKER, np.array(columns).T)
    assert abundance.COLLAPSE_THRESHOLD == pytest.approx(0.15 * (12.0 * np.pi) ** (2.0 / 3.0), rel=1e-5)
    assert abundance._SHETH_TORMEN == (0.707, 0.3)


def test_summary_of_the_microwave_background():
    """[DESI2025DR2] Eq. (A1), (A2), as standard deviations and correlations."""
    mean, covariance = early_universe.CMB_PRIOR_MEAN, early_universe.CMB_PRIOR_COVARIANCE
    assert mean.tolist() == [0.01041, 0.02223, 0.14208]
    assert np.array_equal(covariance, covariance.T)
    sigma = np.sqrt(np.diag(covariance))
    assert sigma == pytest.approx([2.573130e-6, 1.460959e-4, 1.22e-3], rel=1e-5)
    correlation = covariance / np.outer(sigma, sigma)
    assert correlation[[0, 0, 1], [1, 2, 2]] == pytest.approx([0.3310246, -0.3799990, -0.5273935], rel=1e-5)


def test_binding_energies_of_the_light_nuclei():
    """Binding energy per nucleon [keV] of the atomic mass evaluation of 2020, from the masses and charges in the library."""
    known = {"d": 1112.2831, "t": 2827.2654, "he3": 2572.6804, "he4": 7073.9156, "li7": 5606.4401, "be7": 5371.5487}
    nuclei = {
        "n": (1, 0),
        "p": (1, 1),
        "d": (2, 1),
        "t": (3, 1),
        "he3": (3, 2),
        "he4": (4, 2),
        "li7": (7, 3),
        "be7": (7, 4),
    }
    e = light_elements_module
    assert e.NUCLEI == tuple(nuclei)
    for i, (name, (baryons, charge)) in enumerate(nuclei.items()):
        assert (e._BARYONS[i], e._CHARGE[i]) == (baryons, charge)
        if name in known:
            defect = (e._BARYONS[i] - e._CHARGE[i]) * e._MASS[0] + e._CHARGE[i] * e._MASS[1] - e._MASS[i]
            assert 1e3 * defect * e._UNIT_MEV / baryons == pytest.approx(known[name], abs=2e-3)
    # neutron minus proton; the 13.6 eV with which hydrogen holds its electron are left out in the library
    assert e._MASS[0] - e._MASS[1] == pytest.approx(1.29333236 / e._UNIT_MEV, rel=1.1e-5)
    atoms = [8071.318, 7288.971, 13135.723, 14949.811, 14931.219, 2424.916, 14907.105, 15769.0]  # mass excess [keV]
    assert 1e3 * e._EXCESS == pytest.approx(atoms, abs=6e-4)


def test_constants_of_the_weak_rates():
    """[CODATA2022] masses and the fine structure constant; [PDG2024] lifetime; [Pitrou2018] table X."""
    assert (weak_rates._ELECTRON_MEV, weak_rates._PROTON_MEV, weak_rates._NEUTRON_MEV) == (
        0.51099895069,
        938.27208943,
        939.56542194,
    )
    assert weak_rates._ELECTRON_MEV == light_elements_module._ELECTRON_MEV
    assert 1.0 / weak_rates._ALPHA == pytest.approx(137.035999177, rel=1e-14)
    assert (weak_rates._AXIAL, weak_rates._MAGNETISM, weak_rates.NEUTRON_LIFETIME_S) == (1.2723, 1.853, 878.4)


def test_numbers_of_single_methods():
    """One number of each source: [Fang2008] c_Gamma, [MadauDickinson2014] page 6, [vanDokkum2001] Eq. (5)."""
    assert perturbations._PPF_SCALE == 0.4
    assert cosmic_history.RETURN_FRACTION_SALPETER == 0.27
    assert np.array_equal(4.0 * cosmic_rays._LAPLACE, [[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    # 2 s + 1 for n, p, d, t, he3, he4, li7, be7
    assert light_elements_module._SPIN.tolist() == [2, 2, 3, 2, 2, 1, 4, 4]
    assert weak_rates._NUCLEON == pytest.approx(
        0.5 * (1836.152673426 + 1838.683662), rel=1e-9
    )  # masses over that of e-
