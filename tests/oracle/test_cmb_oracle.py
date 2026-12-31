"""The whole solver of ``kozmos.cmb`` against the Boltzmann code CAMB."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cmb import Universe, cmb_spectra, lens_spectra, matter_power, recombination
from kozmos.cosmology.cmb_likelihood import bandpower_residuals
from kozmos.cosmology.power_spectrum import top_hat_sigma

camb = pytest.importorskip("camb", reason="CAMB is not installed (extra: oracles)")
pytestmark = pytest.mark.oracle_heavy

LCDM = {}
# w0-wa dark energy that crosses -1, other densities, three massive neutrinos, another helium fraction
EXOTIC = {"w0": -0.75, "wa": -0.9, "h": 0.66, "omega_b": 0.0230, "omega_c": 0.115, "mass": 0.24, "helium": 0.26}


def reference(w0=-1.0, wa=0.0, h=0.674, omega_b=0.0224, omega_c=0.12, mass=0.06, helium=0.2454):
    p = camb.set_params(
        H0=100 * h, ombh2=omega_b, omch2=omega_c, mnu=mass, omk=0, tau=0.054, As=2.1e-9, ns=0.965, YHe=helium,
        w=w0, wa=wa, dark_energy_model="ppf", **({} if mass < 0.1 else {"num_massive_neutrinos": 3, "neutrino_hierarchy": "degenerate"}),
    )  # fmt: skip
    p.set_for_lmax(3800, lens_potential_accuracy=3, k_eta_fac=3)
    p.set_matter_power(redshifts=[0.0], kmax=10.0)
    p.NonLinear = camb.model.NonLinear_none
    p.set_accuracy(AccuracyBoost=1.5, lSampleBoost=2)
    return camb.get_results(p), p


def ours(w0=-1.0, wa=0.0, h=0.674, omega_b=0.0224, omega_c=0.12, mass=0.06, helium=0.2454):
    masses = (0.0, 0.0, mass) if mass < 0.1 else (mass / 3,) * 3
    dark = None if (w0, wa) == (-1.0, 0.0) else lambda z: (1 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    return Universe(
        h=h, omega_b=omega_b, omega_c=omega_c, optical_depth=0.054, neutrino_masses_ev=masses, helium_fraction=helium,
        dark_energy=dark,
    )  # fmt: skip


@pytest.fixture(scope="module", params=[LCDM, EXOTIC], ids=["LCDM", "exotic"])
def pair(request):
    results, _ = reference(**request.param)
    universe = ours(**request.param)
    names = ("unlensed_scalar", "lensed_scalar", "lens_potential")
    spectra = cmb_spectra(universe, np.log(21.0), 0.965)
    return results, results.get_cmb_power_spectra(CMB_unit="muK", spectra=names), universe, spectra


def test_ionization_history(pair):
    results, _, universe, _ = pair
    z = np.array([100.0, 400, 700, 900, 1000, 1100, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 3000, 4500, 5500, 7000])
    theirs = results.get_background_redshift_evolution(z, ["x_e", "T_b"], format="array")
    x, t = universe.history.evaluate(z)
    assert x == pytest.approx(theirs[:, 0], rel=5e-5)
    assert t == pytest.approx(theirs[:, 1], rel=1e-5)


def test_background_numbers(pair):
    results, _, universe, _ = pair
    derived = results.get_derived_params()
    assert universe.decoupling_redshift == pytest.approx(derived["zstar"], abs=0.05)
    assert universe.drag_redshift == pytest.approx(derived["zdrag"], abs=0.05)
    assert universe.sound_horizon(universe.drag_redshift) == pytest.approx(derived["rdrag"], rel=2e-5)
    assert 100 * universe.acoustic_angle == pytest.approx(derived["thetastar"], rel=3e-5)


def test_spectra(pair):
    # the difference is compared with the variance of a perfect measurement of the whole sky
    _, theirs, _, spectra = pair
    lensed = theirs["lensed_scalar"]
    ell = np.arange(30, 2501)
    for mine, column in ((spectra.tt, 0), (spectra.ee, 1)):
        ratio = mine[ell] / lensed[ell, column] - 1.0
        assert np.max(np.abs(ratio)) < 4e-3
        assert np.sum(ratio**2 * (2 * ell + 1) / 2) < 5.0
        assert np.max(np.abs(mine[2:30] / lensed[2:30, column] - 1.0)) < 0.03
    cross = (spectra.te[ell] - lensed[ell, 3]) / np.sqrt(lensed[ell, 0] * lensed[ell, 1])
    assert np.max(np.abs(cross)) < 2e-3
    ell = np.arange(10, 1500)
    assert spectra.bb[ell] == pytest.approx(lensed[ell, 2], rel=5e-3)


@pytest.mark.parametrize(("lyman_alpha", "decoupling"), [(-0.8, 1125.29), (8.0, 1068.76)])
def test_spectra_after_an_earlier_and_a_later_recombination(lyman_alpha, decoupling):
    # CAMB with a changed escape of the Lyman-alpha photons; its free electrons are the ionization history here
    p = camb.set_params(H0=67.4, ombh2=0.0224, omch2=0.12, mnu=0.06, omk=0, tau=0.054, As=2.1e-9, ns=0.965, YHe=0.2454)
    p.set_for_lmax(3800, lens_potential_accuracy=3, k_eta_fac=3)
    p.NonLinear = camb.model.NonLinear_none
    p.set_accuracy(AccuracyBoost=1.5, lSampleBoost=2)
    p.Recomb.AGauss1, p.Recomb.zGauss1, p.Recomb.wGauss1 = lyman_alpha, np.log(1301.0), 0.5
    results = camb.get_results(p)
    z = np.linspace(20.0, 2800.0, 5601)
    free = results.get_background_redshift_evolution(z, ["x_e"], format="array")[:, 0]

    def history(q, standard):
        return np.where((q > 20.0) & (q < 2800.0), np.interp(q, z, free), standard)

    universe = Universe(h=0.674, omega_b=0.0224, omega_c=0.12, optical_depth=0.054, helium_fraction=0.2454,
                        neutrino_masses_ev=(0.0, 0.0, 0.06), ionization=history)  # fmt: skip
    derived = results.get_derived_params()
    assert derived["zstar"] == pytest.approx(decoupling, abs=0.1)  # the change is large: 1089.86 without it
    assert universe.decoupling_redshift == pytest.approx(derived["zstar"], abs=0.05)
    assert universe.sound_horizon(universe.drag_redshift) == pytest.approx(derived["rdrag"], rel=2e-5)
    mine = cmb_spectra(universe, np.log(21.0), 0.965)
    lensed = results.get_cmb_power_spectra(CMB_unit="muK", spectra=("lensed_scalar",))["lensed_scalar"]
    ell = np.arange(30, 2501)
    for spectrum, column in ((mine.tt, 0), (mine.ee, 1)):
        ratio = spectrum[ell] / lensed[ell, column] - 1.0
        assert np.max(np.abs(ratio)) < 4e-3
        assert np.sum(ratio**2 * (2 * ell + 1) / 2) < 5.0


def test_lensing_potential(pair):
    _, theirs, _, spectra = pair
    ell = np.arange(20, 2001)
    assert spectra.lensing[ell] == pytest.approx(theirs["lens_potential"][ell, 0], rel=5e-3)


def test_lensing_alone(pair):
    # the unlensed spectra of CAMB go in, its lensed spectra must come out
    _, theirs, _, _ = pair
    plain, potential = theirs["unlensed_scalar"], theirs["lens_potential"]
    ell = np.arange(3501)
    f = np.maximum(ell * (ell + 1), 1) / (2 * np.pi)
    s = np.zeros(3501)
    s[2:] = potential[2:3501, 0] * 2 * np.pi / (ell[2:] * (ell[2:] + 1.0)) ** 2
    out = lens_spectra(plain[ell, 0] / f, plain[ell, 3] / f, plain[ell, 1] / f, s, 2500)
    q = np.arange(2, 2501)
    for mine, column in ((out[0], 0), (out[2], 1)):
        assert mine[q] * f[q] == pytest.approx(theirs["lensed_scalar"][q, column], rel=6e-4)


def test_matter_power(pair):
    results, _, universe, _ = pair
    theirs = results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False)
    p = matter_power(universe, 0.0, np.log(21.0), 0.965, k_max=2.0)
    k = np.geomspace(2e-4, 4.0, 300)
    assert p(k) == pytest.approx(theirs.P(0.0, k), rel=4e-3)
    assert top_hat_sigma(8.0 / universe.h, p) == pytest.approx(results.get_sigma8()[-1], rel=1e-3)


@pytest.mark.network
def test_planck_likelihood(tmp_path):
    # the number that matters: chi-square of the 615 bandpowers of Planck 2018 at the best fit of the collaboration
    data = load_planck_lite(tmp_path)
    p = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.12, mnu=0.06, tau=0.0544, As=2.0989e-9, ns=0.9649, YHe=0.2454)
    p.set_for_lmax(3500, lens_potential_accuracy=2)
    c = camb.get_results(p).get_cmb_power_spectra(p, CMB_unit="muK", spectra=("total",))["total"]
    theirs = bandpower_residuals(data, c[:2511, 0], c[:2511, 3], c[:2511, 1])
    s = cmb_spectra(Universe(), np.log(20.989), 0.9649, l_max=2510)
    mine = bandpower_residuals(data, s.tt, s.te, s.ee)
    assert mine @ mine == pytest.approx(theirs @ theirs, abs=1.5)
    assert np.sum((mine - theirs) ** 2) < 1.0


def test_the_numbers_that_stand_for_cosmorec_are_those_of_camb():
    """The changes of the recombination equations that make them agree with the multilevel code: a double entry."""
    theirs = camb.recombination.Recfast()
    lines = (
        (theirs.AGauss1, theirs.zGauss1, theirs.wGauss1),
        (theirs.AGauss2, theirs.zGauss2, theirs.wGauss2),
    )
    assert (recombination.HYDROGEN_FUDGE, recombination._HELIUM_OPACITY) == (
        theirs.RECFAST_fudge,
        theirs.RECFAST_fudge_He,
    )
    assert np.array(recombination._LINE) == pytest.approx(np.array(lines), rel=1e-12, abs=0.0)
