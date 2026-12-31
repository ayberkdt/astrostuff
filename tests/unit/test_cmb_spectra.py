"""Spectra: scaling laws, limits, and the shape of the first peak. The comparison with CAMB is in tests/oracle."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from kozmos.cmb import Universe, cmb_spectra, matter_power, primordial_power, transfer_functions
from kozmos.cosmology.power_spectrum import no_wiggle_transfer, top_hat_sigma

FAST = {"l_max": 700, "accuracy": 0.7}


@pytest.fixture(scope="module")
def planck():
    return cmb_spectra(transfer_functions(Universe(), **FAST), lensed=False, l_max=700)


def test_primordial_power():
    assert primordial_power(0.05) == pytest.approx(np.exp(3.044) * 1e-10, rel=1e-14, abs=0.0)
    assert primordial_power(0.5, tilt=0.96) / primordial_power(0.05) == pytest.approx(10**-0.04, rel=1e-12, abs=0.0)


def test_first_peak_and_plateau(planck):
    assert planck.multipoles[planck.tt.argmax()] == planck.tt.argmax()
    assert planck.tt.argmax() == pytest.approx(220, abs=4)
    assert planck.tt.max() == pytest.approx(5750.0, rel=0.02)
    assert np.all(planck.tt[:2] == 0.0)
    assert 700.0 < planck.tt[10] < 1100.0
    trough = 300 + np.argmin(planck.tt[300:500])
    second = 450 + np.argmax(planck.tt[450:650])
    assert trough == pytest.approx(410, abs=10)
    assert second == pytest.approx(537, abs=10)
    # E modes are strongest where the velocity is largest: between the peaks of the temperature
    assert 350 + np.argmax(planck.ee[350:450]) == pytest.approx(396, abs=8)
    assert np.all(np.abs(planck.te[2:]) <= np.sqrt(planck.tt[2:] * planck.ee[2:]) * (1 + 1e-6))
    assert np.all(planck.bb == 0.0) and planck.lensing is None


def test_amplitude_tilt_and_custom_power(planck):
    double = cmb_spectra(planck.transfer, ln_amplitude=3.044 + np.log(2.0), lensed=False, l_max=700)
    assert double.tt == pytest.approx(2.0 * planck.tt, rel=1e-12)
    red = cmb_spectra(planck.transfer, tilt=0.9, lensed=False, l_max=700)
    assert red.tt[3] > planck.tt[3] and red.tt[600] == pytest.approx(planck.tt[600], rel=0.02)
    mine = cmb_spectra(planck.transfer, power=lambda k: primordial_power(k), lensed=False, l_max=700)
    assert mine.te == pytest.approx(planck.te, rel=1e-12, abs=0.0)
    # power in a narrow band of k appears at l = k times the distance
    band = cmb_spectra(planck.transfer, power=lambda k: np.exp(-(((k - 0.02) / 2e-4) ** 2)), lensed=False, l_max=700)
    assert band.ee.argmax() == pytest.approx(0.02 * planck.transfer.distance, rel=0.03)


def test_finer_multipoles_for_narrow_features():
    fine = transfer_functions(Universe(), **FAST, multipoles=np.concatenate([np.arange(2, 30), np.arange(30, 761, 10)]))
    usual = transfer_functions(Universe(), **FAST)
    smooth = [cmb_spectra(t, lensed=False, l_max=700).tt[30:700] for t in (fine, usual)]
    assert smooth[0] == pytest.approx(smooth[1], rel=2e-3)

    # a band of k that is 10 multipoles wide: the usual grid is too coarse for it
    medium = replace(
        fine,
        multipoles=fine.multipoles[::2],
        temperature=fine.temperature[::2],
        polarization=fine.polarization[::2],
    )

    def band(k):
        return np.exp(-(((k - 0.03) / 7e-4) ** 2))

    sharp = [cmb_spectra(t, power=band, lensed=False, l_max=690).tt for t in (fine, medium, usual)]
    errors = [np.max(np.abs(s - sharp[0])) / sharp[0].max() for s in sharp]
    assert errors[1] < 0.5 * errors[2]
    with pytest.raises(ValueError, match="multipoles"):
        transfer_functions(Universe(), **FAST, multipoles=np.arange(2, 600))


def test_optical_depth_hides_the_small_scales(planck):
    more = cmb_spectra(transfer_functions(Universe(optical_depth=0.0944), **FAST), lensed=False, l_max=700)
    ell = slice(150, 650)
    assert np.mean(more.tt[ell] / planck.tt[ell]) == pytest.approx(np.exp(-0.08), rel=3e-3)
    assert more.ee[3] / planck.ee[3] > 2.0  # and scatters new polarization on large scales


def test_the_same_angle_gives_the_same_peaks(planck):
    # other late universe, same physical densities: the spectrum only shifts with the distance
    other = Universe(h=0.72)
    shifted = cmb_spectra(transfer_functions(other, **FAST), lensed=False, l_max=700)
    stretch = Universe().acoustic_angle / other.acoustic_angle
    ell = np.arange(150, 600)
    assert shifted.tt[ell] == pytest.approx(np.interp(ell / stretch, planck.multipoles, planck.tt), rel=0.01)


def test_lensed_spectra_need_room():
    transfer = transfer_functions(Universe(), l_max=1000, accuracy=0.5)
    lensed = cmb_spectra(transfer, l_max=300)
    plain = cmb_spectra(transfer, l_max=300, lensed=False)
    assert lensed.tt[2:] == pytest.approx(plain.tt[2:], rel=0.01)
    assert np.all(lensed.bb[2:] > 0.0)
    assert 5e-8 < lensed.lensing[2:100].max() < 3e-7
    with pytest.raises(ValueError, match="reach l"):
        cmb_spectra(transfer, l_max=900)
    with pytest.raises(ValueError, match="l_max"):
        transfer_functions(Universe(), l_max=20)
    with pytest.raises(ValueError, match="accuracy"):
        transfer_functions(Universe(), accuracy=0.1)


def test_matter_power():
    u = Universe(neutrino_masses_ev=(0.0, 0.0, 0.0))
    p = matter_power(u, k_max=0.6)
    s8 = float(top_hat_sigma(8.0 / u.h, p))
    assert s8 == pytest.approx(0.82, abs=0.01)
    # long waves have the primordial slope; the smooth fit of Eisenstein and Hu agrees in shape to the oscillations
    assert p(2e-4) / p(1e-4) == pytest.approx(2**0.9649, rel=3e-3)
    k = np.geomspace(1e-3, 0.5, 200)
    smooth = k**0.9649 * no_wiggle_transfer(k, u.omega_matter * u.h**2, u.omega_b) ** 2
    ratio = p(k) / smooth
    ratio /= ratio[0]
    assert np.max(np.abs(ratio - 1.0)) < 0.11
    # structure grew by the growth factor
    earlier = matter_power(u, 1.0, k_max=0.6)
    assert np.sqrt(earlier(0.05) / p(0.05)) == pytest.approx(0.61, abs=0.01)
    assert p(5.0) < p(1.0)
    with pytest.raises(ValueError, match="positive"):
        p(0.0)
    with pytest.raises(ValueError, match="redshift"):
        matter_power(u, -1.0)
