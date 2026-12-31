"""Recombination and reionization."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cmb import (
    helium_recombination_coefficient,
    hydrogen_recombination_coefficient,
    ionization_history,
    reionization_fraction,
)
from kozmos.core.constants import MEGAPARSEC

OMEGA_M, OMEGA_R = 0.1430, 4.18e-5


def hubble(z: float) -> float:
    zp1 = 1.0 + z
    return 1e5 / MEGAPARSEC.value * float(np.sqrt(OMEGA_R * zp1**4 + OMEGA_M * zp1**3 + 0.31))


@pytest.fixture(scope="module")
def standard():
    return ionization_history(0.0224, hubble)


def test_coefficients():
    assert hydrogen_recombination_coefficient(1e4) == pytest.approx(
        4.309e-19 / 1.6703, rel=1e-12, abs=0.0
    )  # 2.6e-19 m^3/s
    cold, hot = hydrogen_recombination_coefficient(np.array([3000.0, 6000.0]))
    assert cold > hot
    t = 5000.0
    s0, s1 = np.sqrt(t / 3.0), np.sqrt(t / 10**5.114)
    assert helium_recombination_coefficient(t) == pytest.approx(
        10**-16.744 / (s0 * (1 + s0) ** 0.289 * (1 + s1) ** 1.711), rel=1e-12, abs=0.0
    )
    assert helium_recombination_coefficient(t, triplet=True) > helium_recombination_coefficient(t)


def test_ionization_stages(standard):
    f = standard.helium_per_hydrogen
    assert f == pytest.approx(0.2454 / (3.9715 * 0.7546), rel=1e-12, abs=0.0)
    x = standard.electrons(np.array([9000.0, 4000.0, 1700.0]))
    assert x[0] == pytest.approx(1 + 2 * f, abs=1e-6)
    assert x[1] == pytest.approx(1 + f, abs=1e-3)
    assert x[2] == pytest.approx(1.0, abs=0.01)
    assert standard.hydrogen_density == pytest.approx(0.19, abs=0.005)  # per cubic metre


def test_history_is_smooth_and_freezes_out(standard):
    z = np.linspace(0.0, 8000.0, 4001)
    x, t = standard.evaluate(z)
    assert np.all(np.diff(x) > -1e-9)
    assert np.max(np.abs(np.diff(x))) < 0.02  # no jump where one phase of the integration follows another
    assert 1.5e-4 < x[0] < 3e-4
    half = np.interp(0.5, x[z < 2000], z[z < 2000])
    assert 1200.0 < half < 1300.0
    assert t[np.searchsorted(z, 1000.0)] == pytest.approx(2.7255 * 1001.0, rel=1e-4)
    late = standard.matter_temperature(np.array([10.0, 20.0]))
    assert late[1] / late[0] == pytest.approx((21 / 11) ** 2, rel=0.03)  # adiabatic cooling after decoupling


def test_saha_at_the_start_of_hydrogen_recombination(standard):
    # Saha holds while 0.5 % is neutral, and overestimates the speed of recombination afterwards
    from kozmos.core.constants import BOLTZMANN, ELECTRON_MASS, PLANCK

    def saha(z: float) -> float:
        t = 2.7255 * (1 + z)
        n = standard.hydrogen_density * (1 + z) ** 3
        r = (2 * np.pi * ELECTRON_MASS.value * BOLTZMANN.value * t / PLANCK.value**2) ** 1.5 * np.exp(-157807.0 / t) / n
        return 2 * r / (r + np.sqrt(r * r + 4 * r))

    assert standard.electrons(1650.0) == pytest.approx(saha(1650.0), abs=2e-3)
    assert standard.electrons(1200.0) > 1.3 * saha(1200.0)


def test_faster_recombination_leaves_fewer_electrons(standard):
    fast = ionization_history(0.0224, hubble, hydrogen_fudge=1.3)
    assert fast.electrons(100.0) < standard.electrons(100.0)
    dense = ionization_history(0.030, hubble)
    assert dense.electrons(100.0) < standard.electrons(100.0)
    plain = ionization_history(0.0224, hubble, hydrogen_fudge=1.14, corrections=False)
    z = np.array([800.0, 1100.0, 2000.0])
    assert np.max(np.abs(plain.electrons(z) / standard.electrons(z) - 1.0)) < 0.03


def test_shapes(standard):
    assert np.ndim(standard.electrons(1000.0)) == 0
    assert standard.electrons(np.ones((2, 3)) * 1000.0).shape == (2, 3)
    with pytest.raises(ValueError, match="negative"):
        standard.electrons(-0.5)


def test_reionization():
    f = 0.08
    assert reionization_fraction(0.0, 7.7, f) == pytest.approx(1 + 2 * f, abs=1e-3)
    assert reionization_fraction(7.7, 7.7, f) == pytest.approx((1 + f) / 2, abs=1e-9)
    assert reionization_fraction(20.0, 7.7, f) < 1e-6
    with pytest.raises(ValueError, match="positive"):
        reionization_fraction(1.0, 0.0, f)


def test_guards():
    with pytest.raises(ValueError, match="positive"):
        ionization_history(0.0, hubble)
    with pytest.raises(ValueError, match="positive"):
        ionization_history(0.02, hubble, helium_fraction=1.0)
