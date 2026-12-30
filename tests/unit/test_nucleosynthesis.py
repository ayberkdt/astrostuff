"""The light elements against published numbers and against laws that any network has to obey."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.nucleosynthesis import (
    NUCLEI,
    REACTIONS,
    light_elements,
    neutrino_temperature_ratio,
    neutron_proton_rates,
    pair_plasma,
)
from kozmos.nucleosynthesis.plasma import ELECTRON_KELVIN

BARYONS = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 7.0, 7.0])


def numbers(made):
    return np.array([made.helium_fraction, 1e5 * made.deuterium, 1e5 * made.helium3, 1e10 * made.lithium7])


def test_pairs_and_neutrinos_at_both_ends():
    energy, entropy = pair_plasma(np.array([1e13, 5e7]))
    assert energy == pytest.approx([1.75, 0.0], abs=1e-5)
    assert entropy == pytest.approx([1.75, 0.0], abs=1e-5)
    assert neutrino_temperature_ratio(np.array([1e13, 5e7])) == pytest.approx([1.0, (4 / 11) ** (1 / 3)], rel=1e-5)
    with pytest.raises(ValueError, match="positive"):
        pair_plasma(0.0)


def test_entropy_is_the_slope_of_the_pressure():
    t = np.geomspace(3e8, 3e10, 7)

    def pressure(temperature):
        energy, entropy = pair_plasma(temperature)
        return (4 / 3 * entropy - energy) * temperature**4

    slope = (pressure(t * 1.0001) - pressure(t * 0.9999)) / (0.0002 * t)
    assert slope == pytest.approx(4 / 3 * pair_plasma(t)[1] * t**3, rel=1e-5)


def test_weak_rates():
    # free neutrons decay with their lifetime; detailed balance is exact where the nucleons are infinitely heavy
    decay, back = neutron_proton_rates(5e7, lifetime_s=900.0)
    assert decay * 900.0 == pytest.approx(1.0, rel=3e-4)
    assert back < 1e-50
    t = np.array([2e9, 1e10, 5e10])
    forward, back = neutron_proton_rates(t, t, corrections=False)
    gap = (939.56542194 - 938.27208943) / 0.51099895069 * ELECTRON_KELVIN
    assert back / forward == pytest.approx(np.exp(-gap / t), rel=1e-8)


def test_published_abundances():
    # [Pitrou2021] table 2: a network of hundreds of reactions with nearly the same rates
    made = numbers(light_elements(0.02242, lifetime_s=879.4))
    assert made[:3] == pytest.approx([0.24721, 2.439, 1.039], rel=1e-3)
    assert made[3] == pytest.approx(5.464, rel=0.02)


def test_effect_of_the_corrections():
    # [Pitrou2018] table V: "Born" and "RC+FM+WM" differ by 0.00443 in Y_p and by 1 % in deuterium
    plain, full = (numbers(light_elements(0.02225, lifetime_s=879.5, corrections=c)) for c in (False, True))
    assert full[0] - plain[0] == pytest.approx(0.00443, abs=2e-5)
    assert full[1] / plain[1] - 1.0 == pytest.approx(0.0099, abs=5e-4)


def test_published_sensitivities():
    # [Pitrou2018] table VI: d ln(abundance) / d ln(parameter) at omega_b = 0.02225, N = 3, 879.5 s
    def slope(step, **change):
        up, down = (numbers(light_elements(**{key: v(1 + s) for key, v in change.items()})) for s in (step, -step))
        return np.log(up / down) / (2 * step)

    fixed = {"n_eff": lambda f: 3.044, "lifetime_s": lambda f: 879.5, "omega_b": lambda f: 0.02225}
    baryons = slope(0.02, **(fixed | {"omega_b": lambda f: 0.02225 * f}))
    neutrinos = slope(0.02, **(fixed | {"n_eff": lambda f: 3.044 + 3.0 * (f - 1.0)}))
    lifetime = slope(0.01, **(fixed | {"lifetime_s": lambda f: 879.5 * f}))
    assert baryons == pytest.approx([0.039, -1.646, -0.567, 2.076], abs=0.03)
    assert neutrinos == pytest.approx([0.164, 0.409, 0.136, -0.277], abs=0.02)
    assert lifetime == pytest.approx([0.732, 0.422, 0.141, 0.438], abs=0.01)


def test_baryons_are_conserved_and_the_start_is_in_equilibrium():
    made = light_elements(0.0224)
    assert BARYONS @ made.abundances == pytest.approx(1.0, abs=1e-7)
    assert np.all(np.diff(made.temperature_k) < 0.0) and made.abundances.shape[0] == len(NUCLEI)
    hot = np.argmin(np.abs(made.temperature_k - 5e10))
    forward, back = neutron_proton_rates(made.temperature_k[hot])
    assert made.abundances[0, hot] == pytest.approx(back / (forward + back), rel=1e-3)
    # helium counted by mass, as the solver for the microwave background wants it
    assert made.helium_mass_fraction == pytest.approx(0.2458, abs=2e-4)


def test_the_clock():
    # with constant numbers of particles t = sqrt(3 / (32 pi G rho)): 0.99 s at 1e10 K (10.7 kinds) and 178 s at 1e9 K
    made = light_elements(0.0224, n_eff=3.044)
    times = np.exp(np.interp(-np.log([5e10, 1e8]), -np.log(made.temperature_k), np.log(made.time_s)))
    photons = 4 * 5.670374419e-8 / 299792458.0**3
    kinds = np.array([1 + 7 / 4 + 3 * 7 / 8, 1 + 3.044 * 7 / 8 * (4 / 11) ** (4 / 3)])
    simple = np.sqrt(3 / (32 * np.pi * 6.6743e-11 * photons * kinds * np.array([5e10, 1e8]) ** 4))
    assert times == pytest.approx(simple, rel=5e-3)
    assert np.all(np.diff(made.time_s) > 0.0)


def test_faster_expansion_is_the_same_as_more_neutrinos():
    extra = 0.7

    def faster(temperature):
        pairs, nu = float(pair_plasma(temperature)[0]), 0.875 * float(neutrino_temperature_ratio(temperature)) ** 4
        cooled = 1.0 - (1.0 - (nu / 0.875) ** 0.25) / (1.0 - (4 / 11) ** (1 / 3))
        standard = 1.0 + pairs + (3.0 + 0.044 * (1.0 - cooled)) * nu
        return np.sqrt(1.0 + extra * nu / standard)

    more, fast = light_elements(0.0224, n_eff=3.044 + extra), light_elements(0.0224, expansion=faster)
    assert numbers(fast) == pytest.approx(numbers(more), rel=2e-5)


def test_reactions_that_burn_deuterium():
    base = light_elements(0.0224).deuterium
    for name in ("d(p,g)he3", "d(d,n)he3", "d(d,p)t"):
        assert light_elements(0.0224, rate_shifts={name: 3.0}).deuterium < 0.995 * base
    assert light_elements(0.0224, rate_shifts={"li7(p,a)he4": 3.0}).deuterium == pytest.approx(base, rel=1e-6)
    assert len(REACTIONS) == 12


@pytest.mark.parametrize(
    "wrong", [{"omega_b": 0.0}, {"omega_b": 0.02, "n_eff": 0.0}, {"omega_b": 0.02, "rate_shifts": {"n(p,x)d": 1.0}}]
)
def test_wrong_input(wrong):
    with pytest.raises(ValueError):
        light_elements(**wrong)
