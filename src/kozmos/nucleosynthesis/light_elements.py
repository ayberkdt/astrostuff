"""The first nuclei: deuterium, helium and a trace of lithium, from the density of the baryons alone.

Above 1e10 K weak reactions keep neutrons and protons in balance. Then they become too slow, one neutron remains for
every six protons, and some of them decay until the universe is cold enough for deuterium to survive, at 8e8 K. Within
minutes nearly all neutrons are bound in helium-4. What is left of the deuterium depends on how dense the baryons are, so
its abundance measures their density without any use of the microwave background.

Eight nuclei and twelve reactions are followed. Reverse reactions come from the masses of the nuclei by detailed balance.
The rates of [Pitrou2018] and of the works that it has been updated with are in ``reaction_rates.txt``:
n(p,g)d Ando et al. (2006); d(p,g)he3 Moscoso et al. (2021) and Coc et al. (2015); d(d,n)he3 and d(d,p)t Gomez Inesta et al.
(2017); t(d,n)he4 and he3(d,p)he4 de Souza et al. (2019); he3(n,p)t, t(a,g)li7 and li7(p,a)he4 Descouvemont et al. (2004);
t(p,g)he4 Serpico et al. (2004); he3(a,g)be7 Iliadis et al. (2016); be7(n,p)li7 de Souza et al. (2020).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from kozmos._sources import source
from kozmos.core.constants import (
    ATOMIC_MASS_UNIT,
    AVOGADRO,
    BOLTZMANN,
    ELEMENTARY_CHARGE,
    GRAVITATIONAL_CONSTANT,
    MEGAPARSEC,
    PLANCK,
    SPEED_OF_LIGHT,
    STEFAN_BOLTZMANN,
)
from kozmos.cosmology.early_universe import CMB_TEMPERATURE, N_EFF
from kozmos.nucleosynthesis.plasma import neutrino_temperature_ratio, pair_plasma
from kozmos.nucleosynthesis.weak_rates import NEUTRON_LIFETIME_S, neutron_proton_rates

Array = NDArray[np.float64]

NUCLEI = ("n", "p", "d", "t", "he3", "he4", "li7", "be7")
_SPIN = np.array([2.0, 2.0, 3.0, 2.0, 2.0, 1.0, 4.0, 4.0])
_BARYONS = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 7.0, 7.0])
_CHARGE = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0])
# mass excess of the neutral atoms [MeV], [NUBASE2020]
_EXCESS = np.array([8.0713181, 7.288971064, 13.135722895, 14.94981090, 14.93121888, 2.42491587, 14.907105, 15.76900])
_ELECTRON_MEV, _UNIT_MEV = 0.51099895069, 931.49410372
_MASS = _BARYONS + (_EXCESS - _CHARGE * _ELECTRON_MEV) / _UNIT_MEV  # of the nuclei, in atomic mass units
REACTIONS: dict[str, tuple[tuple[str, str], tuple[str, ...]]] = {
    "n(p,g)d": (("n", "p"), ("d",)),
    "d(p,g)he3": (("d", "p"), ("he3",)),
    "d(d,n)he3": (("d", "d"), ("he3", "n")),
    "d(d,p)t": (("d", "d"), ("t", "p")),
    "he3(n,p)t": (("he3", "n"), ("t", "p")),
    "t(d,n)he4": (("t", "d"), ("he4", "n")),
    "he3(d,p)he4": (("he3", "d"), ("he4", "p")),
    "t(p,g)he4": (("t", "p"), ("he4",)),
    "t(a,g)li7": (("t", "he4"), ("li7",)),
    "he3(a,g)be7": (("he3", "he4"), ("be7",)),
    "be7(n,p)li7": (("be7", "n"), ("li7", "p")),
    "li7(p,a)he4": (("li7", "p"), ("he4", "he4")),
}
_HOT, _WARM, _COLD = 1e11, 1e10, 6e7  # temperatures [K] where the integration begins, nuclei are added, and it ends


@dataclass(frozen=True, slots=True)
class LightElements:
    """Abundances after the first hours, once tritium and beryllium-7 have decayed.

    Attributes
    ----------
    helium_fraction : float
        Y_p: four times the number of helium-4 nuclei over the number of baryons.
    deuterium, helium3, lithium7 : float
        Numbers of nuclei relative to hydrogen; helium-3 includes tritium and lithium-7 includes beryllium-7.
    temperature_k : ndarray
        Temperatures [K] of the stored history, falling.
    time_s : ndarray
        Times since the beginning [s] at these temperatures.
    abundances : ndarray
        Numbers of ``NUCLEI`` per baryon at these temperatures, one row per nucleus.
    """

    helium_fraction: float
    deuterium: float
    helium3: float
    lithium7: float
    temperature_k: Array
    time_s: Array
    abundances: Array

    @property
    def helium_mass_fraction(self) -> float:
        """Mass of the helium over that of hydrogen and helium, as ``kozmos.cmb.Universe`` counts it: 0.5 % less."""
        atoms = _BARYONS + _EXCESS / _UNIT_MEV
        helium = 0.25 * self.helium_fraction * float(atoms[5] / atoms[1])
        return helium / (helium + 1.0 - self.helium_fraction)


@lru_cache
def _tables() -> tuple[Array, Array]:
    """ln T9 and, for every reaction, ln of the rate and of the factor of one standard deviation."""
    text = (Path(__file__).with_name("reaction_rates.txt")).read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line[0] in "0123456789"]
    table = np.log(np.array([[float(v) for v in row.split()] for row in rows]))
    return table[:, 0], table[:, 1:].reshape(len(rows), len(REACTIONS), 2)


@lru_cache(maxsize=8)
def _weak_splines(lifetime_s: float, corrections: bool) -> CubicSpline:
    t = np.geomspace(0.9 * _COLD, 1.1 * _HOT, 260)
    return CubicSpline(np.log(t), np.array(neutron_proton_rates(t, lifetime_s=lifetime_s, corrections=corrections)).T)


@lru_cache(maxsize=1)
def _plasma_splines() -> CubicSpline:
    """rho_e / rho_gamma, T_nu / T and d ln a / d ln T as functions of ln T."""
    x = np.linspace(np.log(0.9 * _COLD), np.log(1.1 * _HOT), 1200)
    ratio = CubicSpline(x, neutrino_temperature_ratio(np.exp(x)))
    # a T_nu is constant, so ln a = - ln(T_nu / T) - ln T + constant
    slope = -1.0 - ratio(x, 1) / ratio(x)
    return CubicSpline(x, np.array([pair_plasma(np.exp(x))[0], ratio(x), slope]).T)


class _Network:
    """Production and destruction of eight nuclei as a function of ln T."""

    def __init__(self, omega_b: float, n_eff: float, weak: CubicSpline, shifts: Mapping[str, float],
                 expansion: Callable[[float], float] | None) -> None:  # fmt: skip
        self.weak, self.plasma, self.expansion = weak, _plasma_splines(), expansion
        self.extra = n_eff - N_EFF
        ln_t9, table = _tables()
        shift = np.array([float(shifts.get(name, 0.0)) for name in REACTIONS])
        self.rates = CubicSpline(ln_t9, table[:, :, 0] + shift * table[:, :, 1])
        place = {name: i for i, name in enumerate(NUCLEI)}
        self.first, self.second = (np.array([place[r[0][k]] for r in REACTIONS.values()]) for k in (0, 1))
        self.out = np.array([place[r[1][0]] for r in REACTIONS.values()])
        self.other = np.array([place[r[1][1]] if len(r[1]) == 2 else -1 for r in REACTIONS.values()])
        self.stoichiometry = np.zeros((len(NUCLEI), len(REACTIONS)))
        for i in range(len(REACTIONS)):
            for k, sign in ((self.first[i], -1.0), (self.second[i], -1.0), (self.out[i], 1.0), (self.other[i], 1.0)):
                if k >= 0:
                    self.stoichiometry[k, i] += sign
        self.pairs = np.where(self.first == self.second, 0.5, 1.0)
        ln_weight = np.append(np.log(_SPIN) + 1.5 * np.log(_MASS), 0.0)
        mass = np.append(_MASS, 0.0)
        self.ln_balance = ln_weight[self.first] + ln_weight[self.second] - ln_weight[self.out] - ln_weight[self.other]
        heat = mass[self.first] + mass[self.second] - mass[self.out] - mass[self.other]  # energy set free, u c^2
        self.heat_kelvin = heat * _UNIT_MEV * 1e6 * ELEMENTARY_CHARGE.value / BOLTZMANN.value
        # baryons per cm^3 over the cube of the temperature today; the mean mass is that of the final mixture
        mass_kg = 1.006052 * ATOMIC_MASS_UNIT.value  # [Pitrou2018] Eq. (C6), (C7)
        hubble = 1e5 / MEGAPARSEC.value
        density = 3.0 * hubble**2 / (8.0 * np.pi * GRAVITATIONAL_CONSTANT.value) * omega_b  # kg / m^3
        self.baryons_today = density / mass_kg * 1e-6
        # (2 pi m_u k T / h^2)^(3/2) in 1 / cm^3 at 1 K
        thermal = ATOMIC_MASS_UNIT.value * BOLTZMANN.value * 2.0 * np.pi / PLANCK.value**2
        self.ln_thermal = 1.5 * np.log(thermal) - np.log(1e6)

    def state(self, x: float) -> tuple[float, float, float, float]:
        """Baryons per cm^3 and d(time) / d(ln T), to be multiplied with rates per second; temperature; slope of ln a."""
        t = float(np.exp(x))
        pairs, ratio, slope = self.plasma(x)
        cooled = 1.0 - (1.0 - float(ratio)) / (1.0 - (4.0 / 11.0) ** (1.0 / 3.0))  # 1 before the annihilation
        species = 3.0 + (N_EFF - 3.0) * (1.0 - cooled) + self.extra
        photons = 4.0 * STEFAN_BOLTZMANN.value / SPEED_OF_LIGHT.value**3 * t**4  # kg / m^3
        density = photons * (1.0 + pairs + species * 0.875 * ratio**4)
        rate = float(np.sqrt(8.0 * np.pi * GRAVITATIONAL_CONSTANT.value / 3.0 * density))
        if self.expansion is not None:
            rate *= self.expansion(t)
        baryons = self.baryons_today * (t * float(ratio) / (CMB_TEMPERATURE * (4.0 / 11.0) ** (1.0 / 3.0))) ** 3
        return baryons, float(slope) / rate, t, float(slope)

    def flows(self, x: float) -> tuple[Array, Array, float, Array]:
        baryons, clock, t, _ = self.state(x)
        forward = self.pairs * np.exp(self.rates(np.log(t / 1e9))) * baryons / AVOGADRO.value
        ln_back = self.ln_balance - self.heat_kelvin / t
        capture = self.other < 0
        ln_back = np.where(capture, ln_back + self.ln_thermal + 1.5 * np.log(t) - np.log(baryons), ln_back)
        return forward, forward * np.exp(np.minimum(ln_back, 500.0)), clock, self.weak(x)

    def balance(self, x: float, free: Array) -> Array:
        """Nuclei in equilibrium with given neutrons and protons per baryon."""
        baryons, _, t, _ = self.state(x)
        z, n = _CHARGE, _BARYONS - _CHARGE
        bound = (n * _MASS[0] + z * _MASS[1] - _MASS) * _UNIT_MEV * 1e6 * ELEMENTARY_CHARGE.value / BOLTZMANN.value
        ln_y = (np.log(_SPIN) - _BARYONS * np.log(2.0) + 1.5 * np.log(_MASS) - 1.5 * (n * np.log(_MASS[0]) + z * np.log(_MASS[1]))
                + (1.0 - _BARYONS) * (self.ln_thermal + 1.5 * np.log(t) - np.log(baryons)) + bound / t
                + n * np.log(free[0]) + z * np.log(free[1]))  # fmt: skip
        return np.exp(ln_y)

    def rate(self, x: float, y: Array) -> Array:
        forward, back, clock, weak = self.flows(x)
        there = np.append(y, 1.0)
        change = self.stoichiometry @ (
            forward * y[self.first] * y[self.second] - back * y[self.out] * there[self.other]
        )
        turned = weak[0] * y[0] - weak[1] * y[1]
        change[0] -= turned
        change[1] += turned
        return change * clock

    def jacobian(self, x: float, y: Array) -> Array:
        forward, back, clock, weak = self.flows(x)
        there = np.append(y, 1.0)
        by = np.zeros((len(REACTIONS), len(NUCLEI) + 1))
        row = np.arange(len(REACTIONS))
        np.add.at(by, (row, self.first), forward * y[self.second])
        np.add.at(by, (row, self.second), forward * y[self.first])
        np.add.at(by, (row, self.out), -back * there[self.other])
        np.add.at(by, (row, self.other), -back * y[self.out])
        out = self.stoichiometry @ by[:, :-1]
        out[0, 0] -= weak[0]
        out[0, 1] += weak[1]
        out[1, 0] += weak[0]
        out[1, 1] -= weak[1]
        return out * clock


@source(
    "LINX2025",
    where="folder linx/data/nuclear_rates/key_PRIMAT_2023, commit 0e41596: rates and uncertainties of twelve reactions",
    status="read",
    note="the tables are those of PRIMAT v0.2.2; the papers behind them are named in the module",
)
@source(
    "NUBASE2020",
    where="table nubase_4.mas20.txt, columns 19-31: mass excess of n, 1H, 2H, 3H, 3He, 4He, 7Li, 7Be",
    status="read",
    note="read from the copy in the folder generate_rates of PRIMAT, commit 6f7e568",
)
@source(
    "Pitrou2018",
    where="Eq. (12), (40) expansion; (137)-(141) network and reverse rates; (C5)-(C8) baryons; section V.A the three stages "
    "(arXiv:1801.08023 pages 8, 11, 24, 25, 28, 29, 52)",
    status="read",
)
def light_elements(
    omega_b: float,
    *,
    n_eff: float = N_EFF,
    lifetime_s: float = NEUTRON_LIFETIME_S,
    corrections: bool = True,
    rate_shifts: Mapping[str, float] | None = None,
    expansion: Callable[[float], float] | None = None,
) -> LightElements:
    """Compute the abundances of the light elements that the first hours leave behind.

    Parameters
    ----------
    omega_b : float
        Density of the baryons today times h^2.
    n_eff : float
        Effective number of neutrinos. What exceeds 3.044 is taken as radiation that is always there.
    lifetime_s : float
        Mean lifetime of the free neutron [s].
    corrections : bool
        See ``weak_rates.neutron_proton_rates``.
    rate_shifts : mapping or None
        Names of ``REACTIONS`` and by how many standard deviations their rates are raised.
    expansion : callable or None
        ``expansion(temperature_k)``: expansion rate over that of the standard universe, any positive function.

    Returns
    -------
    LightElements

    References
    ----------
    [Pitrou2018] Eq. (12), (40), (137)-(141), (C5)-(C8); [LINX2025]; [NUBASE2020]; results compared with [Pitrou2021].

    Validity
    --------
    The network itself is good to 0.05 % for helium, 0.1 % for deuterium and helium-3 and 2 % for lithium, for which some of
    the missing reactions matter. The error of the deuterium is that of the measured rates: 1.5 % according to [Pitrou2021],
    while a code with another choice of rates finds 5 % more (PArthENoPE). Neutrinos decouple at once and have no chemical
    potential.

    Verification
    ------------
    tests/unit/test_nucleosynthesis.py: the abundances of [Pitrou2021] table 2, whose network has hundreds of reactions, and
    the effect of the corrections in table V of [Pitrou2018]; baryons are conserved; equilibrium at high temperature.
    tests/oracle/test_nucleosynthesis_oracle.py: the tables of PRIMAT that come with CAMB, over a range of baryon densities
    and numbers of neutrinos.
    """
    if not 0.001 <= omega_b <= 0.2:
        raise ValueError("omega_b must lie between 0.001 and 0.2")
    if not n_eff > 0.0:
        raise ValueError("n_eff must be positive")
    shifts = dict(rate_shifts or {})
    if set(shifts) - set(REACTIONS):
        raise ValueError(f"unknown reactions {sorted(set(shifts) - set(REACTIONS))}")
    network = _Network(omega_b, n_eff, _weak_splines(float(lifetime_s), corrections), shifts, expansion)
    hot, warm, cold = np.log(_HOT), np.log(_WARM), np.log(_COLD)

    def weak_only(x: float, y: Array) -> Array:
        weak, clock = network.weak(x), network.state(x)[1]
        return np.array([(weak[1] - (weak[0] + weak[1]) * y[0]) * clock])

    start = network.weak(hot)
    first = solve_ivp(weak_only, (hot, warm), [start[1] / (start[0] + start[1])], method="Radau", rtol=1e-8, atol=1e-12)
    neutrons = float(first.y[0, -1])
    y = network.balance(warm, np.array([neutrons, 1.0 - neutrons]))
    y[1] -= float(_BARYONS @ y) - 1.0
    small = np.array([1e-13, 1e-13, 1e-15, 1e-17, 1e-15, 1e-13, 1e-19, 1e-19])
    found = solve_ivp(network.rate, (warm, cold), y, method="BDF", jac=network.jacobian, rtol=1e-7, atol=small)
    if not found.success:
        raise RuntimeError(f"the network could not be integrated: {found.message}")
    history = np.concatenate([np.zeros((len(NUCLEI), first.t.size - 1)), found.y], axis=1)
    history[0, : first.t.size - 1] = first.y[0, :-1]
    history[1, : first.t.size - 1] = 1.0 - first.y[0, :-1]
    n, p, d, t, he3, he4, li7, be7 = found.y[:, -1]
    hydrogen = p + n
    places = np.concatenate([first.t[:-1], found.t])
    grid = np.linspace(hot, cold, 600)
    clock = CubicSpline(grid[::-1], [network.state(x)[1] for x in grid[::-1]]).antiderivative()
    begin = -0.5 * network.state(hot)[1]  # radiation alone: the time is half of the inverse expansion rate
    return LightElements(
        float(4.0 * he4), float(d / hydrogen), float((he3 + t) / hydrogen), float((li7 + be7) / hydrogen),
        np.exp(places), begin + np.asarray(clock(places) - clock(hot)), history,
    )  # fmt: skip
