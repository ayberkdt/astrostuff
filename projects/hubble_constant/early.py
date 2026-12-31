"""The early universe: Planck spectra for the standard theory and for the assumptions that can be dropped.

Standard: the ionization history of recombination, a primordial spectrum that is a power law, and no energy besides
radiation, matter and the late dark energy.

``ionization``: the free electrons follow *any monotone history*. It is written as x(z) = x_standard(g(z)) with a function
g that increases; g is linear between eleven redshifts, and the conditions are bounds on its steps.

``spectrum``: the primordial spectrum is *any positive function*, linear in k between about a hundred wavenumbers.

``field``: a scalar field takes part in the expansion that *never stands still or turns round*. Its density falls as
(1 + z)^s with any s between 0.05 and 6, which is w between -0.983 and 1, linear in ln(1 + z) between eleven redshifts; before
redshift 150 000 it hardly moves. It is perturbed as a fluid with a sound speed of 1. The limit 0.05 is there because a field that
stands still and then starts with a corner in w would need an infinite force.

``axion``: the usual model of early dark energy, a field in the potential m^2 f^2 (1 - cos(phi / f))^3 ([Smith2020]). It swings
through the minimum of its potential, which no history of the kind above does; here it obeys its own equation of motion.

``potential``: a scalar field in *any potential that falls to a minimum*. V is the sixth power of a function that falls, with a
slope given at thirteen places, 0.065 Planck masses apart, and smooth between them; so V is not negative, and it has its minimum
where the function changes sign. The field starts at rest at the first value. This holds the axion-like field as well as one that
rolls without turning round. The sixth power is that of the axion-like field near its minimum; other shapes of the minimum are
met only as closely as the thirteen slopes allow. Hollows on the way are left out: a field that is caught in one swings like dark matter
from then on.

``ground``: ACT DR6 and SPT-3G D1 are used in addition to Planck, which is then restricted to large angles, as the
collaborations do ([Louis2025] section 6.3, [Camphuis2025] section VII.A).

``own_lensing``: the late history has to bend the light as much as the spectra need.

``maps``: the spectrum of the lenses in the map of ACT DR6 is used too, and structure is nonlinear.

``deuterium``: the abundance of deuterium in old gas clouds is used too. Two evaluations of the nuclear reaction rates differ
by more than their errors: the prediction of ``kozmos.nucleosynthesis`` has those of PRIMAT, those of PArthENoPE give 5.6 %
more. Every value between the two is accepted, so the datum counts only against densities that both exclude.

The spectra are those of ``kozmos.cmb``. The late universe enters them only through the distance to last scattering and
through the strength of the lensing. The latter is a free parameter, because a class of late histories does not say how
structure grows, unless ``own_lensing`` demands that it is the strength that a smooth dark energy with this history has
in general relativity (``lensing.py``). Multipoles below 30 are not used.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from common import ground, lensing_map, planck
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

from kozmos.cmb import (
    TransferFunctions,
    Universe,
    lens_spectra,
    lensing_potential,
    primordial_power,
    transfer_functions,
    with_scalar_field,
)
from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.cmb_likelihood import bandpower_residuals, lensing_residuals, windowed_residuals
from kozmos.nucleosynthesis import light_elements

L_MAX, L_MAX_GROUND, MARGIN = 2510, 3300, 700
OPTICAL_DEPTH = 0.0544  # only its product with the amplitude matters above l = 30
REFERENCE_REDSHIFT = 1090.0
REDSHIFTS = np.array([600.0, 750, 850, 950, 1025, 1100, 1175, 1250, 1350, 1500, 1800])
WAVENUMBERS = np.concatenate([np.geomspace(0.0014, 0.018, 18), np.arange(0.0209, 0.262, 0.0029)])
AMPLITUDE = 2.1e-9
HEAVY = ("transfer", "sets", "potential")  # large parts of a comparison
CALIBRATION_ERROR = 0.0025
STRETCH_ERROR = 0.5  # weak limit on every step of the ionization history, for directions that no datum sees
FIELD_REDSHIFTS = np.array([60000.0, 25000, 12000, 7500, 5000, 3500, 2500, 1800, 1300, 900, 500])
FROZEN_BEFORE = 150000.0  # before this redshift the field hardly moves
SLOWEST, FASTEST = 0.05, 6.0  # limits for the fall of the density
PIVOT_REDSHIFT = 3500.0  # where the share of the field is a parameter
DEUTERIUM, DEUTERIUM_ERROR = 2.527e-5, 0.030e-5  # nuclei per hydrogen, Cooke, Pettini and Steidel (2018)
RATE_ERROR = 0.011  # of the prediction, from the published errors of the twelve reaction rates
OTHER_RATES = 1.056  # prediction with the rates of PArthENoPE over ours; tests/oracle/test_nucleosynthesis_oracle.py


@dataclass(frozen=True)
class EarlyUniverse:
    """Which assumptions about the early universe are dropped, and the parameters that remain."""

    ionization: bool = False
    spectrum: bool = False
    ground: bool = False
    own_lensing: bool = False
    field: bool = False
    maps: bool = False
    deuterium: bool = False
    axion: bool = False
    potential: bool = False

    @property
    def rolling(self) -> bool:
        """Whether there is a scalar field that follows its own equation of motion."""
        return self.axion or self.potential

    @property
    def with_a_field(self) -> bool:
        """Whether there is an early scalar field of any kind."""
        return self.field or self.rolling

    @property
    def names(self) -> list[str]:
        out = ["100 theta", "omega_b", "omega_bc", "lensing", "calibration"]
        out += [] if self.spectrum else ["ln amplitude", "tilt"]
        out += ["ACT calibration", "ACT polarization", "SPT calibration", "SPT polarization"] if self.ground else []
        out += [f"step to z = {z:.0f}" for z in REDSHIFTS] if self.ionization else []
        out += ["field"] + [f"ln fall at z = {z:.0f}" for z in FIELD_REDSHIFTS] if self.field else []
        out += ["ln energy of the axion", "ln mass of the axion", "angle of the axion"] if self.axion else []
        roots = ["root of the potential", *(f"its slope at {d:.3f}" for d in PLACES)]
        return out + (roots if self.potential else [])

    @property
    def l_max(self) -> int:
        """Highest multipole of the lensed spectra."""
        return L_MAX_GROUND if self.ground else L_MAX

    @property
    def calibrations(self) -> tuple[int, ...]:
        """Parameters that change the comparison with the data but not the spectra."""
        first = 5 if self.spectrum else 7
        return (4, *(range(first, first + 4) if self.ground else ()))

    @property
    def start(self) -> np.ndarray:
        out = [1.04125, 0.02237, 0.1424, 1.0, 1.0] + ([] if self.spectrum else [3.044 - 2 * OPTICAL_DEPTH, 0.9649])
        out += [1.0] * (4 if self.ground else 0) + [0.0] * (REDSHIFTS.size if self.ionization else 0)
        out += [0.03, *np.log(FALL_LATE)] if self.field else []
        out += list(AXION) if self.axion else []
        return np.array(out + (list(axion_roots(AXION)) if self.potential else []))

    @property
    def flat_spectrum(self) -> np.ndarray | None:
        return primordial_power(WAVENUMBERS) / AMPLITUDE if self.spectrum else None

    @property
    def steps(self) -> np.ndarray:
        """Natural size of a change of each parameter."""
        out = [3e-4, 2e-4, 1.5e-3, 0.05, 2e-3] + ([] if self.spectrum else [1e-2, 4e-3])
        out += [2e-3] * (4 if self.ground else 0)
        out += list(4.0 / np.diff(REDSHIFTS, prepend=0.0)) if self.ionization else []
        out += [0.01] + [0.3] * FIELD_REDSHIFTS.size if self.field else []
        out += [0.1, 0.05, 0.05] if self.axion else []
        return np.array(out + ([0.1, 0.4] + [1.5] * (PLACES.size - 1) if self.potential else []))

    @property
    def differences(self) -> tuple[np.ndarray, float]:
        """Steps for derivatives, and the accuracy of the spectra for them.

        The spectra are not a smooth function of the history of a field that hardly moves, and its effect is as small as what
        coarse spectra miss.
        """
        return (0.4 * self.steps, 1.0) if self.with_a_field else (self.steps, 0.5)

    @property
    def light(self) -> tuple[int, ...]:
        """Parameters that do not change the transfer functions: lensing, calibrations, amplitude, tilt."""
        return tuple(sorted({3, *self.calibrations, *(() if self.spectrum else (5, 6))}))

    def _place(self, first: str) -> int:
        return next(i for i, name in enumerate(self.names) if name.startswith(first))

    @property
    def ionization_part(self) -> slice:
        """Where the steps of the ionization history are."""
        first = self._place("step to")
        return slice(first, first + REDSHIFTS.size)

    @property
    def field_part(self) -> slice:
        """Where the share of the scalar field and its falls are."""
        first = self._place("field")
        return slice(first, first + 1 + FIELD_REDSHIFTS.size)

    @property
    def lower_bounds(self) -> np.ndarray:
        """Every step of g must be positive, 1 + s >= 0; the field has a positive density and w >= -1."""
        out = np.full(len(self.names), -np.inf)
        if self.ionization:
            out[self.ionization_part] = -0.999
        if self.field:
            out[self.field_part] = np.concatenate([[0.0], np.full(FIELD_REDSHIFTS.size, np.log(SLOWEST))])
        if self.axion:
            out[-3:] = 10.0, 10.0, 0.3
        if self.potential:
            out[-1 - PLACES.size :] = [1.0] + [0.0] * PLACES.size
        return out

    @property
    def upper_bounds(self) -> np.ndarray:
        """w <= 1 for the field."""
        out = np.full(len(self.names), np.inf)
        if self.field:
            out[self.field_part] = np.concatenate([[0.5], np.full(FIELD_REDSHIFTS.size, np.log(FASTEST))])
        if self.axion:
            out[-3:] = 24.0, 15.0, 3.1
        if self.potential:
            out[-1 - PLACES.size] = 6.0
        return out

    @property
    def priors(self) -> tuple[np.ndarray, np.ndarray]:
        """Centre and inverse error of the weak limits."""
        centre, weight = np.zeros(len(self.names)), np.zeros(len(self.names))
        centre[4], weight[4] = 1.0, 1.0 / CALIBRATION_ERROR
        if self.ground:  # the efficiencies of the polarization are free
            first = self.calibrations[1]
            for i, data in zip((first, first + 2), ground(), strict=True):
                centre[i], weight[i] = 1.0, 1.0 / data.calibration_error
        if self.ionization:
            weight[self.ionization_part] = 1.0 / STRETCH_ERROR
        return centre, weight

    def shifted(self, share: float) -> np.ndarray:
        """A start with recombination at redshifts that are higher by this share, at the same angle and drag."""
        x = self.start
        if self.ionization:
            x[self.ionization_part] = -share
            x[2] *= (1.0 + share) ** 2
        return x

    def with_field(self, share: float, fall: np.ndarray) -> np.ndarray:
        """A start with a scalar field, more matter to keep the depth of the potentials, and a steeper spectrum."""
        x = self.start
        x[1], x[2] = 0.0225, 0.1424 + 0.10 * share
        if not self.spectrum:
            x[5], x[6] = x[5] + 0.2 * share, x[6] + 0.2 * share
        x[self.field_part] = np.concatenate([[share], np.log(fall)])
        return x

    @property
    def strong_axion(self) -> np.ndarray:
        """A start with a tenth of the energy in the axion-like field."""
        x = self.start
        x[1], x[2], x[5], x[6] = 0.0227, 0.152, x[5] + 0.02, x[6] + 0.02
        x[-3] += np.log(2.0)
        return x

    @property
    def denser(self) -> np.ndarray:
        """A start with a shorter sound horizon, 142 in place of 147 Mpc, from more matter and more baryons."""
        x = self.start
        x[1], x[2] = 0.0235, 0.160
        return x


# ln of the energy at the beginning [Omega h^2], ln of the mass [100 km/s/Mpc] and phi / f: 5 % of all energy at z = 3700
AXION = np.array([21.2, 12.4, 2.8])
# way of the field from its start in reduced Planck masses, where its potential is a parameter
PLACES = np.arange(13) * 0.065
ROOT, POWER = 10.0, 6  # V = (10 times the spline)^6 as Omega h^2
# falls of the density at FIELD_REDSHIFTS: a field that begins to move at matter-radiation equality, or three times earlier
FALL_LATE = np.array([0.1, 0.1, 0.1, 0.3, 1.0, 2.5, 4.0, 5.0, 5.0, 5.0, 5.0])
FALL_EARLY = np.array([0.1, 0.3, 2.5, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
# the usual model of early dark energy, a field in the potential (1 - cos)^3 with the initial angle 2.8 and its largest share
# at redshift 3700, as closely as the eleven nodes allow: its share of all energy is met within 0.01 at every redshift
FALL_OSCILLATING = np.array([0.05, 0.05, 0.05, 0.30, 0.05, 4.7, 6.0, 3.5, 4.3, 5.2, 4.0])


def embedded(
    early: EarlyUniverse, smaller: EarlyUniverse, x: np.ndarray, powers: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """A universe of a smaller class, or one that was compared with fewer data, as a point of a larger class."""
    values = dict(zip(smaller.names, x, strict=True))
    out = np.array([values.get(name, default) for name, default in zip(early.names, early.start, strict=True)])
    if early.potential and smaller.axion:
        out[-1 - PLACES.size :] = axion_roots(x[-3:])
    if early.spectrum and powers is None:
        powers = primordial_power(WAVENUMBERS, values["ln amplitude"] + 2.0 * OPTICAL_DEPTH, values["tilt"]) / AMPLITUDE
    return out, powers if early.spectrum else None


def clock(steps: np.ndarray) -> np.ndarray:
    """g at the redshifts of the nodes, from the relative steps between them."""
    return np.cumsum(np.diff(REDSHIFTS, prepend=0.0) * (1.0 + np.asarray(steps)))


def ionization_history(steps: np.ndarray):
    """x(z) = x_standard(g(z)) as the option ``ionization`` of ``Universe``; None for the standard history."""
    if not np.any(steps):
        return None
    g = clock(steps)

    def history(z: np.ndarray, x_e: np.ndarray) -> np.ndarray:
        there = np.interp(z, REDSHIFTS, g)
        there = np.where(z < REDSHIFTS[0], z * g[0] / REDSHIFTS[0], there)
        there = np.where(z > REDSHIFTS[-1], z * g[-1] / REDSHIFTS[-1], there)
        order = np.argsort(z)
        return np.interp(there, z[order], x_e[order])

    return history


def field_density(early: EarlyUniverse, x: np.ndarray):
    """Density of the scalar field as a function of redshift, in units of (100 km/s/Mpc)^2; None without a field."""
    if not early.field or x[early.field_part][0] <= 0.0:
        return None
    share, *ln_fall = x[early.field_part]
    plain = Universe(h=0.68, omega_b=x[1], omega_c=x[2] - x[1], optical_depth=OPTICAL_DEPTH)
    others = (float(plain.hubble_km_s_mpc(PIVOT_REDSHIFT)) / 100.0) ** 2
    y = np.log1p(np.append(FIELD_REDSHIFTS[::-1], FROZEN_BEFORE))
    s = np.append(np.exp(ln_fall)[::-1], SLOWEST)
    steps = np.diff(y) * 0.5 * (s[1:] + s[:-1])
    grown = np.concatenate([[0.0], np.cumsum(steps)])

    def rise(z) -> np.ndarray:
        """ln of the density over that at the last node."""
        t = np.log1p(np.asarray(z, dtype=float))
        i = np.clip(np.searchsorted(y, t, side="right") - 1, 0, y.size - 2)
        u = np.clip((t - y[i]) / (y[i + 1] - y[i]), 0.0, 1.0)
        inside = grown[i] + (y[i + 1] - y[i]) * u * (s[i] + 0.5 * u * (s[i + 1] - s[i]))
        return np.where(t < y[0], s[0] * (t - y[0]), inside + s[-1] * np.maximum(t - y[-1], 0.0))

    ln_pivot = np.log(share / (1.0 - share) * others) - float(rise(PIVOT_REDSHIFT))
    return lambda z: np.exp(ln_pivot + rise(z))


def axion(numbers: np.ndarray) -> tuple[float, float, float]:
    """m^2 f^2 [Omega h^2], f [Planck masses] and the initial angle of an axion-like field."""
    ln_energy, ln_mass, angle = numbers
    height = float(np.exp(ln_energy)) / (1.0 - np.cos(angle)) ** 3
    return height, float((3.0 * height) ** 0.5 / np.exp(ln_mass)), float(angle)


def axion_roots(numbers: np.ndarray) -> np.ndarray:
    """The potential of an axion-like field as the parameters of any potential: a root and how steeply it falls."""
    height, scale, angle = axion(numbers)
    top, half = (8.0 * height) ** (1.0 / POWER) / ROOT, 0.5 * (angle - PLACES / scale)  # (1 - cos)^3 = 8 sin(half)^6
    return np.append(top * np.sin(half[0]), 0.5 * top / scale * np.cos(half))


def any_potential(numbers: np.ndarray):
    """A power of a curve that falls from the first number with a slope that follows the others smoothly."""
    fall = PchipInterpolator(PLACES, numbers[1:]).antiderivative()

    def height(phi):
        phi = np.asarray(phi)
        i = np.clip(np.searchsorted(PLACES, phi.real, side="right") - 1, 0, PLACES.size - 2)
        t, fallen = phi - PLACES[i], 0.0
        for coefficient in fall.c:
            fallen = fallen * t + coefficient[i]
        return (ROOT * (numbers[0] - fallen)) ** POWER

    return height


def field_in_its_potential(early: EarlyUniverse, x: np.ndarray):
    """The potential of the scalar field as a function, and the value at which the field starts."""
    if early.potential:
        return any_potential(x[-1 - PLACES.size :]), 0.0
    height, scale, angle = axion(x[-3:])
    return lambda phi: height * (1.0 - np.cos(phi / scale)) ** 3, angle * scale


def universe(early: EarlyUniverse, x: np.ndarray) -> Universe:
    """The background; the Hubble constant of its late part, which is LCDM, follows from the acoustic angle."""
    history = ionization_history(x[early.ionization_part]) if early.ionization else None
    common = {"omega_b": x[1], "omega_c": x[2] - x[1], "optical_depth": OPTICAL_DEPTH, "ionization": history}
    extra = field_density(early, x)

    def built(h: float) -> Universe:
        """The universe with this Hubble constant; the field and the constant are one dark energy."""
        plain = Universe(h=h, **common)
        if early.rolling:
            out = with_scalar_field(plain, *field_in_its_potential(early, x))
            if (
                early.potential
                and not -0.01 < out.dark_energy.value.min() <= out.dark_energy.value.max() < PLACES[-1] + 0.1
            ):
                raise ValueError("the field leaves the part of the potential that has parameters")
            return out
        if extra is None:
            return plain
        now = float(extra(0.0))
        return replace(
            plain, dark_energy=lambda z: 1.0 + (extra(z) - now) / plain._dark, scalar_field=True, reionization_redshift=None
        )  # fmt: skip

    first = built(0.68)
    last = first.decoupling_redshift
    target = first.sound_horizon(last) / (x[0] / 100.0)
    u = np.linspace(0.0, np.log1p(last), 4001)
    z = np.expm1(u)
    squared = (np.asarray(first.hubble_km_s_mpc(z)) / 100.0) ** 2

    def distance(h: float) -> float:
        # at fixed densities h changes the constant part of the squared expansion rate only
        total = squared + (h * h - first.h**2)
        return float(np.trapezoid((1.0 + z) / np.sqrt(total), u)) * SPEED_OF_LIGHT_KM_S / 100.0 - target

    return built(brentq(distance, 0.35, 1.6, xtol=1e-11))


def _lensed(transfer: TransferFunctions, power: np.ndarray, potential: np.ndarray, l_max: int) -> list[np.ndarray]:
    """Lensed D_l for several primordial spectra (columns of ``power``) behind the same lenses."""
    weight = 4.0 * np.pi * (transfer.weights / transfer.wavenumbers)[:, None] * power
    weight = weight * (1e6 * transfer.universe.temperature_k) ** 2
    grid, ell = transfer.multipoles, np.arange(l_max + MARGIN + 1)
    a, b = transfer.temperature, transfer.polarization
    plain = []
    for product in (a * a, a * b, b * b):
        c = np.zeros((power.shape[1], ell.size))
        curve = CubicSpline(grid, (product @ weight) * (grid * (grid + 1.0))[:, None])
        c[:, 2:] = curve(ell[2:]).T / (ell[2:] * (ell[2:] + 1.0))
        plain.append(c)
    factor = ell[: l_max + 1] * (ell[: l_max + 1] + 1.0) / (2.0 * np.pi)
    return [c * factor for c in lens_spectra(*plain, potential, l_max)[:3]]


def spectra(
    early: EarlyUniverse,
    x: np.ndarray,
    powers: np.ndarray | None,
    accuracy: float = 1.0,
    each: bool = False,
    transfer: TransferFunctions | None = None,
):
    """Lensed spectra (sets, l); with ``each`` one set for every node of the primordial spectrum.

    Returns the spectra, the transfer functions, which do not depend on the parameters in ``light``, and the spectrum of the
    lensing potential.
    """
    top = early.l_max + MARGIN
    if transfer is None:
        grid = np.concatenate([np.arange(2, 12), np.arange(12, 30, 3), np.arange(30, top + 15, 14)])
        transfer = transfer_functions(universe(early, x), top, accuracy, multipoles=grid if early.spectrum else None)
    k = transfer.wavenumbers
    if early.spectrum:
        potential = x[3] * lensing_potential(transfer, nonlinear=early.maps)
        hats = np.stack([np.interp(k, WAVENUMBERS, row) for row in np.eye(WAVENUMBERS.size)], axis=1) * AMPLITUDE
        power = hats if each else (hats @ powers)[:, None]
    else:

        def law(q):
            return primordial_power(q, x[5] + 2.0 * OPTICAL_DEPTH, x[6])

        potential = x[3] * lensing_potential(transfer, law, nonlinear=early.maps)
        power = law(k)[:, None]
    return _lensed(transfer, power, potential, early.l_max), transfer, potential


def residuals(
    early: EarlyUniverse, x: np.ndarray, tt: np.ndarray, te: np.ndarray, ee: np.ndarray, potential: np.ndarray | None
) -> np.ndarray:
    """Differences between the data and spectra D_l, in units of their errors and without correlations.

    ``potential``: spectrum of the lensing potential, needed only for the lensing map.
    """
    out = [bandpower_residuals(planck(early.ground), tt, te, ee, calibration=x[4])]
    if early.ground:
        first = early.calibrations[1]
        for i, data in enumerate(ground()):
            out.append(windowed_residuals(data, tt, te, ee, *x[first + 2 * i : first + 2 * i + 2]))
    if early.maps:
        out.append(lensing_residuals(lensing_map(), potential))
    if early.deuterium:
        least = float(np.exp(deuterium_curve()(x[1])))
        nearest = min(max(DEUTERIUM, least), OTHER_RATES * least)
        out.append([(DEUTERIUM - nearest) / np.hypot(DEUTERIUM_ERROR, RATE_ERROR * nearest)])
    return np.concatenate(out)


@lru_cache
def deuterium_curve() -> CubicSpline:
    """ln of the abundance of deuterium as a function of omega_b."""
    baryons = np.linspace(0.018, 0.028, 11)
    return CubicSpline(baryons, [np.log(light_elements(b).deuterium) for b in baryons])


def field_share(u: Universe, z: np.ndarray) -> np.ndarray:
    """Share of an early scalar field in all energy. Today it has nothing left, so the rest is a constant."""
    extra = 0.0 if u.dark_energy is None else u._dark * (np.asarray(u.dark_energy(z)) - 1.0)
    return extra / (np.asarray(u.hubble_km_s_mpc(z)) / 100.0) ** 2


def bare_distance(u: Universe) -> float:
    """Distance to z = 1090 in Mpc without what an early scalar field adds to the expansion after that time.

    The late universe is searched for without the field, so it must not see the shorter distance.
    """
    full = u.age_conformal - float(u.time_at(REFERENCE_REDSHIFT))
    if u.dark_energy is None:
        return full
    y = np.linspace(0.0, np.log1p(REFERENCE_REDSHIFT), 4001)
    z = np.expm1(y)
    squared = (np.asarray(u.hubble_km_s_mpc(z)) / 100.0) ** 2
    without = squared - u._dark * (np.asarray(u.dark_energy(z)) - 1.0)
    missing = np.trapezoid((1.0 + z) * (without**-0.5 - squared**-0.5), y) * SPEED_OF_LIGHT_KM_S / 100.0
    return full + float(missing)


def compare(
    early: EarlyUniverse,
    x: np.ndarray,
    powers=None,
    accuracy: float = 1.0,
    each: bool = False,
    transfer: TransferFunctions | None = None,
) -> dict:
    """Residuals of the bandpowers and the numbers that the late universe needs.

    ``numbers``: ln D_M(1090) / Mpc, omega_bc, r_d / Mpc, then z_*, z_drag and h of LCDM. ``matrix`` holds the change of
    the residuals with each node of the primordial spectrum.
    """
    sets, transfer, potential = spectra(early, x, powers, accuracy, each, transfer)
    u = transfer.universe
    numbers = np.array(
        [
            np.log(bare_distance(u)), x[2], u.sound_horizon(u.drag_redshift),
            u.decoupling_redshift, u.drag_redshift, u.h,
        ]
    )  # fmt: skip
    out = {"numbers": numbers, "matrix": None, "transfer": transfer, "sets": sets, "potential": potential}
    if each:
        if early.maps:
            raise NotImplementedError("the lensing map is not linear in the primordial spectrum at fixed lenses")
        nothing = residuals(early, x, *np.zeros((3, early.l_max + 1)), potential)
        rows = [residuals(early, x, *(s[i] for s in sets), potential) for i in range(powers.size)]
        out["matrix"] = np.stack(rows, axis=1) - nothing[:, None]
        out["residuals"] = nothing + out["matrix"] @ powers
    else:
        out["residuals"] = residuals(early, x, *(s[0] for s in sets), potential)
    return out


def moved(
    early: EarlyUniverse, x: np.ndarray, powers, accuracy: float, which: tuple[int, ...], steps: np.ndarray
) -> list[dict]:
    """The comparison at x and at x with one parameter moved by its step, for parameters that keep the transfer functions."""
    first = compare(early, x, powers, accuracy)
    transfer, sets, potential = (first.pop(name) for name in HEAVY)
    out = [first]
    for i in which:
        there = x + steps[i] * np.eye(x.size)[i]
        if i in early.calibrations:
            out.append({**first, "residuals": residuals(early, there, *(s[0] for s in sets), potential)})
        else:
            out.append(small(compare(early, there, powers, accuracy, transfer=transfer)))
    return out


def small(state: dict) -> dict:
    """A comparison without its large arrays."""
    return {name: value for name, value in state.items() if name not in HEAVY}


if __name__ == "__main__":
    import time

    for early in (
        EarlyUniverse(),
        EarlyUniverse(ground=True),
        EarlyUniverse(ionization=True),
        EarlyUniverse(spectrum=True),
    ):
        x, p = early.start, early.flat_spectrum
        begin = time.time()
        full = compare(early, x, p, each=early.spectrum)
        middle = time.time()
        fast = compare(early, x, p, 0.5)
        print(
            early, f"chi2 {full['residuals'] @ full['residuals']:.3f}, fast {fast['residuals'] @ fast['residuals']:.3f}"
        )
        print("   numbers", np.round(full["numbers"], 4), f"{middle - begin:.1f} s, fast {time.time() - middle:.1f} s")
