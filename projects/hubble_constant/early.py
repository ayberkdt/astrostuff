"""The early universe: Planck spectra for the standard theory and for two assumptions that can be dropped.

Standard: the ionization history of recombination, and a primordial spectrum that is a power law.

``ionization``: the free electrons follow *any monotone history*. It is written as x(z) = x_standard(g(z)) with a function
g that increases; g is linear between eleven redshifts, and the conditions are bounds on its steps.

``spectrum``: the primordial spectrum is *any positive function*, linear in k between about a hundred wavenumbers.

``ground``: ACT DR6 and SPT-3G D1 are used in addition to Planck, which is then restricted to large angles, as the
collaborations do ([Louis2025] section 6.3, [Camphuis2025] section VII.A).

``own_lensing``: the late history has to bend the light as much as the spectra need.

The spectra are those of ``kozmos.cmb``. The late universe enters them only through the distance to last scattering and
through the strength of the lensing. The latter is a free parameter, because a class of late histories does not say how
structure grows, unless ``own_lensing`` demands that it is the strength that a smooth dark energy with this history has
in general relativity (``lensing.py``). Multipoles below 30 are not used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from common import ground, planck
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from kozmos.cmb import (
    TransferFunctions,
    Universe,
    lens_spectra,
    lensing_potential,
    primordial_power,
    transfer_functions,
)
from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.cmb_likelihood import bandpower_residuals, windowed_residuals

L_MAX, L_MAX_GROUND, MARGIN = 2510, 3300, 700
OPTICAL_DEPTH = 0.0544  # only its product with the amplitude matters above l = 30
REFERENCE_REDSHIFT = 1090.0
REDSHIFTS = np.array([600.0, 750, 850, 950, 1025, 1100, 1175, 1250, 1350, 1500, 1800])
WAVENUMBERS = np.concatenate([np.geomspace(0.0014, 0.018, 18), np.arange(0.0209, 0.262, 0.0029)])
AMPLITUDE = 2.1e-9
CALIBRATION_ERROR = 0.0025
STRETCH_ERROR = 0.5  # weak limit on every step of the ionization history, for directions that no datum sees


@dataclass(frozen=True)
class EarlyUniverse:
    """Which assumptions about the early universe are dropped, and the parameters that remain."""

    ionization: bool = False
    spectrum: bool = False
    ground: bool = False
    own_lensing: bool = False

    @property
    def names(self) -> list[str]:
        out = ["100 theta", "omega_b", "omega_bc", "lensing", "calibration"]
        out += [] if self.spectrum else ["ln amplitude", "tilt"]
        out += ["ACT calibration", "ACT polarization", "SPT calibration", "SPT polarization"] if self.ground else []
        return out + ([f"step to z = {z:.0f}" for z in REDSHIFTS] if self.ionization else [])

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
        out += [1.0] * (4 if self.ground else 0)
        return np.array(out + [0.0] * (REDSHIFTS.size if self.ionization else 0))

    @property
    def flat_spectrum(self) -> np.ndarray | None:
        return primordial_power(WAVENUMBERS) / AMPLITUDE if self.spectrum else None

    @property
    def steps(self) -> np.ndarray:
        """Differences for derivatives."""
        out = [3e-4, 2e-4, 1.5e-3, 0.05, 2e-3] + ([] if self.spectrum else [1e-2, 4e-3])
        out += [2e-3] * (4 if self.ground else 0)
        return np.array(out + (list(4.0 / np.diff(REDSHIFTS, prepend=0.0)) if self.ionization else []))

    @property
    def light(self) -> tuple[int, ...]:
        """Parameters that do not change the transfer functions: lensing, calibrations, amplitude, tilt."""
        return tuple(sorted({3, *self.calibrations, *(() if self.spectrum else (5, 6))}))

    @property
    def lower_bounds(self) -> np.ndarray:
        """Every step of g must be positive: 1 + s >= 0."""
        plain = len(self.names) - (REDSHIFTS.size if self.ionization else 0)
        return np.concatenate([np.full(plain, -np.inf), np.full(len(self.names) - plain, -0.999)])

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
            weight[-REDSHIFTS.size :] = 1.0 / STRETCH_ERROR
        return centre, weight

    def shifted(self, share: float) -> np.ndarray:
        """A start with recombination at redshifts that are higher by this share, at the same angle and drag."""
        x = self.start
        if self.ionization:
            x[-REDSHIFTS.size :] = -share
            x[2] *= (1.0 + share) ** 2
        return x

    @property
    def denser(self) -> np.ndarray:
        """A start with a shorter sound horizon, 142 in place of 147 Mpc, from more matter and more baryons."""
        x = self.start
        x[1], x[2] = 0.0235, 0.160
        return x


def embedded(
    early: EarlyUniverse, smaller: EarlyUniverse, x: np.ndarray, powers: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """A universe of a smaller class, or one that was compared with fewer data, as a point of a larger class."""
    values = dict(zip(smaller.names, x, strict=True))
    out = np.array([values.get(name, default) for name, default in zip(early.names, early.start, strict=True)])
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


def universe(early: EarlyUniverse, x: np.ndarray) -> Universe:
    """The background; the Hubble constant of its late part, which is LCDM, follows from the acoustic angle."""
    history = ionization_history(x[-REDSHIFTS.size :]) if early.ionization else None
    common = {"omega_b": x[1], "omega_c": x[2] - x[1], "optical_depth": OPTICAL_DEPTH, "ionization": history}
    first = Universe(h=0.68, **common)
    last = first.decoupling_redshift
    target = first.sound_horizon(last) / (x[0] / 100.0)
    u = np.linspace(0.0, np.log1p(last), 4001)
    z = np.expm1(u)
    squared = (np.asarray(first.hubble_km_s_mpc(z)) / 100.0) ** 2

    def distance(h: float) -> float:
        # at fixed densities h changes the constant part of the squared expansion rate only
        total = squared + (h * h - first.h**2)
        return float(np.trapezoid((1.0 + z) / np.sqrt(total), u)) * SPEED_OF_LIGHT_KM_S / 100.0 - target

    return Universe(h=brentq(distance, 0.35, 1.6, xtol=1e-11), **common)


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

    Returns the spectra and the transfer functions, which depend on the angle, the densities and the ionization only.
    """
    top = early.l_max + MARGIN
    if transfer is None:
        grid = np.concatenate([np.arange(2, 12), np.arange(12, 30, 3), np.arange(30, top + 15, 14)])
        transfer = transfer_functions(universe(early, x), top, accuracy, multipoles=grid if early.spectrum else None)
    k = transfer.wavenumbers
    if early.spectrum:
        potential = x[3] * lensing_potential(transfer)
        hats = np.stack([np.interp(k, WAVENUMBERS, row) for row in np.eye(WAVENUMBERS.size)], axis=1) * AMPLITUDE
        power = hats if each else (hats @ powers)[:, None]
    else:

        def law(q):
            return primordial_power(q, x[5] + 2.0 * OPTICAL_DEPTH, x[6])

        potential = x[3] * lensing_potential(transfer, law)
        power = law(k)[:, None]
    return _lensed(transfer, power, potential, early.l_max), transfer


def residuals(early: EarlyUniverse, x: np.ndarray, tt: np.ndarray, te: np.ndarray, ee: np.ndarray) -> np.ndarray:
    """Differences between the data and spectra D_l, in units of their errors and without correlations."""
    out = [bandpower_residuals(planck(early.ground), tt, te, ee, calibration=x[4])]
    if early.ground:
        first = early.calibrations[1]
        for i, data in enumerate(ground()):
            out.append(windowed_residuals(data, tt, te, ee, *x[first + 2 * i : first + 2 * i + 2]))
    return np.concatenate(out)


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
    sets, transfer = spectra(early, x, powers, accuracy, each, transfer)
    u = transfer.universe
    numbers = np.array(
        [
            np.log(u.age_conformal - float(u.time_at(REFERENCE_REDSHIFT))), x[2], u.sound_horizon(u.drag_redshift),
            u.decoupling_redshift, u.drag_redshift, u.h,
        ]
    )  # fmt: skip
    out = {"numbers": numbers, "matrix": None, "transfer": transfer, "sets": sets}
    if each:
        nothing = residuals(early, x, *np.zeros((3, early.l_max + 1)))
        rows = [residuals(early, x, *(s[i] for s in sets)) for i in range(powers.size)]
        out["matrix"] = np.stack(rows, axis=1) - nothing[:, None]
        out["residuals"] = nothing + out["matrix"] @ powers
    else:
        out["residuals"] = residuals(early, x, *(s[0] for s in sets))
    return out


def moved(early: EarlyUniverse, x: np.ndarray, powers, accuracy: float, which: tuple[int, ...]) -> list[dict]:
    """The comparison at x and at x with one parameter moved by its step, for parameters that keep the transfer functions."""
    first = compare(early, x, powers, accuracy)
    transfer, sets = first.pop("transfer"), first.pop("sets")
    out = [first]
    for i in which:
        there = x + early.steps[i] * np.eye(x.size)[i]
        if i in early.calibrations:
            out.append({**first, "residuals": residuals(early, there, *(s[0] for s in sets))})
        else:
            out.append(compare(early, there, powers, accuracy, transfer=transfer))
            del out[-1]["transfer"], out[-1]["sets"]
    return out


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
