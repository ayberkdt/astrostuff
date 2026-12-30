"""What the star formation history of the universe can and cannot be, without a fitting formula.

The unknown is the rate density psi(z). It must not be negative; as a stronger assumption it may have a single maximum
("unimodal"): it rose, and then it fell. Every measurement is a mean over a range of redshift, weighted with the comoving
volume. Then follow

1. whether the ultraviolet and the infrared data allow such a history at all;
2. the range of every quantity that is an integral of the history: the mass of all stars, the flux of neutrinos from
   all supernovae, the number of ionizing photons before z = 6. The ranges hold with 95 % confidence for all of them
   at the same time, because the bound of chi-square is that for all data;
3. whether the stars that are seen are those that were formed: the factor between the two that no history can remove.

    python limits.py
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2_law
from tables import INFRARED, STELLAR_MASS, ULTRAVIOLET

import kozmos
from kozmos.core.constants import JULIAN_YEAR_SECONDS, MEGAPARSEC, SPEED_OF_LIGHT_KM_S
from kozmos.inversion import linear_data, smallest_chi_square, strict_range
from kozmos.star_formation import (
    core_collapse_efficiency,
    madau_dickinson_rate,
    stellar_mass_density,
    supernova_neutrino_background,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RETURN = 0.27  # Salpeter
EDGES = np.expm1(np.linspace(0.0, np.log(21.0), 161))  # cells in redshift; stars form after z = 20
CENTRE = np.expm1(0.5 * (np.log1p(EDGES[1:]) + np.log1p(EDGES[:-1])))
KMS_MPC = MEGAPARSEC.value / 1e3 / JULIAN_YEAR_SECONDS.value  # 1 / (km/s/Mpc) in years
THRESHOLD_MEV = 17.3


def hubble(z):
    """The cosmology to which the published numbers refer [km/s/Mpc]."""
    return 70.0 * np.sqrt(0.3 * (1.0 + np.asarray(z)) ** 3 + 0.7)


def _fine(low: float, high: float, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (high - low) * x + 0.5 * (high + low), 0.5 * (high - low) * w


def integral_weights(f, low: float = 0.0, high: float = EDGES[-1]) -> np.ndarray:
    """integral f(z) dz over each cell, between two redshifts."""
    x, w = np.polynomial.legendre.leggauss(8)
    a, b = np.clip(EDGES[:-1], low, high), np.clip(EDGES[1:], low, high)
    z = a[:, None] + (b - a)[:, None] * 0.5 * (x + 1.0)
    return np.sum((b - a)[:, None] * 0.5 * w * f(z), axis=1)


_Z = np.linspace(0.0, EDGES[-1], 40001)
_DISTANCE = np.concatenate([[0.0], np.cumsum(0.5 * (1 / hubble(_Z[1:]) + 1 / hubble(_Z[:-1])) * np.diff(_Z))])


def volume_rate(z):
    """Comoving volume per redshift, up to a constant."""
    return np.interp(z, _Z, _DISTANCE) ** 2 / hubble(z)


def years_rate(z):
    """Years per unit of redshift."""
    return KMS_MPC / (hubble(z) * (1.0 + z))


def mean_over(low: float, high: float) -> np.ndarray:
    """Weights of the mean of psi over a range of redshift."""
    w = integral_weights(volume_rate, low, high)
    return w / w.sum()


def mass_over(low: float, high: float) -> np.ndarray:
    """Weights of the mean mass density of stars over a range of redshift."""
    z, w = _fine(low, high, 24)
    w = w * volume_rate(z)
    rows = np.stack([(1.0 - RETURN) * integral_weights(years_rate, low=float(v)) for v in z])
    return w @ rows / w.sum()


def select(table: dict) -> list[tuple]:
    return [row for rows in table.values() for row in rows]


def measurements(
    rows: list[tuple], weights, expected, error: str = "mean"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kernel, values and errors; the errors are given in log10 and applied to an expected value, not to the measured one."""
    kernel = np.stack([weights(a, b) for a, b, *_ in rows])
    values = 10.0 ** np.array([r[2] for r in rows])
    up, down = (np.array([r[i] for r in rows]) for i in (3, 4))
    log_error = {"mean": 0.5 * (up + down), "upper": up, "lower": down}[error]
    return kernel, values, np.log(10.0) * log_error * (kernel @ expected)


EXPECTED = np.asarray(madau_dickinson_rate(CENTRE))  # sets the size of the errors only
RATES = {"ultraviolet": select(ULTRAVIOLET), "infrared": select(INFRARED)}


def properties() -> dict[str, np.ndarray]:
    """Linear properties of the history: name -> weights of the cells."""
    out = {}
    for z in (0.0, 1.0, 2.0, 3.0):
        out[f"mass of stars at z = {z:g} [1e8 Msun / Mpc^3]"] = (
            1e-8 * (1 - RETURN) * integral_weights(years_rate, low=z)
        )
    efficiency = core_collapse_efficiency(8.0, 50.0)
    energy, w = _fine(THRESHOLD_MEV, 150.0, 120)
    for temperature in (4.0, 6.0):
        flux = np.zeros(CENTRE.size)
        for i in range(CENTRE.size):  # response to a rate of 1 in one cell
            low, high = EDGES[i], EDGES[i + 1]
            if low > 6.0:
                break
            z, dz = _fine(low, high, 4)
            unit = SPEED_OF_LIGHT_KM_S / (MEGAPARSEC.value * 1e2) ** 2 / JULIAN_YEAR_SECONDS.value
            q = energy[:, None] * (1.0 + z)
            norm = 5e52 * 624150.90744607 * 120.0 / (7.0 * np.pi**4 * temperature**4)
            flux[i] = w @ (norm * q**2 / (np.exp(q / temperature) + 1.0) / hubble(z) * unit) @ dz
        out[f"neutrinos above {THRESHOLD_MEV} MeV, T = {temperature:g} MeV [1 / cm^2 / s]"] = efficiency * flux
    photons = 10.0**53.14 * JULIAN_YEAR_SECONDS.value / MEGAPARSEC.value**3 / 0.19
    out["ionizing photons that escape before z = 6, per atom and escape fraction"] = photons * integral_weights(
        years_rate, low=6.0
    )
    return out


def check_properties(weights: dict[str, np.ndarray]) -> dict[str, float]:
    """The same properties of the published fit from the functions of the library: a test of the weights."""
    names = list(weights)
    direct = [
        1e-8 * float(stellar_mass_density(z, madau_dickinson_rate, hubble, RETURN, 20.0)) for z in (0.0, 1.0, 2.0, 3.0)
    ]
    energy, w = _fine(THRESHOLD_MEV, 150.0, 120)
    k = core_collapse_efficiency(8.0, 50.0)
    for t in (4.0, 6.0):
        flux = supernova_neutrino_background(energy, lambda z: k * np.asarray(madau_dickinson_rate(z)), hubble, t)
        direct.append(float(w @ flux))
    out = {}
    for name, value in zip(names[:6], direct, strict=True):
        out[name] = float(weights[name] @ EXPECTED) / value - 1.0
    return out


def rate_data(names: tuple[str, ...], error: str = "mean"):
    parts = [measurements(RATES[n], mean_over, EXPECTED, error) for n in names]
    kernel, values, sigma = (np.concatenate(p) for p in zip(*parts, strict=True))
    return kernel, values, sigma


def ranges(kernel, values, sigma, weights, shapes=("positive", "unimodal"), confidence: float = 0.95) -> dict:
    """Range of every property: for all properties at once, and for one of them (chi-square + 4, approximate)."""
    data = linear_data(CENTRE, kernel, values, sigma)
    bound = float(chi2_law.ppf(confidence, values.size))
    out = {"measurements": int(values.size), "bound of chi-square": bound}
    for shape in shapes:
        smallest, best = smallest_chi_square(data, shape)
        part = {"smallest chi-square": smallest, "best history": best}
        for name, w in weights.items():
            part[name] = {}
            for label, level in (("all at once", bound), ("chi-square + 4", smallest + 4.0)):
                low, high = strict_range(data, w, level, shape)
                part[name][label] = [max(low.value, 0.0) + 0.0, high.value if np.isfinite(high.value) else None]
        out[shape] = part
    return out


def factor_between(rates: tuple[str, ...], survey: str, shape: str, confidence: float = 0.95) -> dict:
    """Mass that is seen over mass that was formed: the factors f for which some history fits both.

    The rates are measurements of psi, the masses of f times the integral of psi. For every f the smallest chi-square over
    all histories is compared with the bound for all data.
    """
    kernel, values, sigma = rate_data(rates)
    kernel_m, values_m, _ = measurements(STELLAR_MASS[survey], mass_over, EXPECTED)
    log_error = np.array([0.5 * (r[3] + r[4]) for r in STELLAR_MASS[survey]])
    sigma_m = np.log(10.0) * log_error * values_m
    size = values.size + values_m.size

    def smallest(f: float) -> float:
        data = linear_data(
            CENTRE,
            np.vstack([kernel, f * kernel_m]),
            np.concatenate([values, values_m]),
            np.concatenate([sigma, sigma_m]),
        )
        return smallest_chi_square(data, shape)[0]

    grid = np.geomspace(0.25, 2.5, 47)
    chi = np.array([smallest(f) for f in grid])
    i = int(np.argmin(chi))
    bound = float(chi2_law.ppf(confidence, size))
    out = {
        "measurements": size, "bound of chi-square": bound, "best factor": float(grid[i]),
        "smallest chi-square": float(chi[i]), "chi-square for a factor of 1": smallest(1.0),
    }  # fmt: skip

    def crossing(level: float, steps) -> float | None:
        """Where the smallest chi-square reaches a level, going away from the best factor; None if it does not."""
        for near, far in steps:
            if chi[far] > level:
                return brentq(lambda v: smallest(v) - level, *sorted((grid[near], grid[far])), xtol=1e-4)
        return None

    down = [(j, j - 1) for j in range(i, 0, -1)]
    up = [(j, j + 1) for j in range(i, grid.size - 1)]
    for name, level in (("range (chi-square + 4)", float(chi[i]) + 4.0), ("range (bound for all data)", bound)):
        out[name] = [crossing(level, down), crossing(level, up)] if chi[i] < level else None
    return out


def main() -> None:
    weights = properties()
    result = {
        "made with": {"kozmos": kozmos.__version__, "python": platform.python_version(), "numpy": np.__version__},
        "relative difference of the weights from the library functions": check_properties(weights),
        "the published fit": {n: float(w @ EXPECTED) for n, w in weights.items()},
        "redshift of the cells": CENTRE,
        "limits": {},
        "seen over formed": {},
    }
    for names in (("ultraviolet",), ("infrared",), ("ultraviolet", "infrared")):
        label = " and ".join(names)
        result["limits"][label] = ranges(*rate_data(names), weights)
        for shape in ("positive", "unimodal"):
            part = result["limits"][label][shape]
            print(label, shape, f"smallest chi2 {part['smallest chi-square']:.1f} of {values_size(names)}", flush=True)
            for n in weights:
                print("    ", n, {k: [None if v is None else round(v, 3) for v in r] for k, r in part[n].items()})
    # value of the history at every redshift, for the figure
    kernel, values, sigma = rate_data(("ultraviolet", "infrared"))
    data = linear_data(CENTRE, kernel, values, sigma)
    level = smallest_chi_square(data, "unimodal")[0] + 4.0
    band = []
    for i in range(0, 118, 2):
        low, high = strict_range(data, np.eye(CENTRE.size)[i], level, "unimodal")
        band.append([float(CENTRE[i]), low.value, high.value if np.isfinite(high.value) else None])
    result["histories with one maximum, chi-square + 4"] = band
    # the same with the larger and the smaller of the two published errors
    for error in ("upper", "lower"):
        r = ranges(*rate_data(("ultraviolet",), error), {k: v for k, v in list(weights.items())[:1]}, ("unimodal",))
        result["limits"][f"ultraviolet, {error} errors"] = r
    for survey in STELLAR_MASS:
        for names in (("ultraviolet",), ("infrared",)):
            for shape in ("positive", "unimodal"):
                f = factor_between(names, survey, shape)
                result["seen over formed"][f"{survey} | {names[0]} | {shape}"] = f
                print(
                    survey,
                    names[0],
                    shape,
                    {k: v if not isinstance(v, float) else round(v, 3) for k, v in f.items()},
                    flush=True,
                )

    def plain(v):
        return v.tolist() if isinstance(v, np.ndarray) else float(v)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "limits.json").write_text(json.dumps(result, indent=1, default=plain) + "\n", encoding="utf-8")


def values_size(names: tuple[str, ...]) -> int:
    return sum(len(RATES[n]) for n in names)


if __name__ == "__main__":
    main()
    sys.exit()
