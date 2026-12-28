"""Test the dark energy that a Noether symmetry selects against acoustic oscillations, supernovae and the CMB.

The model (``kozmos.cosmology.noether_dark_energy``) has the potential V_L + V_1 exp(-sqrt(3/2) phi), the only slope at
which the equations of a flat universe with dust and a scalar field are linear. Two versions are fitted:

* "symmetric": the pure exponential, f = 1; no parameter more than the cosmological constant;
* "family": f between 0 (cosmological constant) and 1.

A third model, "exponential", lets the slope of a pure exponential free; it has no closed solution. For comparison the cosmological constant ("lcdm"), a constant equation of state ("wcdm") and w0-wa ("w0wa") are fitted to
the same data. The latter two and the cosmological constant reproduce numbers printed in the DESI DR2 paper
[DESI2025DR2], the free slope those of [Akrami2025]; the record states every difference.

Data: 13 acoustic-scale measurements of DESI DR2, one of four supernova samples at a time (they share
supernovae), and the microwave background compressed to three numbers (Appendix A of the source). The sound horizon, H0
and the supernova magnitude are free where the microwave background is not used.

Usage:
    python projects/dark_energy/symmetric_analysis.py

Output: ``projects/dark_energy/symmetric_result.json`` and ``projects/dark_energy/symmetric_profiles.npz``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, minimize

import kozmos
from kozmos.archives.distance_data import SUPERNOVA_SAMPLES, load_desi_bao, load_supernovae
from kozmos.cosmology.distance_likelihood import acoustic_scale_h_mpc, bao_fit, supernova_fit
from kozmos.cosmology.early_universe import (
    cmb_prior_chi2,
    decoupling_redshift,
    drag_redshift,
    neutrino_density_h2,
    sound_horizon_mpc,
    with_radiation,
)
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.cosmology.noether_dark_energy import thawing_age_gyr, thawing_e_function, thawing_eos
from kozmos.cosmology.scalar_field import thawing_history

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent
REJECTED = 1e6

# [DESI2025DR2], read as page images of arXiv:2503.14738 on 28 December 2026: Eq. (17) page 19, Table V page 20 (posterior
# means), Table VI page 24 (difference of chi-square at the best point).
PUBLISHED = {
    "lcdm, DESI": {"omega_m": 0.2975, "omega_m_sigma": 0.0086, "h_r_d_mpc": 101.54, "h_r_d_sigma": 0.73},
    "delta_chi2 of w0wa": {
        "bao": -4.7,
        "bao+pantheon_plus": -4.9,
        "bao+union3": -10.1,
        "bao+des_y5": -13.6,
        "bao+cmb": -8.0,
    },
    "w of wcdm": {
        "bao": [-0.916, 0.078],
        "bao+pantheon_plus": [-0.914, 0.040],
        "bao+union3": [-0.866, 0.052],
        "bao+des_y5": [-0.872, 0.039],
    },
    "w0wa, bao+cmb": {"omega_m": 0.353, "h0": 63.7, "w0": -0.43, "wa": -1.72},
    # [Akrami2025] (arXiv:2504.04226 pages 2-3, Table I): DESI DR2, DES-SN5YR, Planck distance priors (other numbers than
    # here) and a prior on the baryon density; posterior means and the difference of chi-square at the best point
    "exponential, bao+cmb+des_y5": {
        "slope": [0.698, 0.173, -0.202],
        "omega_m": [0.315, 0.005],
        "h0": [66.81, 0.56],
        "delta_chi2": -6.72,
        "delta_chi2 of w0wa": -20.05,
    },
}


def _w0wa(omega_m: float, w0: float = -1.0, wa: float = 0.0):
    """E(z) of flat w0-wa dark energy, [DESI2025DR2] Eq. (6), (10)."""

    def e(z):
        zp1 = 1.0 + z
        return np.sqrt(
            omega_m * zp1**3 + (1.0 - omega_m) * zp1 ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / zp1)
        )

    return e


def _symmetric(omega_m: float, fraction: float = 1.0):
    return lambda z: thawing_e_function(z, omega_m, fraction)


def _exponential(omega_m: float, slope: float):
    history = thawing_history(
        lambda phi: np.exp(-slope * phi), omega_m, potential_derivative=lambda phi: -slope * np.exp(-slope * phi)
    )
    return history.e_function


# name -> (E(z; omega_m, extra parameters), bounds of the extra parameters, starting values)
MODELS = {
    "lcdm": (_w0wa, [], [[]]),
    "symmetric": (_symmetric, [], [[]]),
    "family": (_symmetric, [(0.0, 1.0)], [[0.6], [0.1]]),
    "exponential": (_exponential, [(0.0, 2.0)], [[0.7]]),
    "wcdm": (_w0wa, [(-3.0, 1.0)], [[-0.95]]),
    "w0wa": (_w0wa, [(-3.0, 1.0), (-3.0, 2.0)], [[-0.85, -0.4], [-0.5, -1.5]]),
}
NEUTRINO_MATTER = float(neutrino_density_h2(0.0) - 2.0 / 3.0 * neutrino_density_h2(0.0, (0.0, 0.0, 0.0)))


class Data:
    """One combination of data sets."""

    def __init__(self, bao, supernovae=None, cmb: bool = False):
        self.bao, self.supernovae, self.cmb = bao, supernovae, cmb

    def chi2_late(self, omega_m: float, e_function) -> float:
        total = bao_fit(self.bao, e_function).chi2
        return total + (supernova_fit(self.supernovae, e_function).chi2 if self.supernovae is not None else 0.0)

    def chi2_all(self, h: float, omega_b_h2: float, omega_bc_h2: float, make_e, extra) -> float:
        omega_m_h2 = omega_bc_h2 + NEUTRINO_MATTER
        e = with_radiation(make_e(omega_m_h2 / h**2, *extra), h)
        hubble_distance = kozmos.core.constants.SPEED_OF_LIGHT_KM_S / (100.0 * h)
        z_star = float(decoupling_redshift(omega_b_h2, omega_m_h2))
        distance = hubble_distance * float(comoving_distance_hubble_units(z_star, e))
        r_d = sound_horizon_mpc(float(drag_redshift(omega_b_h2, omega_m_h2)), omega_b_h2, omega_bc_h2)
        fit = bao_fit(self.bao, e)
        total = cmb_prior_chi2(sound_horizon_mpc(z_star, omega_b_h2, omega_bc_h2) / distance, omega_b_h2, omega_bc_h2)
        total += fit.chi2 + ((hubble_distance / r_d - fit.amplitude) / fit.amplitude_sigma) ** 2
        return total + (supernova_fit(self.supernovae, e).chi2 if self.supernovae is not None else 0.0)


def _objective(data: Data, model: str, fixed: tuple[float, ...] = ()):
    make_e, bounds, _ = MODELS[model]
    n_base = 3 if data.cmb else 1

    def chi2(p) -> float:
        base, extra = p[:n_base], (*p[n_base:], *fixed)
        if any(not low <= x <= high for x, (low, high) in zip(extra, bounds, strict=True)):
            return REJECTED
        if model == "w0wa" and extra[0] + extra[1] >= 0.0:  # prior of the source: dark energy absent at early times
            return REJECTED
        if data.cmb:
            h, wb, wbc = base
            if not (0.4 < h < 1.0 and 0.018 < wb < 0.027 and 0.11 < wbc < 0.18):
                return REJECTED
            return data.chi2_all(h, wb, wbc, make_e, extra)
        if not 0.05 < base[0] < 0.8:
            return REJECTED
        return data.chi2_late(base[0], make_e(base[0], *extra))

    return chi2


def _minimize(chi2, starts, steps=(0.04, 0.005), tolerance=1e-7) -> tuple[np.ndarray, float]:
    best = None
    for start in starts:
        x = np.array(start, dtype=float)
        for step in steps:  # the second run starts a new simplex at the first result
            simplex = np.vstack([x, *(x + step * np.eye(x.size)[i] * (x[i] if x[i] else 1.0) for i in range(x.size))])
            options = {
                "xatol": tolerance,
                "fatol": tolerance,
                "maxiter": 4000,
                "maxfev": 4000,
                "initial_simplex": simplex,
            }
            run = minimize(chi2, x, method="Nelder-Mead", options=options)
            x = run.x
        if best is None or run.fun < best[1]:
            best = (run.x, float(run.fun))
    return best


def fit(data: Data, model: str) -> tuple[np.ndarray, float]:
    """Best parameters and chi-square."""
    base = [0.68, 0.0223, 0.141] if data.cmb else [0.31]
    return _minimize(_objective(data, model), [[*base, *extra] for extra in MODELS[model][2]])


def profile(data: Data, grid: np.ndarray) -> np.ndarray:
    """Smallest chi-square of the family for each value of f."""
    out, start = [], ([0.68, 0.0223, 0.141] if data.cmb else [0.31])
    for f in grid:
        x, value = _minimize(_objective(data, "family", (float(f),)), [start], steps=(0.02,), tolerance=1e-5)
        out.append(value)
        start = list(x)
    return np.array(out)


def _describe(data: Data, model: str, x: np.ndarray, chi2: float) -> dict:
    names = {"family": ["f"], "exponential": ["slope"], "wcdm": ["w"], "w0wa": ["w0", "wa"]}.get(model, [])
    if data.cmb:
        h, wb, wbc = (float(v) for v in x[:3])
        out = {"h0": 100 * h, "omega_b_h2": wb, "omega_bc_h2": wbc, "omega_m": (wbc + NEUTRINO_MATTER) / h**2}
        extra = [float(v) for v in x[3:]]
    else:
        out, extra = {"omega_m": float(x[0])}, [float(v) for v in x[1:]]
        scale = bao_fit(data.bao, MODELS[model][0](out["omega_m"], *extra))
        out["h_r_d_mpc"] = float(acoustic_scale_h_mpc(scale.amplitude))
    out |= dict(zip(names, extra, strict=True))
    if model in ("symmetric", "family"):
        out["w_today"] = float(thawing_eos(0.0, out["omega_m"], *(extra or [1.0])))
        if data.cmb:
            out["age_gyr"] = float(thawing_age_gyr(0.0, out["h0"], out["omega_m"], *(extra or [1.0])))
    if model == "exponential":
        slope = extra[0]
        out["w_today"] = float(thawing_history(lambda phi: np.exp(-slope * phi), out["omega_m"]).eos(0.0))
    return {"chi2": chi2, **out}


def _upper_end(grid: np.ndarray, delta: np.ndarray, level: float) -> float | None:
    """The largest f with delta chi-square below ``level``; None if f = 1 is allowed."""
    if delta[-1] <= level:
        return None
    above = int(np.flatnonzero(delta <= level)[-1])
    return float(brentq(lambda f: np.interp(f, grid, delta) - level, grid[above], grid[above + 1]))


def main() -> None:
    start = time.time()
    bao = load_desi_bao(CACHE / "distance_data")
    samples = {
        name: load_supernovae(name, CACHE if name == "pantheon_plus" else CACHE / "distance_data")
        for name in SUPERNOVA_SAMPLES
    }
    combinations = {"bao": Data(bao)} | {f"bao+{n}": Data(bao, s) for n, s in samples.items()}
    combinations |= {"bao+cmb": Data(bao, cmb=True)}
    combinations |= {f"bao+cmb+{n}": Data(bao, s, cmb=True) for n, s in samples.items()}

    grid = np.linspace(0.0, 1.0, 21)
    results, profiles = {}, {}
    for name, data in combinations.items():
        fits = {model: fit(data, model) for model in MODELS}
        entry = {model: _describe(data, model, *best) for model, best in fits.items()}
        reference = entry["lcdm"]["chi2"]
        for model in entry:
            entry[model]["delta_chi2"] = entry[model]["chi2"] - reference
        curve = profile(data, grid)
        profiles[name] = curve
        relative = curve - min(curve.min(), entry["family"]["chi2"])
        entry["family"]["f_upper_end_of_95_percent_interval"] = _upper_end(grid, relative, 3.841)
        # one extra parameter whose value under the simpler model lies at the edge of its range: the significance is the
        # square root of the improvement (half the two-sided tail probability)
        entry["family"]["sigma_against_lcdm"] = float(np.sqrt(max(0.0, -entry["family"]["delta_chi2"])))
        entry["symmetric"]["sigma_against_family"] = float(np.sqrt(max(0.0, relative[-1])))
        results[name] = entry
        line = "  ".join(f"{m} {entry[m]['delta_chi2']:+.2f}" for m in MODELS if m != "lcdm")
        print(f"{name:24s} lcdm {reference:9.2f}  {line}  f = {entry['family']['f']:.2f}", flush=True)

    published = PUBLISHED["delta_chi2 of w0wa"]
    lcdm, both = results["bao"]["lcdm"], results["bao+cmb"]["w0wa"]
    free = results["bao+cmb+des_y5"]["exponential"]
    checks = {
        "lcdm omega_m difference in published sigma": (lcdm["omega_m"] - 0.2975) / 0.0086,
        "lcdm h r_d difference in published sigma": (lcdm["h_r_d_mpc"] - 101.54) / 0.73,
        "w0wa delta_chi2, ours minus published": {
            k: results[k]["w0wa"]["delta_chi2"] - v for k, v in published.items()
        },
        "wcdm w, (ours - published mean) / published sigma": {
            k: (results[k]["wcdm"]["w"] - m) / s for k, (m, s) in PUBLISHED["w of wcdm"].items()
        },
        "w0wa with bao+cmb, ours": {k: both[k] for k in ("omega_m", "h0", "w0", "wa")},
        "exponential with bao+cmb+des_y5, ours": {k: free[k] for k in ("slope", "omega_m", "h0", "delta_chi2")},
    }
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "data": {
            "bao": len(bao),
            **{name: len(s) for name, s in samples.items()},
            "cmb": "theta_star, omega_b, omega_bc: [DESI2025DR2] Eq. (A1), (A2)",
            "digests": "data/raw/distance_data/SOURCE_RECORD.json",
        },
        "extra_parameters": {model: len(bounds) for model, (_, bounds, _) in MODELS.items()},
        "results": results,
        "published": PUBLISHED,
        "comparison_with_published": checks,
    }
    (OUT_DIR / "symmetric_result.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(OUT_DIR / "symmetric_profiles.npz", f=grid, **profiles)
    print(json.dumps(checks, indent=1))
    print(f"wrote {OUT_DIR / 'symmetric_result.json'} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
