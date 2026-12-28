"""Probability of the shape of the dark energy potential, and Bayes factors, from the data of ``symmetric_analysis.py``.

``symmetric_analysis.py`` gives best fits and limits from the curvature of chi-square. Published results are often means of a
posterior distribution, which is something else when the best fit is close to the border of what is possible or when the
distribution is skewed: the slope 0.83 of an exponential potential found there cannot be compared directly with the 0.70
(+0.17, -0.20) of [Akrami2025]. Here the posterior distribution of the one parameter of the potential is computed:

    p(f) ~ exp(-chi2_min(f) / 2) sqrt(det C(f)),

where the other three parameters (H0 and two densities) are integrated over with a Gaussian of covariance C(f) around their
best values, a very good approximation for them. The prior is flat in the parameter: f between 0 and 1 for the family

    V = V_L + V_1 exp(-sqrt(3/2) phi)    (f = 0: cosmological constant, f = 1: pure exponential, the most symmetric case),

and the slope between 0 and 2 for a pure exponential. The family contains both of its ends, so that ratios of p(f) are ratios
of the evidence for them (Savage and Dickey). The ratio of the two ends does not depend on the prior.

Usage (about half an hour):
    python projects/dark_energy/posterior.py

Output: ``projects/dark_energy/posterior.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from pathlib import Path

import numpy as np
import symmetric_analysis as fits
from scipy.interpolate import PchipInterpolator

import kozmos
from kozmos.archives.distance_data import SUPERNOVA_SAMPLES, load_desi_bao, load_supernovae

OUT = Path(__file__).with_suffix(".json")
GRIDS = {
    "family": np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
    "exponential": np.array([1e-3, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 1.75, 2.0]),
}
STEP = np.array([0.004, 0.00007, 0.0005])  # of h and the two densities, about one standard deviation


def slice_of(chi2, start: list[float]) -> tuple[np.ndarray, float, float]:
    """Best values of the other parameters, chi-square there, and half the logarithm of the determinant of the covariance."""
    x, best = fits._minimize(chi2, [start], steps=(0.01,), tolerance=1e-5)
    n = len(x)
    curvature = np.empty((n, n))
    up, down = np.array([[chi2(x + s * STEP * e) for e in np.eye(n)] for s in (1.0, -1.0)])
    for i in range(n):
        curvature[i, i] = up[i] + down[i] - 2.0 * best
        for j in range(i):
            both = [
                chi2(x + STEP * (a * np.eye(n)[i] + b * np.eye(n)[j])) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            ]
            curvature[i, j] = curvature[j, i] = (both[0] - both[1] - both[2] + both[3]) / 4.0
    # chi2 = best + y^T A y / 2 with y in steps; covariance = 2 A^-1
    _, log_determinant = np.linalg.slogdet(curvature / 2.0)
    return x, best, -0.5 * float(log_determinant)


def summary(grid: np.ndarray, log_density: np.ndarray) -> dict:
    """Mean, 68 per cent interval, limits, and the density at both ends in units of the flat prior."""
    fine = np.linspace(grid[0], grid[-1], 4001)
    log_p = PchipInterpolator(grid, log_density - log_density.max())(fine)
    p = np.exp(log_p)
    p /= np.trapezoid(p, fine)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(fine))])
    low, middle, high, limit_low, limit_high = np.interp([0.1587, 0.5, 0.8413, 0.05, 0.95], cumulative, fine)
    width = grid[-1] - grid[0]
    return {
        "mean": float(np.trapezoid(fine * p, fine)),
        "most probable": float(fine[np.argmax(p)]),
        "median and 68 per cent interval": [float(middle), float(low), float(high)],
        "95 per cent lower and upper limits, one-sided": [float(limit_low), float(limit_high)],
        "density at the lower and the upper end over the prior": [float(p[0] * width), float(p[-1] * width)],
    }


def main() -> None:
    start = time.time()
    folder = fits.CACHE / "distance_data"
    bao = load_desi_bao(folder)
    record: dict = {
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "published, exponential, bao+cmb+des_y5": fits.PUBLISHED["exponential, bao+cmb+des_y5"],
        "results": {},
    }
    for sample in SUPERNOVA_SAMPLES:
        supernovae = load_supernovae(sample, fits.CACHE if sample == "pantheon_plus" else folder)
        data = fits.Data(bao, supernovae, True)
        entry: dict = {}
        for model, grid in GRIDS.items():
            x, rows = [0.67, 0.0224, 0.1395], []
            for value in grid:
                x, best, log_width = slice_of(fits._objective(data, model, (float(value),)), list(x))
                rows.append((best, log_width))
            chi2, log_widths = np.array(rows).T
            result = summary(grid, -0.5 * chi2 + log_widths)
            result |= {"grid": grid.tolist(), "chi2": chi2.tolist(), "log_width": log_widths.tolist()}
            if model == "family":
                ends = -0.5 * chi2 + log_widths
                result["ln of the evidence of the pure exponential over the cosmological constant"] = float(
                    ends[-1] - ends[0]
                )
            entry[model] = result
            print(f"{sample}, {model} ({time.time() - start:.0f} s): mean {result['mean']:.3f}, "
                  f"{result['median and 68 per cent interval']}, {result['95 per cent lower and upper limits, one-sided']}, "
                  f"ends {result['density at the lower and the upper end over the prior']}", flush=True)  # fmt: skip
        record["results"][f"bao+cmb+{sample}"] = entry
    record |= {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
