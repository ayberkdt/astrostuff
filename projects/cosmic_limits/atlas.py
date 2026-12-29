"""What can be known about the equation of state: limits for the data at hand, and limits for any method.

For the mean of w between two redshifts, weighted with ln(1 + z), this script gives

* the range at chi2 <= minimum + 1 and + 4 within classes of histories (see ``price.py``);
* the error that the form w0 + wa z / (1 + z) assigns to the same number;
* the smallest expected length of any 95 per cent confidence set that is right for every history of the class
  ([Armstrong2018] theorem 3.2), if the truth is the best LCDM or the best w0wa universe, as an equivalent error: that
  length divided by 3.33, its value for a number measured directly with a Gaussian error of one.

The same for some other properties, and a map over all pairs of redshifts.

Usage (about an hour on two cores): python projects/cosmic_limits/atlas.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import ModelFit, distance_fit, model_point, write
from scipy.stats import norm

from kozmos.limits import EmptyRegionError, smallest_expected_length

BINS = ((0.1, 0.51), (0.51, 0.934), (0.934, 1.321), (1.321, 2.33), (0.51, 2.33), (0.1, 2.33))
CLASSES = {"field": -1.0, "floor -1.2": -1.2, "floor -1.5": -1.5, "wide": -3.0}
STEPS = np.array([0.3, 0.7, 1.1, 1.5, 1.9, 2.4, 3.0, 3.7])
UNIT = 2.0 * (norm.ppf(0.95) * 0.95 + norm.pdf(norm.ppf(0.95)))  # smallest length for an error of one
GRID = (0.05, 0.1, 0.2, 0.3, 0.51, 0.706, 0.934, 1.321, 1.484, 2.33)


def span(fit, quantity, limit: float, best) -> tuple[float, float]:
    out = []
    for side in (-1, 1):
        try:
            out.append(fit.extreme(quantity, limit, side, best=best).value)
        except EmptyRegionError:
            out.append(float("nan"))
    return out[0], out[1]


def slope_of_w0wa(z1: float, z2: float) -> np.ndarray:
    """The mean of w0 + wa z / (1 + z) between two redshifts is w0 + a wa; returns the derivatives (1, a)."""
    return np.array([1.0, 1.0 - (1.0 / (1.0 + z1) - 1.0 / (1.0 + z2)) / np.log((1.0 + z2) / (1.0 + z1))])


def covariance_of(model: ModelFit, p: np.ndarray, data) -> np.ndarray:
    h = 1e-3 * np.array([1.0, 1.0, 0.1, 1.0, 1.0])
    slope = np.array(
        [
            (model.residuals(p + s, data) - model.residuals(p - s, data)) / (2.0 * d)
            for s, d in zip(np.diag(h), h, strict=True)
        ]
    ).T
    return np.linalg.inv(slope.T @ slope)


def one(task: tuple[str, str, tuple[float, float]]) -> tuple:
    """All numbers for one sample, one class and one range of redshift."""
    name, kind, (z1, z2) = task
    fit = distance_fit(name, lowest_w=CLASSES[kind], extra_redshift=(0.1,))
    quantity = fit.mean_w_between(z1, z2)
    best = fit.best()
    entry = {
        "best": quantity(fit.setting(best.standardized), best.point)[0],
        "range at 1": span(fit, quantity, best.chi2 + 1.0, best),
        "range at 4": span(fit, quantity, best.chi2 + 4.0, best),
    }
    model = ModelFit(fit)
    for truth, extra in (("LCDM", 0), ("w0wa", 2)):
        p = model.best(extra)[1]
        setting, point = model_point(fit, p)
        ideal = fit.with_data(fit.predicted(setting, point, p[:2]))
        nearest = ideal.best()
        # the truth must belong to the class; the best w0wa universe does so only for a low floor
        if nearest.chi2 > 0.01:
            entry[f"any method, truth {truth}"] = None
            continue
        widths = []
        for step in STEPS:
            low, high = span(ideal, quantity, nearest.chi2 + step**2, nearest)
            widths.append(high - low)
        widths = np.maximum.accumulate(np.nan_to_num(widths))
        entry[f"any method, truth {truth}"] = {
            "distance": STEPS.tolist(),
            "width": widths.tolist(),
            "equivalent error": smallest_expected_length(STEPS, widths) / UNIT,
        }
    print(name, kind, z1, z2, {k: v for k, v in entry.items() if k.startswith("range")}, flush=True)
    return name, kind, f"{z1}-{z2}", entry


def pair(task: tuple[str, float, float, float]) -> tuple:
    """Half the range at chi2 <= minimum + 1 for one pair of redshifts."""
    name, floor, z1, z2 = task
    fit = distance_fit(name, lowest_w=floor, extra_redshift=GRID[:4])
    best = fit.best()
    low, high = span(fit, fit.mean_w_between(z1, z2), best.chi2 + 1.0, best)
    return z1, z2, low, high


def others(name: str) -> tuple[str, dict]:
    """Other properties of the expansion for two classes."""
    out = {}
    for kind in ("field", "wide"):
        fit = distance_fit(name, lowest_w=CLASSES[kind], extra_redshift=(0.05, 0.1))
        best = fit.best()
        list_of = {
            "H0 [km/s/Mpc]": fit.expansion_rate_at(0.0),
            "H(0.51) [km/s/Mpc]": fit.expansion_rate_at(0.51),
            "H(2.33) [km/s/Mpc]": fit.expansion_rate_at(2.33),
            "share of dark energy at z = 0": fit.dark_share_at(0.0),
            "share of dark energy at z = 0.51": fit.dark_share_at(0.51),
            "share of dark energy at z = 1.321": fit.dark_share_at(1.321),
            "share of dark energy at z = 2.33": fit.dark_share_at(2.33),
            "ln of da/dt at 0.05 over da/dt at 0.706": fit.speed_ratio_between(0.05, 0.706),
            "ln of da/dt at 0.05 over da/dt at 0.295": fit.speed_ratio_between(0.05, 0.295),
        }
        out[kind] = {
            label: {
                "best": quantity(fit.setting(best.standardized), best.point)[0],
                "range at 1": span(fit, quantity, best.chi2 + 1.0, best),
                "range at 4": span(fit, quantity, best.chi2 + 4.0, best),
            }
            for label, quantity in list_of.items()
        }
    print(name, "other properties done", flush=True)
    return name, out


def main() -> None:
    samples = sys.argv[1:] or ["Pantheon+", "Union3.1", "DES-Dovekie"]
    out: dict = {"mean w": {}, "w0wa": {}, "other properties": {}, "map": {}}
    for name in samples:
        fit = distance_fit(name)
        model = ModelFit(fit)
        p = model.best(2)[1]
        covariance = covariance_of(model, p, fit.data)[3:, 3:]
        out["w0wa"][name] = {}
        for z1, z2 in BINS:
            v = slope_of_w0wa(z1, z2)
            out["w0wa"][name][f"{z1}-{z2}"] = {"mean": float(v @ p[3:]), "error": float(np.sqrt(v @ covariance @ v))}
    tasks = [(name, kind, b) for name in samples for kind in CLASSES for b in BINS]
    pairs = [("DES-Dovekie", floor, a, b) for floor in (-3.0, -1.5) for i, a in enumerate(GRID) for b in GRID[i + 1 :]]
    with ProcessPoolExecutor(2) as pool:
        for name, kind, label, entry in pool.map(one, tasks):
            out["mean w"].setdefault(name, {}).setdefault(kind, {})[label] = entry
        for name, entry in pool.map(others, samples):
            out["other properties"][name] = entry
        found = list(pool.map(pair, pairs))
    half = len(found) // 2
    for floor, rows in (("-3", found[:half]), ("-1.5", found[half:])):
        out["map"][floor] = [{"z1": a, "z2": b, "low": c, "high": d} for a, b, c, d in rows]
    write("atlas", out)


if __name__ == "__main__":
    main()
