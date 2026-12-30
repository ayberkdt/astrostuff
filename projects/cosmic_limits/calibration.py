"""How often would chance do this? Simulated data for the two tests and for the ranges.

Statistics, all with the same data and the class "field" (-1 <= w <= 1; without the upper limit on w, which is ten times
faster and changes chi-square by less than 0.5, see ``price.json``):

    evolution   chi2(LCDM) - chi2(best field)          evidence against a constant density inside the class
    phantom     chi2(best field) - chi2(best w0wa)     evidence for a phantom phase, against *every* field

The second one compares the whole class with the two-parameter form that suggested the phantom phase. In the linear
approximation chi2(best field) <= chi2(truth) for every member of the class, which bounds the probability of the
statistic by that of a chi-square variable with three degrees of freedom: the two parameters of the form, and the
direction from the truth to its nearest w0wa universe. The simulations show how conservative that is.

Truths: the best LCDM universe; the best field history; a thawing field; a field that thawed early; and the best w0wa
universe, for the power.

A separate run, ``calibration.py wide``, asks how much the class -3 <= w <= 1 gains over LCDM by chance alone.

Usage (about half an hour on two cores):
    python projects/cosmic_limits/calibration.py [simulations without supernovae, with them]
    python projects/cosmic_limits/calibration.py wide
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from common import CURRENT, ModelFit, distance_fit, model_point, write
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_law

COVERAGE = ((0.1, 0.51), (0.51, 0.934), (0.51, 2.33))
_CACHE: dict = {}


def truths(name: str) -> dict:
    """Data without errors for every truth, and the values of the mean equation of state."""
    fit = distance_fit(name, highest_w=None)
    model = ModelFit(fit)
    out = {}

    def add(label: str, p) -> None:
        setting, point = model_point(fit, p)
        out[label] = fit.predicted(setting, point, p[:2])

    p0, p2 = model.best(0)[1], model.best(2)[1]
    add("LCDM", p0)
    best = fit.changed(highest_w=1.0).best()
    out["best field"] = fit.predicted(fit.setting(best.standardized), best.point, best.standardized)
    add("w0wa", p2)
    # fields that leave w = -1 late and early: 1 + w = (1 + w0) a^p with the amplitude that fits the data best
    for label, power in (("late thawing", 3.0), ("early thawing", 1.0)):

        def density(z, h, w0, today, power=power):
            return (h * h - today) * np.exp(3.0 * (1.0 + w0) / power * (1.0 - (1.0 + z) ** -power))

        def residuals(q, power=power, density=density):
            setting = fit.setting(q[:2])
            today = float(setting.region.known[0]) / setting.unit
            point = fit.point_of(setting, lambda z: density(z, q[2], q[3], today))
            expected = fit.predicted(setting, point, q[:2])
            parts = [model.bao_root @ (expected.bao - fit.data.bao), model.cmb_root @ (expected.cmb - fit.data.cmb)]
            if model.sn_root is not None:
                parts.append(model.sn_root @ (expected.supernovae - fit.data.supernovae))
            return np.concatenate(parts)

        y1, y2, h, w0 = least_squares(
            residuals,
            [0.0, -0.5, 0.67, -0.9],
            bounds=([-8, -8, 0.45, -1.0], [8, 8, 0.95, 0.5]),
            x_scale=[1, 1, 0.01, 0.1],
        ).x
        setting = fit.setting((y1, y2))
        today = float(setting.region.known[0]) / setting.unit
        point = fit.point_of(setting, partial(density, h=h, w0=w0, today=today))
        out[label] = fit.predicted(setting, point, (y1, y2))
    return out


def _prepared(name: str):
    if name not in _CACHE:
        fit = distance_fit(name, highest_w=None)
        _CACHE[name] = fit, ModelFit(fit), truths(name)
    return _CACHE[name]


def simulate(task: tuple[str, str, int, int]) -> np.ndarray:
    """chi2 of LCDM, of the best w0wa universe and of the best field."""
    name, truth, seed, count = task
    fit, model, table = _prepared(name)
    rng = np.random.default_rng([20261229, seed])
    out = np.full((count, 3), np.nan)
    for i in range(count):
        noise = fit.noise(rng)
        data = type(noise)(*(a + b for a, b in zip(table[truth], noise, strict=True)))
        trial = fit.with_data(data)
        try:
            lcdm = model.best(0, data)[0]
            # the constant is a member of the form, so its chi-square is an upper limit whatever the search does
            form = min(model.best(2, data)[0], lcdm)
            out[i] = lcdm, form, trial.best().chi2
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    return out


def coverage(task: tuple[str, str, int, int]) -> list:
    """Whether the range at chi2 <= minimum + 1 (and + 3.84) contains the true mean w, for the class -3 <= w <= 1."""
    from kozmos.limits import EmptyRegionError

    name, truth, seed, count = task
    fit = distance_fit(name, lowest_w=-3.0, extra_redshift=(0.1,))
    model = ModelFit(fit)
    p = model.best(0 if truth == "LCDM" else 2)[1]
    setting, point = model_point(fit, p)
    clean = fit.predicted(setting, point, p[:2])
    rng = np.random.default_rng([7, seed])
    rows = []
    for _ in range(count):
        noise = fit.noise(rng)
        trial = fit.with_data(type(noise)(*(a + b for a, b in zip(clean, noise, strict=True))))
        best = trial.best()
        row = []
        for z1, z2 in COVERAGE:
            quantity = trial.mean_w_between(z1, z2)
            true = quantity(setting, point)[0]
            for room in (1.0, 3.84):
                try:
                    low, high = (trial.extreme(quantity, best.chi2 + room, s, best=best).value for s in (-1, 1))
                    row += [low, high, float(low <= true <= high)]
                except EmptyRegionError:
                    row += [np.nan] * 3
        rows.append(row)
    return rows


def gain_of_the_wide_class(task: tuple[str, int, int]) -> list[float]:
    """chi2(LCDM) - chi2(best history with -3 <= w <= 1) for data simulated with the best LCDM universe."""
    name, seed, count = task
    fit = distance_fit(name, lowest_w=-3.0)
    model = ModelFit(fit)
    p = model.best(0)[1]
    setting, point = model_point(fit, p)
    clean = fit.predicted(setting, point, p[:2])
    rng = np.random.default_rng([11, seed])
    out = []
    for _ in range(count):
        noise = fit.noise(rng)
        data = type(noise)(*(a + b for a, b in zip(clean, noise, strict=True)))
        out.append(model.best(0, data)[0] - fit.with_data(data).best().chi2)
    return out


def wide(total: int = 200) -> None:
    out: dict = {"simulations": total, "samples": {}}
    with ProcessPoolExecutor(2) as pool:
        for name in CURRENT:
            fit = distance_fit(name, lowest_w=-3.0)
            seen = ModelFit(fit).best(0)[0] - fit.best().chi2
            parts = pool.map(gain_of_the_wide_class, [(name, k, 10) for k in range(total // 10)])
            found = np.array([v for part in parts for v in part])
            out["samples"][name] = {
                "gain in the data": seen,
                "quantiles 16, 50, 84, 95": np.quantile(found, [0.16, 0.5, 0.84, 0.95]).tolist(),
                "share at least as large": float(np.mean(found >= seen)),
            }
            print(name, out["samples"][name], flush=True)
    write("calibration_wide", out)


def main() -> None:
    without, with_supernovae = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (1000, 400)
    chunk = 20
    labels = ("LCDM", "best field", "late thawing", "early thawing", "w0wa")
    out: dict = {"simulations for each truth": [without, with_supernovae], "tests": {}, "coverage": {}}
    with ProcessPoolExecutor(2) as pool:
        for name in CURRENT:
            total = without if name == "none" else with_supernovae
            fit = distance_fit(name, highest_w=None)
            model = ModelFit(fit)
            lcdm, w0wa, field = model.best(0)[0], model.best(2)[0], fit.best().chi2
            observed = {"evolution": lcdm - field, "phantom": field - w0wa}
            entry = {
                "observed": observed,
                "bound with three degrees of freedom": float(chi2_law.sf(max(observed["phantom"], 0.0), 3)),
            }
            for truth in labels:
                tasks = [(name, truth, k, chunk) for k in range(total // chunk)]
                found = np.concatenate(list(pool.map(simulate, tasks)))
                good = np.isfinite(found).all(axis=1)
                a, b, c = found[good].T
                evolution, phantom = a - c, c - b
                n = int(good.sum())
                entry[truth] = {
                    "simulations": n,
                    "failed": int((~good).sum()),
                    "evolution: share at least as large as observed": float(
                        np.mean(evolution >= observed["evolution"])
                    ),
                    "phantom: share at least as large as observed": float(np.mean(phantom >= observed["phantom"])),
                    "evolution: quantiles 50, 95, 99.73": np.quantile(evolution, [0.5, 0.95, 0.9973]).tolist(),
                    "phantom: quantiles 50, 95, 99.73": np.quantile(phantom, [0.5, 0.95, 0.9973]).tolist(),
                    "share with a w0wa fit better than every field by 3.84": float(np.mean(phantom >= 3.84)),
                    "share above the 95 per cent point of three degrees of freedom": float(
                        np.mean(phantom >= chi2_law.isf(0.05, 3))
                    ),
                    "phantom statistic": np.round(np.sort(phantom), 3).tolist(),
                }
                print(
                    f"{name:12s} truth {truth:14s} n {n}: evolution {observed['evolution']:.2f} "
                    f"p = {entry[truth]['evolution: share at least as large as observed']:.3f}; phantom {observed['phantom']:.2f} "
                    f"p = {entry[truth]['phantom: share at least as large as observed']:.3f}; 95 % point "
                    f"{entry[truth]['phantom: quantiles 50, 95, 99.73'][1]:.2f}",
                    flush=True,
                )
            # power at a false alarm rate of 5 per cent for the least favourable of the truths tried
            threshold = max(entry[t]["phantom: quantiles 50, 95, 99.73"][1] for t in labels[:4])
            values = np.array(entry["w0wa"]["phantom statistic"])
            entry["power against the best w0wa universe at 5 per cent"] = float(np.mean(values >= threshold))
            out["tests"][name] = entry
            write("calibration", out)
        count = max(with_supernovae // 4, 20)
        for truth in ("LCDM", "w0wa"):
            tasks = [("DES-Dovekie", truth, k, 10) for k in range(count // 10)]
            rows = np.array([r for part in pool.map(coverage, tasks) for r in part])
            table = {}
            for i, (z1, z2) in enumerate(COVERAGE):
                for j, room in enumerate((1.0, 3.84)):
                    k = 6 * i + 3 * j
                    ok = np.isfinite(rows[:, k])
                    table[f"{z1}-{z2}, room {room}"] = {
                        "share that contains the truth": float(np.mean(rows[ok, k + 2])),
                        "simulations": int(ok.sum()),
                        "median half range": float(np.median(rows[ok, k + 1] - rows[ok, k]) / 2.0),
                    }
            out["coverage"][truth] = table
            print(
                truth, {k: (v["share that contains the truth"], v["simulations"]) for k, v in table.items()}, flush=True
            )
    write("calibration", out)


if __name__ == "__main__":
    wide() if sys.argv[1:] == ["wide"] else main()
