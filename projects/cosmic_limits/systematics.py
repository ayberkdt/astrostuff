"""Attempts to break the results: other data, other assumptions, errors of calibration, every supernova by itself.

For each variation: how much the best field (-1 <= w <= 1) gains over LCDM, how much the best w0wa universe gains, and the
floor of w at which the class gains as much as w0wa ("least phantom").

Usage (about half an hour): python projects/cosmic_limits/systematics.py
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from common import CMB, CURRENT, ModelFit, distance_fit, supernovae, write
from scipy.optimize import brentq

from kozmos.limits import EmptyRegionError

# redshift ranges of the DESI tracers whose expansion rates enter the fit ([DESI2025DR2] table III)
BINS = ((2, 0.4, 0.6), (4, 0.6, 0.8), (6, 0.8, 1.1), (8, 1.1, 1.6), (10, 0.8, 2.1))
TRACERS = {
    "without BGS": (0,), "without LRG1": (1, 2), "without LRG2": (3, 4), "without LRG3+ELG1": (5, 6),
    "without ELG2": (7, 8), "without QSO": (9, 10), "without Lya": (11, 12),
}  # fmt: skip


def without(fit, which: tuple[int, ...]):
    bao = fit.bao
    keep = np.setdiff1d(np.arange(len(bao)), which)
    from kozmos.cosmology.distance_likelihood import BaoData

    return fit.changed(
        bao=BaoData(
            bao.z[keep], tuple(bao.quantity[i] for i in keep), bao.ratio[keep], bao.covariance[np.ix_(keep, keep)]
        )
    )


def gains(fit) -> dict:
    model = ModelFit(fit)
    lcdm, w0wa = model.best(0)[0], model.best(2)[0]
    field = fit.best().chi2

    def excess(w: float) -> float:
        return fit.changed(lowest_w=w).best().chi2 - w0wa

    try:
        floor = -1.0 if excess(-1.0) <= 0.0 else float(brentq(excess, -2.0, -1.0, xtol=1e-3))
    except ValueError:
        floor = float("nan")
    return {"LCDM": lcdm, "field": field - lcdm, "w0wa": w0wa - lcdm, "least phantom": floor}


def shifted(fit, amount: float, below: float = 0.1):
    """All supernovae below a redshift brighter or fainter by the same amount [mag]."""
    sn = fit.supernovae
    return fit.changed(supernovae=replace(sn, difference_mag=sn.difference_mag + amount * (sn.redshift < below)))


def drifting(fit, sigma: float):
    """An unknown drift of the magnitudes, linear in ln(1 + z), with a Gaussian amplitude [mag per unit]."""
    sn = fit.supernovae
    t = np.log1p(sn.redshift)
    pt = sn.precision @ t
    return fit.changed(supernovae=replace(sn, precision=sn.precision - np.outer(pt, pt) / (t @ pt + sigma**-2)))


def matter_profile(fit) -> dict:
    """Chi-square of the best field for given baryon-plus-dark-matter densities, without the prior on them."""
    mean, covariance = fit.cmb
    fixed = np.array(covariance)
    fixed[2, :], fixed[:, 2], fixed[2, 2] = 0.0, 0.0, 1e-12
    densities = np.linspace(0.130, 0.148, 19)
    field, lcdm = [], []
    for value in densities:
        held = fit.changed(cmb=(np.array([mean[0], mean[1], value]), fixed))
        field.append(held.best().chi2)
        lcdm.append(ModelFit(held).best(0)[0])
    return {
        "omega_bc": densities.tolist(),
        "field": field,
        "LCDM": lcdm,
        "measured": [float(mean[2]), float(np.sqrt(covariance[2, 2]))],
    }


def main() -> None:
    out: dict = {"variations": {}, "matter density": {}, "neutrinos": {}, "magnitude step": {}, "every supernova": {}}
    for name in CURRENT:
        fit = distance_fit(name)
        cases = {
            "baseline": fit,
            "prior as printed": distance_fit(name, prior="as printed"),
            "D_H as an average over the bin": fit.changed(averaged=BINS),
            "open universe, Omega_k h^2 = 0.001": fit.changed(curvature_h2=0.001),
            "closed universe, Omega_k h^2 = -0.001": fit.changed(curvature_h2=-0.001),
            "neutrinos 0.12 eV": fit.changed(masses_ev=(0.04, 0.04, 0.04)),
            **{label: without(fit, which) for label, which in TRACERS.items()},
        }
        mean, covariance = CMB["corrected"]
        wide = np.array(covariance)
        wide[2, :], wide[:, 2], wide[2, 2] = 0.0, 0.0, 0.01**2
        cases["no information on the matter density"] = fit.changed(cmb=(mean, wide))
        if name != "none":
            for sigma in (0.05, 0.1):
                cases[f"drift of the magnitudes, {sigma} per ln(1 + z)"] = drifting(fit, sigma)
            sn = fit.supernovae
            far = sn.redshift >= 0.1
            # removing nodes means marginalizing over them
            inner = np.linalg.pinv(sn.precision[np.ix_(~far, ~far)])
            cross = sn.precision[np.ix_(far, ~far)]
            left = sn.precision[np.ix_(far, far)] - cross @ inner @ cross.T
            cases["supernovae at z > 0.1 only"] = fit.changed(
                supernovae=replace(
                    sn,
                    redshift=sn.redshift[far],
                    reference=sn.reference[far],
                    difference_mag=sn.difference_mag[far],
                    precision=left,
                )
            )
        rows = {}
        for label, case in cases.items():
            try:
                rows[label] = gains(case)
            except EmptyRegionError as error:
                rows[label] = {"failed": str(error)}
                continue
            r = rows[label]
            print(
                f"{name:12s} {label:45s} field {r['field']:+7.2f}  w0wa {r['w0wa']:+7.2f}  least phantom {r['least phantom']:.3f}",
                flush=True,
            )
        out["variations"][name] = rows
        out["matter density"][name] = matter_profile(fit)
        table = []
        for total in np.linspace(0.0, 0.24, 13):
            case = fit.changed(masses_ev=(total / 3.0,) * 3)
            model = ModelFit(case)
            table.append([total, case.best().chi2, model.best(0)[0], model.best(2)[0]])
        out["neutrinos"][name] = {"columns": ["sum of the masses [eV]", "field", "LCDM", "w0wa"], "rows": table}
        if name != "none":
            steps = np.linspace(-0.08, 0.04, 13)
            out["magnitude step"][name] = {
                "step at z < 0.1 [mag]": steps.tolist(),
                "rows": [gains(shifted(fit, a)) for a in steps],
            }
        print(name, "done", flush=True)

    # the reduction to 30 nodes against one node for every supernova (the densities are held at their best values)
    for name in ("Pantheon+", "DES-Dovekie"):
        rows = {}
        for nodes in (20, 30, 60):
            fit = distance_fit(name, nodes=nodes)
            rest = fit.supernovae.chi2_rest
            rows[str(nodes)] = {
                "LCDM": ModelFit(fit).best(0)[0] + rest,
                "w0wa": ModelFit(fit).best(2)[0] + rest,
                "field": fit.best().chi2 + rest,
                "without the upper limit on w": fit.changed(highest_w=None).best().chi2 + rest,
            }
            print(name, nodes, "nodes", rows[str(nodes)], flush=True)
        start = time.time()
        full = distance_fit(name, nodes=5000, highest_w=None)
        reference = distance_fit(name, highest_w=None).best()
        setting = full.setting(reference.standardized)
        from kozmos.limits import minimize_convex

        found = minimize_convex(full.objective(setting), setting.region, full._start(setting, None), gap=1e-3)
        model = ModelFit(full)
        rows["every supernova"] = {
            "nodes": int(full.redshift.size),
            "without the upper limit on w": found.value + full.supernovae.chi2_rest,
            "gap to the lower bound": found.value - found.lower_bound,
            "Newton steps": found.steps,
            "seconds": time.time() - start,
            "LCDM": model.best(0)[0] + full.supernovae.chi2_rest,
        }
        print(name, "every supernova", rows["every supernova"], flush=True)
        out["every supernova"][name] = rows
    # supernovae do not enter ``supernovae`` twice: the samples overlap and are never combined
    out["samples share supernovae"] = [supernovae(n).count for n in ("Pantheon+", "DES-Dovekie")]
    write("systematics", out)


if __name__ == "__main__":
    main()
