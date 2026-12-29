"""What it costs to deny a statement: the smallest rise of chi-square over every history for which it is false.

Classes of histories (``kozmos.limits.ExpansionSet``), all with a separately conserved dark energy in a flat universe:

    field     -1 <= w <= 1        every canonical scalar field with a potential that is not negative, and its limits
    floor w1  w1 <= w <= 1        a phantom phase no deeper than w1
    wide      -3 <= w <= 1        the reference class
    fluid     the whole content of the universe as one fluid, without any information on matter

Every minimum comes with its lower bound, for the likelihood as it is and for the version in which D_V, the magnitudes and
the angle of the microwave background are replaced by their tangents, where the bound is a proof.

Usage (about three minutes): python projects/cosmic_limits/price.py
"""

from __future__ import annotations

import numpy as np
from common import CURRENT, SAMPLES, ModelFit, distance_fit, write
from scipy.optimize import brentq

from kozmos.limits import ramp_history

FLOORS = (-1.0, -1.01, -1.02, -1.03, -1.05, -1.075, -1.1, -1.15, -1.2, -1.3, -1.5, -2.0, -3.0)


def certified(fit) -> dict:
    """Best history, its bound, and the same for the straightened data."""
    best = fit.best()
    straight = fit.straightened(best).best(start=best.standardized)
    return {
        "chi2": best.chi2,
        "gap to the lower bound": best.chi2 - best.lower_bound,
        "straightened chi2": straight.chi2,
        "straightened gap to the lower bound": straight.chi2 - straight.lower_bound,
        "omega_b, omega_bc": best.densities.tolist(),
    }


def explicit(fit) -> dict:
    """The best history as an explicit chain of power laws; chi-square is computed again from it."""
    best = fit.best()
    history = ramp_history(best.region, best.point)
    z = best.region.redshift
    point = np.array(best.point)
    point[: z.size] = history.hubble_distance(z)
    point[z.size : 2 * z.size - 1] = np.diff(history.comoving_distance(z))
    again = fit.objective(fit.setting(best.standardized))(point, False)[0]
    w = history.equation_of_state(np.linspace(0.0, float(z[-1]) * 0.9999, 20001))
    density = best.region.dark_density(best.point)
    return {
        "chi2 from the explicit history": again,
        "range of w": [float(w.min()), float(w.max())],
        "redshift": z.tolist(),
        "dark density relative to z = 2.33": (density / density[-1]).tolist(),
        "corners": {"redshift": history.redshift.tolist(), "density": (history.density / density[-1]).tolist()},
    }


def main() -> None:
    out: dict = {}
    for prior in ("corrected", "as printed"):
        out[prior] = {}
        for name in SAMPLES if prior == "corrected" else CURRENT:
            fit = distance_fit(name, prior=prior)
            model = ModelFit(fit)
            lcdm, w0wa = model.best(0)[0], model.best(2)[0]
            field = certified(fit)
            entry = {
                "LCDM": lcdm,
                "w0wa": w0wa,
                "field": field,
                "without the upper limit on w": certified(fit.changed(highest_w=None)),
                "wide": certified(fit.changed(lowest_w=-3.0)),
            }
            entry["floors"] = {str(w): fit.changed(lowest_w=w).best().chi2 for w in FLOORS}

            def excess(w: float, fit=fit, target=w0wa) -> float:
                return fit.changed(lowest_w=w).best().chi2 - target

            # the least phantom class that fits as well as w0wa
            entry["floor that equals w0wa"] = (
                -1.0 if excess(-1.0) <= 0.0 else float(brentq(excess, -2.0, -1.0, xtol=1e-4))
            )
            if prior == "corrected":
                entry["best field history"] = explicit(fit)
                entry["best wide history"] = explicit(fit.changed(lowest_w=-3.0))
            out[prior][name] = entry
            print(
                f"{prior:10s} {name:12s} LCDM {lcdm:7.2f} | field {field['chi2'] - lcdm:+7.3f} (gap "
                f"{field['straightened gap to the lower bound']:.0e}, straightened "
                f"{field['straightened chi2'] - field['chi2']:+.1e}) | w0wa {w0wa - lcdm:+7.3f} | wide "
                f"{entry['wide']['chi2'] - lcdm:+7.3f} | floor equal to w0wa {entry['floor that equals w0wa']:.4f}",
                flush=True,
            )

    print("the content of the universe as one fluid, acoustic oscillations and supernovae only")
    out["one fluid"] = {}
    for name in CURRENT:
        fit = distance_fit(name, prior=None, highest_w=None)
        chi2 = {
            "H never fell with redshift (w >= -1)": fit.best().chi2,
            "never accelerated (w >= -1/3)": fit.changed(lowest_w=-1.0 / 3.0).best().chi2,
            "w >= -2": fit.changed(lowest_w=-2.0).best().chi2,
        }
        # the same question for the expansion after a given redshift: is there acceleration before z = 0.5?
        out["one fluid"][name] = chi2
        print(f"   {name:12s}", {k: round(v, 2) for k, v in chi2.items()}, flush=True)
    write("price", out)


if __name__ == "__main__":
    main()
