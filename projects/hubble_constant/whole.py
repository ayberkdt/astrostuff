"""The best universes again, with their real late history inside the equations for the microwave background.

In the fits the late universe enters the spectra through the distance to last scattering and the strength of the lensing
alone; the rest is that of a cosmological constant. Here the best history of a class is written out as an explicit dark
energy (``ramp_history``) and followed from the first seconds until today, with its effect on the light that passes
(integrated Sachs-Wolfe effect) and on the shape of the lenses. Two numbers are compared: chi-square of the microwave
background as stored by ``joint.py``, and from the whole universe. For the fits with a free strength of the lensing the
strength is adjusted again, and then set to the one that the history has.

    python whole.py                          # all fits with a free ionization history and a class of late histories
    python whole.py "any ionization | every |w| <= 1 | with ladder"
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys

import numpy as np
from common import RESULTS, read, write
from early import MARGIN, OPTICAL_DEPTH, REDSHIFTS, compare, ionization_history
from joint import EARLY
from late import LATE, LateUniverse

from kozmos.cmb import Universe, transfer_functions
from kozmos.limits import ramp_history

LENSING = 3  # place of the strength of the lensing among the parameters


def whole(fit: dict) -> Universe:
    """The universe of a fit with its own dark energy."""
    x = np.array(list(fit["parameters"].values()))
    model = EARLY[fit["early"]]
    late = LateUniverse(fit["late"], fit["ladder"], own_lensing=model.own_lensing)
    q = [fit["ln distance"], fit["parameters"]["omega_bc"], fit["sound horizon"], x[LENSING]]
    setting, point = late.best(q)
    history = ramp_history(setting.region, point)
    today = float(history.dark_density(0.0))
    return Universe(
        h=float(history.hubble_distance(0.0)) ** -1 / setting.unit**0.5, omega_b=x[1], omega_c=x[2] - x[1],
        optical_depth=OPTICAL_DEPTH, ionization=ionization_history(x[-REDSHIFTS.size :]) if model.ionization else None,
        dark_energy=lambda z: history.dark_density(z) / today,
    )  # fmt: skip


def spectra(name: str) -> dict:
    """Chi-square of the microwave background for one stored fit, as stored and from the whole universe."""
    fit = read("joint")[name]
    model, x = EARLY[fit["early"]], np.array(list(fit["parameters"].values()))
    universe = whole(fit)
    transfer = transfer_functions(universe, model.l_max + MARGIN)
    centre, weight = model.priors

    def rest(values: np.ndarray) -> np.ndarray:
        found = compare(model, values, None, 1.0, False, transfer)["residuals"]
        return np.concatenate([found, weight * (values - centre)])

    def adjusted(values: np.ndarray, free: list[int]) -> tuple[float, np.ndarray]:
        for _ in range(4):
            r = rest(values)
            slope = np.stack(
                [(rest(values + model.steps[i] * np.eye(x.size)[i]) - r) / model.steps[i] for i in free], 1
            )
            values = values.copy()
            values[free] -= np.linalg.lstsq(slope, r, rcond=None)[0]
        return float(np.sum(rest(values) ** 2)), values

    quick = list(model.light)
    own = x.copy()
    own[LENSING] = 1.0  # the potential is now that of the history itself
    without = [i for i in quick if i != LENSING]
    out = {
        "stored": fit["chi2 Planck"] + fit["weak limits"],
        "acoustic angle, whole universe over fit": float(
            100.0 * universe.sound_horizon(universe.decoupling_redshift)
            / (universe.age_conformal - float(universe.time_at(universe.decoupling_redshift))) / x[0]
        ),
        "with the lensing of the history": adjusted(own, without)[0],
    }  # fmt: skip
    if not model.own_lensing:
        value, best = adjusted(x.copy(), quick)
        out["with a free strength of the lensing"] = value
        out["strength of the lensing that is needed, over that of the history"] = float(best[LENSING])
    return out


if __name__ == "__main__":
    record = read("whole") if (RESULTS / "whole.json").exists() else {}
    record.pop("made with", None)
    everything = [f"{early} | {late} | {ladder} ladder" for early in EARLY for late in LATE
                  for ladder in ("without", "with") if LATE[late] and "any ionization" in early and "ACT" not in early]  # fmt: skip
    for chosen in sys.argv[1:] or [name for name in everything if name in read("joint")]:
        record[chosen] = spectra(chosen)
        print(chosen, {k: round(v, 5 if "angle" in k else 3) for k, v in record[chosen].items()}, flush=True)
        write("whole", record)
