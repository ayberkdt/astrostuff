"""The universes with a scalar field before recombination, once more with the independent code CAMB.

An axion-like field goes into CAMB as its potential ("early quintessence" there), a field that does not turn round as a table
of w(a) for a fluid with the sound speed of light. Everything else is CAMB's own: background, recombination, perturbations,
lensing, nonlinear structure. Compared are chi-square of the microwave background, the sound horizon and the acoustic angle. A
field in any potential cannot be given to CAMB in Python. Needs ``pip install camb``.

    python check_camb.py          # the stored fits with such a field and a cosmological constant; one minute each
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import camb
import numpy as np
from common import read, write
from early import MARGIN, OPTICAL_DEPTH, axion, compare, residuals, universe
from joint import EARLY


def reference(model, x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Residuals of the microwave background from CAMB, and its derived numbers."""
    u = universe(model, x)
    p = camb.set_params(
        H0=100.0 * u.h, ombh2=x[1], omch2=x[2] - x[1], mnu=0.06, omk=0.0, tau=OPTICAL_DEPTH, YHe=u.helium_fraction,
        As=1e-10 * np.exp(x[5] + 2.0 * OPTICAL_DEPTH), ns=x[6],
    )  # fmt: skip
    if model.axion:
        _, scale, angle = axion(x[-3:])
        c = camb.constants
        planck_time_s = np.sqrt(8.0 * np.pi * c.G * c.h_p / (2.0 * np.pi) / c.c**5)  # that of the reduced Planck mass
        mass = np.exp(x[-2]) * 1e5 / c.Mpc * planck_time_s  # from 100 km/s/Mpc to reduced Planck masses
        p.DarkEnergy = camb.dark_energy.EarlyQuintessence()
        p.DarkEnergy.set_params(n=3, f=scale, m=mass, theta_i=angle, use_zc=False)
    else:
        log_a = np.linspace(np.log(1e-8), 0.0, 6000)
        w = np.clip(u.dark_energy_equation_of_state(log_a)[0], -1.0 + 1e-9, 1.0)
        p.DarkEnergy = camb.dark_energy.DarkEnergyFluid()
        p.DarkEnergy.set_w_a_table(np.exp(log_a), w)
    p.set_for_lmax(model.l_max + MARGIN, lens_potential_accuracy=4, k_eta_fac=4)
    p.NonLinear = camb.model.NonLinear_lens
    p.NonLinearModel.set_params(halofit_version="takahashi")
    p.set_accuracy(AccuracyBoost=1.5, lSampleBoost=2)
    results = camb.get_results(p)
    spectra = results.get_cmb_power_spectra(CMB_unit="muK", spectra=("lensed_scalar", "lens_potential"))
    lensed, multipole = spectra["lensed_scalar"][: model.l_max + 1], np.arange(3001)
    potential = np.zeros(3001)
    potential[1:] = 2.0 * np.pi * spectra["lens_potential"][1:3001, 0] / (multipole[1:] * (multipole[1:] + 1.0)) ** 2
    found = residuals(model, x, lensed[:, 0], lensed[:, 3], lensed[:, 1], potential)
    return found, results.get_derived_params()


if __name__ == "__main__":
    record = {}
    for name, fit in read("joint").items():
        model = EARLY[fit["early"]]
        if not (model.field or model.axion) or fit["late"] != "LCDM":
            continue
        x = np.array(list(fit["parameters"].values()))
        x[3] = 1.0  # the lenses that the universe makes itself
        mine = compare(model, x)
        theirs, derived = reference(model, x)
        record[name] = {
            "chi2 here": float(mine["residuals"] @ mine["residuals"]), "chi2 CAMB": float(theirs @ theirs),
            "difference of the residuals": float(np.sum((mine["residuals"] - theirs) ** 2)),
            "sound horizon here": float(mine["numbers"][2]), "sound horizon CAMB": derived["rdrag"],
            "100 theta here": float(x[0]), "100 theta CAMB": derived["thetastar"],
        }  # fmt: skip
        print(name, {k: round(v, 5) for k, v in record[name].items()}, flush=True)
    write("check_camb", record)
