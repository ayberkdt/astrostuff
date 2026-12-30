"""From the measured spectra of the microwave background to the parameters of the universe, in about a minute.

Fits the standard model to the 613 bandpowers of Planck 2018 with the spectra of ``kozmos.cmb`` and compares the result with
the table of the collaboration. No compiler, no chain: the errors are Gaussian and the model is nearly linear within them,
so a few steps of Gauss and Newton find the best parameters, and the matrix of the last step gives their errors.

    python examples/planck_parameters.py

To test another idea, change ``universe`` (any dark energy, any ionization history, other neutrinos) or pass another
primordial spectrum to ``cmb_spectra``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cmb import Universe, cmb_spectra
from kozmos.cosmology.cmb_likelihood import bandpower_residuals

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("H0", "omega_b", "omega_c", "optical depth", "ln(10^10 A_s)", "n_s", "calibration")
START = np.array([68.0, 0.0222, 0.119, 0.055, 3.04, 0.97, 1.0])
STEP = np.array([0.5, 2e-4, 1.5e-3, 5e-3, 0.01, 4e-3, 2e-3])
# the large-scale polarization, which is not among the bandpowers, measures the optical depth; the calibration is known
PRIOR = {3: (0.0544, 0.0073), 6: (1.0, 0.0025)}
# [Planck2020] Table 2, column TT,TE,EE+lowE
PUBLISHED = {"H0": (67.27, 0.60), "omega_b": (0.02236, 0.00015), "omega_c": (0.1202, 0.0014), "optical depth": (0.0544, 0.0076),
             "ln(10^10 A_s)": (3.045, 0.016), "n_s": (0.9649, 0.0044)}  # fmt: skip


def universe(p: np.ndarray) -> Universe:
    return Universe(h=p[0] / 100.0, omega_b=p[1], omega_c=p[2], optical_depth=p[3])


def main() -> None:
    begin = time.time()
    planck = load_planck_lite(ROOT / "data" / "raw" / "planck_lite", low_multipoles=False)

    def residuals(p: np.ndarray, accuracy: float = 1.0, transfer=None):
        sky = cmb_spectra(transfer or universe(p), p[4], p[5], 2510, accuracy=accuracy)
        rest = bandpower_residuals(planck, sky.tt, sky.te, sky.ee, calibration=p[6])
        return np.concatenate([rest, [(p[i] - centre) / error for i, (centre, error) in PRIOR.items()]]), sky.transfer

    # derivatives once, with coarser grids; amplitude, tilt and calibration do not need new transfer functions
    base, transfer = residuals(START, 0.5)
    moved = [START + STEP * unit for unit in np.eye(START.size)]
    slope = (
        np.stack([residuals(q, 0.5, transfer if i >= 4 else None)[0] - base for i, q in enumerate(moved)], axis=1)
        / STEP
    )
    normal = slope.T @ slope
    p = START
    for _ in range(3):
        rest, _ = residuals(p)
        p = p - np.linalg.solve(normal, slope.T @ rest)
    rest, _ = residuals(p)
    error = np.sqrt(np.diag(np.linalg.inv(normal)))

    print(f"chi-square {rest @ rest:.1f} for {len(planck)} bandpowers, {time.time() - begin:.0f} seconds")
    print(f"{'':16s}{'this script':>24s}{'Planck collaboration':>26s}")
    for name, value, sigma in zip(NAMES, p, error, strict=True):
        known = PUBLISHED.get(name)
        print(f"{name:16s}{value:14.5f} +- {sigma:.5f}" + (f"{known[0]:15.5f} +- {known[1]:.5f}" if known else ""))
    best = universe(p)
    print(f"age {best.age_gyr():.2f} billion years, sound horizon {best.sound_horizon(best.drag_redshift):.1f} Mpc")


if __name__ == "__main__":
    main()
