"""The Hubble constant from three telescopes that saw the oldest light: Planck, ACT and SPT-3G; about three minutes.

Planck measured the whole sky from space, the two others see finer detail from Chile and from the South Pole. The standard
model is fitted to Planck with ACT, and to all three, as the collaborations combine them: Planck counts only up to
multipole 1000 (temperature) and 600 (polarization), where the others take over. The method is that of
``planck_parameters.py``.

    python examples/three_telescopes.py        # downloads 32 MB at the first start
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from kozmos.archives.ground_cmb import load_act_dr6, load_spt3g_d1
from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cmb import Universe, cmb_spectra
from kozmos.cosmology.cmb_likelihood import bandpower_residuals, bandpowers, windowed_residuals

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
NAMES = ("H0", "omega_b", "omega_c", "optical depth", "ln(10^10 A_s)", "n_s")
# then the calibrations: Planck; ACT, its polarization; SPT, its polarization
START = np.array([67.5, 0.0224, 0.1195, 0.055, 3.04, 0.97, 1.0, 1.0, 1.0, 1.0, 1.0])
STEP = np.array([0.5, 2e-4, 1.5e-3, 5e-3, 0.01, 4e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3])
L_MAX = 3300
# published: [Louis2025] Eq. (39) with the low multipoles of Planck, [Camphuis2025] abstract with the lensing maps
PUBLISHED = {"Planck and ACT": "67.62 +- 0.50", "Planck, ACT and SPT-3G": "67.19 +- 0.38 (with lensing maps)"}


def large_scales(data):
    """Planck up to the multipoles at which ACT is better."""
    names = np.array(data.spectrum)
    keep = np.flatnonzero(data.last <= np.where(names == "TT", 1000, 600))
    root = np.linalg.inv(data.whitening)
    return bandpowers(tuple(names[keep].tolist()), data.first[keep], data.last[keep], data.value[keep],
                      (root @ root.T)[np.ix_(keep, keep)])  # fmt: skip


def main() -> None:
    begin = time.time()
    limits = dict.fromkeys(("TT", "TE", "EE"), (0.0, 3000.0))
    planck = large_scales(load_planck_lite(RAW / "planck_lite", low_multipoles=False))
    act = load_act_dr6(RAW / "act_dr6").select(**limits)
    spt = load_spt3g_d1(RAW / "spt3g_d1").select(**limits)

    def spectra(p, accuracy=1.0, transfer=None):
        universe = Universe(h=p[0] / 100.0, omega_b=p[1], omega_c=p[2], optical_depth=p[3])
        return cmb_spectra(transfer or universe, p[4], p[5], L_MAX, accuracy=accuracy)

    def residuals(p, sky, with_spt):
        parts = [bandpower_residuals(planck, sky.tt, sky.te, sky.ee, p[6]),
                 windowed_residuals(act, sky.tt, sky.te, sky.ee, p[7], p[8])]  # fmt: skip
        known = [(p[3] - 0.0544) / 0.0073, (p[6] - 1.0) / 0.0025, (p[7] - 1.0) / act.calibration_error]
        if with_spt:
            parts.append(windowed_residuals(spt, sky.tt, sky.te, sky.ee, p[9], p[10]))
            known.append((p[9] - 1.0) / spt.calibration_error)
        return np.concatenate([*parts, known])

    base = spectra(START, 0.5)
    skies = [spectra(START + STEP[i] * np.eye(11)[i], 0.5, base.transfer if i >= 4 else None) for i in range(6)]
    for name, with_spt in (("Planck and ACT", False), ("Planck, ACT and SPT-3G", True)):
        used = np.arange(11 if with_spt else 9)
        first = residuals(START, base, with_spt)
        moved = [residuals(START + STEP[i] * np.eye(11)[i], skies[i] if i < 6 else base, with_spt) for i in used]
        slope = (np.stack(moved, axis=1) - first[:, None]) / STEP[used]
        normal = slope.T @ slope
        p = START.copy()
        for _ in range(3):
            rest = residuals(p, spectra(p), with_spt)
            p[used] -= np.linalg.solve(normal, slope.T @ rest)
        rest = residuals(p, spectra(p), with_spt)
        error = np.sqrt(np.diag(np.linalg.inv(normal)))
        number = len(planck) + len(act) + (len(spt) if with_spt else 0)
        print(f"{name}: chi-square {rest @ rest:.1f} for {number} bandpowers, {time.time() - begin:.0f} seconds")
        for i, label in enumerate(NAMES):
            print(f"    {label:16s}{p[i]:12.5f} +- {error[i]:.5f}")
        print(f"    published H0    {PUBLISHED[name]}")


if __name__ == "__main__":
    main()
