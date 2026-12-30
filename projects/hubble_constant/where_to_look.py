"""Where a changed ionization history shows itself: the best rival of the standard early universe on smaller scales.

If the ladder is right and the ionization history is what has to go, the best such universe (``joint.py``) fits Planck as
well as the best standard one. The two differ in the damping tail and in the polarization, where Planck was too coarse.
This script computes both up to l = 4000 and answers two questions.

Now: how well do the universes that were fitted to Planck describe the spectra of ACT DR6 and SPT-3G D1, which were not used
for them? Only the calibrations of the telescopes are adjusted.

Later: if the standard model may adjust all of its parameters to the rival, how many standard deviations are left for an
ideal survey? Noise and beam as given, 40 per cent of the sky, foregrounds removed, temperature up to l = 3000 only,
because the foregrounds win beyond. One of the surveys has the noise and the sky that are the goal of the Simons Observatory
([SimonsObservatory2019], abstract).

    python where_to_look.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import ground, planck, read, write
from early import MARGIN, EarlyUniverse, residuals, universe
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from kozmos.cmb import lens_spectra, lensing_potential, primordial_power, transfer_functions

TOP, TEMPERATURE_TOP, LOWEST = 4000, 3000, 30
STANDARD = "standard | LCDM | without ladder"
RIVALS = (
    "any ionization | LCDM | with ladder",
    "any ionization | every |w| <= 1 | with ladder",
    "any ionization | every -3 < w < 1 | with ladder",
    "any ionization | LCDM | without ladder",
)
SKY = 0.4
# noise of the temperature [microkelvin arcmin]; that of the polarization is sqrt(2) larger; beam [arcmin]
SURVEYS = {
    "Planck": (33.0, 7.0),
    "the goal of the Simons Observatory": (6.0, 1.4),
    "limited by the sky alone": (0.0, 0.0),
}
OPTICAL_DEPTH = 0.0544
BANDS = np.arange(400, TEMPERATURE_TOP + 1, 100)  # bands of 100 multipoles for the figure


def spectra(task) -> np.ndarray:
    """Lensed C_l of TT, TE and EE up to TOP."""
    early, x = task
    transfer = transfer_functions(universe(early, x), TOP + MARGIN)

    def law(k):
        return primordial_power(k, x[5] + 2.0 * OPTICAL_DEPTH, x[6])

    weight = 4.0 * np.pi * transfer.weights / transfer.wavenumbers * law(transfer.wavenumbers) * (2.7255e6) ** 2
    grid, ell = transfer.multipoles, np.arange(TOP + MARGIN + 1)
    plain = []
    for a, b in (("temperature",) * 2, ("temperature", "polarization"), ("polarization",) * 2):
        c = np.zeros(ell.size)
        curve = CubicSpline(grid, ((getattr(transfer, a) * getattr(transfer, b)) @ weight) * grid * (grid + 1.0))
        c[2:] = curve(ell[2:]) / (ell[2:] * (ell[2:] + 1.0))
        plain.append(c)
    potential = x[3] * lensing_potential(transfer, law, TOP + 1000)
    return np.stack(lens_spectra(*plain, potential, TOP)[:3])


def d_l(c: np.ndarray) -> np.ndarray:
    ell = np.arange(TOP + 1)
    return c * ell * (ell + 1.0) / (2.0 * np.pi)


def seen_from_the_ground(c: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Chi-square of Planck at large scales, ACT and SPT-3G for given spectra, and the calibrations that are best for it."""
    early = EarlyUniverse(ground=True)
    x, which = early.start, list(early.calibrations)
    centre, weight = early.priors

    def differences(values: np.ndarray) -> np.ndarray:
        there = x.copy()
        there[which] = values
        return np.concatenate([residuals(early, there, *d_l(c), None), (weight * (there - centre))[which]])

    best = least_squares(differences, x[which])
    ends = np.cumsum([0, len(planck(True)), *(len(data) for data in ground())])
    parts = [float(np.sum(best.fun[i:j] ** 2)) for i, j in zip(ends[:-1], ends[1:], strict=True)]
    return dict(zip(("Planck, large scales", "ACT", "SPT", "total"), (*parts, 2.0 * best.cost), strict=True)), best.x


def bands_now(standard, rival) -> dict[str, dict[str, np.ndarray]]:
    """ACT and SPT-3G in bands of 100 multipoles: data and rival minus the standard universe, and the error [microkelvin^2].

    ``standard`` and ``rival`` are pairs of spectra C_l and calibrations; the comparison is made in the units of the data.
    """
    out = {}
    for power, spectrum in enumerate(("TT", "TE", "EE")):
        total = np.zeros((4, BANDS.size - 1))
        for i, data in enumerate(ground()):
            chosen = np.array(data.spectrum) == spectrum
            window = data.window[chosen][:, : TOP + 1]
            models = []
            for c, calibration in (standard, rival):
                a, p = calibration[1 + 2 * i : 3 + 2 * i]
                models.append(window @ d_l(c)[power][: window.shape[1]] / (a**2 * p**power))
            weight = 1.0 / np.diag(data.covariance)[chosen]
            where = np.searchsorted(BANDS, data.multipole[chosen], side="right") - 1
            for row, values in enumerate((np.ones(weight.size), data.multipole[chosen], data.value[chosen] - models[0],
                                          models[1] - models[0])):  # fmt: skip
                np.add.at(total[row], where, weight * values)
        full = total[0] > 0.0
        norm, multipole, measured, expected = total[:, full]
        out[spectrum] = {
            "multipole": multipole / norm, "data": measured / norm, "rival": expected / norm, "error": norm**-0.5
        }  # fmt: skip
    return out


def precision(spectrum: np.ndarray, noise: float, beam: float, top: int, use: tuple[int, ...]) -> np.ndarray:
    """Inverse covariance of the chosen spectra at every multipole (l, i, j)."""
    ell = np.arange(TOP + 1)
    width = np.radians(beam / 60.0) / np.sqrt(8.0 * np.log(2.0))
    with np.errstate(over="ignore"):
        floor = np.radians(noise / 60.0) ** 2 * np.exp(np.minimum(ell * (ell + 1.0) * width**2, 200.0))
    tt, te, ee = spectrum[0] + floor, spectrum[1], spectrum[2] + 2.0 * floor
    out = np.zeros((TOP + 1, 3, 3))
    modes = SKY * (2.0 * ell + 1.0)
    full = np.array([[2 * tt**2, 2 * tt * te, 2 * te**2], [2 * tt * te, tt * ee + te**2, 2 * te * ee],
                     [2 * te**2, 2 * te * ee, 2 * ee**2]]).transpose(2, 0, 1) / modes[:, None, None]  # fmt: skip
    for i in range(LOWEST, top + 1):
        keep = [k for k in use if k == 2 or i <= TEMPERATURE_TOP]
        if keep:
            out[np.ix_([i], keep, keep)] = np.linalg.inv(full[i][np.ix_(keep, keep)])
    return out


def main() -> None:
    record = read("joint")
    model, rival = EarlyUniverse(), EarlyUniverse(ionization=True)
    x0 = np.array(list(record[STANDARD]["parameters"].values()))
    known = [name for name in RIVALS if name in record]
    tasks = [(model, x0)] + [(model, x0 + model.steps * unit) for unit in np.eye(x0.size)]
    tasks += [(rival, np.array(list(record[name]["parameters"].values()))) for name in known]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        found = list(pool.map(spectra, tasks))
    base = found[0]
    slope = np.stack([(c - base) / s for c, s in zip(found[1 : 1 + x0.size], model.steps, strict=True)], axis=-1)
    slope[..., 4] = -2.0 * base / x0[4] ** 3  # of the calibration
    prior = np.zeros(x0.size)
    prior[4] = 1.0 / 0.0025**2
    now, calibration = seen_from_the_ground(base)
    out = {"fitted to Planck, seen by ACT and SPT": {STANDARD: now}}
    for name, c in zip(known, found[1 + x0.size :], strict=True):
        out["fitted to Planck, seen by ACT and SPT"][name], other = seen_from_the_ground(c)
        difference = c - base
        entry = {"bands of ACT and SPT": bands_now((base, calibration), (c, other))}
        for survey, (noise, beam) in SURVEYS.items():
            for label, use in (("all", (0, 1, 2)), ("TT", (0,)), ("TE", (1,)), ("EE", (2,))):
                values = {}
                for top in (2000, 2500, 3000, 4000):
                    weight = precision(base, noise, beam, top, use)
                    weighted = np.einsum("lij,jl->il", weight, difference)
                    normal = np.einsum("ilp,lij,jlq->pq", slope, weight, slope) + np.diag(prior)
                    pull = np.einsum("ilp,il->p", slope, weighted)
                    whole = float(np.sum(difference * weighted))
                    values[top] = max(whole - float(pull @ np.linalg.solve(normal, pull)), 0.0) ** 0.5
                entry[f"{survey} | {label}"] = values
        out[name] = entry
        print(name)
        for key, values in entry.items():
            if " | " in key:
                print("   ", key, {k: round(v, 1) for k, v in values.items()})
    for name, parts in out["fitted to Planck, seen by ACT and SPT"].items():
        print(f"{name:48s}", {k: round(v, 1) for k, v in parts.items()})
    write("where_to_look", out)


if __name__ == "__main__":
    main()
