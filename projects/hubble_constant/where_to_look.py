"""Where a changed ionization history would show itself: the best rival of the standard early universe on smaller scales.

If the ladder is right and the ionization history is what has to go, the best such universe (``joint.py``) differs from
the best standard one in the damping tail and in the polarization, where Planck was too coarse. This script
computes both spectra up to l = 4000, lets the standard model adjust all of its seven parameters to the rival's
spectra, and says in how many standard deviations a survey would then still tell them apart.

The surveys are ideal: noise and beam as given, 40 per cent of the sky, foregrounds removed, temperature used up to
l = 3000 only, because the foregrounds win beyond. The survey from the ground has the noise and the sky that are the goal
of the Simons Observatory ([SimonsObservatory2019], abstract).

    python where_to_look.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import read, write
from early import MARGIN, EarlyUniverse, universe
from scipy.interpolate import CubicSpline

from kozmos.cmb import lens_spectra, lensing_potential, primordial_power, transfer_functions

TOP, TEMPERATURE_TOP, LOWEST = 4000, 3000, 30
RIVALS = ("any ionization | LCDM | with ladder", "any ionization | every -3 < w < 1 | with ladder")
STANDARD = "standard | LCDM | without ladder"
SKY = 0.4
# noise of the temperature [microkelvin arcmin]; that of the polarization is sqrt(2) larger; beam [arcmin]
SURVEYS = {
    "Planck": (33.0, 7.0),
    "the goal of the Simons Observatory": (6.0, 1.4),
    "limited by the sky alone": (0.0, 0.0),
}
OPTICAL_DEPTH = 0.0544
BANDS = np.arange(100, TEMPERATURE_TOP + 1, 100)  # bands of 100 multipoles for the figure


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
    return np.stack(lens_spectra(*plain, potential, TOP)[:3]) / x[4] ** 2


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
    out = {"multipoles": np.arange(LOWEST, TOP + 1, 10), "bands": BANDS}
    prior = np.zeros(x0.size)
    prior[4] = 1.0 / 0.0025**2
    for name, c in zip(known, found[1 + x0.size :], strict=True):
        difference = c - base
        entry = {}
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
                if label == "all":
                    shift = np.linalg.solve(normal, pull)  # of the parameters, for the highest multipole
                    rest = (difference - slope @ shift) / np.where(base == 0.0, 1.0, base)
                    entry[f"{survey} | rest"] = {"TT": rest[0, LOWEST::10], "EE": rest[2, LOWEST::10]}
                    alone = {
                        s: precision(base, noise, beam, top, (i,))[:, i, i] * base[i] ** 2
                        for s, i in (("TT", 0), ("EE", 2))
                    }
                    entry[f"{survey} | relative error of a band"] = {
                        s: [float(v) for v in np.add.reduceat(p[BANDS[0] : BANDS[-1]], BANDS[:-1] - BANDS[0]) ** -0.5]
                        for s, p in alone.items()
                    }
        out[name] = entry
        print(name)
        for key, values in entry.items():
            if key.split(" | ")[1] in ("all", "TT", "TE", "EE"):
                print("   ", key, {k: round(v, 1) for k, v in values.items()})
    write("where_to_look", out)


if __name__ == "__main__":
    main()
