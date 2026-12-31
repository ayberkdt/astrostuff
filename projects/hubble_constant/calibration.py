"""What the price of the ladder and the gain of a free ionization history are worth: simulated measurements.

For a model whose predictions are linear in its parameters, without bounds, the price of the ladder has the chi-square
distribution with one degree of freedom, and its root is a number of standard deviations. The gain from eleven new
parameters has that with eleven. A free ionization history has bounds, because every step of it must be positive, and weak limits
on what no datum sees, so neither is true for it. Here both are simulated.

Around a fit all residuals are taken as linear in the parameters, with the derivatives that the fit itself uses; the bounds
stay. Noise is drawn from the covariances of all data: spectra of Planck, ACT and SPT-3G, lensing map, deuterium, oscillations,
supernovae, Cepheids and the calibrations. For each draw the smallest chi-square is found four times, with the standard
history and with a free one, with the ladder and without. Three true universes:

* "standard": a cosmological constant, standard recombination, and Cepheids that are right;
* "another recombination": the ionization history of the best fit with the ladder, and Cepheids that are right;
* "a wrong ladder": as the first, but the Cepheids are off by as much as the measured ones seem to be.

The linear model is an approximation. ``worlds.py`` makes full fits to a few such data sets, with noise; the linear model is
given the same noise and has to foretell their results (``foretold``).

    python calibration.py            # ten minutes and two processors; results/calibration.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from common import RESULTS, read, write
from early import compare, embedded
from joint import EARLY, Slopes, _point, key
from late import ACCURACY, LateUniverse
from scipy.optimize import lsq_linear
from scipy.stats import chi2, norm

DRAWS = 20000
FREE, STANDARD = "any ionization, all data", "standard, all data"


@dataclass
class Linear:
    """Residuals ``matrix @ change + pull - noise`` around a true universe; the last column moves the zero point of the ladder."""

    matrix: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    pull: np.ndarray  # what the weak limits, which are not measured, say at the true point
    noisy: np.ndarray  # which rows are measurements
    steps: slice  # the ionization history
    truth: np.ndarray
    spectra: int  # so many of the first rows are the microwave background and the deuterium

    def compressed(self) -> Linear:
        """The same with fewer rows: what is orthogonal to every parameter adds the same to all fits and is left out."""
        first, rest = self.matrix[: self.spectra], self.matrix[self.spectra :]
        r = np.linalg.qr(first[:, :-1], mode="r")
        n = r.shape[0]
        return Linear(
            np.vstack([np.column_stack([r, np.zeros(n)]), rest]),
            self.lower,
            self.upper,
            np.concatenate([np.zeros(n), self.pull[self.spectra :]]),
            np.concatenate([np.ones(n, dtype=bool), self.noisy[self.spectra :]]),
            self.steps,
            self.truth,
            n,
        )

    def smallest(self, noise: np.ndarray, free_history: bool, ladder: bool) -> float:
        """The smallest chi-square for one draw of the noise."""
        use = np.ones(self.matrix.shape[1], dtype=bool)
        use[-1] = not ladder
        target = noise - self.pull
        if not free_history:
            use[self.steps] = False
            target = target + self.matrix[:, self.steps] @ self.truth[self.steps]  # back to the standard history
        matrix = self.matrix[:, use]
        size = np.linalg.norm(matrix, axis=0)
        lower, upper = self.lower[use] * size, self.upper[use] * size
        found = lsq_linear(matrix / size, target, (lower, upper), method="bvls", max_iter=500)
        return 2.0 * float(found.cost)


def _late_residuals(late: LateUniverse, q: np.ndarray) -> np.ndarray:
    """Differences of the acoustic oscillations and the supernovae in units of their errors, for a cosmological constant."""
    late(q)
    fit = late._at(q)
    setting = fit.setting()
    today = (late.last["hubble_constant"] / 100.0) ** 2 - float(setting.region.known_density(0.0)) / setting.unit
    expected = fit.predicted(setting, fit.point_of(setting, lambda t: np.full(np.shape(t), today)))
    return np.concatenate(
        [
            late.bao_root @ (expected.bao - fit.data.bao),
            late.sn_root @ (expected.supernovae - fit.data.supernovae),
            [-np.log(q[3]) / ACCURACY],
        ]
    )


def linear(x: np.ndarray, pool) -> Linear:
    """The model around the point ``x`` of the class with a free ionization history."""
    early = EARLY[FREE]
    slopes = Slopes(early, pool)
    slopes.compute(x, None)
    spectra = slopes.residuals
    late = LateUniverse("LCDM", True, own_lensing=True)
    numbers = np.append(compare(early, x, None, 0.5)["numbers"][:3], x[3])
    by_number = [
        (_late_residuals(late, numbers + d) - _late_residuals(late, numbers - d)) / (2.0 * d.sum())
        for d in 0.1 * np.diag(late.step)
    ]
    by = np.vstack([slopes.numbers, np.eye(x.size)[3]])
    later = np.stack(by_number, axis=1) @ by
    centre, weight = early.priors
    used = np.flatnonzero(weight)
    limits = np.diag(weight)[used]
    matrix = np.vstack([spectra, later, limits])
    zero_point = np.zeros(matrix.shape[0])
    first = spectra.shape[0] + late.bao_root.shape[0]
    zero_point[first : first + late.sn_root.shape[0]] = late.sn_root @ np.ones(late.sn_root.shape[1])
    part = early.ionization_part
    weak = np.isin(used, np.arange(part.start, part.stop))
    noisy = np.ones(matrix.shape[0], dtype=bool)
    noisy[-used.size :] = ~weak
    noisy[spectra.shape[0] + later.shape[0] - 1] = False  # the lenses are made by the history; this row is a condition
    pull = np.zeros(matrix.shape[0])
    pull[-used.size :] = np.where(weak, (weight * (x - centre))[used], 0.0)
    return Linear(
        np.column_stack([matrix, zero_point]),
        np.append(early.lower_bounds - x, -np.inf),
        np.append(early.upper_bounds - x, np.inf),
        pull,
        noisy,
        part,
        np.append(x, 0.0),
        spectra.shape[0],
    )


def foretold(model: Linear) -> dict[str, float]:
    """The four smallest chi-squares for the data of the world that is chosen by WORLD, whose truth is that of the model."""
    x = model.truth[:-1]
    state = compare(EARLY[FREE], x, None)
    late = LateUniverse("LCDM", True, own_lensing=True)
    measured = np.concatenate([state["residuals"], _late_residuals(late, np.append(state["numbers"][:3], x[3]))])
    noise = np.zeros(model.noisy.size)
    noise[: measured.size] = -measured
    return {
        key(name, "LCDM", ladder): model.smallest(noise, name == FREE, ladder)
        for name in (STANDARD, FREE)
        for ladder in (False, True)
    }


def simulate(model: Linear, offset_mag: float, seed: int, draws: int = DRAWS) -> dict[str, np.ndarray]:
    """Prices and gains for many draws; the Cepheids give magnitudes that are too large by ``offset_mag``."""
    rng = np.random.default_rng(seed)
    kinds = [(history, ladder) for history in (False, True) for ladder in (False, True)]
    model = model.compressed()
    out = np.empty((draws + 1, 4))
    for i in range(draws + 1):
        noise = np.where(model.noisy, rng.standard_normal(model.noisy.size), 0.0) * (
            i > 0
        )  # the first draw has no noise
        noise = noise + offset_mag * model.matrix[:, -1]
        out[i] = [model.smallest(noise, *kind) for kind in kinds]
    names = {kind: i for i, kind in enumerate(kinds)}
    price = {h: out[:, names[h, True]] - out[:, names[h, False]] for h in (False, True)}
    return {
        "price, standard": price[False],
        "price, any ionization": price[True],
        "gain without ladder": out[:, names[False, False]] - out[:, names[True, False]],
        "gain with ladder": out[:, names[False, True]] - out[:, names[True, True]],
    }


def share(values: np.ndarray, limit: float, above: bool = True) -> dict:
    """Share of the draws beyond a limit, with an interval of 95 % (Wilson)."""
    n = values.size
    k = int(np.sum(values >= limit) if above else np.sum(values <= limit))
    z, p = 1.959964, k / n
    middle, half = (
        (p + z * z / (2 * n)) / (1 + z * z / n),
        z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
    )
    return {"share": p, "interval": [max(middle - half, 0.0), middle + half], "count": k, "draws": n}


def main() -> None:
    fits = json.loads((RESULTS / "joint.json").read_text(encoding="utf-8"))
    chi = {name: fits[name]["chi2"] for name in fits}
    without, ladder = (lambda e: key(e, "LCDM", False)), (lambda e: key(e, "LCDM", True))
    seen = {
        "price, standard": chi[ladder(STANDARD)] - chi[without(STANDARD)],
        "price, any ionization": chi[ladder(FREE)] - chi[without(FREE)],
        "gain without ladder": chi[without(STANDARD)] - chi[without(FREE)],
        "gain with ladder": chi[ladder(STANDARD)] - chi[ladder(FREE)],
    }
    plain, _ = embedded(EARLY[FREE], EARLY[STANDARD], *_point(fits[without(STANDARD)]))
    other, _ = _point(fits[ladder(FREE)])
    plain[[3, *EARLY[FREE].calibrations]] = 1.0  # as in worlds.py
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        around_standard, around_other = linear(plain, pool), linear(other, pool)
    # the error of the Cepheids that gives the standard universe the measured price: they make the distances too short
    unit = simulate(around_standard, 1.0, 0, 0)["price, standard"][0]
    offset = -float(np.sqrt(seen["price, standard"] / unit))
    result = {"seen": seen, "error of the ladder that explains the price [mag]": offset, "worlds": {}}
    for name, model, wrong, seed in (
        ("standard", around_standard, 0.0, 1),
        ("another recombination", around_other, 0.0, 2),
        ("a wrong ladder", around_standard, offset, 3),
    ):
        drawn = simulate(model, wrong, seed)
        world = {"without noise": {what: float(v[0]) for what, v in drawn.items()}, "draws": DRAWS}
        for what, values in drawn.items():
            v = values[1:]
            world[what] = {
                "mean": float(np.mean(v)),
                "quantiles 0.16 0.5 0.84 0.95 0.99": np.quantile(v, [0.16, 0.5, 0.84, 0.95, 0.99]).tolist(),
                "as large as seen": share(v, seen[what]),
                "as small as seen": share(v, seen[what], above=False),
            }
        price = drawn["price, any ionization"][1:]
        world["price, any ionization"]["beyond"] = {
            f"{s} sigma": {**share(price, s * s), "of a normal distribution": float(2.0 * norm.sf(s))}
            for s in (1, 2, 3)
        }
        result["worlds"][name] = world
        print(name, json.dumps(world, indent=1))
    result["gain without ladder"] = by_noise(result)
    print(json.dumps(result["gain without ladder"], indent=1))
    write("calibration", result)
    result["full fits to noisy data"] = against_full_fits(around_standard)
    write("calibration", result)


def by_noise(result: dict) -> dict:
    """How often a free history gains as much as it does if recombination was the standard one.

    Without the ladder its error does not matter, so the draws of two worlds count.
    """
    rows = [
        result["worlds"][name]["gain without ladder"]["as large as seen"] for name in ("standard", "a wrong ladder")
    ]
    share, seen = sum(r["count"] for r in rows) / sum(r["draws"] for r in rows), result["seen"]["gain without ladder"]
    return {
        "seen": seen,
        "probability by chance": share,
        "standard deviations": float(norm.isf(share / 2.0)) if share > 0.0 else None,
        "probability for chi-square with 11 degrees": float(chi2.sf(seen, 11)),
    }


def against_full_fits(model: Linear) -> list[dict]:
    """Every noisy world of ``worlds.py`` with the truth of the model: chi-square of the full fits and of the linear model."""
    out = []
    for place in sorted((RESULTS / "worlds").glob("a wrong ladder, *")):
        if not (place / "joint.json").exists():
            continue
        done = subprocess.run(
            [sys.executable, "-c", "import calibration, pickle, sys, json; "
             "print(json.dumps(calibration.foretold(calibration.Linear(**pickle.load(sys.stdin.buffer)))))"],
            env={**os.environ, "WORLD": place.name}, input=pickle.dumps(vars(model)), stdout=subprocess.PIPE, check=True,
        )  # fmt: skip
        linear_model = json.loads(done.stdout)
        full = json.loads((place / "joint.json").read_text(encoding="utf-8"))
        out.append(
            {"world": place.name, "linear": linear_model, "full": {name: full[name]["chi2"] for name in linear_model}}
        )
        print(json.dumps(out[-1], indent=1))
    return out


if __name__ == "__main__":
    main()
    assert read("calibration")
