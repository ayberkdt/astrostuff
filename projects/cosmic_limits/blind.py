"""A blind test: universes whose nature is sealed until the analysis is finished.

    python projects/cosmic_limits/blind.py make      draws the universes; writes the data, the sealed truths and their digest
    python projects/cosmic_limits/blind.py analyse   reads the data only and writes the verdicts
    python projects/cosmic_limits/blind.py open      checks the digest and compares

The rules were fixed before the first set was drawn:

* a phantom phase is claimed if chi2(best field) - chi2(best w0wa) >= 7.81, the 5 per cent point of a chi-square variable
  with three degrees of freedom, which bounds the false alarms for every field (see ``calibration.py``);
* evolution is claimed if chi2(LCDM) - chi2(best field) reaches the 95 per cent point found under LCDM;
* 95 per cent ranges of the mean w in three ranges of redshift are given twice: chi2 <= minimum + 3.84 in the class
  -3 <= w <= 1, and from the form w0 + wa z / (1 + z).

The errors are those of DESI DR2, the microwave background and DES-Dovekie. Two of the eight families break an assumption
of the analysis on purpose: a step in the supernova magnitudes, and a matter density that is not the one of the prior.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
from common import RESULTS, ModelFit, distance_fit, write

FAMILIES = (
    "constant density", "thawing field", "constant w above -1", "w0wa across -1", "drop of the density at low redshift",
    "oscillating w", "supernova magnitudes with a step", "matter density off by two standard deviations",
)  # fmt: skip
EACH = 6
RANGES = ((0.1, 0.51), (0.51, 0.934), (0.51, 2.33))
PHANTOM, EVOLUTION = 7.81, None  # the second one is read from calibration.json
DATA, TRUTH, SEAL = RESULTS / "blind_data.npz", RESULTS / "blind_truth.json", RESULTS / "blind_seal.json"


def _fit():
    return distance_fit("DES-Dovekie", highest_w=None, lowest_w=-3.0, extra_redshift=(0.1,))


def _dark(family: str, rng: np.random.Generator):
    """Density relative to today and its parameters."""
    if family == "thawing field":
        w0, p = rng.uniform(-0.95, -0.75), rng.uniform(1.0, 5.0)
        return lambda z: np.exp(3.0 * (1.0 + w0) / p * (1.0 - (1.0 + z) ** -p)), {"w0": w0, "p": p}
    if family == "constant w above -1":
        w = rng.uniform(-0.97, -0.92)
        return lambda z: (1.0 + z) ** (3.0 * (1.0 + w)), {"w": w}
    if family == "w0wa across -1":
        w0, wa = rng.uniform(-0.85, -0.70), rng.uniform(-1.1, -0.5)
        return lambda z: (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z)), {"w0": w0, "wa": wa}
    if family == "drop of the density at low redshift":
        size, where = rng.uniform(0.04, 0.12), rng.uniform(0.15, 0.45)
        return lambda z: 1.0 + size * 0.5 * (1.0 + np.tanh((z - where) / 0.03)), {"size": size, "redshift": where}
    if family == "oscillating w":
        size, waves = rng.uniform(0.1, 0.3), rng.uniform(1.0, 2.5)
        k = 2.0 * np.pi * waves
        return lambda z: np.exp(3.0 * size * (1.0 - np.cos(k * np.log1p(z))) / k), {
            "amplitude": size,
            "waves per e-fold": waves,
        }
    return lambda z: np.ones_like(z), {}


def make() -> None:
    fit = _fit()
    seed = int.from_bytes(os.urandom(8), "little")
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.repeat(np.arange(len(FAMILIES)), EACH))
    # a universe near the one that the real data prefer
    base = ModelFit(fit).best(0)[1]
    truths, columns = [], {"bao": [], "supernovae": [], "cmb": []}
    for index in order:
        family = FAMILIES[index]
        shape, parameters = _dark(family, rng)
        y = rng.normal(size=2) * 0.5 + base[:2]
        h = float(rng.uniform(0.665, 0.69))
        setting = fit.setting(y)
        today = h * h - float(setting.region.known[0]) / setting.unit
        point = fit.point_of(setting, lambda z, shape=shape, today=today: today * shape(z))
        expected = fit.predicted(setting, point, y)
        bao, sn, cmb = (np.array(v) for v in expected)
        if family == "supernova magnitudes with a step":
            parameters["step [mag]"] = float(rng.uniform(0.03, 0.06)) * float(rng.choice([-1.0, 1.0]))
            sn = sn + parameters["step [mag]"] * (fit.supernovae.redshift < 0.1)
        if family == "matter density off by two standard deviations":
            parameters["offset"] = 2.0 * float(rng.choice([-1.0, 1.0]))
            cmb[2] += parameters["offset"] * np.sqrt(fit.cmb[1][2, 2])
        noise = fit.noise(rng)
        for key, value, error in zip(columns, (bao, sn, cmb), noise, strict=True):
            columns[key].append(value + error)
        means = [
            float(np.log(shape(np.array(b)) / shape(np.array(a))) / 3.0 / np.log((1.0 + b) / (1.0 + a)) - 1.0)
            for a, b in RANGES
        ]
        z = np.linspace(0.0, 2.33, 2000)
        w = np.gradient(np.log(shape(z)), np.log1p(z)) / 3.0 - 1.0
        truths.append(
            {
                "family": family,
                "parameters": parameters,
                "h": h,
                "mean w": means,
                "phantom": bool(w.min() < -1.001),
                "evolving": bool(np.ptp(shape(z)) > 1e-6),
            }  # fmt: skip
        )
    RESULTS.mkdir(exist_ok=True)
    np.savez(DATA, **{k: np.array(v) for k, v in columns.items()})
    text = json.dumps({"seed": seed, "universes": truths}, indent=1)
    TRUTH.write_text(text, encoding="utf-8")
    SEAL.write_text(
        json.dumps({"sha256 of the truths": hashlib.sha256(text.encode()).hexdigest()}) + "\n", encoding="utf-8"
    )
    print(f"{len(truths)} universes sealed")


def analyse() -> None:
    fit = _fit()
    calibration = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
    evolution = calibration["tests"]["DES-Dovekie"]["LCDM"]["evolution: quantiles 50, 95, 99.73"][1]
    data = np.load(DATA)
    from atlas import covariance_of, slope_of_w0wa, span

    verdicts = []
    for i in range(len(data["cmb"])):
        trial = fit.with_data(type(fit.data)(data["bao"][i], data["supernovae"][i], data["cmb"][i]))
        model = ModelFit(trial)
        lcdm = model.best(0)[0]
        form, p = model.best(2)
        form = min(form, lcdm)
        field = trial.changed(lowest_w=-1.0).best().chi2
        best = trial.best()
        covariance = covariance_of(model, p, trial.data)[3:, 3:]
        ranges, forms = [], []
        for z1, z2 in RANGES:
            ranges.append(span(trial, trial.mean_w_between(z1, z2), best.chi2 + 3.84, best))
            v = slope_of_w0wa(z1, z2)
            mean, error = float(v @ p[3:]), float(np.sqrt(v @ covariance @ v))
            forms.append((mean - 1.96 * error, mean + 1.96 * error))
        verdicts.append(
            {
                "phantom statistic": field - form,
                "evolution statistic": lcdm - field,
                "phantom claimed": bool(field - form >= PHANTOM),
                "evolution claimed": bool(lcdm - field >= evolution),
                "w0wa": [float(p[3]), float(p[4])],
                "w0wa crosses -1": bool(p[3] > -1.0 > p[3] + p[4]),
                "ranges of the class": ranges,
                "ranges of the form": forms,
            }  # fmt: skip
        )
        print(i, {k: v for k, v in verdicts[-1].items() if "claimed" in k or "statistic" in k}, flush=True)
    write("blind_verdicts", {"thresholds": [PHANTOM, evolution], "verdicts": verdicts})


def closest_field(truth: dict) -> float:
    """Distance of a phantom universe from the closest scalar field, in standard deviations, without noise."""
    fit = _fit()
    q = truth["parameters"]
    if "waves per e-fold" in q:
        k, size = 2.0 * np.pi * q["waves per e-fold"], q["amplitude"]

        def shape(z):
            return np.exp(3.0 * size * (1.0 - np.cos(k * np.log1p(z))) / k)
    else:

        def shape(z):
            return (1.0 + z) ** (3.0 * (1.0 + q["w0"] + q["wa"])) * np.exp(-3.0 * q["wa"] * z / (1.0 + z))

    y = ModelFit(fit).best(0)[1][:2]
    setting = fit.setting(y)
    today = truth["h"] ** 2 - float(setting.region.known[0]) / setting.unit
    expected = fit.predicted(setting, fit.point_of(setting, lambda z: today * shape(z)), y)
    return float(np.sqrt(fit.with_data(expected).changed(lowest_w=-1.0).best().chi2))


def unseal() -> None:
    text = TRUTH.read_text(encoding="utf-8")
    seal = json.loads(SEAL.read_text(encoding="utf-8"))["sha256 of the truths"]
    if hashlib.sha256(text.encode()).hexdigest() != seal:
        raise SystemExit("the truths were changed after they had been sealed")
    truths = json.loads(text)["universes"]
    verdicts = json.loads((RESULTS / "blind_verdicts.json").read_text(encoding="utf-8"))["verdicts"]
    distances = [closest_field(t) if t["phantom"] else None for t in truths]
    summary: dict = {}
    for family in FAMILIES:
        rows = [(t, v) for t, v in zip(truths, verdicts, strict=True) if t["family"] == family]
        inside, inside_form = [], []
        for t, v in rows:
            for true, a, b in zip(t["mean w"], v["ranges of the class"], v["ranges of the form"], strict=True):
                inside.append(a[0] <= true <= a[1])
                inside_form.append(b[0] <= true <= b[1])
        summary[family] = {
            "universes": len(rows),
            "distance from the closest field": [
                d for t, d in zip(truths, distances, strict=True) if t["family"] == family and d is not None
            ],
            "really phantom": sum(t["phantom"] for t, _ in rows),
            "phantom claimed": sum(v["phantom claimed"] for _, v in rows),
            "w0wa fit crosses -1": sum(v["w0wa crosses -1"] for _, v in rows),
            "really evolving": sum(t["evolving"] for t, _ in rows),
            "evolution claimed": sum(v["evolution claimed"] for _, v in rows),
            "ranges of the class that contain the truth": [int(sum(inside)), len(inside)],
            "ranges of the form that contain the truth": [int(sum(inside_form)), len(inside_form)],
        }
        print(family, summary[family], flush=True)
    write("blind", {"summary": summary, "truths": truths})


if __name__ == "__main__":
    {"make": make, "analyse": analyse, "open": unseal}[sys.argv[1]]()
