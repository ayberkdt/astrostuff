"""What would the table show if the truth were known? The same programs on made-up data.

A closure test: the truth is one of the stored universes, every measurement is replaced by what it would give there, with the
errors of the real one, and ``joint.py`` fits the classes to that. Three truths:

``a wrong ladder``: the best universe with a cosmological constant and the standard early universe, without the ladder. The
Cepheids find the distances that the real ones find, which is an error of the ladder there.

``an early field``: the best universe with an axion-like field, with the ladder, and a ladder without error.

``another recombination``: the best universe with any ionization history, with the ladder, and a ladder without error.

The made-up data have no noise, so the smallest chi-square of a class is what it would be on average, but for one per free
number that the class has more, and a class that holds the truth has zero. Two questions are answered: do the programs find
what was put in, and which cells of the table tell the three worlds apart?

    python worlds.py               # makes the data, runs the fits (hours) and writes results/worlds.json
    python worlds.py noise 3       # three times "a wrong ladder" with noise, for calibration.py (an hour)
    WORLD="an early field" python joint.py "standard, all data" LCDM      # one fit
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import subprocess
import sys

import numpy as np
from common import (
    DEUTERIUM_ERROR,
    HERE,
    acoustic_oscillations,
    ground,
    lensing_map,
    planck,
    read,
    supernovae,
    write,
)
from early import RATE_ERROR, compare, deuterium_curve, embedded
from joint import EARLY, key
from late import LateUniverse

from kozmos.cosmology.cmb_likelihood import bandpower_residuals, lensing_residuals, windowed_residuals

FOLDER = HERE / "results" / "worlds"
WORLDS = {
    "a wrong ladder": ("standard, all data", False),
    "an early field": ("an axion-like field, all data", True),
    "another recombination": ("any ionization, all data", True),
}
CLASSES = ("standard, all data", "any ionization, all data", "an axion-like field, all data")
NO_FIELD = 10.0  # ln of the energy of an axion-like field that does nothing


def truth(name: str) -> tuple[str, np.ndarray]:
    """Early universe and parameters of the truth: a stored fit with perfect calibrations and lenses."""
    early, with_ladder = WORLDS[name]
    x = np.array(list(read("joint")[key(early, "LCDM", with_ladder)]["parameters"].values()))
    x[[3, *EARLY[early].calibrations]] = 1.0
    return early, x


def made_up(name: str, seed: int | None = None) -> dict:
    """Every measurement as it would be in this world, without noise or with that of one seed."""
    early, x = truth(name)
    model = EARLY[early]
    state = compare(model, x)
    tt, te, ee = (s[0] for s in state["sets"])
    rng = np.random.default_rng([20261231, 0 if seed is None else seed])

    def value(data, rest: np.ndarray) -> np.ndarray:
        noise = 0.0 if seed is None else rng.standard_normal(rest.size)
        return data.value - np.linalg.solve(data.whitening, rest - noise)

    act, spt = ground()
    out = {
        "Planck": value(planck(), bandpower_residuals(planck(), tt, te, ee)),
        "ACT": value(act, windowed_residuals(act, tt, te, ee)),
        "SPT-3G": value(spt, windowed_residuals(spt, tt, te, ee)),
        "lensing map": value(lensing_map(), lensing_residuals(lensing_map(), state["potential"])),
        "deuterium": float(np.exp(deuterium_curve()(x[1]))),
    }
    late = LateUniverse("LCDM", True)
    q = state["numbers"][:3]
    late(q)
    fit = late._at(q)
    setting = fit.setting()
    constant = (late.last["hubble_constant"] / 100.0) ** 2 - float(setting.region.known_density(0.0)) / setting.unit
    expected = fit.predicted(setting, fit.point_of(setting, lambda z: np.full(np.shape(z), constant)))
    sample = supernovae(True)
    magnitude = expected.supernovae
    if name == "a wrong ladder":
        weight = sample.precision.sum(axis=0)
        magnitude = magnitude + float(weight @ (sample.difference_mag - magnitude)) / float(weight.sum())
    out["DESI"], out["supernovae"] = expected.bao, magnitude
    if seed is not None:
        noise = fit.noise(rng)
        out["DESI"], out["supernovae"] = out["DESI"] + noise.bao, out["supernovae"] + noise.supernovae
        out["deuterium"] += float(rng.standard_normal() * np.hypot(DEUTERIUM_ERROR, RATE_ERROR * out["deuterium"]))
    assert acoustic_oscillations().ratio.shape == out["DESI"].shape
    out["truth"] = {
        "early": early, "parameters": x.tolist(), "hubble_constant": late.last["hubble_constant"], "sound horizon": q[2]
    }  # fmt: skip
    return out


def folder(name: str, seed: int | None = None):
    return FOLDER / (name if seed is None else f"{name}, {seed}")


def make(name: str, seed: int | None = None) -> None:
    """Write the data of one world."""
    place = folder(name, seed)
    place.mkdir(parents=True, exist_ok=True)

    def plain(value):
        return value.tolist() if isinstance(value, np.ndarray) else float(value)

    (place / "data.json").write_text(json.dumps(made_up(name, seed), indent=1, default=plain) + "\n", encoding="utf-8")


def holds(early: str, world: str) -> bool:
    """Whether the truth of a world is a member of a class."""
    return early == WORLDS[world][0] or world == "a wrong ladder"


def check(name: str) -> dict:
    """Run inside a world: chi-square of the truth, which must be the weak limits alone, for every class that holds it."""
    early, x = _made_up_truth()
    out = {}
    for other in CLASSES:
        if not holds(other, name):
            continue
        model = EARLY[other]
        there = x if other == early else embedded(model, EARLY[early], x, None)[0]
        if model.axion and other != early:
            there[-3] = NO_FIELD
        state = compare(model, there)
        late = LateUniverse("LCDM", False, own_lensing=True)
        q = np.append(state["numbers"][:3], there[3])
        out[other] = float(state["residuals"] @ state["residuals"]), float(late(q))
    return out


def _made_up_truth():
    from common import _made_up

    found = _made_up()["truth"]
    return found["early"], np.array(found["parameters"])


def main() -> None:
    for name in WORLDS:
        if not (folder(name) / "data.json").exists():
            make(name)
            print(f"{name}: data written", flush=True)
    for name in WORLDS:
        environment = {**os.environ, "WORLD": name}
        subprocess.run(
            [sys.executable, "-c", f"import worlds; print({name!r}, worlds.check({name!r}))"],
            env=environment,
            check=True,
        )
        first = dict.fromkeys(
            (CLASSES[0], WORLDS[name][0], *CLASSES)
        )  # the class that holds the truth before the others
        for early in first:
            subprocess.run([sys.executable, "joint.py", early, "LCDM"], env=environment, check=True)
            summary()


def noisy(count: int) -> None:
    """The world with a wrong ladder again, with noise, for the two classes that ``calibration.py`` takes as linear."""
    for seed in range(1, count + 1):
        place = folder("a wrong ladder", seed)
        if not (place / "data.json").exists():
            make("a wrong ladder", seed)
        for early in CLASSES[:2]:
            environment = {**os.environ, "WORLD": place.name}
            subprocess.run([sys.executable, "joint.py", early, "LCDM"], env=environment, check=True)


def summary() -> dict:
    """The table of every world next to that of the real data, as far as it has been computed."""
    out = {}
    for name in ("the real data", *WORLDS):
        path = FOLDER / name / "joint.json" if name in WORLDS else HERE / "results" / "joint.json"
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        out[name] = {}
        for early in CLASSES:
            pair = [known.get(key(early, "LCDM", ladder)) for ladder in (False, True)]
            if not all(pair):
                continue
            free = known[key(CLASSES[0], "LCDM", False)]["chi2"]
            out[name][early] = {
                "gain without the ladder": free - pair[0]["chi2"],
                "price of the ladder": pair[1]["chi2"] - pair[0]["chi2"],
                "hubble constant": [p["history"]["hubble_constant"] for p in pair],
                "sound horizon": [p["sound horizon"] for p in pair],
                "holds the truth": name in WORLDS and holds(early, name),
            }
            row = out[name][early]
            print(
                f"{name:24s} {early:32s} gain {row['gain without the ladder']:7.2f}  price {row['price of the ladder']:7.2f}"
            )
    out["truth"] = {
        name: json.loads((FOLDER / name / "data.json").read_text(encoding="utf-8"))["truth"]
        for name in WORLDS
        if (FOLDER / name / "data.json").exists()
    }
    write("worlds", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["noise"]:
        noisy(int(sys.argv[2]))
    else:
        main()
