"""Which measurement pays for the distance ladder in the best universes that were fitted to all data?

For every early and late universe the rise of chi-square between the fits without and with the ladder is divided among the
measurements. The parts add up to the price of the table. The abundance of deuterium is given for all stored universes, also
for those that were not fitted to it. Reads results/joint.json, writes results/who_pays.json.

    python who_pays.py            # half a minute for each fit; continues where it stopped
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from common import RESULTS, ground, planck, read, write
from common import deuterium as measured_deuterium
from early import OTHER_RATES, RATE_ERROR, compare, deuterium_curve, field_share, universe
from joint import EARLY
from late import LATE, LateUniverse

SKY = ("Planck", "ACT", "SPT-3G")


def parts(fit: dict) -> dict:
    """chi-square of each measurement in one stored universe."""
    x, model = np.array(list(fit["parameters"].values())), EARLY[fit["early"]]
    state = compare(model, x)
    rest = state["residuals"] ** 2
    ends = np.cumsum([len(planck(True)), *(len(data) for data in ground())])
    out = dict(zip(SKY, (float(np.sum(p)) for p in np.split(rest, ends)[:3]), strict=True))
    out["lensing map"] = float(np.sum(rest[ends[-1] : rest.size - 1]))
    out["deuterium"] = float(rest[-1])
    centre, weight = model.priors
    out["calibrations and weak limits"] = float(np.sum((weight * (x - centre)) ** 2))
    late = LateUniverse(fit["late"], fit["ladder"], own_lensing=True)
    out.update(late.parts([*state["numbers"][:3], x[3]]))
    return out


def deuterium(fit: dict) -> dict:
    """Abundance that the baryons of a universe give, with two evaluations of the nuclear reaction rates."""
    least = 1e5 * float(np.exp(deuterium_curve()(fit["parameters"]["omega_b"])))
    most, seen, error = OTHER_RATES * least, *(1e5 * v for v in measured_deuterium())
    nearest = min(max(seen, least), most)
    return {
        "omega_b": fit["parameters"]["omega_b"], "predicted [1e-5]": [least, most],
        "off [sigma]": (seen - nearest) / np.hypot(error, RATE_ERROR * nearest),
    }  # fmt: skip


def field(fit: dict) -> dict:
    """Largest share of the scalar field in all energy, and where."""
    z = np.geomspace(300.0, 2e5, 2000)
    share = field_share(universe(EARLY[fit["early"]], np.array(list(fit["parameters"].values()))), z)
    return {"largest share": float(share.max()), "redshift": float(z[np.argmax(share)])}


if __name__ == "__main__":
    fits = read("joint")
    record = read("who_pays") if (RESULTS / "who_pays.json").exists() else {}
    record.pop("made with", None)
    record["deuterium"] = {name: deuterium(fit) for name, fit in fits.items()}
    chosen = [name for name, fit in fits.items() if fit["early"].endswith("all data")]
    for kind in ("chi2", "field"):
        record.setdefault(kind, {})
    for name in chosen:
        known = record["chi2"].get(name)
        if known is None or abs(known["total"] - fits[name]["chi2"]) > 0.02:
            found = parts(fits[name])
            record["chi2"][name] = {**found, "total": float(sum(found.values()))}
            print(
                name,
                {k: round(v, 2) for k, v in record["chi2"][name].items()},
                f"stored {fits[name]['chi2']:.2f}",
                flush=True,
            )
            if EARLY[fits[name]["early"]].with_a_field:
                record["field"][name] = field(fits[name])
                print("   field", record["field"][name], flush=True)
            write("who_pays", record)
    for early in EARLY:
        for late in LATE:
            pair = [record["chi2"].get(f"{early} | {late} | {ladder} ladder") for ladder in ("without", "with")]
            if all(pair):
                price = {k: round(pair[1][k] - pair[0][k], 1) for k in pair[0]}
                print(f"{early:28s} {late:18s}", price)
    write("who_pays", record)
