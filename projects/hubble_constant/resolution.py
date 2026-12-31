"""How much of the table is numerical error? Every stored universe once more with finer steps.

The spectra of the microwave background are computed again with an accuracy of 2 in place of 1: a four times smaller tolerance
for the perturbations and twice as many wavenumbers and times. The parameters stay, so the change of chi-square is, to first
order, the change of the minimum itself. The late universe gets the new distance, matter and sound horizon.

    python resolution.py                      # about two hours; continues where it stopped; results/resolution.json
    python resolution.py "all data | LCDM"    # only the universes whose name contains this
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys

import numpy as np
from common import RESULTS, read
from early import compare
from joint import EARLY, _point, key
from late import LATE, LateUniverse

FINE = 2.0


def total(fit: dict, accuracy: float) -> float:
    """Total chi-square of a stored universe with spectra of this accuracy."""
    early = EARLY[fit["early"]]
    x, powers = _point(fit)
    state = compare(early, x, powers, accuracy, each=early.spectrum)
    late = LateUniverse(fit["late"], fit["ladder"], own_lensing=early.own_lensing)
    q = np.append(state["numbers"][:3], x[3]) if early.own_lensing else state["numbers"][:3]
    centre, weight = early.priors
    return float(state["residuals"] @ state["residuals"] + np.sum((weight * (x - centre)) ** 2) + late(q))


def main() -> None:
    path = RESULTS / "resolution.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, fit in read("joint").items():
        if name in known or sys.argv[1:] and not any(piece in name for piece in sys.argv[1:]):
            continue
        known[name] = {"stored": fit["chi2"], "again": total(fit, 1.0), "finer": total(fit, FINE)}
        path.write_text(json.dumps(known, indent=1) + "\n", encoding="utf-8")
        row = known[name]
        print(
            f"{name:76s} again {row['again'] - row['stored']:+.3f}, finer {row['finer'] - row['again']:+.3f}",
            flush=True,
        )
    moved, prices = changes(known)
    print(f"{len(moved)} universes: chi-square moves by {np.min(moved):+.2f} to {np.max(moved):+.2f}, "
          f"the price of the ladder by at most {np.max(np.abs(prices)):.2f}")  # fmt: skip


def changes(known: dict) -> tuple[list[float], list[float]]:
    """How much the finer steps move the chi-squares and the prices of the ladder."""
    moved = {name: row["finer"] - row["again"] for name, row in known.items()}
    prices = []
    for early in EARLY:
        for late in LATE:
            pair = [moved.get(key(early, late, ladder)) for ladder in (False, True)]
            if None not in pair:
                prices.append(pair[1] - pair[0])
    return list(moved.values()), prices


if __name__ == "__main__":
    main()
