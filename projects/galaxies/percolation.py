"""When does a random field percolate? The answer of a finite box depends on what one calls percolation.

The regions {field >= nu sigma} of a Gaussian field with the spectrum k^n are islands for a high threshold nu and a
connected network for a low one. In an infinite box the change happens at one value of nu. In a finite, periodic box there
are several: a region can become as long as the box, wind around it in one direction, in two, or in all three.

Measured here for boxes of 25, 50 and 100 smoothing lengths, with the conditions of [Colombi2000]: cells connected through
faces, Gaussian smoothing exp(-k^2 l^2 / 2) with l = 2.56 cells, thresholds of dense and of empty regions averaged. That paper
defines the threshold for an infinite box and does not print what was used for a finite one.

Usage (about 40 minutes on one core, 2 GB of memory):
    python projects/galaxies/percolation.py [number of fields in the largest box]

Output: ``projects/galaxies/percolation.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

import kozmos
from kozmos.cosmology.random_field import gaussian_random_field
from kozmos.topology.cubical import component_lengths
from kozmos.topology.persistence import persistence_diagram

OUT = Path(__file__).resolve().parent / "percolation.json"
SMOOTHING = 2.56  # cells
DEFINITIONS = ("as long as the box", "winds in one direction", "winds in two directions", "winds in three directions")
# [Colombi2000] (arXiv:astro-ph/0011293 page 2): |delta_c / sigma|, 256^3 cells, l = 0.01 of the box, 10 fields
PUBLISHED = {-2: [1.6, 0.1], -1: [1.4, 0.1], 0: [1.3, 0.1]}


def thresholds(field: np.ndarray) -> list[float]:
    """The four thresholds, in units of the standard deviation, for the region {field >= threshold}."""
    values = field / field.std()
    winding = persistence_diagram(values, periodic=True, corners=False).winding_levels
    low, high = float(winding[0]), float(winding[0]) + 1.5
    while high - low > 0.002:
        middle = 0.5 * (low + high)
        if component_lengths(values >= middle, periodic=True, corners=False).max(initial=0.0) >= len(field):
            low = middle
        else:
            high = middle
    return [low, *map(float, winding)]


def main() -> None:
    start = time.time()
    largest = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    results: dict = {}
    for index in PUBLISHED:
        results[f"n = {index}"] = {"published": PUBLISHED[index]}
        for cells, fields in ((64, 8 * largest), (128, 4 * largest), (256, largest)):
            found = []
            for seed in range(fields):
                field = gaussian_random_field(
                    lambda k, i=index: k**i * np.exp(-((SMOOTHING * k) ** 2)),
                    cells,
                    float(cells),
                    rng=np.random.default_rng([1, seed]),
                )
                found.append(np.mean([thresholds(sign * field) for sign in (1.0, -1.0)], axis=0))
            values = np.array(found)
            results[f"n = {index}"][f"box of {cells / SMOOTHING:.0f} smoothing lengths"] = {
                "cells": cells,
                "fields": fields,
                **{
                    name: {
                        "mean": float(v.mean()),
                        "error": float(v.std(ddof=1) / np.sqrt(fields)) if fields > 1 else None,
                    }
                    for name, v in zip(DEFINITIONS, values.T, strict=True)
                },
            }
            row = "  ".join(f"{v.mean():.3f}+-{v.std(ddof=1) / np.sqrt(fields):.3f}" for v in values.T)
            print(f"n = {index}, {cells}^3 ({time.time() - start:.0f} s): {row}", flush=True)
    record = {
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "smoothing_length_cells": SMOOTHING,
        "thresholds in units of sigma": results,
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
