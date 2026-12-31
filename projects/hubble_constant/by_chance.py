"""How often does noise look like an early scalar field? Simulated measurements for the axion-like field.

The field has three numbers: how much of it there is, when it begins to move and how far from its minimum it starts. If it is
not there, the other two mean nothing, and noise is searched for the best moment and the best angle, but only for a positive
amount. So the gain in chi-square by noise alone does not have the chi-square distribution with three degrees of freedom; it is
the largest value of a random field over moments and angles ([GrossVitells2010]). Here that is simulated.

As long as the field has a small share of all energy, the predictions are linear in this share. For every moment and angle on
a grid the change of all residuals by a field with a share of five per cent is computed with the full program, 77 universes.
Between them the changes are interpolated. For one set of noise the best amount for every moment and angle is then an inner
product, after the parameters of the standard universe have been fitted too, and the largest gain is found by looking at all.

Three truths, as in ``worlds.py``: no field and a ladder that is right, no field and a ladder that is wrong, and the field of
the best fit with a ladder that is right. How far the linear model can be trusted is seen from what it says about the real data
and about the made-up data without noise, for which full fits exist.

    python by_chance.py            # forty minutes on two processors; results/by_chance.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from calibration import FREE, STANDARD, _late_residuals, linear, share
from common import RESULTS, ROOT, write
from early import EarlyUniverse, compare, embedded, field_share, universe
from joint import EARLY, _point, key
from late import LateUniverse
from scipy.interpolate import make_interp_spline
from scipy.stats import chi2, norm

FIELD = "an axion-like field, all data"
MASSES = np.arange(10.0, 15.01, 0.5)  # ln of the mass, which is the moment; the bounds of the class
ANGLES = np.array(
    [1.0, 1.6, 2.1, 2.5, 2.75, 2.95, 3.1]
)  # for smaller ones the potential is a power, and the angle is a mass
FINE_MASSES, FINE_ANGLES = np.linspace(10.0, 15.0, 51), np.linspace(1.0, 3.1, 43)
SHARE = 0.05  # the largest share of the field in all energy for which the changes are computed
DRAWS = 20000
NO_FIELD = 8.0  # ln of the energy of a field that does nothing
SHAPES = (
    ROOT / "data" / "interim" / "early_field_shapes.npz"
)  # most of the time goes into this; delete it to begin again
LOOKED_AT = np.expm1(np.linspace(np.log(200.0), np.log(3e5), 400))


def largest_share(early: EarlyUniverse, x: np.ndarray) -> float:
    """The largest share of the field in all energy at any time."""
    return float(np.max(field_share(universe(early, x), LOOKED_AT)))


def with_share(x: np.ndarray, ln_mass: float, angle: float, wanted: float) -> tuple[np.ndarray, float]:
    """The universe ``x`` with a field of this mass and angle, and its largest share, which is close to the wanted one."""
    early, there = EARLY[FIELD], x.copy()
    there[-3:] = 21.2 + 1.9 * (ln_mass - 12.4), ln_mass, angle
    for _ in range(8):
        now = largest_share(early, there)
        if abs(now / wanted - 1.0) < 0.05:
            return there, now
        there[-3] += np.log(wanted / (1.0 - wanted)) - np.log(now / (1.0 - now))
    raise RuntimeError(f"no field with a share of {wanted} at ln m = {ln_mass}, angle {angle}")


def everything(x: np.ndarray, late: LateUniverse) -> np.ndarray:
    """All residuals of a universe with a field and a cosmological constant, for calibrations that are kept."""
    state = compare(EARLY[FIELD], x)
    return np.concatenate([state["residuals"], _late_residuals(late, np.append(state["numbers"][:3], x[3]))])


def shape(task: tuple[np.ndarray, np.ndarray, float, float, float]) -> np.ndarray:
    """Change of all residuals by a field of a given mass and angle, for each unit of its largest share."""
    base, x, ln_mass, angle, wanted = task
    there, found = with_share(x, ln_mass, angle, wanted)
    return (everything(there, LateUniverse("LCDM", True, own_lensing=True)) - base) / found


def between(shapes: np.ndarray, masses: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The shapes at other moments and angles, by cubic splines; one row for each pair."""
    first = make_interp_spline(MASSES, shapes, k=3, axis=0)(masses)
    return make_interp_spline(ANGLES, first, k=3, axis=1)(angles).reshape(-1, shapes.shape[-1])


def all_shapes(start: np.ndarray, base: np.ndarray, pool) -> tuple[np.ndarray, list[np.ndarray]]:
    """The shapes on the grid, and four more to test them: shares of 2, 5 and 10 per cent, and a place between the nodes."""
    tasks = [(base, start, m, a, SHARE) for m in MASSES for a in ANGLES]
    tasks += [(base, start, 12.25, 2.8, s) for s in (0.02, 0.05, 0.10)] + [(base, start, 11.25, 2.3, SHARE)]
    wanted = np.array([[m, a, s] for *_, m, a, s in tasks])
    known = np.load(SHAPES) if SHAPES.exists() else None
    if known is not None and np.array_equal(known["start"], start) and np.array_equal(known["wanted"], wanted):
        rows = known["rows"]
    else:
        rows = []
        for row in pool.map(shape, tasks):
            rows.append(row)
            print(f"{len(rows)} of {len(tasks)} fields", flush=True)
        rows = np.array(rows)
        SHAPES.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SHAPES, start=start, wanted=wanted, rows=rows)
    return rows[:-4].reshape(MASSES.size, ANGLES.size, base.size), list(rows[-4:])


class Search:
    """The best field and the price of the ladder for any set of measurements, if all predictions are linear."""

    def __init__(self, standard: np.ndarray, zero_point: np.ndarray, shapes: np.ndarray) -> None:
        with_ladder, _ = np.linalg.qr(standard / np.linalg.norm(standard, axis=0))
        self.zero_point = zero_point
        rest = zero_point - with_ladder @ (with_ladder.T @ zero_point)
        self.ladder = rest / np.linalg.norm(rest)
        self.size = np.linalg.norm(rest)
        self.shapes = {}
        for ladder, known in ((True, with_ladder), (False, np.column_stack([with_ladder, self.ladder]))):
            free = shapes - (shapes @ known) @ known.T
            length = np.linalg.norm(free, axis=1)
            self.shapes[ladder] = free / length[:, None], length

    def __call__(self, measured: np.ndarray) -> dict[str, np.ndarray]:
        """Gains and prices; every row is a set of measurements minus what the best standard universe predicts, over errors."""
        gain, best = {}, {}
        for ladder, (unit, length) in self.shapes.items():
            along = np.maximum(measured @ unit.T, 0.0)
            place = np.argmax(along, axis=1)
            rows = np.arange(place.size)
            gain[ladder], best[ladder] = along[rows, place] ** 2, (place, along[rows, place] / length[place])
        price = (measured @ self.ladder) ** 2
        return {
            "price, standard": price,
            "price, field": price - gain[True] + gain[False],
            "gain without ladder": gain[False],
            "gain with ladder": gain[True],
            "place without ladder": best[False][0],
            "share without ladder": best[False][1],
            "place with ladder": best[True][0],
            "share with ladder": best[True][1],
        }


def _place(number: int) -> dict[str, float]:
    i, j = np.unravel_index(number, (FINE_MASSES.size, FINE_ANGLES.size))
    return {"ln mass": float(FINE_MASSES[i]), "angle": float(FINE_ANGLES[j])}


def _only(found: dict[str, np.ndarray]) -> dict:
    """The answer for one set of measurements, for the record."""
    out = {name: float(v[0]) for name, v in found.items() if not name.startswith("place")}
    return out | {name: _place(int(v[0])) for name, v in found.items() if name.startswith("place")}


def main() -> None:
    fits = json.loads((RESULTS / "joint.json").read_text(encoding="utf-8"))

    def chi(early: str, ladder: bool) -> float:
        return fits[key(early, "LCDM", ladder)]["chi2"]

    seen = {
        "price, standard": chi(STANDARD, True) - chi(STANDARD, False),
        "price, field": chi(FIELD, True) - chi(FIELD, False),
        "gain without ladder": chi(STANDARD, False) - chi(FIELD, False),
        "gain with ladder": chi(STANDARD, True) - chi(FIELD, True),
    }
    best = _point(fits[key(STANDARD, "LCDM", False)])
    plain, _ = embedded(EARLY[FREE], EARLY[STANDARD], *best)
    start, _ = embedded(EARLY[FIELD], EARLY[STANDARD], *best)
    start[-3] = NO_FIELD
    fitted = start.copy()
    calibrations = [3, *EARLY[FREE].calibrations]
    plain[calibrations] = start[calibrations] = 1.0  # as in worlds.py
    late = LateUniverse("LCDM", True, own_lensing=True)
    early = _point(fits[key(FIELD, "LCDM", True)])[0]
    early[calibrations] = 1.0
    base = everything(start, late)
    count = base.size
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        model = linear(plain, pool)
        shapes, (small, usual, large, away) = all_shapes(start, base, pool)
    # the limits on the calibrations are measurements too; the field does not change them
    standard = np.delete(model.matrix[:, :-1], model.steps, axis=1)
    keep = np.any(standard != 0.0, axis=1) | (np.arange(standard.shape[0]) < count)
    standard, zero_point, noisy = standard[keep], model.matrix[keep, -1], model.noisy[keep]

    def padded(row: np.ndarray) -> np.ndarray:
        return np.concatenate([row, np.zeros((*row.shape[:-1], standard.shape[0] - count))], axis=-1)

    search = Search(standard, zero_point, padded(between(shapes, FINE_MASSES, FINE_ANGLES)))

    def alike(row: np.ndarray, other: np.ndarray) -> float:
        """Cosine between two shapes after the standard parameters and the zero point have been fitted."""
        known, _ = np.linalg.qr(np.column_stack([standard, zero_point]) / np.linalg.norm(standard, axis=0).max())
        a, b = (padded(r) - known @ (known.T @ padded(r)) for r in (row, other))
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    checks = {
        "cosine of the shapes for shares of 2 and 5 per cent": alike(small, usual),
        "cosine of the shapes for shares of 5 and 10 per cent": alike(usual, large),
        "cosine of an interpolated and a computed shape": [
            alike(between(shapes, np.array([m]), np.array([a]))[0], row)
            for m, a, row in ((12.25, 2.8, usual), (11.25, 2.3, away))
        ],
    }
    print(json.dumps(checks, indent=1), flush=True)
    # the error of the Cepheids that gives the standard universe the measured price: they make the distances too short
    offset = -float(np.sqrt(seen["price, standard"])) / search.size
    truths = {
        "no field, a ladder that is right": np.zeros(standard.shape[0]),
        "no field, a wrong ladder": offset * zero_point,
        "an early field, a ladder that is right": padded(everything(early, late) - base),
    }
    real = padded(-everything(fitted, late))
    centre, weight = EARLY[FIELD].priors
    real[count:] = -(weight * (fitted - centre))[weight != 0.0]
    result = {
        "seen": seen,
        "error of the ladder that explains the price [mag]": offset,
        "pairs of mass and angle": FINE_MASSES.size * FINE_ANGLES.size,
        "checks": checks,
        "linear model": {"the real data": _only(search(real[None]))}
        | {name: _only(search(there[None])) for name, there in truths.items()},
        "worlds": {},
    }
    print(json.dumps(result["linear model"], indent=1), flush=True)
    rng, without_field = np.random.default_rng(11), []
    for name, there in truths.items():
        parts = []
        for _ in range(DRAWS // 1000):
            noise = np.where(noisy, rng.standard_normal((1000, noisy.size)), 0.0)
            found = search(there + noise)
            parts.append(np.stack([found[what] for what in seen], axis=1))
        drawn = dict(zip(seen, np.concatenate(parts).T, strict=True))
        if name.startswith("no field"):
            without_field.append(drawn["gain without ladder"])
        world = {
            what: {
                "mean": float(np.mean(v)),
                "quantiles 0.16 0.5 0.84 0.95 0.99": np.quantile(v, [0.16, 0.5, 0.84, 0.95, 0.99]).tolist(),
                "as large as seen": share(v, seen[what]),
                "as small as seen": share(v, seen[what], above=False),
            }
            for what, v in drawn.items()
        }
        world["price, field"]["beyond"] = {
            f"{s} sigma": {**share(drawn["price, field"], s * s), "of a normal distribution": float(2.0 * norm.sf(s))}
            for s in (1, 2, 3)
        }
        result["worlds"][name] = world
        print(name, json.dumps(world, indent=1), flush=True)
    worlds = result["worlds"]

    def worth(probability: float) -> dict:
        return {
            "probability": probability,
            "standard deviations": float(norm.isf(probability / 2.0)) if probability > 0.0 else None,
        }

    # without a field the gain does not depend on the ladder, so the draws of two worlds tell how often noise makes it
    by_noise = share(np.concatenate(without_field), seen["gain without ladder"])
    result["gain without ladder"] = {
        "seen": seen["gain without ladder"],
        **worth(by_noise["share"]),
        "draws": by_noise,
        "probability for chi-square with 3 degrees": float(chi2.sf(seen["gain without ladder"], 3)),
    }
    result["price of a ladder that is right, if there is a field"] = {
        "seen": seen["price, field"],
        **worth(worlds["an early field, a ladder that is right"]["price, field"]["as large as seen"]["share"]),
    }
    for name in ("gain without ladder", "price of a ladder that is right, if there is a field"):
        print(name, json.dumps(result[name], indent=1))
    write("by_chance", result)


if __name__ == "__main__":
    main()
