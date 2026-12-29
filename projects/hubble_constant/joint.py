"""Joint fits: every early universe with every late universe, without and with the distance ladder.

For each pair the smallest chi-square of Planck (613 bandpowers), or of Planck, ACT and SPT-3G, with DESI DR2 and
Pantheon+ is found, once with the luminosity of the supernovae from the Cepheids and once with an unknown luminosity.
The difference of the two is the price of the ladder: the square root is the tension in standard deviations, because
one number has been added.

The minimization is a Gauss-Newton iteration for Planck with bounds (positive primordial spectrum, monotone ionization)
and a quadratic model of the late universe, from exact derivatives, that is renewed at every step; the reported numbers
are values of the full chi-square, not of the model.

    python joint.py                      # all pairs, about half a day on two processors; continues where it stopped
    python joint.py standard LCDM        # one early and one late universe
    AGAIN=1 python joint.py              # go on from the stored fits; better ones replace them
    WORKERS=1 python joint.py "any ionization" & WORKERS=1 python joint.py "any spectrum"   # the best use of two

The two assumptions about the early universe are dropped one at a time.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from common import RESULTS
from early import EarlyUniverse, clock, compare, embedded, moved
from late import LATE, LateUniverse
from scipy.optimize import lsq_linear

EARLY = {
    "standard": EarlyUniverse(),
    "any spectrum": EarlyUniverse(spectrum=True),
    "any ionization": EarlyUniverse(ionization=True),
    "standard, with ACT and SPT": EarlyUniverse(ground=True),
    "any ionization, with ACT and SPT": EarlyUniverse(ionization=True, ground=True),
    "standard, own lensing": EarlyUniverse(own_lensing=True),
    "any ionization, own lensing": EarlyUniverse(ionization=True, own_lensing=True),
}
# the same class with fewer data or with a free strength of the lensing: its solution is a starting point
SMALLER = {
    "any ionization, with ACT and SPT": "any ionization",
    "standard, own lensing": "standard",
    "any ionization, own lensing": "any ionization",
}
COARSE = 0.5  # accuracy of the spectra from which derivatives are taken
SEARCHED_BACK = "searched again from the fit with ladder"  # mark of a fit without the ladder


@lru_cache(maxsize=2)
def _late(name: str, calibrated: bool, own_lensing: bool) -> LateUniverse:
    return LateUniverse(name, calibrated, own_lensing=own_lensing)


def _work(task):
    """One evaluation in a worker: spectra or late universe."""
    kind, *rest = task
    if kind == "slope":
        *which, q = rest
        return _late(*which).slope(q)
    if kind == "moved":
        return moved(*rest)
    out = compare(*rest)
    del out["transfer"], out["sets"]
    return out


class Joint:
    """One early and one late universe, with or without the ladder."""

    def __init__(self, early: str, late: str, calibrated: bool, pool) -> None:
        self.early_name, self.late_name, self.calibrated, self.pool = early, late, calibrated, pool
        self.early = EARLY[early]
        self.late = LateUniverse(late, calibrated, own_lensing=self.early.own_lensing)
        self.centre, self.weight = self.early.priors

    def seen(self, x, state) -> np.ndarray:
        """What the late universe sees: distance, matter and sound horizon, and the lensing if it has to supply it."""
        return np.append(state["numbers"][:3], x[3]) if self.early.own_lensing else state["numbers"][:3]

    def total(self, x, state) -> tuple[float, float, float, float]:
        """Total chi-square and its parts: Planck, late universe, weak limits."""
        planck = float(state["residuals"] @ state["residuals"])
        prior = float(np.sum((self.weight * (x - self.centre)) ** 2))
        late = self.late(self.seen(x, state))
        return planck + prior + late, planck, late, prior

    def solve(self, x: np.ndarray, powers, rounds: int = 14, tolerance: float = 0.03, log=print) -> dict:
        early, begin = self.early, time.time()
        each = early.spectrum
        state = compare(early, x, powers, 1.0, each)
        total = self.total(x, state)
        damping, calm, small = 1e-3, 0, 0
        for number in range(rounds):
            heavy = [i for i in range(x.size) if i not in early.light]
            tasks = [("moved", early, x, powers, COARSE, early.light)]
            tasks += [("early", early, x + early.steps * np.eye(x.size)[i], powers, COARSE) for i in heavy]
            q, which = self.seen(x, state), (self.late_name, self.calibrated, early.own_lensing)
            tasks += [("slope", *which, q + d) for d in (np.zeros(q.size), *np.diag(self.late.step))]
            first, *done = self.pool.map(_work, tasks)
            base = first[0]
            there = dict(zip((*early.light, *heavy), (*first[1:], *done[: len(heavy)]), strict=True))
            slopes = done[len(heavy) :]
            rows = [there[i]["residuals"] - base["residuals"] for i in range(x.size)]
            slope = np.stack(rows, axis=1) / early.steps
            by = np.stack([(there[i]["numbers"] - base["numbers"])[:3] for i in range(x.size)], axis=1) / early.steps
            if early.own_lensing:
                by = np.vstack([by, np.eye(x.size)[3]])
            if not np.all(np.isfinite(slopes)):
                raise RuntimeError("the late universe has no history here; start elsewhere")
            gradient, hessian = self.late.quadratic(slopes)
            root = np.linalg.cholesky(0.5 * hessian).T
            blocks = [slope, np.diag(self.weight), root @ by]
            wanted = [-state["residuals"], -self.weight * (x - self.centre), -0.5 * np.linalg.solve(root.T, gradient)]
            matrix, target = np.vstack(blocks), np.concatenate(wanted)
            lower = early.lower_bounds - x
            if each:
                matrix = np.hstack([matrix, np.vstack([state["matrix"], np.zeros((x.size + q.size, powers.size))])])
                lower = np.concatenate([lower, -powers])
            size = np.linalg.norm(matrix, axis=0)
            size[size == 0.0] = 1.0
            triangle = np.linalg.qr(np.column_stack([matrix / size, target]), mode="r")
            accepted = False
            for _ in range(7):
                held = np.diag(np.where(np.arange(size.size) < x.size, damping**0.5, 1e-5))
                left = np.vstack([triangle[:, :-1], held])
                right = np.concatenate([triangle[:, -1], np.zeros(size.size)])
                found = lsq_linear(left, right, (lower * size, np.inf), method="bvls", max_iter=2000)
                step = found.x / size
                new_x = x + step[: x.size]
                new_p = np.maximum(powers + step[x.size :], 0.0) if each else None
                try:
                    new_state = compare(early, new_x, new_p, 1.0, each)
                    new_total = self.total(new_x, new_state)
                except ValueError as problem:
                    log(f"      a step was refused: {problem}", flush=True)
                    new_total = (np.inf,)
                if new_total[0] < total[0] + 1e-3:
                    accepted = True
                    break
                damping = max(8.0 * damping, 1e-3)
            if not accepted:
                small += 1
                log(f"   {number}: no better point found", flush=True)
                break
            gain = total[0] - new_total[0]
            x, powers, state, total = new_x, new_p, new_state, new_total
            damping = max(damping / 5.0, 1e-6)
            log(
                f"   {number}: {total[0]:.3f} (Planck {total[1]:.3f}, late {total[2]:.3f}, limits {total[3]:.3f}), "
                f"r_d {state['numbers'][2]:.2f}, z* {state['numbers'][3]:.1f}, damping {damping:.0e}, "
                f"{time.time() - begin:.0f} s", flush=True,
            )  # fmt: skip
            calm = calm + 1 if gain < tolerance else 0
            if calm == 2 or (calm == 1 and gain < 0.2 * tolerance):
                break
        self.late(self.seen(x, state))
        out = {
            "early": self.early_name, "late": self.late_name, "ladder": self.calibrated,
            "supernovae": self.late.fit.supernovae.count,
            "chi2": total[0], "chi2 Planck": total[1], "chi2 late": total[2], "weak limits": total[3],
            "last gain": gain if accepted else None, "rounds": number + 1, "seconds": time.time() - begin,
            "parameters": dict(zip(early.names, x.tolist(), strict=True)),
            "sound horizon": state["numbers"][2], "z decoupling": state["numbers"][3], "z drag": state["numbers"][4],
            "ln distance": state["numbers"][0], "history": self.late.last,
        }  # fmt: skip
        if early.ionization:
            out["clock"] = clock(x[-11:]).tolist()
        if each:
            out["primordial"] = powers.tolist()
        return out


def key(early: str, late: str, calibrated: bool) -> str:
    return f"{early} | {late} | {'with ladder' if calibrated else 'without ladder'}"


@contextmanager
def alone():
    """Only one process at a time changes the file of results, so that several can run."""
    RESULTS.mkdir(exist_ok=True)
    lock = RESULTS / "joint.lock"
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            time.sleep(0.5)
    try:
        yield
    finally:
        lock.unlink()


def store(result: dict) -> None:
    """Add one fit to the stored ones; a better fit of the same problem replaces a worse one."""
    with alone():
        _store(result)


def _store(result: dict) -> None:
    path = RESULTS / "joint.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    name = key(result["early"], result["late"], result["ladder"])
    if name in known and known[name]["chi2"] <= result["chi2"] + 1e-3:
        if SEARCHED_BACK not in result or SEARCHED_BACK in known[name]:
            return
    known[name] = result
    text = json.dumps(known, indent=1, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v))
    path.write_text(text + "\n", encoding="utf-8")


def _point(result: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Parameters and primordial spectrum of a stored fit."""
    powers = np.array(result["primordial"]) if "primordial" in result else None
    return np.array(list(result["parameters"].values())), powers


def run(early: str, late: str, pool) -> None:
    """Without the ladder from the standard start; with it from that solution and from one with a shorter sound horizon.

    The second start with the ladder has an earlier recombination or more matter, or it is the fit to fewer data. With a
    free ionization history the fit without the ladder is then repeated from the solution with it, because a good universe
    that was missed there would make the price too low. If the history has to supply the lensing, the first start is the
    fit with a cosmological constant, whose lenses are strong enough. Stored fits are not repeated. With the environment
    variable AGAIN the search goes on from them, and with the ladder also from the fit without it; a better fit replaces
    the stored one.
    """
    path = RESULTS / "joint.json"
    again = "AGAIN" in os.environ
    model = EARLY[early]
    solution = None
    for calibrated in (False, True):
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        name = key(early, late, calibrated)
        if name in known:
            starts = {"the stored fit": _point(known[name])}
            if not calibrated:
                solution = starts["the stored fit"]
            if not again:
                print(f"{name}: already stored", flush=True)
                continue
        elif calibrated:
            starts = {}
        else:
            starts = {"standard": (model.start, model.flat_spectrum)}
        simple = key(early, "LCDM", calibrated)
        if model.own_lensing and simple in known and simple != name:
            starts = {"the fit with a cosmological constant": _point(known[simple])}
        elif calibrated:
            starts["the fit without ladder"] = solution
        if calibrated:
            smaller = SMALLER.get(early, "")
            if key(smaller, late, True) in known:
                point = _point(known[key(smaller, late, True)])
                starts[f"the fit for {smaller}"] = embedded(model, EARLY[smaller], *point)
            elif model.ionization and name not in known:
                starts["earlier recombination"] = (model.shifted(0.05), model.flat_spectrum)
            elif model.spectrum:
                starts["a denser universe"] = (model.denser, model.flat_spectrum)
        for start, (x, powers) in starts.items():
            print(f"{name}, from {start}", flush=True)
            try:
                result = Joint(early, late, calibrated, pool).solve(np.array(x), powers)
            except (RuntimeError, np.linalg.LinAlgError) as problem:
                print(f"   FAILED: {problem}", flush=True)
                continue
            result["start"] = start
            store(result)
            if not calibrated:
                solution = _point(result)
    if model.ionization:
        known = json.loads(path.read_text(encoding="utf-8"))
        free = known[key(early, late, False)]
        if SEARCHED_BACK not in free:
            print(f"{key(early, late, False)}, from the fit with ladder", flush=True)
            result = Joint(early, late, False, pool).solve(*_point(known[key(early, late, True)]))
            result["start"] = "the fit with ladder"
            best = min((free, result), key=lambda r: r["chi2"])
            store({**best, SEARCHED_BACK: True})


if __name__ == "__main__":
    chosen_early = [sys.argv[1]] if len(sys.argv) > 1 else list(EARLY)
    chosen_late = [sys.argv[2]] if len(sys.argv) > 2 else list(LATE)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as workers:
        for e in chosen_early:
            for w in chosen_late:
                run(e, w, workers)
