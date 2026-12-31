"""Joint fits: every early universe with every late universe, without and with the distance ladder.

For each pair the smallest chi-square of the microwave background with DESI DR2 and Pantheon+ is found, once with the
luminosity of the supernovae from the Cepheids and once with an unknown luminosity. The microwave background is that of Planck
(613 bandpowers) or of Planck, ACT and SPT-3G, and some fits have more measurements; ``early.py`` says which. The difference of
the two chi-squares is the price of the ladder: the square root is the tension in standard deviations, because one number has
been added.

The minimization is a Gauss-Newton iteration for the spectra with bounds (positive primordial spectrum, monotone ionization,
a potential that falls) and a quadratic model of the late universe, from exact derivatives; the reported numbers are values of
the full chi-square, not of the model.

    python joint.py                      # all pairs, about a day on two processors; continues where it stopped
    python joint.py standard LCDM        # one early and one late universe
    python joint.py "a field that does not turn, all data" LCDM "a strong field"      # and only one of the starts
    AGAIN=1 python joint.py              # go on from the stored fits; better ones replace them
    WORKERS=1 python joint.py "any ionization" & WORKERS=1 python joint.py "any spectrum"   # the best use of two

The assumptions about the early universe are dropped one at a time.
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
from typing import ClassVar

import numpy as np
from common import RESULTS, lensing_map
from early import FALL_EARLY, FALL_LATE, FALL_OSCILLATING, EarlyUniverse, clock, compare, embedded, moved, small
from late import LATE, LateUniverse
from scipy.optimize import lsq_linear

# every measurement, and lenses that the history makes itself
ALL = {"ground": True, "own_lensing": True, "maps": True, "deuterium": True}
EARLY = {
    "standard": EarlyUniverse(),
    "any spectrum": EarlyUniverse(spectrum=True),
    "any ionization": EarlyUniverse(ionization=True),
    "standard, with ACT and SPT": EarlyUniverse(ground=True),
    "any ionization, with ACT and SPT": EarlyUniverse(ionization=True, ground=True),
    "standard, own lensing": EarlyUniverse(own_lensing=True),
    "any ionization, own lensing": EarlyUniverse(ionization=True, own_lensing=True),
    "any ionization, with deuterium": EarlyUniverse(ionization=True, deuterium=True),
    "standard, all data": EarlyUniverse(**ALL),
    "any ionization, all data": EarlyUniverse(ionization=True, **ALL),
    "a field that does not turn, all data": EarlyUniverse(field=True, **ALL),
    "an axion-like field, all data": EarlyUniverse(axion=True, **ALL),
    "a field in any potential, all data": EarlyUniverse(potential=True, **ALL),
}
# the same class with fewer data or with a free strength of the lensing: its solution is a starting point
SMALLER = {
    "any ionization, with ACT and SPT": "any ionization",
    "standard, own lensing": "standard",
    "any ionization, own lensing": "any ionization",
    "any ionization, with deuterium": "any ionization",
    "standard, all data": "standard, own lensing",
    "any ionization, all data": "any ionization, own lensing",
    "a field in any potential, all data": "an axion-like field, all data",
}
COARSE = 0.5  # accuracy of the spectra on the way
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
    return small(compare(*rest))


class Slopes:
    """Derivatives of the residuals and of the numbers for the late universe.

    They are computed from differences once and then corrected with every new universe, so that the change over the last
    step comes out right (the update of Broyden). Those of earlier fits of the same early universe are a good start.
    """

    kept: ClassVar[dict[EarlyUniverse, list]] = {}

    def __init__(self, early: EarlyUniverse, pool) -> None:
        self.early, self.pool = early, pool

    def start(self, x: np.ndarray, powers) -> None:
        """The closest derivatives of an earlier fit, or new ones."""
        known = self.kept.get(self.early, [])
        far = [float(np.max(np.abs((x - there) / self.early.steps))) for there, *_ in known]
        if far and min(far) < 12.0:
            _, self.residuals, self.numbers = known[int(np.argmin(far))]
        else:
            self.compute(x, powers)

    def compute(self, x: np.ndarray, powers) -> None:
        early = self.early
        heavy = [i for i in range(x.size) if i not in early.light]
        steps, accuracy = early.differences
        steps = np.where(x + steps > early.upper_bounds, -steps, steps)
        tasks = [("moved", early, x, powers, accuracy, early.light, steps)]
        tasks += [("early", early, x + steps * np.eye(x.size)[i], powers, accuracy) for i in heavy]
        first, *done = self.pool.map(_work, tasks)
        base = first[0]
        there = dict(zip((*early.light, *heavy), (*first[1:], *done), strict=True))
        rows = [(there[i]["residuals"] - base["residuals"]) / steps[i] for i in range(x.size)]
        numbers = [(there[i]["numbers"] - base["numbers"])[:3] / steps[i] for i in range(x.size)]
        self.residuals, self.numbers = np.stack(rows, axis=1), np.stack(numbers, axis=1)
        self.kept.setdefault(early, []).append((x, self.residuals, self.numbers))

    def correct(self, step: np.ndarray, residuals: np.ndarray, numbers: np.ndarray) -> None:
        weight = step / self.early.steps**2
        size = float(weight @ step)
        if size > 0.0:
            self.residuals = self.residuals + np.outer(residuals - self.residuals @ step, weight) / size
            self.numbers = self.numbers + np.outer(numbers[:3] - self.numbers @ step, weight) / size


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
        """Total chi-square and its parts: microwave background, late universe, weak limits."""
        planck = float(state["residuals"] @ state["residuals"])
        prior = float(np.sum((self.weight * (x - self.centre)) ** 2))
        late = self.late(self.seen(x, state))
        return planck + prior + late, planck, late, prior

    def bent(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gradient and second derivatives of the smallest chi-square of the late universe."""
        which = (self.late_name, self.calibrated, self.early.own_lensing)
        slopes = self.pool.map(_work, [("slope", *which, q + d) for d in (np.zeros(q.size), *np.diag(self.late.step))])
        slopes = list(slopes)
        if not np.all(np.isfinite(slopes)):
            raise RuntimeError("the late universe has no history here; start elsewhere")
        return self.late.quadratic(slopes)

    def step(self, x, powers, state, slopes: Slopes, gradient, hessian, damping: float, reach: float):
        """The best step for linear residuals and a quadratic late universe inside the bounds.

        Two ways to keep a step short: ``damping`` in units of what the data see, ``reach`` in natural units.
        """
        early = self.early
        by = slopes.numbers
        if early.own_lensing:
            by = np.vstack([by, np.eye(x.size)[3]])
        root = np.linalg.cholesky(0.5 * hessian).T
        blocks = [slopes.residuals, np.diag(self.weight), root @ by]
        wanted = [-state["residuals"], -self.weight * (x - self.centre), -0.5 * np.linalg.solve(root.T, gradient)]
        matrix, target = np.vstack(blocks), np.concatenate(wanted)
        lower = np.maximum(early.lower_bounds - x, -reach * early.steps)
        upper = np.minimum(early.upper_bounds - x, reach * early.steps)
        if powers is not None:
            matrix = np.hstack([matrix, np.vstack([state["matrix"], np.zeros((x.size + by.shape[0], powers.size))])])
            lower, upper = np.concatenate([lower, -powers]), np.concatenate([upper, np.full(powers.size, np.inf)])
        size = np.linalg.norm(matrix, axis=0)
        natural = np.concatenate([1.0 / early.steps, np.ones(size.size - x.size)])
        size = np.maximum(size, 0.03 * natural)  # what no datum sees must not run away
        triangle = np.linalg.qr(np.column_stack([matrix / size, target]), mode="r")
        held = np.diag(np.where(np.arange(size.size) < x.size, damping**0.5, 1e-5))
        left = np.vstack([triangle[:, :-1], held])
        right = np.concatenate([triangle[:, -1], np.zeros(size.size)])
        lower, upper = np.minimum(lower, 0.0) * size, np.maximum(upper, 0.0) * size + 1e-12
        found = lsq_linear(left, right, (lower, upper), method="bvls", max_iter=2000)
        step = found.x / size
        new_x = np.clip(x + step[: x.size], early.lower_bounds, early.upper_bounds)
        return new_x, np.maximum(powers + step[x.size :], 0.0) if powers is not None else None

    def solve(self, x: np.ndarray, powers, rounds: int = 60, tolerance: float = 0.03, log=print) -> dict:
        """Gauss-Newton steps with derivatives that are corrected on the way and computed again before the end.

        On the way the spectra are coarse; what they miss is measured at the start and at the end and kept constant between.
        For a scalar field that is not good enough, because what they miss depends on the corners of its history.
        """
        early, begin, each = self.early, time.time(), self.early.spectrum

        def exact(x, powers):
            """Accurate numbers, and what the coarse spectra miss."""
            state = small(compare(early, x, powers, 1.0, each))
            if early.with_a_field:
                return state, 0.0
            return state, state["residuals"] - compare(early, x, powers, COARSE, each)["residuals"]

        def corrected(x, powers):
            state = small(compare(early, x, powers, 1.0 if early.with_a_field else COARSE, each))
            return {**state, "residuals": state["residuals"] + missed}

        state, missed = exact(x, powers)
        total = self.total(x, state)
        best = (x, powers, total, state)
        slopes = Slopes(early, self.pool)
        slopes.start(x, powers)
        q = self.seen(x, state)
        gradient, hessian = self.bent(q)
        # the spectra are far from linear in the motion of a field, so its steps are kept short; the others are damped
        curved = early.with_a_field
        damping, reach = (1e-6, 1.0) if curved else (1e-3, np.inf)
        calm, gain, again, before, patience = 0, None, 0, np.inf, 3 if curved else 2
        for number in range(rounds):
            accepted = False
            for _ in range(8):
                new_x, new_p = self.step(x, powers, state, slopes, gradient, hessian, damping, reach)
                try:
                    new_state = corrected(new_x, new_p)
                    new_total = self.total(new_x, new_state)
                except ValueError as problem:
                    log(f"      a step was refused: {problem}", flush=True)
                    new_total = (np.inf,)
                if np.isfinite(new_total[0]) and not each:
                    difference = new_state["residuals"] - state["residuals"], new_state["numbers"] - state["numbers"]
                    slopes.correct(new_x - x, *difference)
                if new_total[0] < total[0] + 1e-3:
                    accepted = True
                    break
                if curved:
                    reach /= 2.5
                else:
                    damping = max(8.0 * damping, 1e-3)
                if damping > 1e4 or reach < 1e-3:
                    break
            if accepted:
                gain = total[0] - new_total[0]
                x, powers, state, total = new_x, new_p, new_state, new_total
                damping, reach = max(damping / 5.0, 1e-6), min(1.5 * reach, 4.0) if curved else reach
                log(
                    f"   {number}: {total[0]:.3f} (microwave background {total[1]:.3f}, late {total[2]:.3f}, limits {total[3]:.3f}),"
                    f" r_d {state['numbers'][2]:.2f}, z* {state['numbers'][3]:.1f}, "
                    f"{f'reach {reach:.2f}' if curved else f'damping {damping:.0e}'}, "
                    f"{time.time() - begin:.0f} s", flush=True,
                )  # fmt: skip
                new_q = self.seen(x, state)
                try:
                    new_gradient = _late(self.late_name, self.calibrated, early.own_lensing).slope(new_q)
                    if not np.all(np.isfinite(new_gradient)):
                        raise RuntimeError("no slope")
                    hessian = _secant(hessian, new_q - q, new_gradient - gradient, self.late.step)
                    q, gradient = new_q, new_gradient
                except RuntimeError:
                    q = new_q
                    gradient, hessian = self.bent(q)
            calm = calm + 1 if not accepted or gain < tolerance else 0
            if calm < patience and accepted:
                continue
            # no more progress: measure everything again at this point and stop if that does not help either
            better, missed_here = exact(x, powers)
            now = self.total(x, better)
            log(f"      accurate: {now[0]:.3f} after {time.time() - begin:.0f} s", flush=True)
            if now[0] < best[2][0]:
                best = (x, powers, now, better)
            if again and before - now[0] < tolerance:
                break
            before, state, missed, total, again = now[0], better, missed_here, now, again + 1
            if again == 6:
                break
            slopes.compute(x, powers)
            q = self.seen(x, state)
            gradient, hessian = self.bent(q)
            damping, reach, calm = (1e-6, 1.0, 0) if curved else (1e-3, np.inf, 0)
        x, powers, total, state = best
        self.total(x, state)  # the late universe that belongs to it
        out = {
            "early": self.early_name, "late": self.late_name, "ladder": self.calibrated,
            "supernovae": self.late.fit.supernovae.count,
            "chi2": total[0], "chi2 Planck": total[1], "chi2 late": total[2], "weak limits": total[3],
            "last gain": gain, "rounds": number + 1, "seconds": time.time() - begin,
            "parameters": dict(zip(early.names, x.tolist(), strict=True)),
            "sound horizon": state["numbers"][2], "z decoupling": state["numbers"][3], "z drag": state["numbers"][4],
            "ln distance": state["numbers"][0], "history": self.late.last,
        }  # fmt: skip
        if early.maps:
            last = state["residuals"].size - early.deuterium
            out["chi2 map"] = float(np.sum(state["residuals"][last - len(lensing_map()) : last] ** 2))
        if early.deuterium:
            out["chi2 deuterium"] = float(state["residuals"][-1] ** 2)
        if early.ionization:
            out["clock"] = clock(x[early.ionization_part]).tolist()
        if each:
            out["primordial"] = powers.tolist()
        return out


def _secant(hessian: np.ndarray, step: np.ndarray, change: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Second derivatives corrected with the change of the gradient (the update of Broyden, Fletcher, Goldfarb and Shanno)."""
    h, s, y = hessian * np.outer(scale, scale), step / scale, change * scale
    curved = float(s @ h @ s)
    if curved <= 1e-12:
        return hessian
    if float(s @ y) < 0.2 * curved:  # keep it positive (Powell)
        share = 0.8 * curved / (curved - float(s @ y))
        y = share * y + (1.0 - share) * (h @ s)
    h = h - np.outer(h @ s, h @ s) / curved + np.outer(y, y) / float(s @ y)
    return h / np.outer(scale, scale)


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


def note(name: str, start: str, chi2: float) -> None:
    """Remember where the search from each starting point ended: ``results/starts.json``."""
    path = RESULTS / "starts.json"
    with alone():
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        known.setdefault(name, {})[start] = round(float(chi2), 3)
        path.write_text(json.dumps(known, indent=1) + "\n", encoding="utf-8")


def _point(result: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Parameters and primordial spectrum of a stored fit."""
    powers = np.array(result["primordial"]) if "primordial" in result else None
    return np.array(list(result["parameters"].values())), powers


def run(early: str, late: str, pool, only: str | None = None) -> None:
    """Without the ladder from the standard start; with it from that solution and from one with a shorter sound horizon.

    The second start with the ladder has an earlier recombination or more matter, or it is the fit to fewer data. For a scalar
    field there are three: a field that moves late, one that moves early, one that oscillates. With a free ionization history
    or a field the fit without the ladder is then repeated from the solution with it, because a good universe that was missed
    there would make the price too low. If the history has to supply the lensing, the first start is the fit with a
    cosmological constant, whose lenses are strong enough. Stored fits are not repeated. With the environment variable AGAIN
    the search goes on from them, and with the ladder also from the fit without it; a better fit replaces the stored one.
    With ``only`` the search has this one start, whatever is stored.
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
            if not again and only is None:
                print(f"{name}: already stored", flush=True)
                continue
        elif calibrated:
            starts = {}
        else:
            starts = {"standard": (model.start, model.flat_spectrum)}
            if model.field:
                starts["a field that moves early"] = (model.with_field(0.01, FALL_EARLY), None)
        smaller = SMALLER.get(early, "")
        if model.potential:
            starts = {
                f"the fit for {smaller}": embedded(
                    model, EARLY[smaller], *_point(known[key(smaller, late, calibrated)])
                )
            }
        simple = key(early, "LCDM", calibrated)
        if model.own_lensing and simple in known and simple != name:
            starts = {"the fit with a cosmological constant": _point(known[simple])}
        elif calibrated:
            starts["the fit without ladder"] = solution
        if calibrated:
            if key(smaller, late, True) in known:
                point = _point(known[key(smaller, late, True)])
                starts[f"the fit for {smaller}"] = embedded(model, EARLY[smaller], *point)
            elif model.ionization and name not in known:
                starts["earlier recombination"] = (model.shifted(0.05), model.flat_spectrum)
            elif model.spectrum:
                starts["a denser universe"] = (model.denser, model.flat_spectrum)
            elif model.field and late == "LCDM":
                starts["a strong field"] = (model.with_field(0.08, FALL_LATE), None)
                starts["a strong field that moves early"] = (model.with_field(0.03, FALL_EARLY), None)
                starts["an oscillating field"] = (model.with_field(0.09, FALL_OSCILLATING), None)
            elif model.axion and late == "LCDM":
                starts["a strong field"] = (model.strong_axion, None)
        if only is not None:
            starts = {name: start for name, start in starts.items() if name == only}
        for start, (x, powers) in starts.items():
            print(f"{name}, from {start}", flush=True)
            try:
                result = Joint(early, late, calibrated, pool).solve(np.array(x), powers)
            except (RuntimeError, np.linalg.LinAlgError) as problem:
                print(f"   FAILED: {problem}", flush=True)
                continue
            result["start"] = start
            note(name, start, result["chi2"])
            store(result)
            if not calibrated:
                solution = _point(result)
    if (model.ionization or model.with_a_field) and only is None:
        known = json.loads(path.read_text(encoding="utf-8"))
        free = known[key(early, late, False)]
        if SEARCHED_BACK not in free:
            print(f"{key(early, late, False)}, from the fit with ladder", flush=True)
            result = Joint(early, late, False, pool).solve(*_point(known[key(early, late, True)]))
            result["start"] = "the fit with ladder"
            note(key(early, late, False), result["start"], result["chi2"])
            best = min((free, result), key=lambda r: r["chi2"])
            store({**best, SEARCHED_BACK: True})


if __name__ == "__main__":
    chosen_early = [sys.argv[1]] if len(sys.argv) > 1 else list(EARLY)
    chosen_late = [sys.argv[2]] if len(sys.argv) > 2 else list(LATE)
    one_start = sys.argv[3] if len(sys.argv) > 3 else None
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as workers:
        for e in chosen_early:
            for w in chosen_late:
                run(e, w, workers, one_start)
