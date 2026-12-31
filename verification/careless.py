"""What careless callers do: the calls that the tests made, repeated in other forms.

Nobody reads the documentation before the first call. The same numbers arrive as integers, as lists, as every second element
of a larger array, as an array that must not be changed, or with one number missing (NaN). For the first forms the result
must stay the same to the last digits. A missing number must be refused or must come out as a missing number somewhere; a function
that returns only ordinary numbers has hidden it.

    python verification/reach.py        # once, before
    python verification/careless.py     # ten minutes; writes verification/results/careless.json

Checks on every kept call of every public function:
  repeated       called twice in a row, both results equal the one that the test saw
  untouched      the call has not changed its arguments
  integers       numbers without a fraction given as integers
  lists          arrays given as lists
  strided        arrays that are not contiguous in memory
  read-only      arrays that must not be written to
  one by one     arrays of one dimension, taken element by element, where argument and result have the same length
  missing        one number replaced by NaN
The reasons for the exceptions are in ``careless_expected.json``; a new one makes the check fail.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import pickle
import signal
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "verification" / "cache"
LEFT_OUT = ("kozmos._sources", "kozmos.archives", "kozmos.visualization")
TOLERANCE = 1e-9  # of a result whose parts cancel; most agree to the last bit
SECONDS, BUDGET = 20, 15.0  # longest call; time for one function, after which the other forms of its calls are left out


class NotComparableError(Exception):
    pass


def flat(value) -> list[np.ndarray]:
    """All numbers of a result."""
    if value is None or isinstance(value, str | bytes | bool | np.bool_):
        return []
    if isinstance(value, int | float | complex | np.number | np.ndarray):
        out = np.asarray(value)
        return [out] if out.dtype.kind in "fciub" else []
    if isinstance(value, dict):
        return [x for v in value.values() for x in flat(v)]
    if isinstance(value, list | tuple | set | frozenset):
        return [x for v in value for x in flat(v)]
    if dataclasses.is_dataclass(value):
        return [x for f in dataclasses.fields(value) for x in flat(getattr(value, f.name))]
    raise NotComparableError(type(value).__name__)


def distance(a, b) -> float:
    """Largest difference between two results over the size of the numbers; infinite if the shapes differ."""
    one, two = flat(a), flat(b)
    if len(one) != len(two):
        return float("inf")
    worst = 0.0
    for x, y in zip(one, two, strict=True):
        if x.shape != y.shape:
            return float("inf")
        if x.size == 0:
            continue
        x, y = x.astype(complex), y.astype(complex)
        known = np.isfinite(x)
        if np.any(known != np.isfinite(y)):
            return float("inf")
        if known.any():
            size = max(float(np.max(np.abs(x[known]))), 1e-300)
            worst = max(worst, float(np.max(np.abs(x[known] - y[known]))) / size)
    return worst


def changed(value, how, top: bool = True):
    """The argument in another form; None if this form does not exist for it."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiu" and value.ndim > 0 and value.size:
        if how == "integers":
            return value.astype(np.int64) if value.dtype.kind == "f" and _whole(value) else None
        if how == "lists":
            return value.tolist()
        if how == "strided":
            wide = np.repeat(value, 2, axis=-1)
            wide[..., 1::2] = 77
            return wide[..., ::2]
        if how == "read-only":
            out = value.copy()
            out.flags.writeable = False
            return out
        if how == "missing":
            if value.dtype.kind != "f" or not np.isfinite(value).any():
                return None
            out = value.copy()
            out[np.unravel_index(out.size // 2, out.shape)] = np.nan
            return out
    if isinstance(value, float | np.floating) and top:
        if how == "integers":
            return int(value) if _whole(np.asarray(value)) else None
        if how == "missing":
            return float("nan") if np.isfinite(value) else None
    return None


def _whole(value: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(value)) and np.all(value == np.round(value)) and np.all(np.abs(value) < 2**53))


def one_by_one(function, arguments: dict, result) -> str | None:
    """The verdict for a function that treats the elements of a list independently; None if it does not look like one."""
    text = inspect.getdoc(function) or ""
    lengths = {v.shape for v in arguments.values() if isinstance(v, np.ndarray) and v.ndim > 0}
    if not isinstance(result, np.ndarray) or len(lengths) != 1 or result.shape not in lengths or result.ndim != 1:
        return None
    if "float or ndarray" not in text or result.size < 2:
        return None
    worst = 0.0
    size = float(np.max(np.abs(result[np.isfinite(result)]), initial=1e-300))
    for i in sorted({0, result.size // 2, result.size - 1}):
        single = {n: (float(v[i]) if isinstance(v, np.ndarray) and v.ndim else v) for n, v in arguments.items()}
        alone = np.asarray(function(**single))
        if alone.ndim != 0:
            return f"a single number gives an array of shape {alone.shape}"
        if np.isfinite(result[i]) != np.isfinite(alone):
            return "a number became infinite or missing"
        if np.isfinite(alone):
            worst = max(worst, abs(float(alone) - float(result[i])) / size)
    return None if worst < TOLERANCE else f"differs by {worst:.1e}"


def examine(function, names: tuple, kept: list) -> dict[str, str]:
    """What goes wrong with the kept calls of one function."""
    out: dict[str, str] = {}
    begin = time.monotonic()
    for call in kept:
        if time.monotonic() - begin > BUDGET:
            break
        try:
            arguments = lambda call=call: dict(zip(names, pickle.loads(call["given"]), strict=True))  # noqa: E731
            old = pickle.loads(call["result"])
            flat(old)
        except Exception:
            continue
        given, before = arguments(), arguments()
        try:
            first = _within(function, given)
        except Exception as problem:
            out.setdefault("repeated", f"{type(problem).__name__}: {problem}"[:150])
            continue
        for name in names:
            try:
                if distance(before[name], given[name]) > 0.0 or _changed_array(before[name], given[name]):
                    out.setdefault("untouched", f"{name} is another one after the call")
            except NotComparableError:
                continue
        again = _within(function, given)
        far = max(distance(old, first), distance(first, again))
        if far > TOLERANCE:
            out.setdefault("repeated", f"differs by {far:.1e}")
            continue
        for how in ("integers", "lists", "strided", "read-only", "missing"):
            for name in names:
                if time.monotonic() - begin > BUDGET:
                    break
                other = arguments()
                new = changed(other[name], how)
                if new is None:
                    continue
                other[name] = new
                try:
                    result = _within(function, other)
                except (ValueError, FloatingPointError, ArithmeticError) as problem:
                    if how != "missing":
                        out.setdefault(how, f"{name}: {type(problem).__name__}: {problem}"[:150])
                    continue
                except Exception as problem:
                    out.setdefault(how, f"{name}: {type(problem).__name__}: {problem}"[:150])
                    continue
                if how == "missing":
                    parts = [x for x in flat(result) if x.dtype.kind in "fc"]
                    if (
                        parts
                        and all(np.all(np.isfinite(x)) for x in parts)
                        and any(np.all(np.isfinite(x)) for x in flat(old))
                    ):
                        out.setdefault(how, f"{name}: the result has only ordinary numbers")
                    elif not parts:
                        out.setdefault(how, f"{name}: the result does not show it")
                else:
                    far = distance(old, result)
                    if far > TOLERANCE:
                        out.setdefault(how, f"{name}: differs by {far:.1e}")
        try:
            verdict = one_by_one(function, arguments(), old)
        except Exception as problem:
            verdict = f"{type(problem).__name__}: {problem}"[:150]
        if verdict:
            out.setdefault("one by one", verdict)
    return out


def _changed_array(a, b) -> bool:
    return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and (a.shape != b.shape or a.dtype != b.dtype)


def _within(function, arguments: dict):
    signal.alarm(SECONDS)
    try:
        return function(**arguments)
    finally:
        signal.alarm(0)


def main() -> int:
    for folder in ("unit", "oracle", "claims", "property"):
        sys.path.append(str(ROOT / "tests" / folder))
    calls = pickle.loads((CACHE / "calls.pickle").read_bytes())
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")

    def too_long(*_):
        raise TimeoutError("too long")

    signal.signal(signal.SIGALRM, too_long)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    found: dict[str, dict[str, str]] = {}
    examined = 0
    for name, kept in sorted(calls.items()):
        module, _, plain = name.partition(":")
        if plain.startswith("_") or "._" in module or module.startswith(LEFT_OUT) or only not in name or not kept:
            continue
        function = getattr(importlib.import_module(module), plain, None)
        if not inspect.isfunction(function):
            continue
        examined += 1
        if examined % 100 == 0:
            print(f"{examined} functions", flush=True)
        wrong = examine(function, kept[0]["names"], kept)
        if wrong:
            found[name] = wrong
    path = ROOT / "verification" / "careless_expected.json"
    expected = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    new = {
        f"{name} | {check}": what
        for name, wrong in found.items()
        for check, what in wrong.items()
        if f"{name} | {check}" not in expected
    }
    here = {f"{name} | {check}" for name, wrong in found.items() for check in wrong}
    stale = [k for k in expected if k not in here and only in k]
    count = {check: sum(check in wrong for wrong in found.values()) for check in CHECKS}
    print(f"{examined} functions, exceptions: {count}")
    for name, what in new.items():
        print(f"  not expected: {name}: {what}")
    for name in stale:
        print(f"  no longer so: {name}")
    if not only:
        (ROOT / "verification" / "results").mkdir(exist_ok=True)
        (ROOT / "verification" / "results" / "careless.json").write_text(
            json.dumps({"functions": examined, "exceptions": count, "found": found}, indent=1, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
    return int(bool(new or stale))


CHECKS = ("repeated", "untouched", "integers", "lists", "strided", "read-only", "one by one", "missing")

if __name__ == "__main__":
    sys.exit(main())
