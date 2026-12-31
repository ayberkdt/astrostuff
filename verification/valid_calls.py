"""One valid call for every public function that takes single numbers: the table for ``tests/property/test_plain_numbers.py``.

The calls that the tests make (``reach.py``) are reduced to single numbers. A function belongs into the table if it then
gives finite numbers and if it takes an array for at least one argument. The table is written once and kept in the
repository; run this again when new functions of this kind were added.

    python verification/reach.py          # once, before
    python verification/valid_calls.py    # writes tests/property/valid_calls.json
"""

from __future__ import annotations

import importlib
import inspect
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEFT_OUT = ("kozmos._sources", "kozmos.archives", "kozmos.visualization")
BY_HAND = {  # where the first call of the tests is a special point, or the function only looks as if it took numbers
    "kozmos.coordinates.transforms:icrs_to_galactic": {"ra_rad": 1.0, "dec_rad": 0.4},  # not the pole of the Galaxy
    "kozmos.mechanics.noether:t_translation_generator": None,  # the same for all times and places
}


def takes_arrays(function) -> list[str]:
    """Names of the arguments that may be an array of any shape."""
    return [n for n, p in inspect.signature(function).parameters.items() if str(p.annotation).startswith("ArrayLike")]


def single(value):
    """One number in place of an array; anything else that JSON can hold as it is."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiu" and value.size:
        return float(value.ravel()[value.size // 2])
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(type(value).__name__)


def is_plain(result, shape: tuple) -> bool:
    """Whether the result is finite numbers of this shape, or a tuple of such."""
    parts = result if isinstance(result, tuple) else (result,)
    return bool(parts) and all(
        isinstance(p, int | float | np.number | np.ndarray)
        and np.shape(p) == shape
        and np.asarray(p).dtype.kind in "fiu"
        and bool(np.all(np.isfinite(p)))
        for p in parts
    )


def reduced(function, kept: list) -> dict | None:
    """Arguments of the first kept call that also works with single numbers and with arrays of them."""
    names = takes_arrays(function)
    for call in kept if names else []:
        try:
            given = dict(zip(call["names"], pickle.loads(call["given"]), strict=True))
            arguments = {n: single(v) for n, v in given.items()}
            if any(isinstance(v, float) and not np.isfinite(v) for v in arguments.values()):
                continue
            wide = {n: np.full(3, float(v)) if n in names and v is not None else v for n, v in arguments.items()}
            if is_plain(function(**arguments), ()) and is_plain(function(**wide), (3,)):
                return arguments
        except Exception:
            continue
    return None


def main() -> None:
    for folder in ("unit", "oracle", "claims", "property"):
        sys.path.append(str(ROOT / "tests" / folder))
    calls = pickle.loads((ROOT / "verification" / "cache" / "calls.pickle").read_bytes())
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    table = {}
    for name, kept in sorted(calls.items()):
        module, _, plain = name.partition(":")
        if plain.startswith("_") or module.startswith(LEFT_OUT):
            continue
        function = getattr(importlib.import_module(module), plain, None)
        if inspect.isfunction(function):
            arguments = BY_HAND[name] if name in BY_HAND else reduced(function, kept)
            if arguments is not None:
                defaults = {n: p.default for n, p in inspect.signature(function).parameters.items()}
                table[name] = {n: v for n, v in arguments.items() if not _same(v, defaults[n])}
    path = ROOT / "tests" / "property" / "valid_calls.json"
    path.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"{len(table)} functions")


def _same(a, b) -> bool:
    return type(a) is type(b) and a == b


if __name__ == "__main__":
    main()
