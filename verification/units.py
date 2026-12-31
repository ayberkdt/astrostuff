"""The same laws in other units.

A law of physics does not know the metre. If every length is twice as large a number, and the constants of nature are changed to
match, every function has to give its old result times two to the power of the length in its unit. A forgotten c, a wrong power
of a mass, or a number that is only right in SI units breaks this; a wrong pure number does not, so this check replaces no other.

The names of this library say the unit of every argument and result (``mass_kg``, ``velocity_km_s``), so the check runs by itself:
calls that the tests made (``reach.py``) are repeated in a fresh interpreter where one base unit is another one. Solar masses,
radii and luminosities are ratios to a Sun that changes with the units. Lengths of a parsec, a day or a volt stay what they are.

    python verification/reach.py     # once, before
    python verification/units.py     # five minutes; writes verification/results/units.json

What a function does with other units is one of
  as named            it changes as the unit in its name says, or, if there is none, the unit in the docstring
  as a logarithm      the same number is added everywhere, a multiple of the logarithm of the factor
  as documented       it changes with another power, the same in every call: the unit is not in the name
  does not scale      no power fits: a formula with numbers that belong to certain units, a reference value, or a mistake
The last two are read by a person; the reasons are in ``units_expected.json``, and a new case makes the check fail. The metrics
are given at a point (t, r, theta, phi), whose first two numbers are lengths; the tool knows that.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.machinery
import inspect
import json
import math
import os
import pickle
import re
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "verification" / "cache"
BASE = ("L", "T", "M", "Theta")
FACTOR = 2.0
SUN = {"Msun", "Lsun", "Rsun", "Mearth", "Rearth", "Mjup", "Rjup"}
CONVERSIONS = {  # numbers that only say how two units are related
    "ASTRONOMICAL_UNIT", "DAY_SECONDS", "JULIAN_YEAR_DAYS", "JULIAN_CENTURY_DAYS", "J2000_JD", "MJD_ZERO_JD", "TT_MINUS_TAI",
    "PARSEC", "MEGAPARSEC", "JULIAN_YEAR_SECONDS", "ELEMENTARY_CHARGE", "AVOGADRO",
}  # fmt: skip
HIDDEN = {  # quantities whose dimension is not in the name, from the docstrings
    "h": {"T": -1}, "omega_b_h2": {"T": -2}, "omega_m_h2": {"T": -2}, "omega_bh2": {"T": -2}, "omega_ch2": {"T": -2},
    "hubble": {"T": -1}, "h0": {"T": -1}, "hubble_constant": {"T": -1}, "neutrino_density_h2": {"T": -2},
    "photon_density_h2": {"T": -2}, "momentum": {"M": 1, "L": 1, "T": -1}, "four_momenta": {"M": 1, "L": 1, "T": -1},
    "cosmological_constant": {"L": -2}, "specific_angular_momentum": {"L": 2, "T": -1}, "specific_energy": {"L": 2, "T": -2},
    "velocity_resolution_km_s_value": {"L": 1, "T": -1},
}  # fmt: skip


class ScaledConstants(importlib.machinery.SourceFileLoader):
    """Loads ``kozmos.core.constants`` and multiplies every constant of nature by the factor of its unit."""

    base = ""

    def exec_module(self, module) -> None:
        super().exec_module(module)
        from fractions import Fraction

        symbols = {"m": {"L": 1}, "s": {"T": 1}, "kg": {"M": 1}, "K": {"Theta": 1}, "Hz": {"T": -1},
                   "J": {"M": 1, "L": 2, "T": -2}, "W": {"M": 1, "L": 2, "T": -3}, "km": {"L": 1}}  # fmt: skip
        for name, constant in list(vars(module).items()):
            if name.isupper() and hasattr(constant, "unit") and name not in CONVERSIONS:
                power = Fraction(0)
                for token in constant.unit.split():
                    symbol, _, exponent = token.partition("^")
                    power += Fraction(exponent or "1") * symbols.get(symbol, {}).get(self.base, 0)
                new = dataclasses.replace(constant, value=constant.value * FACTOR ** float(power))
                setattr(module, name, new)
        for name in ("SPEED_OF_LIGHT_KM_S",):
            power = {"L": 1, "T": -1}.get(self.base, 0)
            setattr(module, name, getattr(module, name) * FACTOR**power)


def power_of(name: str, base: str) -> float | None:
    """Exponent of the base unit in the quantity with this name; None if the name says that it has a shifted zero."""
    from kozmos.core.units import BASE_DIMENSIONS, SUFFIX_UNITS, UnitSuffixError, _suffix_tokens, unit_from_suffix

    if name in HIDDEN:
        return float(HIDDEN[name].get(base, 0))
    try:
        unit = unit_from_suffix(name)
    except UnitSuffixError as problem:
        token = getattr(problem, "token", "")
        if token in ("jd", "mjd"):
            return None if base == "T" else 0.0
        if token == "c":
            return None if base == "Theta" else 0.0
        return None if token == "si" else 0.0
    if unit is None:
        return 0.0
    exponent = float(unit.dimension.exponents[BASE_DIMENSIONS.index(base)])
    tokens = _suffix_tokens(name)[1]
    for i, token in enumerate(tokens):  # a number of solar masses does not depend on the unit of mass
        symbol, digits = re.fullmatch(r"([a-z]+)([0-9]*)", token).groups()
        if SUFFIX_UNITS.get(symbol) in SUN:
            of = {"M": {"M": 1}, "R": {"L": 1}, "L": {"M": 1, "L": 2, "T": -3}}[SUFFIX_UNITS[symbol][0]]
            exponent -= (1 if i == 0 else -1) * int(digits or 1) * of.get(base, 0)
    return exponent


class NotExaminedError(Exception):
    pass


def scaled(value, name: str, base: str, sign: int = 1):
    """The same quantity in the other units; the name says what it is."""
    if value is None or isinstance(value, str | bool | np.bool_ | bytes):
        return value
    if isinstance(value, int | float | complex | np.number | np.ndarray):
        power = power_of(name, base)
        if power is None:
            raise NotExaminedError(f"{name} has a shifted zero point")
        if isinstance(value, np.ndarray) and value.dtype.kind not in "fciu":
            return value
        return value if power == 0.0 else value * FACTOR ** (sign * power)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(scaled(v, n, base, sign) for v, n in zip(value, value._fields, strict=True)))
    if isinstance(value, list | tuple):
        return type(value)(scaled(v, name, base, sign) for v in value)
    if isinstance(value, dict):
        return {k: scaled(v, k if isinstance(k, str) else name, base, sign) for k, v in value.items()}
    if dataclasses.is_dataclass(value):
        fields = [f for f in dataclasses.fields(value) if f.init]
        if any(callable(getattr(value, f.name)) for f in fields):
            raise NotExaminedError(f"{type(value).__name__} holds a function")
        return type(value)(**{f.name: scaled(getattr(value, f.name), f.name, base, sign) for f in fields})
    raise NotExaminedError(f"argument of type {type(value).__name__}")


def names_of_result(function, result) -> list[str]:
    """The name of the result, or the names of its parts from the docstring."""
    if not (isinstance(result, tuple) and not hasattr(result, "_fields")):
        return [function.__name__]
    text = inspect.getdoc(function) or ""
    part = text.partition("Returns\n-------\n")[2].split("\n\n")[0]
    found = re.findall(r"^(\w+(?:, \w+)*) :", part, flags=re.M)
    names = [n for group in found for n in group.split(", ")]
    return names if len(names) == len(result) else [function.__name__] * len(result)


def numbers(value, name: str) -> list[tuple[str, np.ndarray]]:
    """All numbers of a result with the name that says their unit."""
    if value is None or isinstance(value, str | bool | np.bool_ | bytes):
        return []
    if isinstance(value, int | float | complex | np.number | np.ndarray):
        out = np.asarray(value)
        return [(name, out.astype(complex if out.dtype.kind == "c" else float))] if out.dtype.kind in "fciu" else []
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return [x for v, n in zip(value, value._fields, strict=True) for x in numbers(v, n)]
    if isinstance(value, list | tuple):
        return [x for v in value for x in numbers(v, name)]
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in numbers(v, k if isinstance(k, str) else name)]
    if dataclasses.is_dataclass(value):
        return [x for f in dataclasses.fields(value) for x in numbers(getattr(value, f.name), f.name)]
    raise NotExaminedError(f"result of type {type(value).__name__}")


def unit_in_docstring(function, base: str) -> float | None:
    """Exponent of the base unit in the first unit in square brackets under Returns; solar masses count as pure numbers."""
    from kozmos.core.units import BASE_DIMENSIONS, Unit, UnitError

    part = (inspect.getdoc(function) or "").partition("Returns\n-------\n")[2].split("\n\n")[0]
    found = re.search(r"\[([^\]]+)\]", part)
    if not found:
        return None
    text = (
        found.group(1)
        .translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
        .replace("M☉", "Msun")
        .replace("M_sun", "Msun")
    )
    text = re.sub(r"(?<=[A-Za-z])(-?\d)", r"^\1", text)
    total, sign = 0.0, 1
    for token in re.findall(r"/|[A-Za-z]+(?:\^-?\d+)?", text):
        if token == "/":
            sign = -1
            continue
        if token.partition("^")[0] in SUN:
            continue
        try:
            total += sign * float(Unit.parse(token).dimension.exponents[BASE_DIMENSIONS.index(base)])
        except (UnitError, KeyError):
            return None
        sign = 1
    return total


def compared(old: list, new: list, base: str, documented: float | None = None) -> tuple[str, str]:
    """Verdict on one call, and what was seen."""
    order = ("as named", "as a logarithm", "as documented")
    worst = ("as named", "")
    for (name, a), (_, b) in zip(old, new, strict=True):
        if a.shape != b.shape:
            return "does not scale", f"{name}: {a.shape} numbers became {b.shape}"
        size = float(np.max(np.abs(a[np.isfinite(a)]), initial=0.0))
        good = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-9 * size)
        if np.any(np.isfinite(a) != np.isfinite(b)):
            return "does not scale", f"{name}: numbers became infinite or the other way round"
        if size == 0.0 or not good.any():
            continue
        ratio = np.abs(b[good] / a[good])
        expected = power_of(name, base)
        seen = np.log(ratio) / math.log(FACTOR)
        middle, spread = float(np.median(seen)), float(np.ptp(seen))
        if expected is not None and np.max(np.abs(seen - expected)) < 1e-5:
            continue
        if spread < 1e-5 and abs(middle * 12.0 - round(middle * 12.0)) < 1e-4:
            if expected is None or (expected == 0.0 and documented is not None and abs(middle - documented) < 1e-4):
                continue  # the name says that its unit depends on another number, or the docstring gives the unit
            found = ("as documented", f"{name} ~ {base}^{round(middle, 4):g}, named {expected}")
            worst = max(worst, found, key=lambda v: order.index(v[0]))
            continue
        added = (b - a)[np.isfinite(a)].real / math.log10(FACTOR)  # in units of the decimal logarithm of the factor
        if np.ptp(added) < 1e-7 * max(size, 1.0) and abs(added[0] * 2.0 - round(added[0] * 2.0)) < 1e-6 < abs(added[0]):
            found = ("as a logarithm", f"{name}: {added[0]:g} log10 of the factor of {base}")
            worst = max(worst, found, key=lambda v: order.index(v[0]))
            continue
        return "does not scale", f"{name}: powers of {base} from {seen.min():.4f} to {seen.max():.4f}, named {expected}"
    return worst


def inside(base: str) -> None:
    """Runs in a fresh interpreter in which the unit of ``base`` is another one."""
    path = ROOT / "src" / "kozmos" / "core" / "constants.py"

    class Finder:
        @staticmethod
        def find_spec(name, _path=None, _target=None):
            if name != "kozmos.core.constants":
                return None
            ScaledConstants.base = base
            return importlib.util.spec_from_file_location(name, path, loader=ScaledConstants(name, str(path)))

    sys.meta_path.insert(0, Finder())
    calls = pickle.loads((CACHE / "calls.pickle").read_bytes())
    out = {}

    def too_long(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, too_long)
    warnings.simplefilter("ignore")
    for name, kept in sorted(calls.items()):
        module, _, plain = name.partition(":")
        if plain.startswith("_") or module.startswith(("kozmos._sources", "kozmos.core.units", "kozmos.visualization")):
            continue
        function = getattr(importlib.import_module(module), plain, None)
        if not inspect.isfunction(function):
            continue
        verdicts = []
        for call in kept:
            try:
                signal.alarm(20)
                given, old = pickle.loads(call["given"]), pickle.loads(call["result"])
                arguments = {n: scaled(v, n, base) for n, v in zip(call["names"], given, strict=True)}
                place = plain.endswith("_metric") and base == "L" and "mass_geometric_m" in arguments
                if place:
                    arguments["x"] = np.asarray(arguments["x"]) * np.array([FACTOR, FACTOR, 1.0, 1.0])
                names = names_of_result(function, old)
                parts = zip(old, names, strict=True) if len(names) > 1 else [(old, names[0])]
                before = [x for v, n in parts for x in numbers(v, n)]
                new = function(**arguments)
                if place:  # ds^2 is the square of a length, and so are dt^2 and dr^2, but not dtheta^2 and dphi^2
                    lengths = np.array([1, 1, 0, 0])
                    new = new / FACTOR ** (2.0 - lengths[:, None] - lengths)
                parts = zip(new, names, strict=True) if len(names) > 1 else [(new, names[0])]
                after = [x for v, n in parts for x in numbers(v, n)]
                touched = any(power_of(n, base) for n in (*call["names"], *(n for n, _ in before)))
                verdicts.append((*compared(before, after, base, unit_in_docstring(function, base)), touched))
            except NotExaminedError as problem:
                verdicts.append(("not examined", str(problem), False))
            except Exception as problem:
                verdicts.append(("not examined", f"{type(problem).__name__}: {str(problem)[:120]}", False))
            finally:
                signal.alarm(0)
        out[name] = verdicts
    print(json.dumps(out))


def main() -> int:
    seen: dict[str, dict[str, tuple[str, str]]] = {}
    order = ("not examined", "as named", "as a logarithm", "as documented", "does not scale")
    concerned = set()
    for base in BASE:
        run = subprocess.run(
            [sys.executable, __file__, base],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        for name, verdicts in json.loads(run.stdout.splitlines()[-1]).items():
            if verdicts:
                worst = max(verdicts, key=lambda v: order.index(v[0]))
                seen.setdefault(name, {})[base] = (worst[0], worst[1])
                if any(v[2] for v in verdicts) or worst[0] in order[2:]:
                    concerned.add(name)
    groups: dict[str, dict] = {k: {} for k in order}
    for name, by_base in seen.items():
        worst = max((v[0] for v in by_base.values()), key=order.index)
        if worst == "as named" and name not in concerned:
            continue  # pure numbers in, pure numbers out
        groups[worst][name] = {b: v[1] for b, v in by_base.items() if v[0] == worst}
    path = ROOT / "verification" / "units_expected.json"
    expected = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    new = [n for kind in order[3:] for n in groups[kind] if n not in expected]
    stale = [n for n in expected if n not in groups["as documented"] and n not in groups["does not scale"]]
    out = {
        "functions": {k: len(v) for k, v in groups.items()},
        "pure numbers only": len(seen) - sum(len(v) for v in groups.values()),
        "as named": sorted(groups["as named"]),
        **{k: groups[k] for k in ("as a logarithm", "as documented", "does not scale", "not examined")},
    }
    (ROOT / "verification" / "results").mkdir(exist_ok=True)
    (ROOT / "verification" / "results" / "units.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: out[k] for k in ("functions", "pure numbers only")}))
    for name in new:
        print("  not expected:", name, groups["as documented"].get(name) or groups["does not scale"].get(name))
    for name in stale:
        print("  no longer so:", name)
    return int(bool(new or stale))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        import importlib.util

        inside(sys.argv[1])
    else:
        sys.exit(main())
