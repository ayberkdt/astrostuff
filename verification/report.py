"""Write the tables of ``README.md`` in this folder from the records in ``results``.

python verification/report.py            # rewrites what stands between the marks
python verification/report.py --check    # changes nothing; fails if the page does not say what the records say
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "README.md"


def read(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf-8"))


def number(value: float, error: list[float] | tuple[float, float]) -> str:
    """A value with its error, both to the two leading digits of the larger error."""
    up, down = error
    largest = max(up, down)
    if largest == 0.0:
        return f"{value:.4g}".replace("-", "\u2212")
    places = max(0, 1 - math.floor(math.log10(largest)))
    text = f"{value:.{places}f}"
    text += (
        f" \u00b1 {up:.{places}f}"
        if math.isclose(up, down, rel_tol=0.05)
        else f" +{up:.{places}f} \u2212{down:.{places}f}"
    )
    return text.replace("-", "\u2212")


UNIT = {
    "arcsec per century": "\u2033 per century", "mas/yr": "mas/yr", "1e-15": "10\u207b\u00b9\u2075", "1e-12": "10\u207b\u00b9\u00b2",
    "arcmin": "arcmin", "microarcsec": "\u00b5as", "Gyr": "Gyr", "mass fraction": "of the mass",
    "1e-5 of hydrogen": "10\u207b\u2075 of H", "1e-10 of hydrogen": "10\u207b\u00b9\u2070 of H", "km/s/Mpc": "km/s/Mpc",
    "1e-5 per Mpc^3 and year": "10\u207b\u2075 /Mpc\u00b3/yr", "1e10 suns": "10\u00b9\u2070 M\u2299", "km/s": "km/s",
}  # fmt: skip


def _key(source: str) -> str:
    return ", ".join(dict.fromkeys(re.findall(r"\[\w+\]", source)))


def _table(head: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:" if h.startswith(">") else "---" for h in head[1:]]
    lines = ["| " + " | ".join(h.lstrip(">") for h in head) + " |", "| " + " | ".join(align) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def predictions() -> str:
    rows = []
    for r in read("measurements")["predictions"]:
        far = abs(r["deviations"]) > 2.0
        off = f"{r['deviations']:+.1f}".replace("-", "\u2212")
        rows.append([
            r["name"], f"{number(r['measured'], r['error'])}", f"{number(r['predicted'], r['error of the prediction'])}",
            UNIT[r["unit"]], f"**{off}**" if far else off, _key(r["source"]),
        ])  # fmt: skip
    return _table(["Quantity", ">measured", ">predicted", "unit", ">deviation / \u03c3", "measured by"], rows)


def data_sets() -> str:
    rows = []
    for r in read("measurements")["data sets"]:
        p = r["probability"]
        rows.append([
            r["name"], f"{r['chi2']:.1f}", str(r["numbers"] - r["free"]), f"{p:.4f}" if p > 0.999 or p < 0.01 else f"{p:.2f}",
            _key(r["source"]), r["note"],
        ])  # fmt: skip
    return _table(["Data", ">\u03c7\u00b2", ">degrees of freedom", ">probability", "source", "what is left free"], rows)


def repeated() -> str:
    rows = []
    for r in read("measurements")["repeated"]:
        printed, found = r["printed"], r["found"]
        known = found[1] is not None and math.isfinite(found[1])
        places = max(len(f"{v!r}".partition(".")[2]) for v in printed)  # as many digits as the source prints
        here = f"{found[0]:.{places}f}" + (f" \u00b1 {found[1]:.{places}f}" if known else "")
        rows.append([r["name"], f"{printed[0]:.{places}f} \u00b1 {printed[1]:.{places}f}", here, _key(r["source"])])
    return _table(["Analysis", ">printed", ">found here", "source"], rows)


def convergence() -> str:
    rows = []
    for name, r in read("convergence").items():
        promise = {"tolerance": "error follows the tolerance", "digits per node": "exponential"}.get(r["promised"])
        seen = f"{r['observed']:.2f}" if r["promised"] != "digits per node" else f"{r['observed']:.2g} digits per node"
        rows.append([
            name, r["compared with"], promise or f"order {r['promised']}", seen, f"{r['relative error'][-1]:.0e}",
        ])  # fmt: skip
    return _table(["Solver", "compared with", "promised", ">observed", ">smallest error"], rows)


def _share(r: dict) -> str:
    low, high = r["95 % interval"]
    return f"{r['found']} of {r['errors']}, {100 * r['share']:.1f} % ({100 * low:.1f} to {100 * high:.1f})"


def planted() -> str:
    first, second, third = read("planted_1"), read("planted_2"), read("planted_3")
    then = first["with the tests of that time"]
    rows = [
        ["lot 1, when it was drawn", _share(then["in the code"]), _share(then["in tables"]), ""],
        ["lot 1, after tests had been written for what was missed", _share(first["in the code"]), _share(first["in tables"]),
         str(first["change nothing"])],
        ["**lot 2, drawn afterwards**", _share(second["in the code"]), _share(second["in tables"]),
         str(second["change nothing"])],
        ["**lot 3, a sample, drawn after more tests had been written**", _share(third["in the code"]),
         _share(third["in tables"]), str(third["change nothing"])],
    ]  # fmt: skip
    names = {
        "comparison": "a comparison turned round", "forgotten": "a term forgotten", "function": "a wrong function, `sin` for `cos`",
        "name": "one variable for another", "number": "a digit wrong", "operation": "`+` for `\u2212`, `*` for `/`",
        "order": "the order of a difference or a quotient", "sign": "a sign lost",
    }  # fmt: skip
    kinds = [[names[k], _share(r)] for k, r in second["by kind"].items()]
    return "\n\n".join((
        _table(["Errors", "found in the code", "found in tables of numbers", ">change nothing"], rows),
        _table(["Kind of error, lot 2", "found"], kinds),
    ))  # fmt: skip


def units() -> str:
    r = read("units")
    f = r["functions"]
    return _table(["Outcome", ">functions"], [
        ["the result changes as its unit says", str(f["as named"] + f.get("as a logarithm", 0))],
        ["it changes as the documentation says, the name carries no unit", str(f.get("as documented", 0))],
        ["it does not scale, for a known reason (`units_expected.json`)", str(f.get("does not scale", 0))],
        ["only numbers without a unit go in and come out", str(r["pure numbers only"])],
        ["not examined: takes files, functions or objects", str(f["not examined"])],
    ])  # fmt: skip


def careless() -> str:
    r = read("careless")
    rows = [[k, str(v)] for k, v in r["exceptions"].items()]
    return _table([f"What the caller does ({r['functions']} functions)", ">exceptions"], rows)


BLOCKS = {
    "predictions": predictions, "data sets": data_sets, "repeated": repeated, "convergence": convergence, "planted": planted,
    "units": units, "careless": careless,
}  # fmt: skip


def written(text: str) -> str:
    """The page with every block made anew."""
    for name, make in BLOCKS.items():
        begin, end = f"<!-- begin {name} -->", f"<!-- end {name} -->"
        if text.count(begin) != 1 or text.count(end) != 1:
            raise SystemExit(f"the marks of the block {name!r} are missing")
        before, _, rest = text.partition(begin)
        text = f"{before}{begin}\n{make()}\n{end}{rest.partition(end)[2]}"
    return text


def main() -> int:
    text = PAGE.read_text(encoding="utf-8")
    new = written(text)
    if "--check" in sys.argv[1:]:
        if new != text:
            print("verification/README.md does not agree with the records: run python verification/report.py")
        return int(new != text)
    PAGE.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
