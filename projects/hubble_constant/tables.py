"""Numbers and tables of the paper in ``papers/hubble_constant`` and of README.md, from the records in ``results`` alone.

python tables.py        # writes numbers.tex, tables/*.tex and the table between the marks in README.md
"""

from __future__ import annotations

import json

import numpy as np
from common import HERE, RESULTS, ROOT, read
from late import LATE, LateUniverse

PAPER = ROOT / "papers" / "hubble_constant"
EARLY = {
    "standard": ("standard", "Std"),
    "any spectrum": ("any positive primordial spectrum", "Spec"),
    "any ionization": ("any monotone ionization history", "Ion"),
    "standard, with ACT and SPT": ("standard", "StdG"),
    "any ionization, with ACT and SPT": ("any monotone ionization history", "IonG"),
}
GROUPS = {
    "Planck 2018": ("standard", "any spectrum", "any ionization"),
    "Planck 2018, ACT DR6 and SPT-3G D1": ("standard, with ACT and SPT", "any ionization, with ACT and SPT"),
}
LATER = {
    "LCDM": ("\\lcdm", "L"),
    "w0wa": ("\\form", "W"),
    "every |w| <= 1": ("every $-1\\le w\\le1$", "A"),
    "every -3 < w < 1": ("every $-3<w<1$", "B"),
}


def interval(low: float, best: float, high: float) -> str:
    """A value with its two errors, or with one if they are the same after rounding."""
    up, down = f"{high - best:.1f}", f"{best - low:.1f}"
    return f"{best:.1f}\\pm{up}" if up == down else f"{best:.1f}^{{+{up}}}_{{-{down}}}"


def fits() -> dict:
    """chi-square without and with the ladder, and its rise, for every pair that has been fitted."""
    record, out = read("joint"), {}
    for early in EARLY:
        for late in LATE:
            pair = [record.get(f"{early} | {late} | {w} ladder") for w in ("without", "with")]
            if all(pair):
                out[early, late] = (*pair, max(pair[1]["chi2"] - pair[0]["chi2"], 0.0))
    return out


def into_readme(found: dict) -> None:
    """The same table in Markdown, between the two marks."""
    head = ("early universe", "ΛCDM", "w₀ + wₐ z/(1 + z)", "every −1 ≤ w ≤ 1", "every −3 < w < 1")
    words = {"any spectrum": "any positive primordial spectrum", "any ionization": "any monotone ionization history",
             "standard, with ACT and SPT": "standard",
             "any ionization, with ACT and SPT": "any monotone ionization history"}  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * 5]
    for title, members in GROUPS.items():
        lines.append(f"| *{title}* | | | | |")
        for early in members:
            cells = [found.get((early, w)) for w in LATE]
            text = ["—" if c is None else f"{c[2]:.1f} ({c[2] ** 0.5:.1f})" for c in cells]
            lines.append(f"| {words.get(early, early)} | " + " | ".join(text) + " |")
    path = HERE / "README.md"
    before, rest = path.read_text(encoding="utf-8").split("<!-- table from tables.py -->\n")
    _, after = rest.split("<!-- end of the table -->\n")
    marks = ("<!-- table from tables.py -->\n", "<!-- end of the table -->\n")
    path.write_text(before + marks[0] + "\n".join(lines) + "\n" + marks[1] + after, encoding="utf-8")


def main() -> None:
    lines = ["% written by projects/hubble_constant/tables.py; do not edit"]

    def put(name: str, text: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{text}}}}}")

    found = fits()
    for (early, late), (without, with_, rise) in found.items():
        tag = EARLY[early][1] + LATER[late][1]
        put(f"rise{tag}", f"{rise:.1f}")
        put(f"sigma{tag}", f"{rise**0.5:.1f}")
        put(f"free{tag}", f"{without['chi2']:.1f}")
        put(f"horizon{tag}", f"{without['sound horizon']:.1f}")
        put(f"horizonladder{tag}", f"{with_['sound horizon']:.1f}")
        put(f"hubbleladder{tag}", f"{with_['history']['hubble_constant']:.1f}")
        put(f"sky{tag}", f"{without['chi2 Planck']:.1f}")
        put(f"skyladder{tag}", f"{with_['chi2 Planck'] - without['chi2 Planck']:.1f}")
        put(f"lateladder{tag}", f"{with_['chi2 late'] - without['chi2 late']:.1f}")
        plain = found.get(("standard, with ACT and SPT" if tag.startswith("IonG") else "standard", late))
        if plain is not None and not tag.startswith("Std"):
            put(f"gain{tag}", f"{plain[0]['chi2'] - without['chi2']:.1f}")
        put(f"dragladder{tag}", f"{with_['z drag']:.0f}")
        put(f"lastladder{tag}", f"{with_['z decoupling']:.0f}")
        put(f"baryonsladder{tag}", f"{with_['parameters']['omega_b']:.4f}")
        put(f"matterladder{tag}", f"{with_['parameters']['omega_bc']:.3f}")
        put(f"weak{tag}", f"{with_['weak limits'] - without['weak limits']:.1f}")

    ladder = read("ladder")
    whole = ladder["published ladder"]
    put("hubbleline", f"{whole['H0']:.2f}\\pm{whole['error']:.2f}")
    free = ladder["relation of the Cepheids"]["decreasing, 25 numbers"]
    put("hubblefree", interval(*free["H0"]))
    put("gainfree", f"{free['gain over the straight line']:.0f}")
    put("chancefree", f"{free['probability of such a gain by chance']:.3f}")
    for name, tag in (("straight", "line"), ("decreasing", "free")):
        put(f"planck{tag}", f"{ladder['against Planck in LCDM'][name]['sigma']:.1f}")

    put("weakmost", f"{max(f['weak limits'] for f in read('joint').values() if f['early'].startswith('any ion')):.1f}")
    fit = found["any ionization", "every |w| <= 1"][1]
    place = [fit["ln distance"], fit["parameters"]["omega_bc"], fit["sound horizon"]]
    redshift, density = LateUniverse(fit["late"], True).dark_energy(place)
    for z, tag in ((1.0, "one"), (2.3, "two")):
        put(f"grow{tag}", f"{np.interp(z, redshift, density):.1f}")

    seen = read("where_to_look")["fitted to Planck, seen by ACT and SPT"]
    put("groundstandard", f"{seen['standard | LCDM | without ladder']['total']:.0f}")
    put("groundrival", f"{seen['any ionization | LCDM | with ladder']['total']:.0f}")
    put("groundrivalA", f"{seen['any ionization | every |w| <= 1 | with ladder']['total']:.0f}")
    put("groundrivalB", f"{seen['any ionization | every -3 < w < 1 | with ladder']['total']:.0f}")
    forecast = read("where_to_look")["any ionization | LCDM | with ladder"]
    put("forecast", f"{forecast['the goal of the Simons Observatory | all']['3000']:.0f}")

    horizon = read("horizon")
    for late, entry in horizon["late universe"].items():
        low, high = entry["chi2 + 1"]
        value, tag = entry["r_d [Mpc]"], LATER[late][1]
        put(f"ruler{tag}", interval(low, value, high))
        put(f"rulercost{tag}", f"{entry['rise of chi-square with the horizon of Planck']:.1f}")
        put(f"rulersigma{tag}", f"{entry['rise of chi-square with the horizon of Planck'] ** 0.5:.1f}")
    put("rulerplanck", f"{horizon['Planck in LCDM'][0]:.2f}\\pm{horizon['Planck in LCDM'][1]:.2f}")

    for kind, tag in (("field", "field"), ("nec", "nec")):
        content = json.loads((RESULTS / "certificates" / f"ladder_{kind}.json").read_text(encoding="utf-8"))
        price = content["claimed lower bound"] - content["chi2 of a history of the class without the ladder"]
        put(f"proved{tag}", f"{np.floor(100.0 * price) / 100.0:.2f}")
        put(f"provedsigma{tag}", f"{np.floor(100.0 * price**0.5) / 100.0:.2f}")

    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = []
    for title, members in GROUPS.items():
        rows.append(("\\addlinespace\n" if rows else "") + f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for early in members:
            cells = [
                f"{found[early, w][2]:.1f} ({found[early, w][2] ** 0.5:.1f})" if (early, w) in found else "---"
                for w in LATE
            ]
            rows.append(f"\\quad {EARLY[early][0]} & " + " & ".join(cells) + " \\\\")
    head = "early universe & " + " & ".join(LATER[w][0] for w in LATE) + " \\\\"
    table = ["\\begin{tabular}{lcccc}", "\\toprule", head, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    (PAPER / "tables" / "price.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    into_readme(found)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
