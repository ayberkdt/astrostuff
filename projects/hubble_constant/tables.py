"""Numbers and tables of the paper in ``papers/hubble_constant``, from the records in ``results`` alone.

python tables.py        # writes numbers.tex and tables/*.tex; a number that is missing there is not in the paper
"""

from __future__ import annotations

import json

import numpy as np
from common import RESULTS, ROOT, read
from late import LATE

PAPER = ROOT / "papers" / "hubble_constant"
EARLY = {
    "standard": ("standard", "Std"),
    "any spectrum": ("any positive primordial spectrum", "Spec"),
    "any ionization": ("any monotone ionization history", "Ion"),
    "any ionization and spectrum": ("both", "Both"),
}
LATER = {
    "LCDM": ("\\lcdm", "L"),
    "w0wa": ("\\form", "W"),
    "every |w| <= 1": ("every $-1\\le w\\le1$", "A"),
    "every -3 < w < 1": ("every $-3<w<1$", "B"),
}


def fits() -> dict:
    """chi-square without and with the ladder, and its rise, for every pair that has been fitted."""
    record, out = read("joint"), {}
    for early in EARLY:
        for late in LATE:
            pair = [record.get(f"{early} | {late} | {w} ladder") for w in ("without", "with")]
            if all(pair):
                out[early, late] = (*pair, max(pair[1]["chi2"] - pair[0]["chi2"], 0.0))
    return out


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
        put(f"planckladder{tag}", f"{with_['chi2 Planck'] - without['chi2 Planck']:+.1f}")
        put(f"dragladder{tag}", f"{with_['z drag']:.0f}")
        put(f"lastladder{tag}", f"{with_['z decoupling']:.0f}")
        put(f"baryonsladder{tag}", f"{with_['parameters']['omega_b']:.4f}")
        put(f"matterladder{tag}", f"{with_['parameters']['omega_bc']:.3f}")

    ladder = read("ladder")
    whole = ladder["published ladder"]
    put("hubbleline", f"{whole['H0']:.2f}\\pm{whole['error']:.2f}")
    free = ladder["relation of the Cepheids"]["decreasing, 25 numbers"]
    low, best, high = free["H0"]
    put("hubblefree", f"{best:.1f}^{{+{high - best:.1f}}}_{{-{best - low:.1f}}}")
    put("gainfree", f"{free['gain over the straight line']:.0f}")
    put("chancefree", f"{free['probability of such a gain by chance']:.3f}")
    for name, tag in (("straight", "line"), ("decreasing", "free")):
        put(f"planck{tag}", f"{ladder['against Planck in LCDM'][name]['sigma']:.1f}")

    horizon = read("horizon")
    for late, entry in horizon["late universe"].items():
        low, high = entry["chi2 + 1"]
        value, tag = entry["r_d [Mpc]"], LATER[late][1]
        put(f"ruler{tag}", f"{value:.1f}^{{+{high - value:.1f}}}_{{-{value - low:.1f}}}")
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
    for early, (text, _) in EARLY.items():
        cells = [
            f"{found[early, w][2]:.1f} ({found[early, w][2] ** 0.5:.1f})" if (early, w) in found else "---"
            for w in LATE
        ]
        rows.append(f"{text} & " + " & ".join(cells) + " \\\\")
    head = "early universe & " + " & ".join(LATER[w][0] for w in LATE) + " \\\\"
    table = ["\\begin{tabular}{lcccc}", "\\toprule", head, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    (PAPER / "tables" / "price.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
