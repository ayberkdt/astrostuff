"""Numbers and tables of the paper in ``papers/hubble_constant`` and of README.md, from the records in ``results`` alone.

python tables.py        # writes numbers.tex, tables/*.tex and the table between the marks in README.md
"""

from __future__ import annotations

import json

import numpy as np
import resolution
from common import HERE, RESULTS, ROOT, read
from late import LATE, LateUniverse
from scipy.stats import norm

PAPER = ROOT / "papers" / "hubble_constant"
EARLY = {
    "standard": ("standard", "Std"),
    "any spectrum": ("any primordial spectrum", "Spec"),
    "any ionization": ("any ionization history", "Ion"),
    "standard, with ACT and SPT": ("standard", "StdG"),
    "any ionization, with ACT and SPT": ("any ionization history", "IonG"),
    "standard, own lensing": ("standard", "StdO"),
    "any ionization, own lensing": ("any ionization history", "IonO"),
    "any ionization, with deuterium": ("any ionization history", "IonD"),
    "standard, all data": ("standard", "StdE"),
    "any ionization, all data": ("any ionization history", "IonE"),
    "a field that does not turn, all data": ("early field that does not turn", "FieldE"),
    "an axion-like field, all data": ("early axion-like field", "AxionE"),
    "a field in any potential, all data": ("early field in any potential", "PotE"),
}
GROUPS = {
    "Planck 2018": ("standard", "any spectrum", "any ionization"),
    "Planck 2018, lensing as strong as the history makes it": ("standard, own lensing", "any ionization, own lensing"),
    "Planck 2018 and the abundance of deuterium": ("any ionization, with deuterium",),
    "Planck 2018, ACT DR6 and SPT-3G D1": ("standard, with ACT and SPT", "any ionization, with ACT and SPT"),
    "everything: also the lensing map of ACT, deuterium, and lensing from the history": (
        "standard, all data", "any ionization, all data", "a field that does not turn, all data",
        "an axion-like field, all data", "a field in any potential, all data",
    ),
}  # fmt: skip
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
             "standard, with ACT and SPT": "standard", "standard, own lensing": "standard",
             "any ionization, with ACT and SPT": "any monotone ionization history",
             "any ionization, own lensing": "any monotone ionization history",
             "any ionization, with deuterium": "any monotone ionization history", "standard, all data": "standard",
             "any ionization, all data": "any monotone ionization history",
             "a field that does not turn, all data": "an early scalar field that does not turn round",
             "an axion-like field, all data": "an early axion-like field",
             "a field in any potential, all data": "an early scalar field in any potential"}  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * 5]
    for title, members in GROUPS.items():
        lines.append(f"| *{title}* | | | | |")
        for early in members:
            cells = [found.get((early, w)) for w in LATE]
            text = ["—" if c is None else f"{c[2]:.1f} ({c[2] ** 0.5:.1f})" for c in cells]
            lines.append(f"| {words.get(early, early)} | " + " | ".join(text) + " |")
    between("table from tables.py", "end of the table", lines)


def between(begin: str, end: str, lines: list[str]) -> None:
    """Replace what stands between two marks in README.md."""
    path, marks = HERE / "README.md", (f"<!-- {begin} -->\n", f"<!-- {end} -->\n")
    before, rest = path.read_text(encoding="utf-8").split(marks[0])
    _, after = rest.split(marks[1])
    path.write_text(before + marks[0] + "\n".join(lines) + "\n" + marks[1] + after, encoding="utf-8")


WORLDS = ("the real data", "a wrong ladder", "an early field", "another recombination")
ROWS = (
    ("price of the ladder", "standard, all data", "standard"),
    ("price of the ladder", "any ionization, all data", "any ionization history"),
    ("price of the ladder", "an axion-like field, all data", "early axion-like field"),
    ("gain without the ladder", "any ionization, all data", "any ionization history"),
    ("gain without the ladder", "an axion-like field, all data", "early axion-like field"),
)


def made_up(worlds: dict) -> tuple[list[str], list[str]]:
    """The table of the made-up worlds, in Markdown and in LaTeX. A dash: not computed."""
    markdown = ["| | " + " | ".join(WORLDS) + " |", "|---|" + "---|" * len(WORLDS)]
    latex = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & " + " & ".join(name.replace("the real", "real") for name in WORLDS) + " \\\\", "\\midrule"]  # fmt: skip
    titles = {
        "price of the ladder": "Price of the ladder",
        "gain without the ladder": "Gain over standard, without the ladder",
    }
    before = None
    for what, early, words in ROWS:
        if what != before:
            markdown.append(f"| *{titles[what]}* |" + " |" * len(WORLDS))
            latex.append(
                ("\\addlinespace\n" if before else "") + f"\\multicolumn{{5}}{{l}}{{\\emph{{{titles[what]}}}}} \\\\"
            )
            before = what
        found = [worlds.get(name, {}).get(early) for name in WORLDS]
        cells = ["\u2014" if row is None else f"{abs(row[what]):.1f}" for row in found]
        markdown.append(f"| {words} | " + " | ".join(cells) + " |")
        latex.append(f"\\quad {words} & " + " & ".join(c.replace("\u2014", "---") for c in cells) + " \\\\")
    return markdown, [*latex, "\\bottomrule", "\\end{tabular}"]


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
        kind = early if early in ("standard", "any spectrum", "any ionization") else early.split(", ")[0]
        plain = found.get(("standard" + early.removeprefix(kind), late))
        if plain is not None and not tag.startswith("Std"):
            put(f"gain{tag}", f"{plain[0]['chi2'] - without['chi2']:.1f}")
        put(f"dragladder{tag}", f"{with_['z drag']:.0f}")
        put(f"lastladder{tag}", f"{with_['z decoupling']:.0f}")
        put(f"baryonsladder{tag}", f"{with_['parameters']['omega_b']:.4f}")
        put(f"matterladder{tag}", f"{with_['parameters']['omega_bc']:.3f}")
        put(f"weak{tag}", f"{with_['weak limits'] - without['weak limits']:.1f}")
        put(f"lenses{tag}", f"{with_['parameters']['lensing']:.2f}")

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
    z = np.concatenate([[1.0, 2.3], np.geomspace(2.33, 1000.0, 2000)])
    density, share = LateUniverse(fit["late"], True).dark_energy(place, z)
    put("growone", f"{density[0]:.1f}")
    put("growtwo", f"{density[1]:.1f}")
    put("sharemost", f"{100.0 * share.max():.0f}")
    put("sharewhere", f"{z[np.argmax(share)]:.1f}")

    everything = [entry for name, entry in read("whole").items() if " | " in name]
    changes = [
        abs(
            entry.get("with a free strength of the lensing", entry["with the lensing of the history"]) - entry["stored"]
        )
        for entry in everything
    ]
    put("wholemost", f"{max(changes):.1f}")
    for late, tag in (("every |w| <= 1", "A"), ("every -3 < w < 1", "B")):
        price = found["any ionization, own lensing", late][2]
        for ladder, sign in (("with", 1.0), ("without", -1.0)):
            entry = read("whole")[f"any ionization, own lensing | {late} | {ladder} ladder"]
            price += sign * (entry["with the lensing of the history"] - entry["stored"])
        put(f"explicit{tag}", f"{price:.1f}")
        put(f"sigmaexplicit{tag}", f"{price**0.5:.1f}")
    again = read("whole")["any ionization | every |w| <= 1 | with ladder"]
    put("wholeshift", f"{abs(again['with a free strength of the lensing'] - again['stored']):.1f}")
    put("wholeneeded", f"{again['strength of the lensing that is needed, over that of the history']:.2f}")
    put(
        "wholepenalty", f"{again['with the lensing of the history'] - again['with a free strength of the lensing']:.0f}"
    )

    seen = read("where_to_look")["fitted to Planck, seen by ACT and SPT"]
    put("groundstandard", f"{seen['standard | LCDM | without ladder']['total']:.0f}")
    put("groundrival", f"{seen['any ionization | LCDM | with ladder']['total']:.0f}")
    put("groundrivalA", f"{seen['any ionization | every |w| <= 1 | with ladder']['total']:.0f}")
    put("groundrivalB", f"{seen['any ionization | every -3 < w < 1 | with ladder']['total']:.0f}")
    forecast = read("where_to_look")["any ionization | LCDM | with ladder"]
    put("forecast", f"{forecast['the goal of the Simons Observatory | all']['3000']:.0f}")

    paid = read("who_pays")
    for name, entry in paid["deuterium"].items():
        early, late, ladder = name.split(" | ")
        if ladder == "with ladder":
            put(f"deuterium{EARLY[early][1]}{LATER[late][1]}", f"{abs(entry['off [sigma]']):.1f}")
    short = {"supernovae": "supernovae", "oscillations": "oscillations", "Planck": "planck", "ACT": "act",
             "SPT-3G": "spt", "lensing map": "map", "deuterium": "deut"}  # fmt: skip
    for early in ("standard, all data", "any ionization, all data", "a field in any potential, all data"):
        pair = [paid["chi2"][f"{early} | LCDM | {ladder} ladder"] for ladder in ("without", "with")]
        for name, tag in short.items():
            put(f"pay{tag}{EARLY[early][1]}", f"{pair[1][name] - pair[0][name]:.1f}")
        put(f"paysky{EARLY[early][1]}", f"{sum(pair[1][k] - pair[0][k] for k in ('Planck', 'ACT', 'SPT-3G')):.1f}")
    for ladder, tag in (("without ladder", "free"), ("with ladder", "")):
        entry = paid["field"][f"a field in any potential, all data | LCDM | {ladder}"]
        put(f"fieldshare{tag}", f"{100.0 * entry['largest share']:.1f}")
        put(f"fieldwhere{tag}", f"{round(entry['redshift'], -2):.0f}")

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

    simulated = read("simulations")
    put("simulated", f"{simulated['data sets']}")
    for late, tag in (("every |w| <= 1", "A"), ("every -3 < w < 1", "B")):
        put(f"simmean{tag}", f"{simulated[late]['mean']:+.2f}")
        put(f"simwidth{tag}", f"{simulated[late]['standard deviation']:.2f}")

    worlds, calibration = read("worlds"), read("calibration")
    tag = {"standard, all data": "Std", "any ionization, all data": "Ion", "an axion-like field, all data": "Axion"}
    for world, name in (("a wrong ladder", "wrong"), ("an early field", "early"), ("another recombination", "other")):
        for early, row in worlds[world].items():
            put(f"{name}{tag[early]}", f"{abs(row['price of the ladder']):.1f}")
            put(f"{name}gain{tag[early]}", f"{abs(row['gain without the ladder']):.1f}")
            put(f"{name}hubble{tag[early]}", f"{row['hubble constant'][1]:.1f}")
        put(f"{name}hubbletrue", f"{worlds['truth'][world]['hubble_constant']:.1f}")
    # the largest chi-square that is left where the truth belongs to the class and the data have no noise
    left = {}
    for world in worlds["truth"]:
        stored = json.loads((RESULTS / "worlds" / world / "joint.json").read_text(encoding="utf-8"))
        for early, row in worlds[world].items():
            if row["holds the truth"]:
                fit = stored[f"{early} | LCDM | {'without' if world == 'a wrong ladder' else 'with'} ladder"]
                left[world, early] = fit["chi2"] - fit["weak limits"]
    pulled = left.pop(("another recombination", "any ionization, all data"))
    put("closureleft", f"{pulled:.2f}")
    put("closurebest", f"{max(left.values()):.2f}")
    put("ladderoffset", f"{abs(calibration['error of the ladder that explains the price [mag]']):.2f}")

    def percent(share: float) -> str:
        exact = 100.0 * share + 1e-9  # a half is rounded up
        return f"{exact:.1f}" if share >= 0.0095 else f"{exact:.2f}"

    drawn = calibration["worlds"]
    put("draws", f"{drawn['standard']['draws']:,}".replace(",", "\\,"))
    for sigma, name in (("1 sigma", "one"), ("2 sigma", "two"), ("3 sigma", "three")):
        put(f"beyond{name}", percent(drawn["standard"]["price, any ionization"]["beyond"][sigma]["share"]))
    gain = calibration["gain without ladder"]
    put("chancegain", percent(gain["probability by chance"]))
    put("chancegainsigma", f"{gain['standard deviations']:.1f}")
    put("chancegainsimple", percent(gain["probability for chi-square with 11 degrees"]))
    put("wrongprice", percent(drawn["a wrong ladder"]["price, any ionization"]["as small as seen"]["share"]))
    put("wronggain", percent(drawn["a wrong ladder"]["gain with ladder"]["as large as seen"]["share"]))
    put("seengain", f"{calibration['seen']['gain with ladder']:.1f}")
    put("otherprice", percent(drawn["another recombination"]["price, standard"]["as large as seen"]["share"]))
    rare = drawn["another recombination"]["price, any ionization"]["as large as seen"]["share"]
    put("otherpriceion", percent(rare))
    put("otherpriceionsigma", f"{norm.isf(rare / 2.0):.1f}")
    field = read("by_chance")
    none, wrong, there = (
        field["worlds"][name]
        for name in (
            "no field, a ladder that is right",
            "no field, a wrong ladder",
            "an early field, a ladder that is right",
        )
    )
    gain, price = field["gain without ladder"], field["price of a ladder that is right, if there is a field"]
    put("fieldchance", percent(gain["probability"]))
    put("fieldchancesigma", f"{gain['standard deviations']:.1f}")
    put("fieldchancesimple", percent(gain["probability for chi-square with 3 degrees"]))
    put("onlyfield", percent(price["probability"]))
    put("onlyfieldsigma", f"{price['standard deviations']:.1f}")
    put("pairs", f"{field['pairs of mass and angle']}")
    for sigma, name in (("1 sigma", "one"), ("2 sigma", "two"), ("3 sigma", "three")):
        put(f"fieldbeyond{name}", percent(there["price, field"]["beyond"][sigma]["share"]))
        put(f"nofieldbeyond{name}", percent(none["price, field"]["beyond"][sigma]["share"]))
    put("fieldwrongprice", percent(wrong["price, field"]["as small as seen"]["share"]))
    put("fieldtruegain", percent(there["gain without ladder"]["as small as seen"]["share"]))
    put("fieldtrueprice", percent(there["price, standard"]["as large as seen"]["share"]))
    linear = field["linear model"]
    put("lineargain", f"{linear['the real data']['gain without ladder']:.1f}")
    put("linearprice", f"{linear['the real data']['price, field']:.1f}")
    put("linearearly", f"{linear['an early field, a ladder that is right']['gain without ladder']:.1f}")
    put("linearwrong", f"{linear['no field, a wrong ladder']['price, field']:.1f}")
    moved, prices = resolution.changes(read("resolution"))
    put("finer", f"{np.max(np.abs(moved)):.2f}")
    put("finerprice", f"{np.max(np.abs(prices)):.2f}")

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
    markdown, latex = made_up(worlds)
    between("worlds from tables.py", "end of the worlds", markdown)
    (PAPER / "tables" / "worlds.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
