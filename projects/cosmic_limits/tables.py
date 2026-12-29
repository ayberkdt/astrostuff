"""Numbers and tables of the paper and the supplement, written from the records in ``results/``.

Usage: python projects/cosmic_limits/tables.py

Writes ``papers/cosmic_limits/numbers.tex`` (one command for every number in the text) and ``papers/cosmic_limits/tables/*.tex``.
A number that is missing here is not in the paper.
"""

from __future__ import annotations

import json

import numpy as np
from common import CURRENT, RESULTS, ROOT, SAMPLES

PAPER = ROOT / "papers" / "cosmic_limits"
SHORT = {
    "none": "None",
    "Pantheon+": "Pan",
    "Union3.1": "Uni",
    "DES-Dovekie": "Dov",
    "Union3": "OldUni",
    "DES-SN5YR": "OldDes",
}
NAME = {
    "none": "DESI + CMB", "Pantheon+": "\\quad + Pantheon+", "Union3.1": "\\quad + Union3.1", "DES-Dovekie": "\\quad + DES-Dovekie",
    "Union3": "\\quad + Union3", "DES-SN5YR": "\\quad + DES-SN5YR",
}  # fmt: skip
RANGES = ("0.1-0.51", "0.51-0.934", "0.934-1.321", "1.321-2.33")
VARIATION = {
    "baseline": "as in table~\\ref{tab:cost}",
    "prior as printed": "$\\omega_{bc}$ as printed",
    "D_H as an average over the bin": "$D_H$ averaged over the bins",
    "open universe, Omega_k h^2 = 0.001": "open, $\\Omega_kh^2=0.001$",
    "closed universe, Omega_k h^2 = -0.001": "closed, $\\Omega_kh^2=-0.001$",
    "neutrinos 0.12 eV": "neutrinos, 0.12\\,eV",
    "without BGS": "without $z=0.30$",
    "without LRG1": "without $z=0.51$",
    "without LRG2": "without $z=0.71$",
    "without LRG3+ELG1": "without $z=0.93$",
    "without ELG2": "without $z=1.32$",
    "without QSO": "without $z=1.48$",
    "without Lya": "without $z=2.33$",
    "no information on the matter density": "error of $\\omega_{bc}$ 0.01",
    "drift of the magnitudes, 0.05 per ln(1 + z)": "magnitudes drift, 0.05",
    "drift of the magnitudes, 0.1 per ln(1 + z)": "magnitudes drift, 0.1",
    "supernovae at z > 0.1 only": "supernovae at $z>0.1$",
}
SPECTRA = {
    "spectra": "spectra",
    "spectra, lensing": "\\quad + reconstructed lensing",
    "spectra, lensing, growth": "\\quad + lensing, growth rate",
    "spectra, free smoothing": "spectra, smoothing free",
    "spectra, lensing, growth, free smoothing": "\\quad + lensing, growth rate",
}
UNIVERSE = {
    "constant w above -1": "constant $w>-1$",
    "w0wa across -1": "$w_0w_a$ across $-1$",
    "drop of the density at low redshift": "drop of the density",
    "oscillating w": "oscillating $w$",
    "supernova magnitudes with a step": "step in the magnitudes",
    "matter density off by two standard deviations": "matter density off by $2\\sigma$",
}


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def number(value: float, digits: int) -> str:
    """A number for mathematics mode, with a real minus sign and without a negative zero."""
    text = f"{value:.{digits}f}"
    return text[1:] if float(text) == 0.0 and text.startswith("-") else text


def m(value: float, digits: int) -> str:
    return f"${number(value, digits)}$"


def table(name: str, columns: str, head: list[str], rows: list[list[str]]) -> None:
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" if row else "\\addlinespace" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    macro: dict[str, str] = {}
    price, atlas, twins, design = read("price"), read("atlas"), read("twins"), read("design")
    chance, system, blind = read("calibration"), read("systematics"), read("blind")
    verify, forms, spectrum, symmetry, baseline = (
        read("verify"), read("representations"), read("spectrum"), read("symmetry"), read("baseline"),
    )  # fmt: skip

    # ---- cost of the limits on w
    rows, more = [], []
    for name in SAMPLES:
        e = price["corrected"][name]
        lcdm = e["LCDM"]
        gain = {
            "field": e["field"]["chi2"] - lcdm,
            "nec": e["without the upper limit on w"]["chi2"] - lcdm,
            "wide": e["wide"]["chi2"] - lcdm,
            "form": e["w0wa"] - lcdm,
        }
        floor = e["floor that equals w0wa"]
        rows.append(
            [NAME[name], m(gain["form"], 2), m(gain["field"], 2), m(gain["nec"], 2), m(gain["wide"], 2), m(floor, 3)]
        )
        if name in CURRENT:
            for key, value in gain.items():
                macro[f"gain{key}{SHORT[name]}"] = number(value, 1)
                macro[f"size{key}{SHORT[name]}"] = number(-value, 1)
                macro[f"exact{key}{SHORT[name]}"] = number(value, 3)
            macro[f"floor{SHORT[name]}"] = number(floor, 2)
        if name == "DES-Dovekie":
            rows.append([])
    table(
        "cost", "lrrrrr", ["Data", "$w_0w_a$", "$-1\\le w\\le1$", "$-1\\le w$", "$-3\\le w\\le1$", "least $w_-$"], rows
    )
    floors = sorted({float(k) for k in price["corrected"]["none"]["floors"]}, reverse=True)
    for w in floors:
        row = [m(w, 3)]
        for name in CURRENT:
            e = price["corrected"][name]
            value = {float(k): v for k, v in e["floors"].items()}[w]
            row.append(m((value["chi2"] if isinstance(value, dict) else value) - e["LCDM"], 3))
        more.append(row)
    table("floors", "rrrrr", ["$w_-$", *(NAME[n].replace("\\quad ", "") for n in CURRENT)], more)

    # ---- distance of the twins
    rows = []
    for title, group in (
        ("preferred", "distance of the preferred universe"),
        ("published", "distance of the published universe"),
    ):
        for name, e in twins[group].items():
            w0, wa = e["w0, wa"]
            near = e["distance from the closest field"]
            power = 100.0 * e["largest power at 5 per cent false alarms"]
            shrink = e["factor by which all errors must shrink for a distance of 3 and of 5"]
            rows.append(
                [
                    NAME[name],
                    title,
                    f"$({number(w0, 2)}, {number(wa, 2)})$",
                    m(e["distance from LCDM"], 2),
                    m(near, 2),
                    m(power, 0),
                    m(shrink[1], 1),
                ]
            )
            if title == "preferred":
                macro[f"twin{SHORT[name]}"] = number(near, 1)
                macro[f"twinexact{SHORT[name]}"] = number(near, 2)
                macro[f"power{SHORT[name]}"] = number(power, 0)
                macro[f"strict{SHORT[name]}"] = number(100.0 * e["largest power at 0.27 per cent false alarms"], 0)
                macro[f"fromlcdm{SHORT[name]}"] = number(e["distance from LCDM"], 1)
            else:
                macro[f"published{SHORT[name]}"] = number(near, 1)
        rows.append([])
    table(
        "twins",
        "llcrrrr",
        ["Data", "universe", "$(w_0,w_a)$", "$\\Lambda$CDM", "field", "power [\\%]", "for $5\\sigma$"],
        rows[:-1],
    )
    pair = twins["distance of the preferred universe"]["DES-Dovekie"]["closest field"]  # the one in the figure
    macro["twindm"] = number(100.0 * pair["largest difference of D_M / r_d at z >= 0.05"], 1)
    macro["twindh"] = number(100.0 * pair["largest difference of D_H / r_d at z >= 0.05"], 1)

    # ---- mean equation of state
    rows, ratios = [], []
    for name in CURRENT[1:]:
        for i, key in enumerate(RANGES):
            form = atlas["w0wa"][name][key]
            wide, narrow = atlas["mean w"][name]["wide"][key], atlas["mean w"][name]["field"][key]
            limit = wide["any method, truth w0wa"]["equivalent error"]
            limit_field = narrow["any method, truth LCDM"]["equivalent error"]
            ratios.append(limit / form["error"])
            low, high = wide["range at 1"]
            low4, high4 = wide["range at 4"]
            a, b = narrow["range at 1"]
            z = key.replace("-", "\\,--\\,").replace("0.934", "0.93").replace("1.321", "1.32")
            rows.append(
                [NAME[name].replace("\\quad ", "") if i == 0 else "", z, f"${number(form['mean'], 2)}\\pm{number(form['error'], 3)}$",
                 f"$[{number(low, 2)},{number(high, 2)}]$", f"$[{number(low4, 2)},{number(high4, 2)}]$", m(limit, 2),
                 f"$[{number(a, 2)},{number(b, 2)}]$", m(limit_field, 2)]
            )  # fmt: skip
        rows.append([])
    table(
        "atlas",
        "llcccrcr",
        ["Data", "redshift", "within $w_0w_a$", "$\\Delta\\chi^2=1$", "$\\Delta\\chi^2=4$", "any", "field, $1$", "any"],
        rows[:-1],
    )
    macro["ratiolow"], macro["ratiohigh"] = number(min(ratios), 0), number(max(ratios), 0)
    for kind, word in (("floor -1.2", "Narrow"), ("floor -1.5", "Middle")):
        limits, share = [], []
        for name in CURRENT[1:]:
            for key in RANGES:
                limit = atlas["mean w"][name][kind][key]["any method, truth LCDM"]["equivalent error"]
                limits.append(limit)
                share.append(1.0 - (atlas["w0wa"][name][key]["error"] / limit) ** 2)
        macro[f"any{word}low"], macro[f"any{word}high"] = number(min(limits), 2), number(max(limits), 2)
        macro[f"share{word}"] = number(100.0 * min(share), 0)
    macro["shareWide"] = number(100.0 * (1.0 - 1.0 / min(ratios) ** 2), 0)
    limits = {
        key: [atlas["mean w"][n]["wide"][key]["any method, truth w0wa"]["equivalent error"] for n in CURRENT[1:]]
        for key in RANGES
    }
    for key, word in zip(RANGES, ("One", "Two", "Three", "Four"), strict=True):
        macro[f"anylow{word}"], macro[f"anyhigh{word}"] = number(min(limits[key]), 2), number(max(limits[key]), 2)
        errors = [atlas["w0wa"][n][key]["error"] for n in CURRENT[1:]]
        macro[f"formlow{word}"], macro[f"formhigh{word}"] = number(min(errors), 3), number(max(errors), 3)
    h0 = [atlas["other properties"][n]["field"]["H0 [km/s/Mpc]"]["range at 4"] for n in CURRENT[1:]]
    macro["hubblelow"], macro["hubblehigh"] = number(min(v[0] for v in h0), 1), number(max(v[1] for v in h0), 1)
    rows = []
    for name in CURRENT[1:]:
        for key in atlas["other properties"][name]["field"]:
            digits = 1 if key.startswith("H") else 3
            row = [
                NAME[name].replace("\\quad ", "") if not rows or rows[-1] == [] else "",
                key.replace(" [km/s/Mpc]", "")
                .replace("H0", "$H_0$")
                .replace("H(0.51)", "$H(0.51)$")
                .replace("H(2.33)", "$H(2.33)$")
                .replace("share of dark energy at z = ", "$\\Omega_X$ at ")
                .replace("ln of da/dt at 0.05 over da/dt at 0.706", "$\\ln[\\dot a(0.05)/\\dot a(0.71)]$")
                .replace("ln of da/dt at 0.05 over da/dt at 0.295", "$\\ln[\\dot a(0.05)/\\dot a(0.30)]$"),
            ]
            for kind in ("field", "wide"):
                e = atlas["other properties"][name][kind][key]
                for level in ("range at 1", "range at 4"):
                    row.append(f"$[{number(e[level][0], digits)},{number(e[level][1], digits)}]$")
            rows.append(row)
        rows.append([])
    table(
        "properties", "llcccc", ["Data", "property", "field, 1", "field, 4", "$w\\ge-3$, 1", "$w\\ge-3$, 4"], rows[:-1]
    )

    # ---- chance
    rows = []
    for name in CURRENT:
        e = chance["tests"][name]
        for truth in ("LCDM", "best field", "late thawing", "early thawing", "w0wa"):
            t = e[truth]
            rows.append(
                [NAME[name].replace("\\quad ", "") if truth == "LCDM" else "", {"LCDM": "$\\Lambda$CDM", "w0wa": "$w_0w_a$"}.get(truth, truth),
                 str(t["simulations"]), m(t["evolution: share at least as large as observed"], 3), m(t["evolution: quantiles 50, 95, 99.73"][1], 1),
                 m(t["phantom: share at least as large as observed"], 3), m(t["phantom: quantiles 50, 95, 99.73"][1], 1)]
            )  # fmt: skip
        rows.append([])
        macro[f"evolution{SHORT[name]}"] = number(e["LCDM"]["evolution: share at least as large as observed"], 2)
        fields = [
            e[t]["phantom: share at least as large as observed"]
            for t in ("LCDM", "best field", "late thawing", "early thawing")
        ]
        macro[f"phantom{SHORT[name]}"] = number(max(fields), 3 if max(fields) < 0.1 else 2)
        macro[f"bound{SHORT[name]}"] = number(e["bound with three degrees of freedom"], 2)
        macro[f"seen{SHORT[name]}"] = number(e["observed"]["phantom"], 1)
        reached = e["power against the best w0wa universe at 5 per cent"]
        macro[f"reached{SHORT[name]}"] = number(100.0 * reached, 0)
    table(
        "chance",
        "llrrrrr",
        ["Data", "truth", "number", "$p$ evolution", "95\\,\\%", "$p$ phantom", "95\\,\\%"],
        rows[:-1],
    )
    free = read("calibration_wide")["samples"]
    for name in CURRENT:
        macro[f"wideshare{SHORT[name]}"] = number(free[name]["share at least as large"], 2)
    macro["widelow"] = number(min(e["quantiles 16, 50, 84, 95"][1] for e in free.values()), 0)
    macro["widehigh"] = number(max(e["quantiles 16, 50, 84, 95"][1] for e in free.values()), 0)
    worst = max(
        chance["tests"][n][t]["phantom: quantiles 50, 95, 99.73"][1]
        for n in CURRENT
        for t in ("LCDM", "best field", "late thawing", "early thawing")
    )
    macro["worstquantile"] = number(worst, 1)
    rows = []
    for truth, e in chance["coverage"].items():
        for key, v in e.items():
            z, room = key.split(", room ")
            rows.append(
                [
                    {"LCDM": "$\\Lambda$CDM", "w0wa": "$w_0w_a$"}[truth],
                    z.replace("-", "\\,--\\,"),
                    room,
                    str(v["simulations"]),
                    m(100.0 * v["share that contains the truth"], 0),
                    m(v["median half range"], 2),
                ]
            )
    table(
        "coverage", "llrrrr", ["truth", "redshift", "$\\Delta\\chi^2$", "number", "coverage [\\%]", "half range"], rows
    )

    # ---- robustness
    rows = []
    labels = list(system["variations"]["DES-Dovekie"])
    for label in labels:
        row = [VARIATION[label]]
        for name in CURRENT:
            e = system["variations"][name].get(label)
            # Union3.1 is a curve through nodes: leaving out the lowest one does not leave out the nearby supernovae
            if e is None or "failed" in e or (name == "Union3.1" and "z > 0.1" in label):
                row += ["--", "--"]
            else:
                row += [m(e["field"], 1), m(e["w0wa"], 1)]
        rows.append(row)
    head = ["Variation", *(f"\\multicolumn{{2}}{{c}}{{{NAME[n].replace(chr(92) + 'quad ', '')}}}" for n in CURRENT)]
    table("robustness", "lrrrrrrrr", head, rows)

    # ---- the spectra of the microwave background
    full = read("spectra")
    rows = [["three numbers (table~\\ref{tab:cost})"]]
    for name in CURRENT:
        e = system["variations"][name]["baseline"]
        rows[0] += [m(e["field"], 1), m(e["w0wa"], 1)]
    for variant, text in SPECTRA.items():
        row = [text]
        for name in CURRENT:
            e = full["fits"][variant][name]
            row += [m(-e["best field"]["gain over LCDM"], 1), m(-e["w0wa"]["gain over LCDM"], 1)]
        rows.append(row)
    table("spectra", "lrrrrrrrr", ["Microwave background", *head[1:]], rows)
    everything, free = "spectra, lensing, growth", "spectra, lensing, growth, free smoothing"
    rows = []
    for name in CURRENT:
        e, t = full["fits"][everything][name], full["twins"][name]
        chances = [
            full["chance"][name][truth]["phantom: share at least as large as observed"]
            for truth in ("LCDM", "best field")
        ]
        statistic, bound = e["phantom statistic"], e["bound with three degrees of freedom"]
        least = e["least w that does as well as w0wa"]
        near, power = t["distance from the closest field"], 100.0 * t["largest power at 5 per cent false alarms"]
        rows.append(
            [NAME[name].replace("CMB", "spectra"), m(statistic, 1), m(max(chances), 3), m(bound, 2), m(least, 2), m(near, 2), m(power, 0),
             m(full["fits"][free][name]["phantom statistic"], 1),
             m(full["fits"]["spectra, free smoothing"][name]["phantom statistic"], 1)]
        )  # fmt: skip
        base = system["variations"][name]["baseline"]
        macro[f"basestat{SHORT[name]}"] = number(base["field"] - base["w0wa"], 1)
        macro[f"specstat{SHORT[name]}"] = number(statistic, 1)
        macro[f"specform{SHORT[name]}"] = number(e["w0wa"]["gain over LCDM"], 1)
        macro[f"specfield{SHORT[name]}"] = number(e["best field"]["gain over LCDM"], 1)
        macro[f"specchance{SHORT[name]}"] = number(max(chances), 3 if max(chances) < 0.1 else 2)
        macro[f"specbound{SHORT[name]}"] = number(bound, 2)
        macro[f"specfloor{SHORT[name]}"] = number(least, 2)
        macro[f"spectwin{SHORT[name]}"] = number(near, 1)
        macro[f"specpower{SHORT[name]}"] = number(power, 0)
        macro[f"freestat{SHORT[name]}"] = number(full["fits"][free][name]["phantom statistic"], 1)
        macro[f"freespectra{SHORT[name]}"] = number(
            full["fits"]["spectra, free smoothing"][name]["phantom statistic"], 1
        )
        macro[f"onlyspectra{SHORT[name]}"] = number(full["fits"]["spectra"][name]["phantom statistic"], 1)
        macro[f"onlyform{SHORT[name]}"] = number(full["fits"]["spectra"][name]["w0wa"]["gain over LCDM"], 1)
    table(
        "spectratest",
        "lrrrrrrrr",
        ["Data", "statistic", "$p$", "bound", "least $w_-$", "twins", "power [\\%]", "free", "free, spectra"],
        rows,
    )
    chances = [full["chance"][n]["LCDM"]["phantom: share at least as large as observed"] for n in CURRENT]
    bounds = [full["fits"][everything][n]["bound with three degrees of freedom"] for n in CURRENT]
    macro["chancelow"], macro["chancehigh"] = number(min(chances), 3), number(max(chances), 2)
    macro["boundlow"], macro["boundhigh"] = number(min(bounds), 2), number(max(bounds), 2)
    strength = full["checks"]["LCDM, spectra alone: strength of the smoothing and its error"]
    macro["strength"], macro["strengtherror"] = number(strength[0], 2), number(strength[1], 2)
    macro["ppfdifference"] = number(
        abs(np.subtract(*full["checks"]["chi2 of the best field without supernovae, PPF and fluid"])), 2
    )

    # ---- design
    rows = []
    for name, e in design["samples"].items():
        best = {q: int(np.argmax(e["one more measurement"][q])) for q in ("DH", "DM")}
        improved = e["one measurement improved"]
        rows.append(
            [NAME[name].replace("\\quad ", ""), m(e["distance now"], 2),
             f"${number(e['one more measurement']['DH'][best['DH']], 2)}$ ({e['redshift'][best['DH']]})",
             f"${number(e['one more measurement']['DM'][best['DM']], 2)}$ ({e['redshift'][best['DM']]})",
             m(improved["all supernovae"], 2), m(improved["matter density of the microwave background"], 2),
             m(improved["all acoustic oscillations"], 2)]
        )  # fmt: skip
        macro[f"designhubble{SHORT[name]}"] = number(e["one more measurement"]["DH"][best["DH"]], 2)
        macro[f"designsn{SHORT[name]}"] = number(improved["all supernovae"], 2)
        macro[f"designmatter{SHORT[name]}"] = number(improved["matter density of the microwave background"], 2)
    table(
        "design",
        "lrrrrrr",
        [
            "Data",
            "now",
            "new $D_H$ (at $z$)",
            "new $D_M$ (at $z$)",
            "SN$\\times\\frac12$",
            "$\\omega_{bc}\\times\\frac12$",
            "BAO$\\times\\frac12$",
        ],
        rows,
    )

    rows = []
    for name, e in design["samples"].items():
        for i, (error, values) in enumerate(e["D_H at z = 1.7 by relative error"].items()):
            rows.append(
                [
                    NAME[name].replace("\\quad ", "") if i == 0 else "",
                    m(100.0 * float(error), 2),
                    m(values[0], 2),
                    m(values[1], 2),
                ]
            )
    table(
        "precision",
        "lrrr",
        ["Data", "error of $D_H(1.7)$ [\\%]", "distance", "with $\\omega_{bc}\\times\\frac12$"],
        rows,
    )
    for error, word in (("0.01", "One"), ("0.0025", "Quarter")):
        values = [e["D_H at z = 1.7 by relative error"][error][0] for e in design["samples"].values()]
        macro[f"hubble{word}low"], macro[f"hubble{word}high"] = number(min(values), 1), number(max(values), 1)

    # ---- blind test
    rows = []
    for family, e in blind["summary"].items():
        a, b = e["ranges of the class that contain the truth"], e["ranges of the form that contain the truth"]
        rows.append(
            [
                UNIVERSE.get(family, family),
                str(e["universes"]),
                str(e["really phantom"]),
                str(e["phantom claimed"]),
                str(e["w0wa fit crosses -1"]),
                str(e["evolution claimed"]),
                f"{a[0]}/{a[1]}",
                f"{b[0]}/{b[1]}",
            ]
        )
    table(
        "blind",
        "lrrrrrrr",
        ["Universe", "drawn", "phantom", "claimed", "fit crosses", "evolution", "class", "form"],
        rows,
    )

    # ---- verification
    rows = []
    for name in CURRENT:
        e = verify["conic solver"][name]
        c = verify["CAMB"][name]
        rows.append(
            [NAME[name].replace("\\quad ", ""), m(e["certified value"], 4), m(e["conic solver by number of steps"]["600"], 4),
             f"${verify['minimum over the densities on a grid'][name]['local minima on the grid']}$",
             f"${1e4 * c['largest relative difference of the comoving distance [Mpc] to CAMB']:.1f}$",
             f"${1e4 * c['largest relative difference of c / H']:.1f}$"]
        )  # fmt: skip
    table(
        "verification",
        "lrrrrr",
        ["Data", "certified $\\chi^2$", "conic, 600 steps", "minima", "$D_M$ to CAMB", "$1/H$ to CAMB"],
        rows,
    )
    rows = []
    for name, e in forms["samples"].items():
        for kind in ("steps", "lines", "cubic"):
            values = dict(zip(forms["number of parameters of w"], e[kind], strict=False))
            rows.append(
                [
                    NAME[name].replace("\\quad ", "") if kind == "steps" else "",
                    kind,
                    *(m(values[k], 2) for k in (1, 2, 4, 6, 8, 16, 32)),
                    m(e["every function"], 2) if kind == "steps" else "",
                ]
            )
    table("forms", "llrrrrrrrr", ["Data", "form", "1", "2", "4", "6", "8", "16", "32", "all"], rows)
    six = [forms["samples"][n][k][3 + 1] for n in ("Pantheon+",) for k in ("steps", "lines", "cubic")]
    macro["sixlow"], macro["sixhigh"] = number(-max(six), 1), number(-min(six), 1)

    # ---- symmetry
    rows = []
    for name, e in symmetry["samples"].items():
        rows.append(
            [
                NAME[name].replace("\\quad ", ""),
                m(e["improvement of the best field of all"], 1),
                m(e["improvement of the symmetric family"], 1),
                m(100.0 * e["share"], 0),
                m(e["share f of the exponential"], 2),
                m(e["w today"], 2),
            ]
        )
    table("symmetry", "lrrrrr", ["Data", "best field", "symmetric", "share [\\%]", "$f$", "$w$ today"], rows)
    far = [r["distance of the closest symmetric universe"] for r in symmetry["other slopes"]["DES-Dovekie"]]
    macro["symmetryfar"] = number(max(far), 2)
    shares = [symmetry["samples"][n]["share"] for n in CURRENT[1:]]
    macro["sharelow"], macro["sharehigh"] = number(100.0 * min(shares), 0), number(100.0 * max(shares), 0)

    # ---- modes
    rows = []
    for name in CURRENT:
        e = spectrum["samples"][name]
        errors, seen = e["errors of the modes by grid"]["800"], e["evidence for every mode, in standard deviations"]
        rows.append(
            [
                NAME[name].replace("\\quad ", ""),
                *(f"${number(a, 2)}$ (${number(b, 1)}$)" for a, b in zip(errors[:6], seen[:6], strict=True)),
            ]
        )
    table("modes", "lcccccc", ["Data", "1", "2", "3", "4", "5", "6"], rows)
    rows = []
    for label, e in baseline["posterior"].items():
        row = [
            label.replace("BAO and ", "")
            .replace("microwave background, as printed", "CMB, as printed")
            .replace("microwave background, corrected", "CMB, corrected")
        ]
        for quantity, digits in (("omega_m", 3), ("w0", 3), ("wa", 2)):
            v = e[quantity]
            row.append(f"${number(v['mean'], digits)}\\pm{number(v['half of the 68 per cent interval'], digits)}$")
            row.append(f"${number(v['published mean'], digits)}\\pm{number(v['published half interval'], digits)}$")
        rows.append(row)
    table(
        "baseline",
        "lcccccc",
        ["DESI DR2 and", "$\\Omega_m$", "published", "$w_0$", "published", "$w_a$", "published"],
        rows,
    )
    rows = []
    for e in twins["pairs"]:
        a, b = (t["mean w"] for t in e["twins"])
        rows.append(
            [
                e["property"].replace("mean w between z = ", "").replace(" and ", "\\,--\\,"),
                f"${e['class'].replace('<=', chr(92) + 'le ').replace('.0', '')}$",
                m(e["distance between the twins"], 2),
                m(a, 2),
                m(b, 2),
            ]
        )
    table("pairs", "llrrr", ["redshift", "class", "distance", "$\\bar w$, first", "second"], rows)
    macro["printedgain"] = number(-baseline["best points"]["as printed"]["none"]["w0wa"]["delta_chi2"], 1)

    text = "% written by projects/cosmic_limits/tables.py; do not edit\n"
    text += "".join(f"\\newcommand{{\\{key}}}{{\\ensuremath{{{value}}}}}\n" for key, value in macro.items())
    (PAPER / "numbers.tex").write_text(text, encoding="utf-8")
    print(len(macro), "numbers,", len(list((PAPER / "tables").glob("*.tex"))), "tables")


if __name__ == "__main__":
    main()
