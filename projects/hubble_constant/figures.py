"""Figures of this project and of its paper, from the records in ``results`` alone.

python figures.py        # writes three PNG files in figures/ at the top of the repository and three PDF files for the paper
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, read
from early import REDSHIFTS, EarlyUniverse, field_in_its_potential, field_share, universe
from joint import EARLY as MODELS
from late import LATE, LateUniverse
from matplotlib import font_manager

BLUE, ORANGE, TEAL, AMBER = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9e8fb"
LABEL = {"LCDM": "cosmological constant", "w0wa": "w$_0$ + w$_a$ z / (1 + z)", "every |w| <= 1": "every \u22121 \u2264 w \u2264 1",
         "every -3 < w < 1": "every \u22123 < w < 1"}  # fmt: skip
STYLE = dict(zip(LATE, ((BLUE, "o"), (AMBER, "^"), (TEAL, "D"), (ORANGE, "s")), strict=True))
GROUPS = {
    "Planck": {
        "standard": "standard early universe",
        "any spectrum": "any primordial spectrum",
        "any ionization": "any ionization history",
    },
    "Any ionization, Planck and also \u2026": {
        "any ionization, with deuterium": "the light elements",
        "any ionization, own lensing": "lenses made by the history",
        "any ionization, with ACT and SPT": "ACT and SPT-3G",
    },
    "Everything together": {
        "standard, all data": "standard early universe",
        "any ionization, all data": "any ionization history",
        "an axion-like field, all data": "early axion-like field",
        "a field in any potential, all data": "early field, any potential",
    },
}
VIOLET, GREEN, GRAY = "#6a4ce2", "#008a17", "#8a8a8a"
PAPER = {
    "facecolor": "white",
    "edgecolor": "none",
    "pad": 1.5,
}  # behind words, so that no line of the grid runs through them
WAYS = {  # the early universes that were fitted to all data
    "standard, all data": ("standard early universe", GRAY, "o"),
    "any ionization, all data": ("any ionization history", VIOLET, "s"),
    "a field in any potential, all data": ("early field, any potential", GREEN, "D"),
}

installed = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"], "font.size": 9.5, "axes.titlesize": 10, "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c4c4c4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9, "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.it": FAMILY, "mathtext.rm": FAMILY, "savefig.dpi": 200,
    }
)  # fmt: skip


def price() -> dict[tuple[str, str], float]:
    """Square root of the rise of chi-square by the ladder, for every pair that has been fitted."""
    record = read("joint")
    out = {}
    for early in (row for group in GROUPS.values() for row in group):
        for late in LATE:
            names = [f"{early} | {late} | {which} ladder" for which in ("without", "with")]
            if all(n in record for n in names):
                rise = record[names[1]]["chi2"] - record[names[0]]["chi2"]
                out[early, late] = max(rise, 0.0) ** 0.5
    return out


def price_and_ruler() -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.4, 6.6), layout="constrained", width_ratios=(1.2, 1.0))
    found = price()
    y, ticks = 0.0, {}
    for title, rows in GROUPS.items():
        y -= 0.55
        left.text(0.14, y, title, color=MUTED, fontsize=9, va="center", bbox=PAPER)
        for early, words in rows.items():
            y -= 0.75
            ticks[y] = words
            known = [late for late in LATE if (early, late) in found]
            for j, late in enumerate(known):
                color, marker = STYLE[late]
                here, first = y + 0.155 * (0.5 * (len(known) - 1) - j), early == "standard"
                left.plot([0.0, found[early, late]], [here, here], color=color, linewidth=1.6)
                left.plot(found[early, late], here, marker, color=color, markersize=6, markeredgecolor="white",
                          label=LABEL[late] if first else None)  # fmt: skip
        y -= 0.55
    left.set_yticks(list(ticks), list(ticks.values()))
    left.tick_params(axis="y", colors=INK, length=0)
    left.grid(axis="y", visible=False)
    left.set_xlim(0.0, 6.5)
    left.set_ylim(y + 0.1, -0.1)
    left.set_xlabel("tension with the ladder [standard deviations]")
    left.set_title("The price of the ladder,\nwhatever is given up")
    figure.legend(loc="outside upper left", ncols=4, handletextpad=0.3, columnspacing=1.4)

    record = read("horizon")
    names = list(LATE)
    for i, late in enumerate(names):
        entry = record["late universe"][late]
        color, marker = STYLE[late]
        y = len(names) - i
        right.plot(entry["chi2 + 4"], [y, y], color=color, linewidth=1.4)
        right.plot(entry["chi2 + 1"], [y, y], color=color, linewidth=4.0, solid_capstyle="round")
        right.plot(entry["r_d [Mpc]"], y, marker, color=color, markersize=7.5, markeredgecolor="white")
    centre, error = record["Planck in LCDM"]
    right.axvspan(centre - 2 * error, centre + 2 * error, color=BAND, linewidth=0)
    right.axvline(centre, color=INK, linewidth=1.0)
    right.annotate("Planck, with the\nstandard early universe", (centre, 0.25), xytext=(-12, 0), textcoords="offset points",
                   ha="right", va="center", fontsize=9, color=MUTED)  # fmt: skip
    right.set_yticks(range(1, len(names) + 1), [LABEL[n] for n in names[::-1]])
    right.tick_params(axis="y", colors=INK, length=0)
    right.grid(False)
    right.set_ylim(-0.2, len(names) + 0.6)
    right.set_xlim(129.0, 149.0)
    right.set_xticks([130, 135, 140, 145])
    right.set_xlabel("sound horizon [Mpc]")
    right.set_title("The sound horizon,\nasked of the late universe alone")
    save(figure, "hubble_constant")
    for (early, late), value in found.items():
        print(f"{early:34s} {late:18s} {value:.2f}")
    print(np.round([record["late universe"][n]["r_d [Mpc]"] for n in names], 2))


def rival() -> None:
    """The universe that reconciles Planck with the ladder, and where the maps from the ground tell it from the standard one."""
    name = "any ionization | every |w| <= 1 | with ladder"
    fit, record = read("joint")[name], read("where_to_look")
    model = EarlyUniverse(ionization=True)
    x = np.array(list(fit["parameters"].values()))
    figure = plt.figure(figsize=(7.4, 4.6), layout="constrained")
    changes, sky = figure.subfigures(1, 2, width_ratios=(1.0, 1.12), wspace=0.03)

    early, late = changes.subplots(2, 1, height_ratios=(1.2, 1.0))
    for history, color, style, label in ((np.zeros(REDSHIFTS.size), INK, "--", "standard recombination"),
                                         (x[model.ionization_part], BLUE, "-", "best with the ladder")):  # fmt: skip
        u = universe(model, np.concatenate([x[: -REDSHIFTS.size], history]))
        z = 1.0 / u.scale_factor - 1.0
        keep = (z > 600.0) & (z < 1700.0)
        early.plot(z[keep], u.electrons[keep], color=color, linestyle=style, linewidth=2.0, label=label)
    for axis in (early, late):
        axis.grid(False)  # words stand inside
    early.set_yscale("log")
    early.set_xlim(600.0, 1700.0)
    early.set_xlabel("redshift")
    early.set_ylabel("electrons per hydrogen")
    early.set_title("Two changes that Planck\nand the ladder accept together")
    early.legend(loc="lower right")
    place = [fit["ln distance"], fit["parameters"]["omega_bc"], fit["sound horizon"]]
    z = np.expm1(np.linspace(0.0, np.log(16.0), 1200))
    _, share = LateUniverse(fit["late"], True).dark_energy(place, z)
    late.plot(1.0 + z, 0.685 / (0.685 + 0.315 * (1.0 + z) ** 3), color=INK, linestyle="--", linewidth=2.0)
    late.plot(1.0 + z, share, color=BLUE, linewidth=2.0)
    late.set_xscale("log")
    ticks = np.array([0, 1, 2, 3, 5, 10, 15])
    late.set_xticks(1.0 + ticks, [str(t) for t in ticks])
    late.minorticks_off()
    late.set_xlim(1.0, 16.0)
    late.set_ylim(0.0, 0.75)
    late.annotate("no distances from here on", (3.33, 0.66), xytext=(5, 0), textcoords="offset points", fontsize=9,
                  color=MUTED)  # fmt: skip
    late.axvline(3.33, color=MUTED, linewidth=0.9)
    late.set_xlabel("redshift")
    late.set_ylabel("share of dark energy")

    rows = (("TT", "temperature"), ("TE", "temperature \u00d7 polarization"), ("EE", "polarization"))
    for axis, (spectrum, words) in zip(sky.subplots(3, 1, sharex=True, sharey=True), rows, strict=True):
        band = {k: np.array(v) for k, v in record[name]["bands of ACT and SPT"][spectrum].items()}
        axis.grid(False)
        axis.axhline(0.0, color=INK, linestyle="--", linewidth=1.4)
        axis.errorbar(band["multipole"], band["data"] / band["error"], np.ones(band["error"].size), fmt="o",
                      color="#8a8a8a", markersize=4, elinewidth=1.2, label="measured by ACT and SPT-3G")  # fmt: skip
        axis.plot(band["multipole"], band["rival"] / band["error"], color=BLUE, linewidth=2.0)
        axis.set_xlim(400.0, 3000.0)
        axis.set_ylim(-4.6, 4.6)
        axis.set_yticks([-3, 0, 3])
        axis.text(430.0, 4.3, words, va="top", color=MUTED, fontsize=9)
        if spectrum == "TT":
            axis.set_title("The same universe at small angles,\nminus the standard one")
            axis.legend(loc="lower left", borderaxespad=0.1)
        elif spectrum == "TE":
            axis.set_ylabel("difference / error")
    axis.set_xlabel("multipole")
    changes.align_ylabels()
    save(figure, "changed_recombination")


def everything() -> None:
    """The best scalar field for all data: its potential and its energy; and which measurement pays for the ladder."""
    fits, paid = read("joint"), read("who_pays")["chi2"]
    figure = plt.figure(figsize=(7.4, 4.9), layout="constrained")
    fields, prices = figure.subfigures(1, 2, width_ratios=(1.0, 1.0), wspace=0.03)
    hill, energy = fields.subplots(2, 1, height_ratios=(1.0, 1.15))
    z = np.geomspace(500.0, 2e5, 700)
    for name, ladder, color, style, words in (
        ("an axion-like field, all data", "with", "#b9b9b9", "-", "axion-like, with the ladder"),
        ("a field in any potential, all data", "without", GREEN, "--", "any potential, without the ladder"),
        ("a field in any potential, all data", "with", GREEN, "-", "any potential, with the ladder"),
    ):
        x = np.array(list(fits[f"{name} | LCDM | {ladder} ladder"]["parameters"].values()))
        u = universe(MODELS[name], x)
        motion = u.dark_energy
        potential, start = field_in_its_potential(MODELS[name], x)
        gone = start - motion.value if MODELS[name].axion else motion.value  # way from the start
        place = np.linspace(0.0, float(gone.max()), 300)
        height = potential(start - place if MODELS[name].axion else place)
        wide = 3.5 if color != GREEN else 2.0
        hill.plot(place, height / 1e9, color=color, linestyle=style, linewidth=wide, label=words)
        energy.plot(z, 100.0 * field_share(u, z), color=color, linestyle=style, linewidth=wide)
    for axis in (hill, energy):
        axis.grid(False)  # words stand inside
    hill.set_xlim(0.0)
    hill.set_ylim(0.0)
    hill.set_xlabel("way of the field [reduced Planck mass]")
    hill.set_ylabel("potential [10$^9$ \u03a9h\u00b2]")
    hill.set_title("The early scalar field\nthat is best for all data")
    energy.axvline(1090.0, color=MUTED, linewidth=0.9)
    energy.annotate("last\nscattering", (1090.0, 1.0), xycoords=("data", "axes fraction"), xytext=(5, -3),
                    textcoords="offset points", va="top", fontsize=9, color=MUTED)  # fmt: skip
    energy.set_xscale("log")
    energy.set_xlim(500.0, 1e5)
    energy.set_ylim(0.0, 18.0)
    energy.set_xlabel("redshift")
    energy.set_ylabel("share of all energy [%]")
    hill.legend(loc="upper right", borderaxespad=0.0, handlelength=1.6)
    fields.align_ylabels()

    axis = prices.subplots()
    rows = {"supernovae": "supernovae", "oscillations": "acoustic oscillations", "Planck": "Planck", "ACT": "ACT",
            "SPT-3G": "SPT-3G", "lensing map": "map of the lenses", "deuterium": "deuterium"}  # fmt: skip
    for j, (early, (words, color, marker)) in enumerate(WAYS.items()):
        pair = [paid[f"{early} | LCDM | {ladder} ladder"] for ladder in ("without", "with")]
        for i, row in enumerate(rows):
            rise, y = pair[1][row] - pair[0][row], len(rows) - 1 - i + 0.22 * (1 - j)
            axis.plot([0.0, rise], [y, y], color=color, linewidth=1.6)
            axis.plot(rise, y, marker, color=color, markersize=6, markeredgecolor="white",
                      label=words if i == 0 else None)  # fmt: skip
    axis.axvline(0.0, color=INK, linewidth=0.9)
    axis.set_yticks(range(len(rows)), list(rows.values())[::-1])
    axis.tick_params(axis="y", colors=INK, length=0)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("rise of \u03c7\u00b2 by the ladder")
    axis.set_title("Who pays for the ladder,\nwith a cosmological constant")
    axis.legend(loc="center right", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.2)
    save(figure, "everything_together")


def save(figure, name: str) -> None:
    figure.savefig(ROOT / "figures" / f"{name}.png", bbox_inches="tight", facecolor="white")
    folder = ROOT / "papers" / "hubble_constant" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    price_and_ruler()
    rival()
    everything()
