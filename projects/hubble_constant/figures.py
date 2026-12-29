"""Figure of this project and of its paper, from the records in ``results`` alone.

python figures.py        # writes figures/hubble_constant.png at the top of the repository and a PDF for the paper
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, read
from late import LATE
from matplotlib import font_manager

BLUE, ORANGE, TEAL, AMBER = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9e8fb"
LABEL = {"LCDM": "cosmological constant", "w0wa": "w$_0$ + w$_a$ z / (1 + z)", "every |w| <= 1": "every \u22121 \u2264 w \u2264 1",
         "every -3 < w < 1": "every \u22123 < w < 1"}  # fmt: skip
STYLE = dict(zip(LATE, ((BLUE, "o"), (AMBER, "^"), (TEAL, "D"), (ORANGE, "s")), strict=True))
EARLY = {
    "standard": "standard early universe",
    "any spectrum": "any primordial spectrum",
    "any ionization": "any ionization history",
    "any ionization and spectrum": "both",
}

installed = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"], "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c4c4c4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9.5, "mathtext.fontset": "custom", "mathtext.it": FAMILY, "mathtext.rm": FAMILY, "savefig.dpi": 200,
    }
)  # fmt: skip


def price() -> dict[tuple[str, str], float]:
    """Square root of the rise of chi-square by the ladder, for every pair that has been fitted."""
    record = read("joint")
    out = {}
    for early in EARLY:
        for late in LATE:
            names = [f"{early} | {late} | {which} ladder" for which in ("without", "with")]
            if all(n in record for n in names):
                rise = record[names[1]]["chi2"] - record[names[0]]["chi2"]
                out[early, late] = max(rise, 0.0) ** 0.5
    return out


def main() -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained", width_ratios=(1.15, 1.0))
    found = price()
    rows = [e for e in EARLY if any(k[0] == e for k in found)]
    for i, early in enumerate(rows):
        for j, late in enumerate(LATE):
            if (early, late) in found:
                color, marker = STYLE[late]
                y = len(rows) - 1 - i + 0.24 - 0.16 * j
                left.plot([0.0, found[early, late]], [y, y], color=color, linewidth=1.6)
                left.plot(found[early, late], y, marker, color=color, markersize=7, markeredgecolor="white",
                          label=LABEL[late] if i == 0 else None)  # fmt: skip
    left.set_yticks(range(len(rows)), [EARLY[e] for e in rows[::-1]])
    left.tick_params(axis="y", colors=INK, length=0)
    left.grid(axis="y", visible=False)
    left.set_xlim(0.0, 6.5)
    left.set_ylim(-0.55, len(rows) - 0.4)
    left.set_xlabel("tension with the distance ladder [standard deviations]")
    left.set_title("The price of the ladder, whatever is given up")
    figure.legend(loc="outside upper left", ncols=4, handletextpad=0.3, columnspacing=1.6)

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
                   ha="right", va="center", fontsize=9.5, color=MUTED)  # fmt: skip
    right.set_yticks(range(1, len(names) + 1), [LABEL[n] for n in names[::-1]])
    right.tick_params(axis="y", colors=INK, length=0)
    right.grid(axis="y", visible=False)
    right.set_ylim(-0.2, len(names) + 0.6)
    right.set_xlim(129.0, 149.0)
    right.set_xticks([130, 135, 140, 145])
    right.set_xlabel("sound horizon [Mpc]")
    right.set_title("The sound horizon, asked of the late universe alone")
    figure.savefig(ROOT / "figures" / "hubble_constant.png", bbox_inches="tight", facecolor="white")
    folder = ROOT / "papers" / "hubble_constant" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / "hubble_constant.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(figure)
    for (early, late), value in found.items():
        print(f"{early:28s} {late:18s} {value:.2f}")
    print(np.round([record["late universe"][n]["r_d [Mpc]"] for n in names], 2))


if __name__ == "__main__":
    main()
