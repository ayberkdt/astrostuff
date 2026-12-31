"""Figures of the verification, from the records in ``results`` alone.

python verification/figures.py        # writes three PNG files in figures/ at the top of the repository
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from report import UNIT, number, read

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEAL, AMBER = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEAR, FAR = "#191919", "#666666", "#e6e6e6", "#cfe1f8", "#e9f1fc"

installed = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"], "font.size": 9.5, "axes.titlesize": 10, "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c4c4c4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
        "savefig.dpi": 200,
    }
)  # fmt: skip


SHORT = (
    "Mercury, advance of the perihelion", "Gravity Probe B, drift of a gyroscope", "PSR J1738+0333, period of the orbit",
    "PSR J0348+0432, period of the orbit", "J0651+2844, period of the orbit", "Star S2, advance per orbit",
    "Sgr A*, diameter of the ring", "M87, diameter of the ring", "Age of the universe", "Helium of the first minutes",
    "Deuterium of the first minutes", "Lithium of the first minutes", "Hubble constant", "Supernovae of heavy stars",
    "Stars of the Milky Way", "Speed of the Sun's orbit",
)  # fmt: skip


def deviations() -> plt.Figure:
    """Sixteen predictions and what was measured."""
    rows = read("measurements")["predictions"]
    assert len(rows) == len(SHORT)
    figure, (axis, table) = plt.subplots(
        1, 2, figsize=(7.4, 4.9), layout="constrained", width_ratios=(1.0, 1.05), sharey=True
    )
    y = np.arange(len(rows))[::-1]
    axis.axvspan(-2.0, 2.0, color=FAR, zorder=0, linewidth=0)
    axis.axvspan(-1.0, 1.0, color=NEAR, zorder=0, linewidth=0)
    axis.axvline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    for row, at in zip(rows, y, strict=True):
        far = abs(row["deviations"]) > 2.0
        axis.plot([0.0, row["deviations"]], [at, at], color=ORANGE if far else BLUE, linewidth=1.6, zorder=2)
        axis.plot(
            row["deviations"], at, "D" if far else "o", color=ORANGE if far else BLUE, markersize=6.5,
            markeredgecolor="white", markeredgewidth=1.0, zorder=3,
        )  # fmt: skip
    axis.set_yticks(y, SHORT)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.grid(axis="y", visible=False)
    axis.set_xlim(-6.5, 14.0)
    axis.set_xticks([-6, -4, -2, 0, 2, 4, 6, 8, 10, 12])
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlabel("prediction less measurement, in units of their joint error", x=0.35)
    table.axis("off")
    table.set_xlim(0.0, 1.0)
    for x, title, words in (
        (0.0, "measured", [number(r["measured"], r["error"]) for r in rows]),
        (0.36, "predicted", [number(r["predicted"], r["error of the prediction"]) for r in rows]),
        (0.76, "", [UNIT[r["unit"]] for r in rows]),
    ):
        table.text(x, len(rows) - 0.3, title, color=MUTED, fontsize=9)
        for at, word in zip(y, words, strict=True):
            table.text(x, at, word, fontsize=8.8, va="center_baseline", color=INK if title else MUTED)
    return figure


BRIEF = {
    "spectrum of the microwave background": "microwave background",
    "perturbations of the early universe": "early perturbations",
    "geodesic around a black hole": "orbit near a black hole",
}


def convergence() -> plt.Figure:
    """The errors of sixteen solvers when the resolution grows, each against the slope that its method promises."""
    record = read("convergence")
    figure, axes = plt.subplots(4, 4, figsize=(7.4, 6.6), layout="constrained")
    for axis, (name, row) in zip(axes.flat, record.items(), strict=True):
        x, y = np.array(row["resolution"]), np.array(row["relative error"])
        exponential = row["promised"] == "digits per node"
        controlled = row["promised"] == "tolerance"
        if controlled:
            x = 1.0 / x
        axis.set_yscale("log")
        if not exponential:
            axis.set_xscale("log")
            order = -1.0 if controlled else float(row["promised"])
            middle = len(x) // 2
            axis.plot(x, y[middle] * (x / x[middle]) ** -order, "--", color=MUTED, linewidth=1.0, zorder=1)
        if controlled:
            axis.invert_xaxis()
        axis.plot(x, y, "o-", color=BLUE, linewidth=1.6, markersize=4.5, markeredgecolor="white", markeredgewidth=0.7)
        axis.set_title(BRIEF.get(name, name), fontsize=8.6)
        seen = f"{row['observed']:.2f}"
        words = {
            "digits per node": "falls exponentially",
            "tolerance": f"error ~ tolerance$^{{{seen}}}$",
        }.get(row["promised"], f"order {seen}, promised {row['promised']}")
        axis.text(0.98, 0.97, words, transform=axis.transAxes, fontsize=8, color=INK, ha="right", va="top",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})  # fmt: skip
        axis.tick_params(labelsize=7.5, length=2)
        axis.minorticks_off()
        below, above = np.floor(np.log10(y.min())), np.ceil(np.log10(y.max()))
        axis.set_ylim(10.0 ** (below - 0.2), 10.0 ** (above + 0.2 * (above - below)))
    figure.supylabel("relative error", fontsize=9.5)
    figure.supxlabel("number of steps, cells or nodes; tolerance where the solver chooses its steps", fontsize=9.5)
    return figure


def planted() -> plt.Figure:
    """The share of the planted errors that the tests found, for every package, with intervals of 95 %."""
    found = read("planted_2")
    rows = sorted(found["by package"].items(), key=lambda item: (item[1]["share"], item[1]["errors"]))
    figure, axis = plt.subplots(figsize=(7.4, 0.24 * len(rows) + 1.0), layout="constrained")
    whole = found["in the code"]
    axis.axvline(100.0 * whole["share"], color=MUTED, linewidth=1.0, linestyle="--", zorder=1)
    for at, (_, row) in enumerate(rows):
        low, high = (100.0 * v for v in row["95 % interval"])
        axis.plot([low, high], [at, at], color=BLUE, linewidth=1.6, solid_capstyle="butt", zorder=2)
        axis.plot(100.0 * row["share"], at, "o", color=BLUE, markersize=6.5, markeredgecolor="white", zorder=3)
        axis.text(102.5, at, f"{row['found']} of {row['errors']}", va="center", fontsize=8.6, color=MUTED)
    axis.set_yticks(range(len(rows)), [name.replace("_", " ") for name, _ in rows])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.grid(axis="y", visible=False)
    axis.set_xlim(min(40.0, 10.0 * math.floor(10.0 * min(r["95 % interval"][0] for _, r in rows))), 101.0)
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlabel("planted errors that a test noticed [%]; the dashed line is the whole library")
    return figure


def main() -> None:
    folder = ROOT / "figures"
    for name, draw in (("agreement", deviations), ("convergence", convergence), ("planted_errors", planted)):
        if name == "planted_errors" and not (ROOT / "verification" / "results" / "planted_2.json").exists():
            continue
        draw().savefig(folder / f"{name}.png")
        print(f"figures/{name}.png")


if __name__ == "__main__":
    main()
