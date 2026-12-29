"""Figure of this project, from ``results/limits.json`` and the tables.

python figures.py        # writes figures/star_formation_history.png at the top of the repository
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from tables import INFRARED, STELLAR_MASS, ULTRAVIOLET

from kozmos.star_formation import madau_dickinson_rate

HERE = Path(__file__).resolve().parent
GALLERY = HERE.parents[1] / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#e3e3e3"

installed = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"], "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c4c4c4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9.5, "savefig.dpi": 200,
    }
)  # fmt: skip


def main() -> None:
    record = json.loads((HERE / "results" / "limits.json").read_text(encoding="utf-8"))
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained", width_ratios=(1.25, 1.0))

    band = np.array([[z, a, b] for z, a, b in record["histories with one maximum, chi-square + 4"] if b is not None])
    left.fill_between(band[:, 0], np.maximum(band[:, 1], 1e-4), band[:, 2], color=BAND, linewidth=0, step=None,
                      label="every history with one maximum")  # fmt: skip
    z = np.linspace(0.0, 8.4, 400)
    left.plot(z, madau_dickinson_rate(z), color=INK, linewidth=1.2, linestyle=(0, (4, 3)), label="fitting formula")
    for table, color, marker, name in ((ULTRAVIOLET, BLUE, "o", "ultraviolet"), (INFRARED, ORANGE, "s", "infrared")):
        rows = np.array([row for rows in table.values() for row in rows])
        middle, value = 0.5 * (rows[:, 0] + rows[:, 1]), 10.0 ** rows[:, 2]
        up, down = 10.0 ** (rows[:, 2] + rows[:, 3]) - value, value - 10.0 ** (rows[:, 2] - rows[:, 4])
        left.errorbar(middle, value, yerr=[down, up], xerr=0.5 * (rows[:, 1] - rows[:, 0]), fmt=marker, color=color,
                      markersize=4.5, linewidth=1.0, markeredgecolor="white", markeredgewidth=0.6, label=name)  # fmt: skip
    left.set_yscale("log")
    left.set_xlim(0.0, 8.5)
    left.set_ylim(4e-3, 0.42)
    left.set_xlabel("redshift")
    left.set_ylabel("star formation rate [solar masses / yr / Mpc$^3$]")
    left.set_title("Stars formed per year")
    left.legend(loc="upper right")

    names = list(STELLAR_MASS)
    for offset, table, color, marker in ((0.13, "ultraviolet", BLUE, "o"), (-0.13, "infrared", ORANGE, "s")):
        for i, survey in enumerate(names):
            entry = record["seen over formed"][f"{survey} | {table} | positive"]
            low, high = entry["range (chi-square + 4)"]
            y = len(names) - 1 - i + offset
            right.plot([low or 0.25, high], [y, y], color=color, linewidth=2.0, solid_capstyle="round")
            right.plot(entry["best factor"], y, marker, color=color, markersize=7, markeredgecolor="white")
            if low is None:
                right.annotate("", (0.235, y), (0.27, y), arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6})
    right.axvline(1.0, color=INK, linewidth=1.0)
    right.annotate("all stars seen", (1.0, 4.42), xytext=(5, 0), textcoords="offset points", fontsize=9.5, color=MUTED)
    right.set_yticks(range(len(names)), names[::-1])
    right.tick_params(axis="y", colors=INK, length=0)
    right.grid(axis="y", visible=False)
    right.set_xlim(0.2, 1.5)
    right.set_ylim(-0.5, 4.75)
    right.set_xlabel("mass of the stars seen / mass that was formed")
    right.set_title("Four of five surveys see fewer stars than were formed")
    figure.savefig(GALLERY / "star_formation_history.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
