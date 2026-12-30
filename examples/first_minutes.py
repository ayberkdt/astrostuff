"""Figure: the first nuclei, computed from the density of the atoms alone.

Left: how the light elements form while the universe cools. Right: what is left of them for other densities, with the
abundances measured in old gas and the density that the microwave background gives. Writes ``figures/first_minutes.png``;
needs no data.

Usage:
    python examples/first_minutes.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from kozmos.nucleosynthesis import light_elements

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, VIOLET, INK, MUTED, GRID = (
    "#257de0",
    "#f47230",
    "#2f9e6e",
    "#8a63d2",
    "#191919",
    "#666666",
    "#e6e6e6",
)
CMB = (0.02237, 0.00015)  # density of the baryons times h^2 from the spectra of Planck 2018
DEUTERIUM = (2.527e-5, 0.030e-5)  # Cooke, Pettini and Steidel (2018): seven clouds of gas in front of quasars
HELIUM = (0.2453, 0.0034)  # Aver et al. (2021): dwarf galaxies with few heavy elements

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
    made = light_elements(CMB[0])
    print(
        f"helium {made.helium_fraction:.4f}, deuterium {made.deuterium:.3e}, helium-3 {made.helium3:.3e}, lithium-7 {made.lithium7:.2e}"
    )
    figure = plt.figure(figsize=(10.6, 4.9), layout="constrained")
    left, right = figure.subfigures(1, 2, width_ratios=(1.12, 1.0), wspace=0.04)

    axis = left.subplots()
    t = made.temperature_k / 1e9
    names = (("n", INK, "neutrons", 0), ("p", MUTED, "protons", 1), ("he4", BLUE, "helium-4", 5), ("d", ORANGE, "deuterium", 2),
             ("he3", GREEN, "helium-3", 4), ("t", GREEN, "tritium", 3), ("be7", VIOLET, "beryllium-7", 7), ("li7", VIOLET, "lithium-7", 6))  # fmt: skip
    for key, color, _, row in names:
        axis.plot(
            t, made.abundances[row], color=color, linewidth=1.9, linestyle="--" if key in ("t", "li7", "p") else "-"
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(20.0, 0.06)
    axis.set_ylim(1e-12, 3.0)
    axis.set_xticks([10.0, 1.0, 0.1], ["10", "1", "0.1"])
    axis.set_xlabel("temperature [billion kelvin], falling with time")
    axis.set_ylabel("nuclei per baryon")
    axis.set_title("In a few minutes nearly all neutrons end in helium")
    for text, x, y, color in (("protons", 0.18, 1.35, MUTED), ("helium-4", 0.18, 2.1e-2, BLUE), ("neutrons", 5.0, 3.6e-2, INK),
                              ("deuterium", 0.18, 7e-5, ORANGE), ("helium-3", 0.18, 3.2e-6, GREEN), ("tritium", 0.18, 2.3e-7, GREEN),
                              ("beryllium-7", 0.52, 8.0e-10, VIOLET), ("lithium-7", 0.20, 5.5e-12, VIOLET)):  # fmt: skip
        axis.text(x, y, text, color=color, fontsize=9.5)
    clock = axis.twiny()
    clock.set_xscale("log")
    clock.set_xlim(axis.get_xlim())
    moments = {
        "1 s": 1.0,
        "10 s": 10.0,
        "1 min": 60.0,
        "3 min": 180.0,
        "10 min": 600.0,
        "1 hour": 3600.0,
        "5 hours": 18000.0,
    }
    places = np.exp(np.interp(np.log(list(moments.values())), np.log(made.time_s), np.log(t)))
    clock.set_xticks(places, list(moments))
    clock.minorticks_off()
    clock.grid(visible=False)
    clock.spines["top"].set_visible(True)

    top, bottom = right.subplots(2, 1, sharex=True)
    density = np.geomspace(0.008, 0.045, 28)
    many = [light_elements(b) for b in density]
    for axis, values, (value, error), color, label in (
        (top, [m.helium_fraction for m in many], HELIUM, BLUE, "helium, share of the mass"),
        (
            bottom,
            [1e5 * m.deuterium for m in many],
            (1e5 * DEUTERIUM[0], 1e5 * DEUTERIUM[1]),
            ORANGE,
            "deuterium per 100 000 hydrogen",
        ),
    ):
        axis.axvspan(CMB[0] - 2 * CMB[1], CMB[0] + 2 * CMB[1], color="#d9d9d9", linewidth=0)
        axis.axhspan(value - error, value + error, color=color, alpha=0.25, linewidth=1.5)
        axis.plot(density, values, color=color, linewidth=2.0)
        axis.set_xscale("log")
        axis.set_title(label)
    bottom.set_yscale("log")
    bottom.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    bottom.minorticks_off()
    top.set_ylim(0.232, 0.258)
    bottom.set_xticks([0.01, 0.02, 0.04], ["0.01", "0.02", "0.04"])
    bottom.set_xlim(density[0], density[-1])
    bottom.set_xlabel("density of the baryons today, times h²")
    top.text(0.0088, HELIUM[0] + 1.2 * HELIUM[1], "measured in dwarf galaxies", fontsize=8.8, color=INK)
    bottom.text(0.0088, 2.0, "measured in old gas clouds", fontsize=8.8, color=INK)
    bottom.text(0.0236, 8.0, "microwave\nbackground", fontsize=8.8, color=MUTED, va="center")
    figure.savefig(ROOT / "figures" / "first_minutes.png")


if __name__ == "__main__":
    main()
