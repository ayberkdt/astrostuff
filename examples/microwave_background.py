"""Figure: the spectra of the microwave background from the library, on top of the measurements of Planck.

Writes ``figures/microwave_background.png``. Downloads the compressed Planck likelihood (3 MB) at the first run.

Usage:
    python examples/microwave_background.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cmb import Universe, cmb_spectra
from kozmos.cosmology.cmb_likelihood import bandpower_residuals

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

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


def earlier(z: np.ndarray, x_e: np.ndarray) -> np.ndarray:
    """An ionization history in which everything happens at redshifts that are higher by 5 per cent."""
    order = np.argsort(z)
    return np.interp(z / 1.05, z[order], x_e[order])


def main() -> None:
    planck = load_planck_lite(ROOT / "data" / "raw" / "planck_lite", low_multipoles=False)
    densities = {"h": 0.6736, "omega_b": 0.02237, "omega_c": 0.1200, "optical_depth": 0.0544}
    standard = cmb_spectra(Universe(**densities), l_max=2510)
    changed = cmb_spectra(Universe(**densities, ionization=earlier), l_max=2510)
    r = bandpower_residuals(planck, standard.tt, standard.te, standard.ee)
    print(f"chi-square {r @ r:.1f} for {len(planck)} bandpowers, no parameter adjusted")

    middle = 0.5 * (planck.first + planck.last)
    names = np.array(planck.spectrum)
    inverse = np.linalg.inv(planck.whitening)
    error = np.sqrt(np.sum(inverse**2, axis=1))
    figure, axes = plt.subplots(3, 1, figsize=(8.4, 7.6), sharex=True, layout="constrained", height_ratios=(1.4, 1, 1))
    titles = ("Temperature", "Temperature and polarization", "Polarization")
    for axis, name, mine, other, title in zip(
        axes,
        ("TT", "TE", "EE"),
        (standard.tt, standard.te, standard.ee),
        (changed.tt, changed.te, changed.ee),
        titles,
        strict=True,
    ):
        at = names == name
        scale = middle[at] * (middle[at] + 1.0) / (2.0 * np.pi)
        # four neighbouring bins together, weighted with their errors
        groups = np.array_split(np.flatnonzero(at), int(at.sum()) // 4)
        ell = [np.average(middle[g], weights=error[g] ** -2.0) for g in groups]
        flat = planck.value * np.where(at, middle * (middle + 1.0) / (2.0 * np.pi), 0.0)
        size = error * np.where(at, middle * (middle + 1.0) / (2.0 * np.pi), 1.0)
        value = [np.average(flat[g], weights=size[g] ** -2.0) for g in groups]
        spread = [np.sum(size[g] ** -2.0) ** -0.5 for g in groups]
        assert scale.size == at.sum()
        axis.plot(np.arange(30, 2500), other[30:2500], color=ORANGE, linewidth=1.3, linestyle=(0, (4, 2)),
                  label="the same universe, recombination 5 % earlier")  # fmt: skip
        axis.plot(np.arange(30, 2500), mine[30:2500], color=BLUE, linewidth=1.8, label="computed with kozmos.cmb")
        axis.errorbar(ell, value, yerr=spread, fmt="o", color=INK, markersize=2.6, linewidth=0.9, label="Planck 2018")
        axis.set_title(title)
        axis.set_xlim(0, 2500)
    axes[0].legend(loc="upper right")
    axes[1].set_ylabel("$\\ell\\,(\\ell + 1)\\,C_\\ell / 2\\pi$ [\u00b5K\u00b2]")
    axes[2].set_xlabel("multipole $\\ell$")
    figure.savefig(ROOT / "figures" / "microwave_background.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
