"""Figures from the symmetry, topology, dark energy and galaxy modules.

- ``symmetry_search``: singular values of the generalized Killing equations of scalar-field cosmology against the slope of an
  exponential potential; they vanish together at one slope;
- ``third_integral``: where stars cross the plane of two model galaxies, one with a third integral of motion and one
  without, from ``projects/galaxies/third_integral.py``;
- ``light_ring_charge``: the vector field whose zeros are light rings, around a rotating black hole and around a star
  without a horizon;
- ``symmetric_dark_energy``: fits of the potential with the most symmetries, from
  ``projects/dark_energy/symmetric_analysis.py``;
- ``dark_energy_growth``: the same models against the full spectra of the microwave background and against the measured growth
  of structure, from ``projects/dark_energy/spectra_analysis.py``;
- ``cosmic_web``: density before and after the collapse of structure, with Betti numbers and the percolation
  thresholds, from ``projects/galaxies/web_and_spin.py``;
- ``galaxy_spin``: spin of proto-galaxies from the tides around them, from the same project;
- ``halo_spin``: how the matter of simulated haloes gains its angular momentum, and their spin today, from
  ``projects/galaxies/halo_spin.py``;
- ``spin_comparison``: the same with a second N-body code, and with one way of measuring changed at a time, from
  ``projects/galaxies/spin_comparison.py``;
- ``topological_waves``: waves along the equator of a planet and oscillations of a star, with the modes that an integer
  protects.

Usage:
    python examples/symmetry_topology_gallery.py [name ...]      # no name: all figures
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import _plotting
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from kozmos.cosmology.history import linear_growth
from kozmos.cosmology.noether_dark_energy import SLOPE, flat_minisuperspace_lagrangian, thawing_e_function
from kozmos.mechanics.symmetry import point_symmetries
from kozmos.relativity.light_rings import find_light_rings, light_ring_field
from kozmos.relativity.metrics import kerr_metric
from kozmos.waves.shallow_water import equatorial_wave_frequencies
from kozmos.waves.stellar import oscillation_frequencies, polytropic_wave_profile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
ACCENT, GRAY, INK, MUTED = "#c2410c", "#6b7280", "#111827", "#4b5563"
BLUE, TEAL = "#2563eb", "#0d9488"  # with ACCENT: three hues that stay apart for color-blind readers
GRID = "#e5e7eb"

if not _plotting.HAS_DATAWIZ:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "font.size": 11.5,
            "axes.titlesize": 12,
            "axes.titlelocation": "left",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#c4c8ce",
            "axes.linewidth": 0.8,
            "mathtext.fontset": "custom",
            "mathtext.it": family,
            "mathtext.rm": family,
        }
    )


def _quiet(ax, *, grid: bool = True) -> None:
    """Axis lines and grid that stay behind the data (the plotting tool does this itself)."""
    if _plotting.HAS_DATAWIZ:
        return
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, width=0.8, color="#c4c8ce")
    ax.tick_params(axis="y", length=0)
    if grid:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)


# --------------------------------------------------------------------------------------


def symmetry_search() -> None:
    """The search refuses to decide closer than about 1e-8 to the special slope: 1e-5 is the nearest slope used."""
    near = np.geomspace(1e-5, 0.03, 24)
    slopes = np.unique(np.concatenate([np.linspace(0.3, 2.2, 90), SLOPE - near, [SLOPE], SLOPE + near]))
    values = []
    for slope in slopes:
        lagrangian = flat_minisuperspace_lagrangian(lambda phi, s=slope: np.exp(-s * phi))
        search = point_symmetries(
            lagrangian, 2, order=3, q_range=[(1.0, 2.0), (-0.6, 0.6)], rng=np.random.default_rng(5)
        )
        values.append(np.sort(search.singular_values)[:7])
    values = np.maximum(values, 1e-16)
    fig, ax = _plotting.figure("web", target="web-640", ratio=0.56)
    ax.semilogy(slopes, values[:, 6], color="#b6bbc3", lw=1.4)
    for k in range(2, 6):
        ax.semilogy(slopes, values[:, k], color=ACCENT, lw=1.6)
    ax.semilogy(slopes, values[:, :2].max(axis=1), color=GRAY, lw=2)
    ax.plot(
        SLOPE, values[np.argmin(np.abs(slopes - SLOPE)), 5], "o", ms=8, color=ACCENT, mec="white", mew=1.5, zorder=5
    )
    ax.text(
        0.34,
        2e-15,
        "zero for every slope: two symmetries,\ntranslation of time and a scaling",
        color=MUTED,
        va="bottom",
    )
    ax.text(
        1.33,
        3e-10,
        "slope √(3/2): four more reach zero,\nand the equations of motion\ncan be solved in closed form",
        color=INK,
        va="center",
    )
    ax.set_ylim(2e-17, 4e-3)
    ax.set_xlim(0.3, 2.2)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4])
    ax.set_xlabel("Slope λ of the potential V ~ exp(−λφ)")
    ax.set_title("Size of the violation of each candidate symmetry (singular values)")
    _quiet(ax)
    _plotting.save(fig, str(OUT_DIR / "symmetry_search"), formats=("png",))
    print(f"symmetry_search: at the special slope {values[np.argmin(np.abs(slopes - SLOPE))]}")


# --------------------------------------------------------------------------------------


def third_integral() -> None:
    folder = ROOT / "projects" / "galaxies"
    record = json.loads((folder / "third_integral.json").read_text(encoding="utf-8"))["sections"]
    data = np.load(folder / "third_integral.npz")
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.56, mosaic=[["kuzmin_kutuzov", "logarithmic"]])
    count = {n: sum(x > 0.02 for x in record[n]["lyapunov_exponents"]) for n in record}
    words = {0: "every star stays on a curve", 2: "two stars are chaotic"}
    titles = {"kuzmin_kutuzov": "Kuzmin-Kutuzov disc", "logarithmic": "Logarithmic halo"}
    for name, title in titles.items():
        ax, points = axes[name], data[name]
        for orbit, exponent in enumerate(record[name]["lyapunov_exponents"]):
            here = points[points[:, 0] == orbit]
            chaotic = exponent > 0.02
            ax.plot(here[:, 1], here[:, 2], ".", ms=2.2 if chaotic else 1.8, mew=0, color=ACCENT if chaotic else GRAY,
                    zorder=3 if chaotic else 2)  # fmt: skip
        top = 1.03 * points[:, 2].max()
        ax.set_ylim(-top, 1.38 * top)
        ax.set_xlim(0.0, 1.04 * points[:, 1].max())
        ax.set_xlabel("Distance from the centre")
        ax.set_yticks([0], ["0"])
        ax.set_title(title)
        exact = "a third integral exists:" if name == "kuzmin_kutuzov" else "no third integral:"
        ax.text(0.99, 0.98, f"{exact}\n{words[count[name]]}", transform=ax.transAxes, ha="right", va="top",
                color=INK if count[name] == 0 else ACCENT)  # fmt: skip
        _quiet(ax, grid=False)
    axes["kuzmin_kutuzov"].set_ylabel("Velocity away from the centre")
    _plotting.save(fig, str(OUT_DIR / "third_integral"), formats=("png",))


# --------------------------------------------------------------------------------------


def _star(x, radius: float = 2.5):
    """A sphere of constant density and mass 1, too large to have a horizon and small enough to have light rings."""
    r, theta = x[1], x[2]
    if np.real(r) >= radius:
        g_tt, g_rr = -(1.0 - 2.0 / r), 1.0 / (1.0 - 2.0 / r)
    else:
        inside = np.sqrt(1.0 - 2.0 * r**2 / radius**3)
        g_tt, g_rr = -0.25 * (3.0 * np.sqrt(1.0 - 2.0 / radius) - inside) ** 2, 1.0 / inside**2
    return np.diag([g_tt, g_rr, r**2, r**2 * np.sin(theta) ** 2])


def light_ring_charge() -> None:
    hole = partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7)
    horizon = 1.0 + np.sqrt(1.0 - 0.7**2)
    cases = {
        "hole": (hole, (horizon * 1.03, 12.0), "Rotating black hole: total charge −1"),
        "star": (_star, (0.45, 12.0), "Star without a horizon: −1 + 1 = 0"),
    }
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.5, mosaic=[["hole", "star"]])
    for name, (metric, (r_low, r_high), title) in cases.items():
        ax = axes[name]
        rings = find_light_rings(metric, (r_low, r_high), 1)
        u = np.linspace(np.log(r_low), np.log(r_high), 23)
        theta = np.linspace(0.16, np.pi - 0.16, 17)
        arrows = np.array([[light_ring_field(metric, np.exp(a), b, 1, False) for a in u] for b in theta])
        arrows /= np.linalg.norm(arrows, axis=-1, keepdims=True)
        # theta grows downwards on the page
        ax.quiver(u, np.degrees(theta), arrows[..., 0], -arrows[..., 1], color="#9ca3af", pivot="mid", angles="uv",
                  scale=26, width=0.0042, headwidth=4, headlength=4.5, headaxislength=4)  # fmt: skip
        for ring in rings.rings:
            face = ACCENT if ring.charge < 0 else BLUE
            ax.plot(np.log(ring.r), np.degrees(ring.theta), "o", ms=11, color=face, mec="white", mew=2, zorder=4)
            label = f"{'−1' if ring.charge < 0 else '+1'}\n{'stable' if ring.stable else 'unstable'}"
            side = -1 if ring.charge > 0 else 1
            ax.annotate(label, (np.log(ring.r), 90), xytext=(11 * side, 0), textcoords="offset points", color=INK,
                        ha="left" if side > 0 else "right", va="center",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))  # fmt: skip
        ticks = [2, 3, 5, 10] if name == "hole" else [0.5, 1, 2, 3, 5, 10]
        ax.set_xticks(np.log(ticks), [f"{t:g}" for t in ticks])
        ax.set_xlim(np.log(r_low) - 0.03, np.log(r_high) + 0.03)
        ax.set_ylim(180, 0)
        ax.set_yticks([0, 90, 180], ["pole", "equator", "pole"])
        ax.set_xlabel("Radius r in units of GM/c²")
        ax.set_title(title)
        _quiet(ax, grid=False)
        print(
            f"light_ring_charge: {name} total {rings.total}, {[(round(x.r, 4), x.charge, x.stable) for x in rings.rings]}"
        )
    _plotting.save(fig, str(OUT_DIR / "light_ring_charge"), formats=("png",))


# --------------------------------------------------------------------------------------

SAMPLES = {
    "des_dovekie": ("DES-Dovekie", ACCENT),
    "union3": ("Union3", BLUE),
    "pantheon_plus": ("Pantheon+", TEAL),
}


def symmetric_dark_energy() -> None:
    folder = ROOT / "projects" / "dark_energy"
    record = json.loads((folder / "symmetric_result.json").read_text(encoding="utf-8"))["results"]
    curves = np.load(folder / "symmetric_profiles.npz")
    f = curves["f"]
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.62, mosaic=[["late", "all"]], sharey=True)
    panels = {
        "late": ("bao", "Acoustic oscillations + supernovae"),
        "all": ("bao+cmb", "With the microwave background"),
    }
    for name, (prefix, title) in panels.items():
        ax = axes[name]
        ax.axhline(0.0, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
        for key, (label, color) in SAMPLES.items():
            entry = record[f"{prefix}+{key}"]
            y = curves[f"{prefix}+{key}"] - entry["lcdm"]["chi2"]
            ax.plot(f, y, color=color, lw=2, label=label, solid_capstyle="round", zorder=3)
            ax.plot(1.0, y[-1], "o", ms=7, color=color, mec="white", mew=1.5, zorder=4, clip_on=False)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-11, 22)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.set_xlabel("Exponential part f of the potential")
        ax.set_title(title)
        _quiet(ax)
    axes["late"].set_ylabel("Δχ² against the cosmological constant")
    axes["late"].text(0.03, 0.7, "cosmological constant", color=MUTED, va="bottom")
    axes["late"].legend(loc="upper left", handlelength=1.4, borderaxespad=0.2, labelcolor=INK, facecolor="white",
                        edgecolor="none", framealpha=1.0)  # fmt: skip
    axes["all"].annotate("pure exponential:\ndisfavoured", (0.985, 19.3), xytext=(0.36, 17.5), color=INK, va="center",
                         arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkB=6))  # fmt: skip
    _plotting.save(fig, str(OUT_DIR / "symmetric_dark_energy"), formats=("png",))


def dark_energy_growth() -> None:
    record = json.loads((ROOT / "projects" / "dark_energy" / "spectra_result.json").read_text(encoding="utf-8"))
    results = record["results"]
    fig, axes = _plotting.figure(
        "web", target="web-640", ratio=0.62, mosaic=[["fit", "growth"]], width_ratios=[1.0, 1.0]
    )
    ax = axes["fit"]
    rows = {
        "cmb+bao": "no supernovae", "cmb+bao+pantheon_plus": "Pantheon+", "cmb+bao+union3": "Union3",
        "cmb+bao+des_dovekie": "DES-Dovekie", "cmb+bao+des_dovekie+growth": "DES-Dovekie\n+ growth",
    }  # fmt: skip
    shown = {"symmetric": ("pure exponential", ACCENT), "family": ("mixture", BLUE), "w0wa": ("w0-wa", GRAY)}
    for k, (model, (label, color)) in enumerate(shown.items()):
        values = [results[r][model]["delta_chi2"] for r in rows]
        ax.barh(np.arange(len(rows)) + 0.26 * (k - 1), values, height=0.22, color=color, label=label, zorder=3)
    ax.axvline(0.0, color=MUTED, lw=1.2)
    ax.set_yticks(range(len(rows)), rows.values())
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(-16, 27)
    ax.set_xticks([-10, 0, 10, 20], ["−10", "0", "10", "20"])
    ax.set_xlabel("Δχ² against the\ncosmological constant")
    ax.set_title("Full Planck spectra + DESI")
    first = results["cmb+bao"]["symmetric"]["delta_chi2"]
    for k, x in enumerate((first + 0.8, 0.8, 0.8)):
        label, color = list(shown.values())[k]
        ax.text(x, 0.26 * (k - 1), label, color=color, va="center", fontsize=10.5)
    _quiet(ax, grid=False)

    ax = axes["growth"]
    z = np.linspace(0.0, 1.6, 81)
    for model, color, label in (("lcdm", INK, "cosmological\nconstant"), ("symmetric", ACCENT, "pure\nexponential")):
        fit = results["cmb+bao+des_dovekie"][model]
        m = fit["omega_m"]
        e = (
            (lambda x, m=m: np.sqrt(m * (1 + x) ** 3 + 1 - m))
            if model == "lcdm"
            else partial(thawing_e_function, omega_m=m)
        )
        growth = linear_growth(z, e, m)
        ax.plot(z, fit["sigma8"] * growth.factor * growth.rate, color=color, lw=2, label=label)
    measured = {0.15: (0.53, 0.16), 0.38: (0.4974, 0.045), 0.51: (0.459, 0.038), 0.698: (0.473, 0.044),
                0.85: (0.315, 0.095), 1.48: (0.462, 0.045)}  # fmt: skip
    ax.errorbar(list(measured), [v for v, _ in measured.values()], yerr=[s for _, s in measured.values()], fmt="o",
                ms=6, color=GRAY, ecolor=GRAY, elinewidth=1.4, mec="white", zorder=4)  # fmt: skip
    ax.text(1.12, 0.448, "cosmological\nconstant", color=INK, ha="center", va="bottom")
    ax.text(1.24, 0.35, "pure\nexponential", color=ACCENT, ha="center", va="top")
    ax.set_xlim(0.0, 1.62)
    ax.set_ylim(0.2, 0.7)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xlabel("Redshift\n")
    ax.set_title("Growth of structure, f σ₈")
    _quiet(ax)
    _plotting.save(fig, str(OUT_DIR / "dark_energy_growth"), formats=("png",))


# --------------------------------------------------------------------------------------


def cosmic_web() -> None:
    folder = ROOT / "projects" / "galaxies"
    record = json.loads((folder / "web_and_spin.json").read_text(encoding="utf-8"))["results"]["cosmic_web"]
    data = np.load(folder / "web_and_spin.npz")
    box, fraction = float(data["web_box_mpc"]), 100.0 * data["fractions"]
    night = LinearSegmentedColormap.from_list("night", ["#0b1020", "#26385f", "#7b6a83", "#e39a6b", "#fff1d6"])
    fig, axes = _plotting.figure(
        "web",
        target="web-640",
        ratio=0.95,
        mosaic=[["initial"] * 3 + ["evolved"] * 3, ["b0"] * 2 + ["b1"] * 2 + ["b2"] * 2],
        height_ratios=[1.75, 1.0],
    )
    for name, title in (("initial", "Before: a Gaussian random field"), ("evolved", "After: the cosmic web")):
        ax = axes[name]
        shade = data[f"slice_{name}"] if name == "initial" else np.log10(data["slice_evolved"] + 1.12)
        low, high = np.quantile(shade, [0.01, 0.997])
        ax.imshow(
            shade.T, cmap=night, vmin=low, vmax=high, extent=(0, box, 0, box), origin="lower", interpolation="bicubic"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
        ax.set_title(title)
    axes["initial"].plot([14, 64], [14, 14], color="white", lw=2.5, solid_capstyle="butt")
    axes["initial"].text(39, 19, "50 Mpc", color="white", ha="center", va="bottom")
    for k, title in enumerate(("Islands", "Tunnels", "Cavities")):
        ax = axes[f"b{k}"]
        ax.plot(fraction, data["betti_initial"][:, k], color=GRAY, lw=2, label="before")
        ax.plot(fraction, data["betti_evolved"][:, k], color=ACCENT, lw=2, label="after")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, None)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(title)
        _quiet(ax)
    axes["b0"].legend(loc="upper right", handlelength=1.3, borderaxespad=0.0, labelcolor=INK, facecolor="white",
                      edgecolor="none", framealpha=1.0)  # fmt: skip
    axes["b0"].set_ylabel("Number per (100 Mpc)³")
    axes["b1"].set_xlabel("Densest part of the volume")
    _plotting.save(fig, str(OUT_DIR / "cosmic_web"), formats=("png",))
    for name in ("initial", "evolved"):
        print("cosmic_web:", name, {k: np.round(v, 3).tolist() for k, v in record[name].items()})


def galaxy_spin() -> None:
    folder = ROOT / "projects" / "galaxies"
    record = json.loads((folder / "web_and_spin.json").read_text(encoding="utf-8"))["results"]["proto_galaxies"]
    data = np.load(folder / "web_and_spin.npz")
    published = record["spin_at_turnaround"]["published_haloes"]
    fig, axes = _plotting.figure(
        "web", target="web-640", ratio=0.5, mosaic=[["spin", "axes"]], width_ratios=[1.75, 1.0]
    )
    ax = axes["spin"]
    edges = np.linspace(np.log10(0.002), np.log10(0.5), 25)
    counts, _ = np.histogram(np.log10(data["spin"]), bins=edges)
    middle, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    density = counts / counts.sum() / width
    ax.bar(middle, density, width=width * 0.9, color=ACCENT)
    x = np.linspace(edges[0], edges[-1], 400)
    mean, sigma = np.log10(published["median"][0]), published["ln_scatter"][0] / np.log(10.0)
    haloes = np.exp(-0.5 * ((x - mean) / sigma) ** 2) / np.sqrt(2 * np.pi) / sigma
    ax.plot(x, haloes, color=INK, lw=2)
    ax.set_xticks(np.log10([0.003, 0.01, 0.03, 0.1, 0.3]), ["0.003", "0.01", "0.03", "0.1", "0.3"])
    ax.set_xlim(edges[0], edges[-1])
    ax.set_yticks([])
    ax.set_xlabel("Spin parameter")
    ax.set_title("Spin from the tides at turnaround")
    ax.text(np.log10(0.020), 1.62, "haloes in simulations\n(Bullock et al. 2001)", color=INK, ha="right", va="center")
    ax.text(np.log10(0.10), 1.25, f"this calculation,\n{record['objects']} proto-galaxies", color=MUTED, va="center")
    _quiet(ax, grid=False)
    ax = axes["axes"]
    cos2 = record["mean_cos2_with_tidal_axes_from_smallest_to_largest_eigenvalue"]
    bars = ["weakest", "middle", "strongest"]
    ax.bar(range(3), cos2["values"], yerr=cos2["errors"], width=0.4, color=[GRAY, ACCENT, GRAY],
           error_kw=dict(ecolor=INK, lw=1.2))  # fmt: skip
    ax.axhline(1 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(2.42, 1 / 3 + 0.014, "no\npreference", color=MUTED, ha="right", va="bottom")
    ax.set_xticks(range(3), bars)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Axis of the tide")
    ax.set_title("Mean cos² to the axis")
    _quiet(ax)
    _plotting.save(fig, str(OUT_DIR / "galaxy_spin"), formats=("png",))


def halo_spin() -> None:
    folder = ROOT / "projects" / "galaxies"
    results = json.loads((folder / "halo_spin.json").read_text(encoding="utf-8"))["results"]
    data, linear = np.load(folder / "halo_spin.npz"), np.load(folder / "web_and_spin.npz")
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.62, mosaic=[["growth", "spin"]])

    ax = axes["growth"]
    names = ["100 L(50) / L(0)", "L(3) / L(0)", "L(1.2) / L(0)", "L(0.6) / L(0)", "L(0.2) / L(0)"]
    time = (1.0 + np.array([50.0, 3.0, 1.2, 0.6, 0.2, 0.0])) ** -1.5  # in units of the age today, Omega_m = 1
    ratios = {k: results[k]["comparison_with_porciani_2002"]["ratios"] for k in ("tcdm", "tcdm, sigma_8 = 0.60")}

    def medians(name: str, kind: str) -> np.ndarray:
        rows = [ratios[name][n] for n in names]
        middle = [
            r["published_16_50_84"][1] if kind == "published" else r["ours"]["percentiles_16_50_84"][1] for r in rows
        ]
        return np.array([middle[0] / 100.0, *middle[1:], 1.0])

    high = medians("tcdm, sigma_8 = 0.60", "ours")
    dots = {"lw": 2, "marker": "o", "ms": 6, "mec": "white", "mew": 1.2}
    ax.plot([0.0, 0.42], [0.0, 0.42 * high[0] / time[0]], color=GRAY, lw=1.6, ls=(0, (5, 3)), label="tides alone")
    ax.plot(
        time, medians("tcdm", "published"), "D", ms=6.5, color=INK, mec="white", mew=1.2, zorder=5, label="published"
    )
    ax.plot(time, high, color=ACCENT, label="here, σ₈ = 0.60", **dots)
    ax.plot(time, medians("tcdm", "ours"), color=BLUE, label="here, σ₈ = 0.51", **dots)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, borderaxespad=0.2, handlelength=1.8)
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "today"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Age of the universe")
    ax.set_title("Spin gained, relative to today")
    _quiet(ax)

    ax = axes["spin"]
    published = results["lcdm"]["spin_parameter"]["published"]
    edges = np.linspace(np.log10(0.002), np.log10(0.5), 25)
    middle, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    values = data["lcdm_lambda"]
    counts, _ = np.histogram(np.log10(values[np.isfinite(values)]), bins=edges)
    ax.bar(middle, counts / counts.sum() / width, width=width * 0.9, color=ACCENT)
    counts, _ = np.histogram(np.log10(linear["spin"]), bins=edges)
    ax.stairs(counts / counts.sum() / width, edges, color=GRAY, lw=1.6)
    x = np.linspace(edges[0], edges[-1], 400)
    mean, sigma = np.log10(published["median"][0]), published["sigma_ln"][0] / np.log(10.0)
    ax.plot(x, np.exp(-0.5 * ((x - mean) / sigma) ** 2) / np.sqrt(2 * np.pi) / sigma, color=INK, lw=2)
    ax.set_xticks(np.log10([0.01, 0.03, 0.1, 0.3]), ["0.01", "0.03", "0.1", "0.3"])
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0.0, 2.05)
    ax.set_yticks([])
    ax.set_xlabel("Spin parameter")
    ax.set_title("Spin of the haloes today")
    ax.text(np.log10(0.0023), 1.12, f"here,\n{np.isfinite(values).sum()} haloes", color=ACCENT, va="center")
    ax.text(np.log10(0.056), 1.72, "published haloes\n(Bullock et al.)", color=INK, va="center")
    ax.text(np.log10(0.14), 0.95, "tides alone", color=MUTED, va="center")
    _quiet(ax, grid=False)
    _plotting.save(fig, str(OUT_DIR / "halo_spin"), formats=("png",))


# --------------------------------------------------------------------------------------


def spin_comparison() -> None:
    record = json.loads((ROOT / "projects" / "galaxies" / "spin_comparison.json").read_text(encoding="utf-8"))
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.62, mosaic=[["growth", "spin"]])

    ax = axes["growth"]
    growth = record["growth and theory"]
    time = (1.0 + np.array([50.0, 3.0, 1.2, 0.6, 0.2, 0.0])) ** -1.5  # in units of the age today, Omega_m = 1
    published = list(growth["published"]["growth"].values())
    for sigma, color in (("0.60", ACCENT), ("0.51", BLUE)):
        for code, dashes in (("tree", "-"), ("mesh", (0, (3, 2)))):
            rows = [v[0] for v in growth[f"sigma_8 = {sigma}, {code}"]["growth"].values()]
            ax.plot(
                time, [rows[0] / 100.0, *rows[1:], 1.0], color=color, lw=2 if code == "tree" else 1.4, ls=dashes,
                label=f"σ₈ = {sigma}, {'fine' if code == 'tree' else 'coarse'}",
            )  # fmt: skip
    ax.plot(
        time, [published[0] / 100.0, *published[1:], 1.0], "D", ms=6.5, color=INK, mec="white", mew=1.2, zorder=5,
        label="published",
    )  # fmt: skip
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, borderaxespad=0.2, handlelength=1.8)
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "today"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Age of the universe")
    ax.set_title("Spin gained, relative to today")
    _quiet(ax)

    ax = axes["spin"]
    steps = record["spin parameter"]["tree, 256^3 particles"]
    rows = [
        ("all particles", steps["all particles in the sphere"]),
        ("only bound ones", steps["bound particles"]),
        ("noise removed", steps["bound particles, noise removed"]),
        ("no recent merger", steps["the same, haloes with an offset below 0.07"]),
    ]
    places = np.arange(len(rows))[::-1]
    for value, error, name, side in ((0.50, 0.03, "Bullock", "right"), (0.55, 0.01, "Macciò", "left")):
        ax.axvspan(value - error, value + error, color="#dfe3e8" if name == "Bullock" else "#c9ced6", lw=0, zorder=0)
        ax.text(value + (0.03 if side == "right" else 0.016), 3.62, name, ha=side, va="center", color=MUTED)
    ax.errorbar(
        [r["sigma_ln"] for _, r in rows], places, xerr=[r["error of sigma_ln"] for _, r in rows], fmt="o", ms=8,
        color=ACCENT, mec="white", mew=1.2, elinewidth=2, zorder=3,
    )  # fmt: skip
    for (name, _), y in zip(rows, places, strict=True):
        ax.text(0.278, y, name, ha="left", va="center", color=INK)
    ax.set_xlim(0.275, 0.70)
    ax.set_ylim(-0.6, 3.95)
    ax.set_yticks([])
    ax.set_xticks([0.5, 0.6, 0.7], ["0.5", "0.6", "0.7"])
    ax.set_xlabel("Scatter of ln(spin)")
    ax.set_title("Spin of haloes, one step at a time")
    _quiet(ax, grid=False)
    _plotting.save(fig, str(OUT_DIR / "spin_comparison"), formats=("png",))


# --------------------------------------------------------------------------------------


def topological_waves() -> None:
    fig, axes = _plotting.figure("web", target="web-640", ratio=0.6, mosaic=[["planet", "star"]])

    ax = axes["planet"]
    k = np.linspace(-3.4, 3.4, 681)
    for n in range(-1, 6):
        for branch in equatorial_wave_frequencies(k, n):
            wave = np.where(branch > 0.0, branch, np.nan)
            special = n < 1
            ax.plot(
                k, wave, color=ACCENT if special else "#b6bbc3", lw=2.2 if special else 1.2, zorder=3 if special else 2
            )
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(0.0, 4.3)
    ax.set_xticks([-3, 0, 3], ["westward", "0", "eastward"])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Wavenumber along the equator")
    ax.set_title("Waves of an ocean at the equator")
    ax.text(3.3, 0.12, "two waves\ncross the gap", color=ACCENT, ha="right", va="bottom")
    _quiet(ax)

    ax = axes["star"]
    profile = polytropic_wave_profile(3.0, points=300)
    degrees = np.concatenate([np.linspace(0.02, 1.0, 15), np.linspace(1.1, 14.0, 130)])
    values = np.array([oscillation_frequencies(profile, d) for d in degrees])
    middle = values.shape[1] // 2  # as many gravity as pressure modes below and above
    for i in range(middle - 9, middle + 10):
        special = i == middle
        ax.plot(degrees, np.where(values[:, i] < 12.0, values[:, i], np.nan), color=ACCENT if special else "#b6bbc3", lw=2.4 if special else 1.2,
                zorder=3 if special else 2)  # fmt: skip
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 13.3)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 4, 8, 12])
    ax.set_xlabel("Angular degree")
    ax.set_title("Oscillations of a star")
    ax.text(13.8, 0.25, "gravity modes", color=MUTED, ha="right", va="bottom")
    ax.text(13.8, 12.15, "pressure modes", color=MUTED, ha="right", va="bottom")
    ax.text(0.2, 12.15, "one changes sides", color=ACCENT, va="bottom")
    _quiet(ax)
    _plotting.save(fig, str(OUT_DIR / "topological_waves"), formats=("png",))


FIGURES = {
    "symmetry_search": symmetry_search,
    "third_integral": third_integral,
    "light_ring_charge": light_ring_charge,
    "symmetric_dark_energy": symmetric_dark_energy,
    "dark_energy_growth": dark_energy_growth,
    "cosmic_web": cosmic_web,
    "galaxy_spin": galaxy_spin,
    "halo_spin": halo_spin,
    "spin_comparison": spin_comparison,
    "topological_waves": topological_waves,
}

if __name__ == "__main__":
    for chosen in sys.argv[1:] or FIGURES:
        FIGURES[chosen]()
