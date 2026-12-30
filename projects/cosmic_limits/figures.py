"""Figures of the paper, from the records in ``results/`` alone.

Usage: python projects/cosmic_limits/figures.py [name ...]      # no name: all figures

Writes PDF files to ``papers/cosmic_limits/figures`` and PNG files of the first two to ``figures``.
"""

from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from common import CURRENT, RESULTS, ROOT, distance_fit, model_point
from matplotlib import font_manager

PAPER = ROOT / "papers" / "cosmic_limits" / "figures"
GALLERY = ROOT / "figures"
BLUE, ORANGE, TEAL, AMBER = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9e8fb"
SAMPLE = dict(zip(CURRENT, (BLUE, ORANGE, TEAL, AMBER), strict=True))
MARK = dict(zip(CURRENT, ("o", "s", "D", "^"), strict=True))
LABEL = {"none": "DESI + CMB", "Pantheon+": "+ Pantheon+", "Union3.1": "+ Union3.1", "DES-Dovekie": "+ DES-Dovekie"}

installed = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next((f for f in ("Source Sans 3", "Source Sans Pro") if f in installed), "DejaVu Sans")
plt.rcParams.update(
    {
        "font.family": [FAMILY, "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c4c4c4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 9.5, "lines.linewidth": 2.0, "lines.markersize": 5.0, "mathtext.fontset": "custom",
        "mathtext.it": FAMILY, "mathtext.rm": FAMILY, "savefig.dpi": 200, "pdf.fonttype": 42,
    }
)  # fmt: skip


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def without_grid(*axes) -> None:
    """For axes with words inside: a grid line must not run through them."""
    for axis in axes:
        axis.grid(False)


def save(figure, name: str, gallery: str | None = None) -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    figure.savefig(PAPER / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if gallery:
        figure.savefig(GALLERY / f"{gallery}.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def allowed_region() -> None:
    """Pairs of Hubble distances that a dark energy with given limits on w can have, for one matter density."""
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, sharey=True, layout="constrained")
    matter = 0.3
    known = np.array([matter, matter * 2.0**3])  # at z = 0 and z = 1
    u1 = np.linspace(0.02, known[0] ** -0.5 * 0.999, 4000)
    cases = (("\u22121 \u2264 w \u2264 1", -1.0, 1.0, "convex: averages of allowed histories are allowed"),
             ("w \u2264 \u22121", None, -1.0, "not convex: matter has w = 0"))  # fmt: skip
    for axis, (title, low, high, text) in zip(axes, cases, strict=True):
        x = u1**-2 - known[0]
        top = (x * (2.0 ** (3.0 * (1.0 + low)) if low is not None else 0.0) + known[1]) ** -0.5
        bottom = (x * 2.0 ** (3.0 * (1.0 + high)) + known[1]) ** -0.5
        axis.fill_between(u1, bottom, top, color=BAND, linewidth=0)
        axis.plot(u1, top, color=BLUE)
        axis.plot(u1, bottom, color=BLUE)
        axis.set_title(f"{title}\n{text}")
        axis.set_xlabel("H$_0$ / H at z = 0, matter density 0.3")
        axis.set_xlim(0.0, 1.9)
        axis.set_ylim(0.0, 0.72)
    # two members and their average
    a, b = 0.35, 1.6
    left, right = axes

    def edge(u, factor):
        return ((u**-2 - known[0]) * factor + known[1]) ** -0.5

    points = np.array([[a, edge(a, 1.0)], [b, edge(b, 1.0)]])
    for axis in axes:
        axis.plot(*points.T, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
        axis.plot(*points.T, "o", color=INK, markersize=5)
        middle = points.mean(axis=0)
        axis.plot(*middle, "o", color="white", markeredgecolor=INK, markeredgewidth=1.4, markersize=6.5)
    left.annotate("average", points.mean(axis=0), xytext=(8, -14), textcoords="offset points", fontsize=9)
    right.annotate("average", points.mean(axis=0), xytext=(8, -14), textcoords="offset points", fontsize=9)
    left.set_ylabel("H$_0$ / H at z = 1")
    without_grid(*axes)
    save(figure, "allowed_region")


def cost() -> None:
    """Improvement over LCDM as a function of the lowest w that is allowed."""
    record = read("price")["corrected"]
    figure, axis = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
    for name in CURRENT:
        entry = record[name]
        floors = {float(k): v if not isinstance(v, dict) else v["chi2"] for k, v in entry["floors"].items()}
        floors[-1.0] = entry["field"]["chi2"]
        x = np.array(sorted(floors))
        y = np.array([floors[v] for v in x]) - entry["LCDM"]
        keep = x >= -1.5001
        axis.plot(x[keep], y[keep], color=SAMPLE[name], marker=MARK[name], label=LABEL[name], markeredgecolor="white")
        floor, level = entry["floor that equals w0wa"], entry["w0wa"] - entry["LCDM"]
        axis.plot(
            [floor],
            [level],
            marker="*",
            markersize=13,
            color=SAMPLE[name],
            markeredgecolor=INK,
            markeredgewidth=0.9,
            zorder=5,
        )
    axis.plot(
        [],
        [],
        marker="*",
        markersize=11,
        linestyle="",
        color="white",
        markeredgecolor=INK,
        label="same \u03c7\u00b2 as the best $w_0w_a$",
    )
    axis.axvline(-1.0, color=MUTED, linewidth=1.0)
    axis.annotate("scalar\nfields", (-1.0, -22.4), xytext=(6, 0), textcoords="offset points", fontsize=9, color=MUTED)
    axis.set_xlim(-1.52, -0.93)
    axis.set_xlabel("lowest equation of state that is allowed (highest: 1)")
    axis.set_ylabel("\u03c7\u00b2 of the best history minus \u039bCDM")
    axis.set_ylim(-23.0, 0.8)
    axis.legend(loc="upper left")
    without_grid(axis)
    save(figure, "cost_of_the_floor", "dark_energy_floor")


def forms() -> None:
    """How far forms of w(z) with N parameters stay behind the best of all functions."""
    record = read("representations")
    numbers = np.array(record["number of parameters of w"])
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False, layout="constrained")
    kinds = (("steps", BLUE, "o"), ("lines", ORANGE, "s"), ("cubic", TEAL, "D"), ("Chebyshev", AMBER, "^"))
    for axis, name in zip(axes, ("Pantheon+", "DES-Dovekie"), strict=True):
        entry = record["samples"][name]
        for kind, color, mark in kinds:
            y = np.array([np.nan if v is None else v for v in entry[kind]], dtype=float)
            label = {"steps": "steps", "lines": "straight lines", "cubic": "cubic splines", "Chebyshev": "polynomials"}[
                kind
            ]
            axis.plot(numbers[: y.size], y, color=color, marker=mark, markeredgecolor="white", label=label)
        axis.axhline(entry["every function"], color=INK, linewidth=1.6)
        axis.annotate(
            "every function (proved)",
            (1.0, entry["every function"]),
            xytext=(0, -12),
            textcoords="offset points",
            fontsize=9,
        )
        axis.set_xscale("log")
        axis.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        axis.minorticks_off()
        axis.set_ylim(entry["every function"] - 0.9, 0.0)
        axis.set_xlabel("number of parameters of w(z)")
        axis.set_title(f"DESI + CMB {LABEL[name]}")
    axes[0].set_ylabel("\u03c7\u00b2 of the best field minus \u039bCDM")
    axes[0].legend(loc="upper right")
    without_grid(*axes)
    save(figure, "forms")


def twins() -> None:
    """Two universes with a different nature of dark energy, and the difference of what is measured."""
    record = read("twins")["distance of the preferred universe"]["DES-Dovekie"]
    fit = distance_fit("DES-Dovekie")
    from common import ModelFit

    p = ModelFit(fit).best(2)[1]
    setting, point = model_point(fit, p)
    data = fit.with_data(fit.predicted(setting, point, p[:2]))
    best = data.best()
    from kozmos.limits import ramp_history

    history = ramp_history(best.region, best.point)
    twin_setting = data.setting(best.standardized)
    z = np.linspace(0.0, 2.33, 1500)
    w0, wa = p[3], p[4]
    known = float(setting.region.known[0]) / setting.unit
    form = (p[2] ** 2 - known) * (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))
    field = history.dark_density(z) / twin_setting.unit
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    left, right = axes
    left.plot(z, form / form[0], color=ORANGE, label=f"$w_0$ = {w0:.2f}, $w_a$ = {wa:.2f}")
    left.plot(z, field / form[0], color=BLUE, label="closest scalar field")
    left.set_xlabel("redshift")
    left.set_title("Density of the dark energy")
    left.set_ylabel("in units of today's value of the first")
    left.legend(loc="lower left")
    d1, d2 = best.region.hubble_distances(best.point), setting.region.hubble_distances(point)
    r1, r2 = best.region.comoving_distances(best.point), setting.region.comoving_distances(point)
    nodes = fit.redshift
    use = nodes >= 0.02
    right.plot(nodes[use], 100.0 * (d1 / d2 - 1.0)[use], color=TEAL, label="D$_H$ / r$_d$")
    right.plot(nodes[use], 100.0 * (r1[1:] / r2[1:] - 1.0)[use[1:]], color=AMBER, label="D$_M$ / r$_d$")
    bao = fit.bao
    for i in range(len(bao)):
        if bao.quantity[i] == "DV":
            continue
        color = TEAL if bao.quantity[i] == "DH" else AMBER
        error = 100.0 * np.sqrt(bao.covariance[i, i]) / bao.ratio[i]
        offset = 0.012 if bao.quantity[i] == "DH" else -0.012
        right.errorbar(bao.z[i] + offset, 0.0, yerr=error, color=color, linewidth=1.4, alpha=0.75, capsize=0)
    right.axhline(0.0, color=MUTED, linewidth=0.8)
    right.set_xlabel("redshift")
    right.set_ylabel("field minus $w_0w_a$, per cent")
    right.set_title(f"What is measured: {record['distance from the closest field']:.1f} standard deviations in all")
    right.set_ylim(-4.6, 6.4)
    right.legend(loc="upper left", title="lines: difference; bars: errors of DESI DR2", title_fontsize=9, ncols=2)
    without_grid(*axes)
    save(figure, "twins", "dark_energy_twins")


def atlas() -> None:
    """Mean equation of state in ranges of redshift: what the form says and what remains without it."""
    record = read("atlas")
    ranges = ["0.1-0.51", "0.51-0.934", "0.934-1.321", "1.321-2.33"]
    figure, axes = plt.subplots(1, 3, figsize=(7.4, 3.5), sharey=True, layout="constrained")
    for axis, name in zip(axes, CURRENT[1:], strict=True):
        for i, key in enumerate(ranges):
            form = record["w0wa"][name][key]
            wide = record["mean w"][name]["wide"][key]
            field = record["mean w"][name]["field"][key]
            low4, high4 = wide["range at 4"]
            low, high = wide["range at 1"]
            axis.plot([i - 0.22] * 2, [low4, high4], color=BLUE, linewidth=1.4)
            axis.plot([i - 0.22] * 2, [low, high], color=BLUE, linewidth=6.0, solid_capstyle="butt")
            limit = wide["any method, truth w0wa"]["equivalent error"]
            axis.plot(
                [i] * 2, [form["mean"] - limit, form["mean"] + limit], color=TEAL, linewidth=6.0, solid_capstyle="butt"
            )
            axis.plot(
                [i + 0.22] * 2,
                [form["mean"] - form["error"], form["mean"] + form["error"]],
                color=ORANGE,
                linewidth=6.0,
                solid_capstyle="butt",
            )
            del field
        axis.axhline(-1.0, color=INK, linewidth=1.0)
        axis.set_xticks(range(4), ["0.1\n0.51", "0.51\n0.93", "0.93\n1.32", "1.32\n2.33"])
        axis.set_title(f"DESI + CMB\n{LABEL[name]}")
        axis.grid(axis="x", visible=False)
        axis.set_xlabel("from redshift\nto redshift")
        axis.set_ylim(-2.35, 0.1)
    axes[0].set_ylabel("mean equation of state")
    for color, text in (
        (BLUE, "every history with \u22123 \u2264 w \u2264 1"),
        (TEAL, "smallest error any method can have"),
        (ORANGE, "within $w_0w_a$"),
    ):
        axes[0].plot([], [], color=color, linewidth=6.0, label=text, solid_capstyle="butt")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(figure, "atlas", "dark_energy_atlas")


def simulations() -> None:
    """Distribution of the phantom statistic for universes without a phantom phase, and the bound for all of them."""
    from scipy.stats import chi2

    record = read("calibration")["tests"]
    figure, axes = plt.subplots(1, 4, figsize=(7.6, 3.0), sharey=True, layout="constrained")
    truths = (("LCDM", BLUE), ("best field", ORANGE), ("late thawing", TEAL), ("early thawing", AMBER))
    x = np.linspace(0.0, 16.0, 400)
    for axis, name in zip(axes, CURRENT, strict=True):
        for truth, color in truths:
            values = np.sort(np.array(record[name][truth]["phantom statistic"]))
            share = 1.0 - np.arange(values.size) / values.size
            axis.step(
                np.maximum(values, 0.0),
                share,
                where="post",
                color=color,
                linewidth=1.5,
                label={"LCDM": "\u039bCDM"}.get(truth, truth),
            )
        axis.plot(x, chi2.sf(x, 3), color=INK, linewidth=1.4, linestyle=(0, (4, 2)), label="bound for every field")
        seen = record[name]["observed"]["phantom"]
        axis.axvline(max(seen, 0.0), color=MUTED, linewidth=1.2)
        axis.annotate(
            f"data {seen:.1f}".replace("-", "\u2212"), (max(seen, 0.0), 1.3), xytext=(3, 0), textcoords="offset points",
            fontsize=9, color=INK, va="center", annotation_clip=False,
        )  # fmt: skip
        axis.set_yscale("log")
        axis.set_ylim(2e-3, 1.8)
        axis.set_xlim(0.0, 14.0)
        axis.set_title(LABEL[name])
        axis.set_xlabel("\u03c7\u00b2(field) \u2212 \u03c7\u00b2($w_0w_a$)")
    axes[0].set_ylabel("share of simulations above")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    save(figure, "simulations")


def design() -> None:
    """Distance between the twins after one more measurement of 0.5 per cent."""
    record = read("design")["samples"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, layout="constrained")
    for axis, quantity, title in zip(
        axes, ("DH", "DM"), ("Expansion rate, D$_H$ / r$_d$", "Distance, D$_M$ / r$_d$"), strict=True
    ):
        for name in ("Pantheon+", "Union3.1", "DES-Dovekie"):
            entry = record[name]
            axis.plot(
                entry["redshift"],
                entry["one more measurement"][quantity],
                color=SAMPLE[name],
                marker=MARK[name],
                markeredgecolor="white",
                label=LABEL[name],
            )
            axis.axhline(entry["distance now"], color=SAMPLE[name], linewidth=1.0, linestyle=(0, (4, 3)))
        axis.set_title(title)
        axis.set_xlabel("redshift of a new measurement with an error of 0.5 %")
    axes[0].set_ylabel("distance between the twins [\u03c3]")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(figure, "design")


def matter() -> None:
    """Chi-square of the best field and of LCDM against the matter density."""
    record = read("systematics")["matter density"]
    figure, axes = plt.subplots(1, 4, figsize=(7.6, 3.1), sharey=True, layout="constrained")
    for axis, name in zip(axes, CURRENT, strict=True):
        entry = record[name]
        x = np.array(entry["omega_bc"])
        field, lcdm = np.array(entry["field"]), np.array(entry["LCDM"])
        base = field.min()
        mean, error = entry["measured"]
        axis.axvspan(mean - error, mean + error, color="#ececec", linewidth=0)
        axis.plot(x, field - base, color=BLUE, label="best field")
        axis.plot(x, lcdm - base, color=ORANGE, label="\u039bCDM")
        axis.set_ylim(0.0, 40.0)
        axis.set_xlim(x[0], x[-1])
        axis.set_xticks([0.132, 0.138, 0.144])
        axis.set_title(LABEL[name])
        axis.set_xlabel("$\\omega_{bc}$")
    axes[0].set_ylabel("\u03c7\u00b2 minus its smallest value for fields")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "matter_density")


def preference() -> None:
    """What the preference for a phantom phase rests on: the statistic for changed data and assumptions."""
    from scipy.stats import chi2

    system, spectra = read("systematics")["variations"], read("spectra")["fits"]
    groups = (
        (
            "Three numbers of the CMB",
            [
                ("as they are", "baseline"),
                ("without the galaxies at z = 0.71", "without LRG2"),
                ("slightly open universe", "open universe, Omega_k h^2 = 0.001"),
                ("matter density unknown", "no information on the matter density"),
            ],
        ),
        (
            "Planck 2018 spectra",
            [
                ("spectra", "spectra"),
                ("+ lensing, growth", "spectra, lensing, growth"),
                ("the same, smoothing of the peaks free", "spectra, lensing, growth, free smoothing"),
                ("spectra, smoothing of the peaks free", "spectra, free smoothing"),
            ],
        ),
    )
    figure, axis = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    place, ticks, names = 0.0, [], []
    for title, rows in groups:
        axis.text(-0.022, place, title, transform=axis.get_yaxis_transform(), ha="right", va="center", weight="bold")
        place += 1.0
        for text, key in rows:
            for k, name in enumerate(CURRENT):
                if title.startswith("Three"):
                    value = system[name][key]["field"] - system[name][key]["w0wa"]
                else:
                    value = spectra[key][name]["phantom statistic"]
                axis.plot(
                    [value], [place + 0.16 * (k - 1.5)], linestyle="", marker=MARK[name], markersize=7, color=SAMPLE[name],
                    markeredgecolor="white", label=LABEL[name] if place == 1.0 else None, clip_on=False,
                )  # fmt: skip
            ticks.append(place)
            names.append(text)
            place += 1.0
        place += 0.35
    threshold = chi2.isf(0.05, 3)
    axis.axvline(0.0, color=MUTED, linewidth=1.0)
    axis.axvline(threshold, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    axis.annotate("chance does this in\nat most 5 % of the cases", (threshold, -0.95), xytext=(5, 0), textcoords="offset points",
                  fontsize=9, color=INK, va="center", annotation_clip=False)  # fmt: skip
    axis.annotate("a scalar field\nfits better", (0.0, -0.95), xytext=(-5, 0), textcoords="offset points", fontsize=9,
                  color=MUTED, ha="right", va="center", annotation_clip=False)  # fmt: skip
    axis.annotate("$w_0w_a$\nfits better", (0.0, -0.95), xytext=(5, 0), textcoords="offset points", fontsize=9,
                  color=MUTED, va="center", annotation_clip=False)  # fmt: skip
    axis.set_yticks(ticks, names)
    axis.set_ylim(place - 0.6, -0.4)
    axis.set_xlim(-6.5, 12.0)
    axis.set_xticks([-5, 0, 5, 10])
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("\u03c7\u00b2 of the best scalar field minus \u03c7\u00b2 of the best $w_0w_a$")
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(figure, "preference", "dark_energy_preference")


def modes() -> None:
    """The combinations of w(z) that the data measure best, and the evidence in each."""
    record = read("spectrum")["samples"]
    figure = plt.figure(figsize=(7.6, 3.2), layout="constrained")
    grid = figure.add_gridspec(1, 7)
    axes = [figure.add_subplot(grid[0, i]) for i in range(4)]
    for k, axis in enumerate(axes):
        for name in CURRENT[1:]:
            entry = record[name]
            mode = np.array(entry["modes"][k])
            mode = mode * np.sign(mode[np.argmax(np.abs(mode))])
            axis.plot(np.expm1(entry["ln(1 + z)"]), mode, color=SAMPLE[name], linewidth=1.6, label=LABEL[name])
        axis.axhline(0.0, color=MUTED, linewidth=0.8)
        axis.set_title(f"mode {k + 1}")
        axis.set_xlabel("redshift")
        axis.set_ylim(-3.2, 3.6)
        if k:
            axis.set_yticklabels([])
    axes[0].set_ylabel("change of w")
    last = figure.add_subplot(grid[0, 4:])
    for name in CURRENT[1:]:
        entry = record[name]
        gained = entry["improvement of chi2 with the first k modes"][:8]
        last.plot(np.arange(1, 9), gained, color=SAMPLE[name], marker=MARK[name], markeredgecolor="white")
    last.set_title("evidence, linear approximation")
    last.set_xlabel("number of modes")
    last.set_ylabel("\u03c7\u00b2 gained")
    last.set_ylim(0.0, 21.0)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(figure, "modes")


ALL = (allowed_region, cost, forms, twins, atlas, simulations, preference, design, matter, modes)


def main() -> None:
    wanted = set(sys.argv[1:])
    for draw in ALL:
        if not wanted or draw.__name__ in wanted:
            draw()
            print(draw.__name__)


if __name__ == "__main__":
    main()
