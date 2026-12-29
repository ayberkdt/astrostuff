"""Universes that differ in the nature of dark energy and hardly at all in what we measure.

For a universe with the w0-wa dark energy that the data prefer, the closest universe with a dark energy that is nowhere
phantom is found over *all* histories with -1 <= w <= 1. Their distance in standard deviations of all data together
limits what any analysis of these data can do to tell them apart. The twin is then turned into a scalar field with a
smooth potential, and the equation of motion of that field is integrated to check that it is a possible universe.

Usage (about five minutes): python projects/cosmic_limits/twins.py
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from common import CURRENT, NEUTRINO_MATTER, ModelFit, distance_fit, model_point, write
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from kozmos.cosmology.early_universe import photon_density_h2
from kozmos.cosmology.scalar_field import integrate_quintessence
from kozmos.limits import largest_power, ramp_history

# posterior means with the full microwave background: [DESI2025DR2] Eq. (26) for Pantheon+, [Hoyt2026] abstract for Union3.1
# and [Hauptmann2026] table 2 for DES-Dovekie
PUBLISHED = {"Pantheon+": (-0.838, -0.62), "Union3.1": (-0.719, -0.95), "DES-Dovekie": (-0.81, -0.73)}
FLOORS = (-1.02, -1.05, -1.1, -1.2)


def ideal(fit, p):
    """The fit with the data that the flat model p = (y1, y2, h, w0, wa) would give without errors."""
    setting, point = model_point(fit, p)
    return fit.with_data(fit.predicted(setting, point, p[:2])), setting, point


def scaled(fit, factor: float):
    """The same data with all errors multiplied by a factor."""
    options = {
        "bao": replace(fit.bao, covariance=fit.bao.covariance * factor**2),
        "cmb": (fit.cmb[0], fit.cmb[1] * factor**2),
    }
    if fit.supernovae is not None:
        options["supernovae"] = replace(fit.supernovae, precision=fit.supernovae.precision / factor**2)
    return fit.changed(**options)


def differences(fit, best, setting, point) -> dict:
    """Largest relative differences between two universes at the redshifts of the data, in units of the sound horizon."""
    a, b = best.region, setting.region
    d = a.hubble_distances(best.point) / b.hubble_distances(point) - 1.0
    r = a.comoving_distances(best.point)[1:] / b.comoving_distances(point)[1:] - 1.0
    seen = fit.redshift >= 0.05
    return {
        "largest difference of D_M / r_d at z >= 0.05": float(np.max(np.abs(r[seen[1:]]))),
        "largest difference of D_H / r_d at z >= 0.05": float(np.max(np.abs(d[seen]))),
        "at redshift": float(fit.redshift[seen][np.argmax(np.abs(d[seen]))]),
    }


def distances_to(fit, p) -> dict:
    """Distance of a universe from the closest member of several classes."""
    data, setting, point = ideal(fit, p)
    field = data.best()
    delta = float(np.sqrt(field.chi2))
    out = {
        "w0, wa": [float(p[3]), float(p[4])],
        "distance from LCDM": float(np.sqrt(ModelFit(data).best(0)[0])),
        "distance from the closest field": delta,
        "largest power at 5 per cent false alarms": float(largest_power(delta, 0.05)),
        "largest power at 0.27 per cent false alarms": float(largest_power(delta, 0.0027)),
        "factor by which all errors must shrink for a distance of 3 and of 5": [3.0 / delta, 5.0 / delta],
        "distance from the closest dark energy with w >= floor": {
            str(w): float(np.sqrt(max(data.changed(lowest_w=w).best().chi2, 0.0))) for w in FLOORS
        },
        "closest field": {
            **differences(data, field, setting, point),
            "H0": float(fit.changed().expansion_rate_at(0.0)(data.setting(field.standardized), field.point)[0]),
            "omega_bc": float(field.densities[1]),
        },
    }
    half = scaled(data, 0.5).best()
    out["check: distance with half the errors, over two"] = float(np.sqrt(half.chi2)) / 2.0
    return out


def as_scalar_field(fit, best, label: str) -> dict:
    """Smooth the closest history and express it as a canonical scalar field; return its potential and the checks."""
    history = ramp_history(best.region, best.point)
    setting = fit.setting(best.standardized)
    x = np.linspace(-0.3, np.log(40.0), 24001)  # ln(1 + z)
    step = x[1] - x[0]
    z = np.expm1(np.maximum(x, 0.0))
    density = np.log(history.dark_density(np.minimum(z, 2.33)) / setting.unit)  # in units of (100 km/s/Mpc)^2
    smooth = gaussian_filter1d(density, 0.012 / step) + 2e-4 * (x - x[0])  # w stays above -1 everywhere
    slope = np.gradient(smooth, step)
    keep = x >= -1e-12
    x, smooth, slope = x[keep], smooth[keep], slope[keep]
    dark = np.exp(smooth)
    w = slope / 3.0 - 1.0
    matter = float(best.densities[1]) + NEUTRINO_MATTER
    radiation = float(photon_density_h2()) * 1.68
    total = matter * np.exp(3.0 * x) + radiation * np.exp(4.0 * x) + dark
    h2 = float(total[0])
    # with 8 pi G = 1: phi' = sqrt(3 (1 + w) Omega), V = (1 - w) rho / 2
    speed = np.sqrt(slope * dark / total)
    field = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * step)])  # grows with ln(1 + z)
    potential = 0.5 * (1.0 - w) * dark / h2
    curve = PchipInterpolator(field, potential)
    slope_of_v = curve.derivative()
    first = -1 - int(0.02 / step)
    solution = integrate_quintessence(
        lambda q: curve(np.real(q)),
        float(field[first]),
        -float(speed[first]),
        (-float(x[first]), 0.0),
        matter / h2,
        radiation / h2,
        potential_derivative=lambda q: float(slope_of_v(q)),
        n_eval=np.linspace(-float(x[first]), 0.0, 600),
        rtol=1e-9,
    )
    rebuilt = np.interp(-solution.n, x, np.sqrt(total / h2))
    # chi-square of the smooth history for the real data, with the baryon and matter densities of the twin refitted
    today = np.interp(0.0, x, dark)
    curve_x = PchipInterpolator(x, dark)

    def dark_density(t):
        return curve_x(np.minimum(np.log1p(t), x[-1]))

    def shifted(q):
        s = fit.setting(q[:2])
        return s, fit.point_of(s, lambda t: q[2] * dark_density(t))

    model = ModelFit(fit)

    def residuals(q):
        s, point = shifted(q)
        expected = fit.predicted(s, point, q[:2])
        parts = [model.bao_root @ (expected.bao - fit.data.bao), model.cmb_root @ (expected.cmb - fit.data.cmb)]
        if model.sn_root is not None:
            parts.append(model.sn_root @ (expected.supernovae - fit.data.supernovae))
        return np.concatenate(parts)

    found = least_squares(residuals, [*best.standardized, 1.0], x_scale=[1.0, 1.0, 0.01])
    show = np.unique(np.round(np.linspace(0, field.size - 1, 400)).astype(int))
    print(
        f"   {label}: field moves {field[np.searchsorted(x, np.log(3.33))]:.3f}; equation of motion reproduces H to "
        f"{np.max(np.abs(solution.e / rebuilt - 1.0)):.1e}; w in [{w.min():.4f}, {w.max():.3f}]",
        flush=True,
    )
    return {
        "smoothing in ln(1 + z)": 0.012,
        "range of w": [float(w.min()), float(w.max())],
        "distance the field moves for z < 2.33, in reduced Planck masses": float(
            field[np.searchsorted(x, np.log(3.33))]
        ),
        "largest relative difference of H from the integrated equation of motion": float(
            np.max(np.abs(solution.e / rebuilt - 1.0))
        ),
        "chi2 of the smooth field": 2.0 * float(found.cost),
        "today's density": float(today),
        "field": field[show].tolist(),
        "potential over critical density": potential[show].tolist(),
        "redshift": np.expm1(x[show]).tolist(),
        "w": w[show].tolist(),
    }


def at_a_point(fit, where: float = 0.5) -> list[dict]:
    """A cosmological constant except for a short interval with w = 1: how short must it be to go unnoticed?"""
    p = ModelFit(fit).best(0)[1]
    data, setting, _ = ideal(fit, p)
    today = p[2] ** 2 - float(setting.region.known[0]) / setting.unit
    model = ModelFit(data)
    rows = []
    for width in (0.003, 0.01, 0.03, 0.1):
        low, high = np.log1p(where - width / 2), np.log1p(where + width / 2)

        def dark(z, scale=1.0, low=low, high=high):
            return scale * today * np.exp(6.0 * np.clip(np.log1p(z) - low, 0.0, high - low))

        # the integration must see the corners
        fine = data.changed(extra_redshift=(where - width / 2, where, where + width / 2))

        def residuals(q, dark=dark, fine=fine):
            s = fine.setting(q[:2])
            expected = fine.predicted(s, fine.point_of(s, lambda z: dark(z, q[2])), q[:2])
            return np.concatenate(
                [
                    model.bao_root @ (expected.bao - data.data.bao),
                    model.sn_root @ (expected.supernovae - data.data.supernovae),
                    model.cmb_root @ (expected.cmb - data.data.cmb),
                ]
            )

        found = least_squares(residuals, [p[0], p[1], 1.0], x_scale=[1.0, 1.0, 0.01])
        rows.append({"width in redshift": width, "w there": 1.0, "distance": float(np.sqrt(2.0 * found.cost))})
        print(f"   w = +1 at z = {where} over {width}: distance {rows[-1]['distance']:.3f}", flush=True)
    return rows


def pairs(fit, p) -> list[dict]:
    """The two members of a class that lie within one standard deviation of a universe and differ most in a property."""
    out = []
    for floor, (z1, z2) in (
        (-3.0, (0.1, 0.51)), (-3.0, (0.51, 0.934)), (-3.0, (0.934, 1.321)), (-1.5, (0.51, 2.33)), (-3.0, (1.321, 2.33)),
    ):  # fmt: skip
        wide = fit.changed(lowest_w=floor, extra_redshift=(0.1,))
        data, _, _ = ideal(wide, p)
        nearest = data.best()
        quantity = data.mean_w_between(z1, z2)
        both = [data.extreme(quantity, nearest.chi2 + 1.0, side, best=nearest) for side in (-1, 1)]
        ends = []
        for end in both:
            history = ramp_history(end.region, end.point)
            ends.append(
                {
                    "mean w": end.value,
                    "distance from the common centre": float(np.sqrt(end.chi2)),
                    "corners": {"redshift": history.redshift.tolist(), "density": history.density.tolist()},
                }
            )
        a, b = (data.predicted(data.setting(e.standardized), e.point, e.standardized) for e in both)
        model = ModelFit(data)
        gap = np.concatenate(
            [
                model.bao_root @ (a.bao - b.bao),
                model.sn_root @ (a.supernovae - b.supernovae),
                model.cmb_root @ (a.cmb - b.cmb),
            ]
        )
        entry = {
            "class": f"{floor} <= w <= 1",
            "property": f"mean w between z = {z1} and {z2}",
            "distance between the twins": float(np.linalg.norm(gap)),
            "twins": ends,
        }
        print(
            f"   {entry['property']}, {entry['class']}: {ends[0]['mean w']:+.3f} and {ends[1]['mean w']:+.3f} at a "
            f"distance of {entry['distance between the twins']:.2f}",
            flush=True,
        )
        out.append(entry)
    return out


def main() -> None:
    out: dict = {"distance of the preferred universe": {}, "distance of the published universe": {}, "potential": {}}
    for name in CURRENT:
        fit = distance_fit(name)
        model = ModelFit(fit)
        p = model.best(2)[1]
        entry = distances_to(fit, p)
        out["distance of the preferred universe"][name] = entry
        print(
            f"{name:12s} w0 {p[3]:+.3f} wa {p[4]:+.3f}: LCDM {entry['distance from LCDM']:.2f}, closest field "
            f"{entry['distance from the closest field']:.2f}, floors "
            f"{ {k: round(v, 2) for k, v in entry['distance from the closest dark energy with w >= floor'].items()} }",
            flush=True,
        )
        if name in PUBLISHED:
            w0, wa = PUBLISHED[name]
            held = least_squares(
                lambda q, m=model, f=fit, a=w0, b=wa: m.residuals([*q, a, b], f.data), p[:3], x_scale=[1.0, 1.0, 0.01]
            )
            published = distances_to(fit, np.array([*held.x, w0, wa]))
            out["distance of the published universe"][name] = published
            print(f"   published mean ({w0}, {wa}): {published['distance from the closest field']:.2f}", flush=True)
        best = fit.best()
        out["potential"][name] = {"chi2 of the best field history": best.chi2, **as_scalar_field(fit, best, name)}
    centre = distance_fit("DES-Dovekie")
    out["w at one redshift"] = at_a_point(centre)
    out["pairs"] = pairs(centre, ModelFit(centre).best(0)[1])
    write("twins", out)


if __name__ == "__main__":
    main()
