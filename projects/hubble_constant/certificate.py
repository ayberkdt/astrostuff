"""Certificates: how much the distance ladder costs in every universe whose dark energy has w >= -1.

    python projects/hubble_constant/certificate.py export     writes results/certificates/*.json
    python projects/hubble_constant/certificate.py check      proves the lower bounds from these files alone

The data are DESI DR2, Pantheon+ and the compressed microwave background (angle and two densities), so the early universe is
the standard one; the statement covers every expansion history of the class and all densities of baryons and matter at
once. Without the ladder a history with a certain chi-square exists: it is written in the file. With the ladder no history
can go below the proved bound. The difference is a lower limit of the price of the ladder in the whole class.

Method and check are those of ``projects/cosmic_limits/certificate.py``, whose text explains the theorem. New is one term:
supernovae with distances in megaparsec depend on the sound horizon too, r_d = c / (100 km/s/Mpc) / s_r, which adds the
derivative of -5 log10(s_r) to the tangents. The check uses interval arithmetic of uncertis and shares no code with the
search.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "certificates"
CLASSES = {"field": 1.0, "nec": None}
STATEMENT = {"field": "-1 <= w <= 1", "nec": "w >= -1"}


def _other(name: str):
    """A module of the project ``cosmic_limits``, under a name of its own."""
    folder = HERE.parent / "cosmic_limits"
    spec = importlib.util.spec_from_file_location(f"cosmic_limits_{name}", folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export() -> None:
    import numpy as np
    from common import acoustic_oscillations, supernovae

    from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE, CMB_PRIOR_MEAN, neutrino_density_h2
    from kozmos.limits import DistanceFit, minimize_convex
    from kozmos.limits.distance_limits import _radiation

    base = _other("certificate")
    neutrinos = float(neutrino_density_h2(0.0) - 2.0 / 3.0 * neutrino_density_h2(0.0, (0.0, 0.0, 0.0)))
    prior = (CMB_PRIOR_MEAN - np.array([0.0, 0.0, neutrinos]), CMB_PRIOR_COVARIANCE)
    gauss, weight = np.polynomial.legendre.leggauss(8)

    def hexed(a):
        a = np.asarray(a, dtype=float)
        return float(a).hex() if a.ndim == 0 else [hexed(v) for v in a]

    def rule(a: float, b: float, light) -> dict:
        if not b > a:
            return {"z": [], "g": [], "radiation": []}
        z = a + (b - a) * 0.5 * (gauss + 1.0)
        return {"z": hexed(z), "g": hexed((b - a) * 0.5 * weight), "radiation": hexed(light(z))}

    def tangents(fit, tight, setting, x, omega):
        """M and m as in ``cosmic_limits``, with the dependence of calibrated magnitudes on the sound horizon."""
        sn = fit.supernovae
        plain = fit.changed(supernovae=None, extra_redshift=tuple(sn.redshift))  # the same nodes
        matrix, offset, point = base.linear_chi_square(plain, plain.changed(tangent=tight.tangent), setting, x, omega)
        value, vector = np.linalg.eigh(sn.precision)
        good = value > 1e-10 * value[-1]
        whitening = (vector[:, good] * np.sqrt(value[good])).T
        n, size = setting.region.n, setting.region.size
        path = np.zeros((n + 1, size + 2))
        for i in range(n):
            path[i + 1, n + 1 : n + 2 + i] = 1.0
        r = setting.region.comoving_distances(x)
        magnitude, by, _ = tight._magnitudes(r, setting.sound_horizon)
        rows = by[:, None] * path[tight._sn_at]
        rows[:, size + 1] = -5.0 / np.log(10.0) / point[size + 1]  # r_d = c / (100 s_r)
        rest = sn.difference_mag - magnitude
        return (
            np.vstack([matrix, whitening @ rows]),
            np.concatenate([offset, whitening @ (rest + rows @ point)]),
            point,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    for kind, highest in CLASSES.items():
        options = {"bao": acoustic_oscillations(), "cmb": prior, "highest_w": highest}
        without = DistanceFit(supernovae=supernovae(False), **options).best()
        fit = DistanceFit(supernovae=supernovae(True), **options)
        best = base.polished(fit)
        tight = fit.straightened(best)
        setting = tight.setting(best.standardized)
        region = setting.region
        found = minimize_convex(tight.objective(setting), region, tight._start(setting, None), gap=1e-10)
        light, _ = _radiation(fit.masses_ev)
        matrix, offset, point = tangents(fit, tight, setting, found.point, np.array(best.densities))
        chi2 = float(np.sum((matrix @ point - offset) ** 2))
        z, n = region.redshift, region.n
        density = region.hubble_distances(found.point) ** -2 - region.known
        intervals = []
        for i in range(n):
            a, b = z[i], z[i + 1]
            if highest is None:
                long, short = b, a
            else:
                x1, x2, rise = np.log1p(a), np.log1p(b), np.log(density[i + 1] / density[i])
                long = float(np.clip(np.expm1((6.0 * x2 - rise) / 6.0), a, b))
                short = float(np.clip(np.expm1((6.0 * x1 + rise) / 6.0), a, b))
            intervals.append(
                {
                    "longest": [rule(a, long, light), rule(long, b, light)],
                    "shortest": [rule(a, short, light), rule(short, b, light)],
                }
            )
        edges = np.linspace(np.log1p(z[-1]), np.log1p(region.last_redshift), 41)
        y = (edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (gauss + 1.0)).ravel()
        behind = (np.diff(edges)[:, None] * 0.5 * weight).ravel() * np.exp(y)
        content = {
            "statement": f"smallest chi-square with the ladder over every history with {STATEMENT[kind]} and all densities of "
            "baryons and matter for which s_m and s_r lie within 20 per cent of the point",
            "highest w": highest,
            "omega_b, omega_bc of the point": best.densities.tolist(),
            "chi2 of a history of the class without the ladder": without.chi2,
            "claimed lower bound": chi2 - 1e-3,
            "value at the point": chi2,
            "redshift of the nodes": hexed(z),
            "radiation at the nodes": hexed(light(z)),
            "intervals": intervals,
            "behind": {"z": hexed(np.expm1(y)), "g": hexed(behind), "radiation": hexed(light(np.expm1(y)))},
            "M": hexed(matrix),
            "m": hexed(offset),
            "point": hexed(point),
            "multipliers": hexed(np.maximum(found.multipliers, 0.0)),
        }
        path = RESULTS / f"ladder_{kind}.json"
        path.write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")
        print(
            f"{STATEMENT[kind]:12s} with ladder {chi2:.6f} (search {best.chi2:.6f}), without {without.chi2:.6f}",
            flush=True,
        )


def check() -> None:
    base = _other("certificate")
    for kind, words in STATEMENT.items():
        content = json.loads((RESULTS / f"ladder_{kind}.json").read_text(encoding="utf-8"))
        bound = base.proved_bound(content)
        free = content["chi2 of a history of the class without the ladder"]
        verdict = "PROVED" if bound.lo >= content["claimed lower bound"] else "NOT PROVED"
        price = bound.lo - free
        print(f"{verdict}: with the ladder chi2 >= {bound.lo:.6f} for every history with {words} and all densities; without it "
              f"{free:.6f} is reached, so the ladder costs at least {price:.3f}, or {price**0.5:.2f} standard deviations")  # fmt: skip
        if verdict != "PROVED":
            raise SystemExit(1)


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
