"""Can distances tell whether dark energy has the symmetries of a special potential?

For a flat universe with matter and a scalar field the equations have the most Noether symmetries for one potential,

    V = V_L + V_1 exp(-lambda phi)  with  lambda = sqrt(3/2)

(``kozmos.cosmology.noether_dark_energy``, ``kozmos.mechanics.symmetry``). Two questions:

1. How much of the improvement that *any* scalar field can reach over the cosmological constant does the symmetric
   family reach? It has one parameter more than LCDM.
2. For fields of the same shape with another slope, which do not have these symmetries, how far is the closest universe
   of the symmetric family? This is a limit for every analysis (theorem 6 of the plan ``cosmic-limits``).

The field starts at rest. The corrected prior on the matter density is used, see ``common.py``.

Usage (about five minutes): python projects/cosmic_limits/symmetry.py
"""

from __future__ import annotations

import json

import numpy as np
from common import RESULTS, SAMPLES, ModelFit, distance_fit, write
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from kozmos.cosmology.noether_dark_energy import SLOPE, thawing_e_function, thawing_eos
from kozmos.cosmology.scalar_field import thawing_history
from kozmos.limits import largest_power

SLOPES = (0.3, 0.6, 1.0, SLOPE, 1.5, 2.0, 3.0)
_GRID = np.expm1(np.linspace(0.0, np.log(6.0), 160))


def symmetric_shape(omega_m: float, fraction: float):
    """Density of the dark energy of the symmetric family over its present value, as a function of redshift."""
    rho = thawing_e_function(_GRID, omega_m, fraction) ** 2 - omega_m * (1.0 + _GRID) ** 3
    return _shape(rho / rho[0])


def other_shape(omega_m: float, fraction: float, slope: float):
    """The same for V = V_L + V_1 exp(-slope phi) with the share ``fraction`` of V_1 at the start."""
    history = thawing_history(
        lambda phi: (1.0 - fraction) + fraction * np.exp(-slope * phi),
        omega_m,
        potential_derivative=lambda phi: -slope * fraction * np.exp(-slope * phi),
    )
    rho = history.e_function(_GRID) ** 2 - omega_m * (1.0 + _GRID) ** 3
    return _shape(rho / rho[0])


def _shape(values: np.ndarray):
    curve = CubicSpline(np.log1p(_GRID), np.log(values))
    last = float(np.log1p(_GRID[-1]))
    return lambda z: np.exp(curve(np.minimum(np.log1p(z), last)))


class Fields:
    """Least-squares fits of p = (y1, y2, h, f) with a shape that depends on Omega_m and f."""

    def __init__(self, name: str) -> None:
        self.fit = distance_fit(name)
        self.model = ModelFit(self.fit)

    def expected(self, p, shape):
        setting = self.fit.setting(p[:2])
        known = float(setting.region.known[0]) / setting.unit
        curve = shape(known / p[2] ** 2, float(p[3]))
        return self.fit.predicted(setting, self.fit.point_of(setting, lambda z: (p[2] ** 2 - known) * curve(z)), p[:2])

    def best(self, shape, data=None, start=(0.3, -0.8, 0.67, 0.6), fixed: float | None = None):
        """Smallest chi-square and the parameters; ``fixed`` holds f."""
        data = self.fit.data if data is None else data
        model = self.model

        def residuals(q):
            p = np.append(q, fixed) if fixed is not None else q
            e = self.expected(p, shape)
            parts = [model.bao_root @ (e.bao - data.bao), model.cmb_root @ (e.cmb - data.cmb)]
            if model.sn_root is not None:
                parts.append(model.sn_root @ (e.supernovae - data.supernovae))
            return np.concatenate(parts)

        low, high = np.array([-8.0, -8.0, 0.45, 0.0]), np.array([8.0, 8.0, 0.95, 1.0])
        k = 3 if fixed is not None else 4
        found = least_squares(
            residuals, np.array(start)[:k], bounds=(low[:k], high[:k]), x_scale=np.array([1.0, 1.0, 0.01, 0.2])[:k],
            xtol=1e-10, ftol=1e-10, gtol=1e-10,
        )  # fmt: skip
        return 2.0 * float(found.cost), np.append(found.x, fixed) if fixed is not None else found.x


def main() -> None:
    out: dict = {"slope of the symmetric potential": SLOPE, "samples": {}}
    price = json.loads((RESULTS / "price.json").read_text())["corrected"]
    for name in SAMPLES:
        fields = Fields(name)
        lcdm = fields.model.best(0)[0]
        family, p = fields.best(symmetric_shape)
        pure, _ = fields.best(symmetric_shape, fixed=1.0)
        field = price[name]["field"]["chi2"] if isinstance(price[name]["field"], dict) else price[name]["field"]
        setting = fields.fit.setting(p[:2])
        omega_m = float(setting.region.known[0]) / setting.unit / p[2] ** 2
        entry = {
            "improvement of the best field of all": field - lcdm,
            "improvement of the symmetric family": family - lcdm,
            "share": (family - lcdm) / (field - lcdm),
            "improvement of the pure exponential": pure - lcdm,
            "share f of the exponential": float(p[3]),
            "omega_m": omega_m,
            "w today": float(thawing_eos(0.0, omega_m, float(p[3]))),
        }
        out["samples"][name] = entry
        print(name, {k: round(v, 3) for k, v in entry.items()}, flush=True)
    # closest symmetric universe to fields without the symmetry
    table = {}
    for name in ("DES-Dovekie", "DES-SN5YR"):
        fields = Fields(name)
        rows = []
        for slope in SLOPES:
            chi2, p = fields.best(lambda m, f, slope=slope: other_shape(m, f, slope), start=(0.3, -0.8, 0.67, 0.5))
            ideal = fields.expected(p, lambda m, f, slope=slope: other_shape(m, f, slope))
            distance2, q = fields.best(symmetric_shape, data=ideal, start=(*p[:3], 0.5))
            constant2, _ = fields.best(symmetric_shape, data=ideal, start=p[:3], fixed=0.0)
            distance = float(np.sqrt(distance2))
            rows.append(
                {
                    "slope": slope,
                    "share of the exponential in the best fit": float(p[3]),
                    "chi2 of the best fit relative to LCDM": chi2 - fields.model.best(0)[0],
                    "distance of the closest symmetric universe": distance,
                    "its share f": float(q[3]),
                    "distance of the closest LCDM universe": float(np.sqrt(constant2)),
                    "largest power at 5 per cent false alarms": float(largest_power(distance, 0.05)),
                }
            )
            print(name, {k: round(v, 4) for k, v in rows[-1].items()}, flush=True)
        table[name] = rows
    out["other slopes"] = table
    write("symmetry", out)


if __name__ == "__main__":
    main()
