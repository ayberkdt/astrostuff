"""The distance ladder: what it says, on which rung it rests, and whether it needs the straight line of the Cepheids.

python ladder.py        # some seconds; downloads 49 MB at the first call
"""

from __future__ import annotations

import numpy as np
from common import ladder, write
from scipy.optimize import minimize_scalar
from scipy.stats import chi2 as chi2_law

from kozmos.cosmology.distance_ladder import CEPHEIDS, hubble_constant_range, solve_ladder

PLANCK_H0 = (67.36, 0.54)  # LCDM, [Planck2020] Table 2


def tension(relation: str) -> tuple[float, float]:
    """Rise of chi-square if the ladder and Planck in LCDM share one Hubble constant, and the common value."""
    system = ladder()
    best = hubble_constant_range(system, 1.0, relation)
    # the profile of chi-square is close to a parabola in log H0 on each side; it is evaluated through its ranges
    levels = np.array([1.0, 4.0, 9.0, 16.0, 25.0, 36.0])
    low = np.array([hubble_constant_range(system, v, relation).lowest for v in levels])
    x = np.log(np.concatenate([[best.best], low]))
    root = np.concatenate([[0.0], np.sqrt(levels)])

    def total(h0: float) -> float:
        mine = np.interp(-np.log(h0), -x, root) ** 2
        return float(mine + ((h0 - PLANCK_H0[0]) / PLANCK_H0[1]) ** 2)

    found = minimize_scalar(total, bounds=(PLANCK_H0[0], best.best), method="bounded", options={"xatol": 1e-6})
    return float(found.fun), float(found.x)


def main() -> None:
    system = ladder()
    whole = solve_ladder(system)
    out = {
        "published ladder": {
            "H0": whole.hubble_constant, "error": whole.hubble_error, "chi2": whole.chi2,
            "degrees of freedom": whole.degrees_of_freedom,
            "luminosity of the supernovae [mag]": whole.value("supernova"),
            "metallicity [mag / dex]": whole.value("metallicity"),
        },
        "anchors": {}, "relation of the Cepheids": {}, "against Planck in LCDM": {},
    }  # fmt: skip
    choices = {
        "NGC 4258 alone": ("LMC", CEPHEIDS), "Milky Way alone": ("N4258", "LMC"), "LMC alone": ("N4258", CEPHEIDS),
        "without NGC 4258": ("N4258",), "without the Milky Way": (CEPHEIDS,), "without the LMC": ("LMC",),
    }  # fmt: skip
    for name, without in choices.items():
        straight, free = solve_ladder(system, without), hubble_constant_range(system, without=without)
        out["anchors"][name] = {
            "straight": [straight.hubble_constant, straight.hubble_error],
            "any decreasing relation": [free.lowest, free.best, free.highest],
        }
    for relation in ("straight", "decreasing", "any"):
        for nodes in (25,) if relation == "straight" else (10, 25, 40):
            one = hubble_constant_range(system, 1.0, relation, nodes)
            five = hubble_constant_range(system, 25.0, relation, nodes)
            free = 2 if relation == "straight" else nodes
            gain = whole.chi2 - one.chi2
            out["relation of the Cepheids"][f"{relation}, {free} numbers"] = {
                "H0": [one.lowest, one.best, one.highest], "chi-square + 25": [five.lowest, five.highest],
                "chi2": one.chi2, "gain over the straight line": gain,
                "probability of such a gain by chance": float(chi2_law.sf(gain, free - 2)) if free > 2 else None,
                "log10 period": one.log_period, "absolute magnitude": one.luminosity,
            }  # fmt: skip
    for relation in ("straight", "decreasing"):
        rise, common = tension(relation)
        out["against Planck in LCDM"][relation] = {"rise of chi-square": rise, "sigma": rise**0.5, "common H0": common}
    write("ladder", out)
    print(f"H0 = {whole.hubble_constant:.2f} +- {whole.hubble_error:.2f}")
    for name, v in out["anchors"].items():
        print(f"{name:24s}", np.round(v["straight"], 2), np.round(v["any decreasing relation"], 2))
    for name, v in out["relation of the Cepheids"].items():
        print(f"{name:24s}", np.round(v["H0"], 2), np.round(v["chi-square + 25"], 2), round(v["gain over the straight line"], 1),
              v["probability of such a gain by chance"])  # fmt: skip
    print(out["against Planck in LCDM"])


if __name__ == "__main__":
    main()
