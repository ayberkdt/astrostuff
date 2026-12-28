"""Compare the chi-squares of ``kozmos.cosmology.distance_likelihood`` with the likelihood code Cobaya.

Both codes get the same expansion history and sound horizon (from CAMB) at 40 random points of (H0, omega_b, omega_c,
w0, wa) and the same data files; what is compared is everything after that: distances, the order of the rows, the
covariances, and the treatment of the free magnitude. Check LK-V05 of the expansion plan asks for a difference below
1e-6 at 30 points or more.

Needs Cobaya and CAMB, which are not dependencies of the library, and their data:

    pip install cobaya==3.6.2 camb==2.0.5
    cobaya-install bao.desi_dr2.desi_bao_all sn.pantheonplus sn.union3 sn.desy5 sn.desdovekie -p PACKAGES
    python projects/dark_energy/compare_with_cobaya.py PACKAGES

Output: ``projects/dark_energy/cobaya_comparison.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import camb
import cobaya
import numpy as np
from cobaya.model import get_model

from kozmos.archives.distance_data import SUPERNOVA_SAMPLES, load_desi_bao, load_supernovae
from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.distance_likelihood import bao_fit, supernova_fit

CACHE = Path(__file__).resolve().parents[2] / "data" / "raw"
OUT = Path(__file__).resolve().with_name("cobaya_comparison.json")
NAMES = {
    "bao": "bao.desi_dr2.desi_bao_all",
    "pantheon_plus": "sn.pantheonplus",
    "union3": "sn.union3",
    "des_y5": "sn.desy5",
    "des_dovekie": "sn.desdovekie",
}
RANGES = {"H0": (60.0, 76.0), "ombh2": (0.021, 0.0235), "omch2": (0.09, 0.15), "w": (-1.3, -0.4), "wa": (-1.8, 0.3)}
POINTS = 40


def main(packages: str) -> None:
    model = get_model(
        {
            "likelihood": dict.fromkeys(NAMES.values()),
            "theory": {"camb": {"extra_args": {"dark_energy_model": "ppf", "num_massive_neutrinos": 1, "nnu": 3.044}}},
            "params": {k: {"prior": {"min": low, "max": high}} for k, (low, high) in RANGES.items()}
            | {"mnu": 0.06, "tau": 0.055, "As": 2.1e-9, "ns": 0.965, "rdrag": None},
            "packages_path": packages,
            "stop_at_error": True,
        }
    )
    model.add_requirements({"CAMBdata": None})
    bao = load_desi_bao(CACHE / "distance_data")
    samples = {
        name: load_supernovae(name, CACHE if name == "pantheon_plus" else CACHE / "distance_data")
        for name in SUPERNOVA_SAMPLES
    }
    rng = np.random.default_rng(5)
    difference: dict[str, list[float]] = {name: [] for name in NAMES}
    for _ in range(POINTS):
        point = {k: float(rng.uniform(*limits)) for k, limits in RANGES.items()}
        reference = model.logposterior(point, as_dict=True, cached=False)
        background = model.provider.get_CAMBdata()

        def e_function(z, background=background, h0=point["H0"]):
            return np.asarray(background.hubble_parameter(np.atleast_1d(z))).reshape(np.shape(z)) / h0

        fit = bao_fit(bao, e_function)
        amplitude = SPEED_OF_LIGHT_KM_S / point["H0"] / reference["derived"]["rdrag"]
        ours = {"bao": fit.chi2 + ((amplitude - fit.amplitude) / fit.amplitude_sigma) ** 2}
        ours |= {name: supernova_fit(sample, e_function).chi2 for name, sample in samples.items()}
        for name, key in NAMES.items():
            difference[name].append(ours[name] + 2.0 * reference["loglikes"][key])
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": {"cobaya": cobaya.__version__, "camb": camb.__version__, "numpy": np.__version__},
        "points": POINTS,
        "ranges": RANGES,
        "largest_difference_in_chi_square": {name: float(np.max(np.abs(v))) for name, v in difference.items()},
        "target": 1e-6,
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["largest_difference_in_chi_square"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
