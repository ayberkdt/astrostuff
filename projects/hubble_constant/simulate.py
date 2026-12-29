"""Is the square root of a rise of chi-square a tension? Simulated data from a universe in which nothing is wrong.

In a linear model with Gaussian errors one more measured number raises the smallest chi-square by the square of a standard
normal number. A class of histories is not linear: its bounds hold the best history back in some directions, and a
cosmological constant lies on the edge of the class -1 <= w <= 1. So the distances of DESI, the supernovae with Cepheid
distances and the compressed microwave background are drawn again and again from a universe with a cosmological constant,
and each time the smallest chi-square of the class is found with and without the ladder. The root of the rise gets a sign:
positive if the ladder finds shorter distances, that is a larger Hubble constant, than the rest, as the real one does. If
the root is a tension in standard deviations, it is above 1, 2 and 3 in 15.9, 2.28 and 0.13 per cent of the cases.

    python simulate.py 1000      # number of data sets; about half an hour on two processors

The early universe is the standard one. Free ionization histories need the full spectra and are not simulated.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from common import acoustic_oscillations, supernovae, write
from late import LATE
from scipy.optimize import brentq
from scipy.stats import norm

from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE, CMB_PRIOR_MEAN, neutrino_density_h2
from kozmos.limits import DistanceFit

CLASSES = tuple(name for name, options in LATE.items() if options)


@lru_cache
def universe(name: str) -> tuple[DistanceFit, tuple[np.ndarray, ...]]:
    """The class with the errors of the real data, and the data without errors of a universe with a cosmological constant."""
    neutrinos = float(neutrino_density_h2(0.0) - 2.0 / 3.0 * neutrino_density_h2(0.0, (0.0, 0.0, 0.0)))
    mean = CMB_PRIOR_MEAN - np.array([0.0, 0.0, neutrinos])
    fit = DistanceFit(
        bao=acoustic_oscillations(), supernovae=supernovae(True), cmb=(mean, CMB_PRIOR_COVARIANCE), **LATE[name]
    )
    densities = np.zeros(2)
    setting = fit.setting(densities)

    def data(constant: float):
        return fit.predicted(setting, fit.point_of(setting, lambda z: np.full(np.shape(z), constant)), densities)

    right = brentq(lambda constant: data(constant).cmb[0] - mean[0], 0.1, 0.8, xtol=1e-13)
    return fit, data(right)


def root(fit: DistanceFit) -> float:
    """Root of the rise of chi-square by the ladder, positive if the ladder finds shorter distances than the rest."""
    nodes = fit.supernovae
    free = fit.changed(supernovae=nodes.with_unknown_luminosity()).best(gap=1e-5)
    rise = fit.best(gap=1e-5).chi2 - free.chi2
    expected = fit.predicted(fit.setting(free.standardized), free.point, free.standardized).supernovae
    longer = float(np.sum(nodes.precision @ (expected - nodes.difference_mag)))
    return float(np.copysign(max(rise, 0.0) ** 0.5, longer))


def roots(seed: int) -> list[float]:
    """The root for every class in one simulated data set; the errors are the same for all classes."""
    out = []
    for name in CLASSES:
        fit, clean = universe(name)
        noise = fit.noise(np.random.default_rng([20261229, seed]))
        out.append(root(fit.with_data(type(clean)(*(a + b for a, b in zip(clean, noise, strict=True))))))
    return out


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    record = {"data sets": count, "expected share above": {str(k): float(norm.sf(k)) for k in (1, 2, 3)}}
    record["real data"] = {name: root(universe(name)[0]) for name in CLASSES}
    print("real data:", {k: round(v, 2) for k, v in record["real data"].items()}, flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        found = np.array(list(pool.map(roots, range(count), chunksize=5))).T
    for name, values in zip(CLASSES, found, strict=True):
        record[name] = {
            "mean": float(values.mean()),
            "standard deviation": float(values.std(ddof=1)),
            "share above": {str(k): float(np.mean(values > k)) for k in (1, 2, 3)},
            "share below": {str(-k): float(np.mean(values < -k)) for k in (1, 2, 3)},
            "roots": np.round(np.sort(values), 3).tolist(),
        }
        print(
            name,
            {k: v for k, v in record[name].items() if k != "roots"},
            "smallest and largest",
            values.min(),
            values.max(),
        )
    write("simulations", record)
