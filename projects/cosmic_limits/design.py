"""Which measurement would tell the universes apart?

The distance between the preferred w0wa universe and its closest field (see ``twins.py``) is computed again with one
more measurement, or with one of the present ones improved, and the closest field is searched anew every time: a
measurement that the field can adapt to is worth nothing. This is the criterion of T-optimality ([Dette2009] Eq. 2.4).
At the best redshift the precision is varied, alone and together with a better matter density.

Usage (about five minutes): python projects/cosmic_limits/design.py
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from common import ModelFit, distance_fit, model_point, write

from kozmos.cosmology.distance_likelihood import BaoData

PRECISION = 0.005
PRECISIONS = (0.02, 0.01, 0.005, 0.0025)
REDSHIFTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0, 2.3, 2.7, 3.2, 4.0)
TRACERS = {
    "BGS z = 0.295": (0,),
    "LRG1 z = 0.51": (1, 2),
    "LRG2 z = 0.706": (3, 4),
    "LRG3+ELG1 z = 0.934": (5, 6),
    "ELG2 z = 1.321": (7, 8),
    "QSO z = 1.484": (9, 10),
    "Lya z = 2.33": (11, 12),
}


def with_measurement(fit, p, kind: str, z: float, precision: float = PRECISION):
    """One more distance in units of r_d at a redshift, with the value that the assumed universe gives."""
    wide = fit.changed(extra_redshift=(z,))
    setting, point = model_point(wide, p)
    region = setting.region
    i = wide.node(z)
    value = region.hubble_distances(point)[i] if kind == "DH" else region.comoving_distances(point)[i]
    covariance = np.zeros((len(fit.bao) + 1,) * 2)
    covariance[:-1, :-1], covariance[-1, -1] = fit.bao.covariance, (precision * value) ** 2
    more = BaoData(np.append(fit.bao.z, z), (*fit.bao.quantity, kind), np.append(fit.bao.ratio, value), covariance)
    return fit.changed(bao=more)


def improved(fit, which: tuple[int, ...], factor: float = 0.5):
    """The errors of some acoustic measurements multiplied by a factor."""
    scale = np.ones(len(fit.bao))
    scale[list(which)] = factor
    return fit.changed(bao=replace(fit.bao, covariance=fit.bao.covariance * scale * scale[:, None]))


def main() -> None:
    out: dict = {"relative error of a new measurement": PRECISION, "samples": {}}
    for name in ("Pantheon+", "Union3.1", "DES-Dovekie"):
        fit = distance_fit(name)
        p = ModelFit(fit).best(2)[1]
        setting, point = model_point(fit, p)
        ideal = fit.with_data(fit.predicted(setting, point, p[:2]))
        start = float(np.sqrt(ideal.best().chi2))
        entry: dict = {"distance now": start, "one more measurement": {}, "one measurement improved": {}}
        for kind in ("DH", "DM"):
            entry["one more measurement"][kind] = [
                float(np.sqrt(with_measurement(ideal, p, kind, z).best().chi2)) for z in REDSHIFTS
            ]
        entry["redshift"] = list(REDSHIFTS)
        for label, which in TRACERS.items():
            entry["one measurement improved"][label] = float(np.sqrt(improved(ideal, which).best().chi2))
        mean, covariance = ideal.cmb
        for label, scale in (
            ("matter density of the microwave background", (1.0, 1.0, 0.5)),
            ("all of the microwave background", (0.5, 0.5, 0.5)),
        ):
            s = np.array(scale)
            better = ideal.changed(cmb=(mean, covariance * s * s[:, None]))
            entry["one measurement improved"][label] = float(np.sqrt(better.best().chi2))
        better = ideal.changed(supernovae=replace(ideal.supernovae, precision=4.0 * ideal.supernovae.precision))
        entry["one measurement improved"]["all supernovae"] = float(np.sqrt(better.best().chi2))
        better = improved(ideal, tuple(range(13)))
        entry["one measurement improved"]["all acoustic oscillations"] = float(np.sqrt(better.best().chi2))
        s = np.array([1.0, 1.0, 0.5])
        better = ideal.changed(cmb=(mean, covariance * s * s[:, None]))
        entry["D_H at z = 1.7 by relative error"] = {
            str(e): [float(np.sqrt(with_measurement(f, p, "DH", 1.7, e).best().chi2)) for f in (ideal, better)]
            for e in PRECISIONS
        }
        print(
            "      D_H at z = 1.7",
            {k: np.round(v, 2).tolist() for k, v in entry["D_H at z = 1.7 by relative error"].items()},
        )
        out["samples"][name] = entry
        best = {k: (REDSHIFTS[int(np.argmax(v))], round(max(v), 2)) for k, v in entry["one more measurement"].items()}
        print(f"{name:12s} now {start:.2f}; best new measurement {best}", flush=True)
        for label, value in entry["one measurement improved"].items():
            print(f"      errors halved, {label:45s} {value:.2f}", flush=True)
    write("design", out)


if __name__ == "__main__":
    main()
