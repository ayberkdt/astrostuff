"""Which model galaxies, planets and black holes have an exact third integral of motion?

For every field below the number of integrals of motion that are polynomials in the momenta is counted, degree by degree
(``kozmos.mechanics.axisymmetric``, ``kozmos.relativity.killing``). Integrals that follow from the energy and the angular
momentum L_z are not counted. The search is local; it is repeated at three places, and a degree is entered only if the answer
is the same at all places where rounding errors allow one. This is evidence; ``projects/hidden_symmetry/proofs.py`` counts in
exact arithmetic.

The second part draws surfaces of section: where stars of the same energy and L_z cross the plane of the galaxy upwards.
With a third integral every star stays on a curve. Without one, some stars fill an area. For every star the rate at which a
neighbouring orbit departs is measured as well (the largest Lyapunov exponent): it tends to zero for regular orbits. The
steps are small, because errors of the energy smear curves into areas: with steps of 0.02 a regular orbit of the
logarithmic halo looked chaotic.

Usage (five minutes):
    python projects/galaxies/third_integral.py

Output: ``projects/galaxies/third_integral.json`` and ``third_integral.npz`` (the sections).
"""

from __future__ import annotations

import datetime as dt
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

import kozmos
from kozmos.galaxies.potentials import (
    kuzmin_kutuzov_potential,
    logarithmic_potential,
    milky_way_potential_km2_s2,
    miyamoto_nagai_potential,
)
from kozmos.mechanics.axisymmetric import (
    axisymmetric_integrals,
    two_centre_potential,
    vinti_potential,
    zonal_potential,
)
from kozmos.relativity.killing import KillingResolutionError, killing_tensors
from kozmos.relativity.metrics import kerr_metric

OUT = Path(__file__).resolve().parent / "third_integral.json"
HIGHEST_DEGREE = 8

HERE = ((1.1, 0.43), (0.8, 0.3), (1.6, 0.9))
OUTSIDE = ((1.1, 0.43), (1.4, 0.7), (1.9, 0.5))
FIELDS = {
    "sphere (isochrone)": (partial(kuzmin_kutuzov_potential, gm=1.0, a=0.6, c=0.6), HERE),
    "Kuzmin-Kutuzov disc, c/a = 0.1": (partial(kuzmin_kutuzov_potential, gm=1.0, a=1.0, c=0.1), HERE),
    "Miyamoto-Nagai disc, b/a = 0.3": (partial(miyamoto_nagai_potential, gm=1.0, a=1.0, b=0.3), HERE),
    "Miyamoto-Nagai disc, b/a = 0.04": (partial(miyamoto_nagai_potential, gm=1.0, a=1.0, b=0.04), HERE),
    "logarithmic halo, q = 0.6": (partial(logarithmic_potential, v=np.sqrt(0.5), d=0.1, q=0.6), HERE),
    "Milky Way of Helmi (2004), q = 1": (milky_way_potential_km2_s2, ((8.0, 0.5), (5.0, 2.0), (12.0, 4.0))),
    "Milky Way of Helmi (2004), q = 0.8": (
        partial(milky_way_potential_km2_s2, halo_flattening=0.8),
        ((8.0, 0.5), (5.0, 2.0), (12.0, 4.0)),
    ),
    "two fixed centres": (partial(two_centre_potential, gm_1=1.0, gm_2=0.6, half_distance=0.4), OUTSIDE),
    "Vinti's planet": (partial(vinti_potential, gm=1.0, focal_radius=0.4), OUTSIDE),
    "planet with J2 = 0.1 only": (
        partial(zonal_potential, gm=1.0, reference_radius=1.0, coefficients={2: 0.1}),
        OUTSIDE,
    ),
}


def deformed_black_hole(q: np.ndarray) -> np.ndarray:
    """Zipoy-Voorhees spacetime, delta = 2, in prolate spheroidal coordinates (t, x, y, phi)."""
    _, x, y, _ = q
    f = ((x - 1.0) / (x + 1.0)) ** 2
    factor = ((x**2 - 1.0) / (x**2 - y**2)) ** 4 * (x**2 - y**2) / f
    out = np.zeros((4, 4), dtype=np.result_type(q, float))
    out[0, 0], out[3, 3] = -f, (x**2 - 1.0) * (1.0 - y**2) / f
    out[1, 1], out[2, 2] = factor / (x**2 - 1.0), factor / (1.0 - y**2)
    return out


SPACETIMES = {
    "Kerr black hole, a = 0.7 M": (
        partial(kerr_metric, mass_geometric_m=1.0, spin_a_m=0.7),
        ((0.0, 5.0, 1.1, 0.0), (0.0, 8.0, 0.7, 0.0), (0.0, 3.5, 1.3, 0.0)),
    ),
    "Zipoy-Voorhees, delta = 2": (
        deformed_black_hole,
        ((0.0, 3.1, 0.37, 0.0), (0.0, 2.2, 0.55, 0.0), (0.0, 5.0, 0.2, 0.0)),
    ),
}


def count(search) -> dict:
    """New integrals of every degree; stops where double precision ends at all places."""
    found: dict[str, int] = {}
    margin, resolution = np.inf, 0.0
    for degree in range(1, HIGHEST_DEGREE + 1):
        answers = set()
        for place in range(3):
            try:
                result = search(place, degree)
            except KillingResolutionError:
                continue
            answers.add(result.irreducible)
            info = getattr(result, "search", result)
            margin, resolution = min(margin, info.separation), max(resolution, info.resolution)
        if not answers:
            break
        if len(answers) > 1:
            raise RuntimeError(f"degree {degree}: different answers at different places: {answers}")
        found[str(degree)] = answers.pop()
    return {
        "new_integrals_by_degree": found,
        "decided_up_to_degree": max(map(int, found)),
        "least_ratio_of_condition_to_rounding_error": float(margin),
        "weakest_condition_that_would_be_seen": float(resolution),
    }


def surface_of_section(potential, energy: float, lz: float, starts: np.ndarray, duration: float, step: float):
    """Crossings of z = 0 with p_z > 0 (orbit number, R, p_R), Lyapunov exponents and the largest error of the energy.

    Fourth-order symplectic steps for all orbits at once. Each orbit has a twin at a distance of 1e-9, which is brought back to
    that distance after every unit of time.
    """
    h, apart = 1e-30, 1e-9
    r = np.asarray(starts, dtype=float)
    pz = np.sqrt(2.0 * (energy - 0.5 * lz**2 / r**2 - potential(r, np.zeros_like(r))))
    n = r.size
    y = np.zeros((4, 2 * n))
    y[0], y[3] = np.tile(r, 2), np.tile(pz, 2)
    y[1, n:] = apart
    outer = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    weights = (outer, 1.0 - 2.0 * outer, outer)

    def force(r, z):
        return np.stack([lz**2 / r**3 - potential(r + 1j * h, z).imag / h, -potential(r, z + 1j * h).imag / h])

    crossings, stretch, every = [], np.zeros(n), round(1.0 / step)
    for count in range(1, int(duration / step) + 1):
        before = y[:, :n].copy()
        for w in weights:
            y[:2] += 0.5 * w * step * y[2:]
            y[2:] += w * step * force(y[0], y[1])
            y[:2] += 0.5 * w * step * y[2:]
        hit = np.flatnonzero((before[1] < 0.0) & (y[1, :n] >= 0.0))
        if hit.size:  # from the last point with the acceleration there, to the time of z = 0
            r0, z0, pr0, pz0 = before[:, hit]
            fr, fz = force(r0, z0)
            s = -z0 / pz0
            for _ in range(3):
                s = s - (z0 + s * pz0 + 0.5 * s**2 * fz) / (pz0 + s * fz)
            crossings.append(np.column_stack([hit, r0 + s * pr0 + 0.5 * s**2 * fr, pr0 + s * fr]))
        if count % every == 0:
            difference = y[:, n:] - y[:, :n]
            distance = np.linalg.norm(difference, axis=0)
            stretch += np.log(distance / apart)
            y[:, n:] = y[:, :n] + difference * apart / distance
    r, z, pr, pz = y[:, :n]
    drift = 0.5 * (pr**2 + pz**2 + lz**2 / r**2) + potential(r, z) - energy
    return np.concatenate(crossings), stretch / duration, float(np.max(np.abs(drift)))


SECTIONS = {
    # name: field, energy, L_z, starting radii in the plane (p_R = 0), duration, step
    "kuzmin_kutuzov": ("Kuzmin-Kutuzov disc, c/a = 0.1", -0.55, 0.1, np.linspace(0.13, 0.46, 13), 2000.0, 0.005),
    "logarithmic": (
        "logarithmic halo, q = 0.6",
        0.0,
        0.05,
        np.r_[0.03, 0.0354, 0.0362, np.linspace(0.055, 0.39, 12)],
        3000.0,
        0.002,
    ),
}


def main() -> None:
    start = time.time()
    results = {}
    for name, (potential, places) in FIELDS.items():
        results[name] = count(lambda k, d, f=potential, p=places: axisymmetric_integrals(f, *p[k], d))
        print(f"{name:36s} {results[name]['new_integrals_by_degree']}  ({time.time() - start:.0f} s)", flush=True)
    for name, (metric, places) in SPACETIMES.items():
        results[name] = count(lambda k, d, g=metric, p=places: killing_tensors(g, p[k], d, ignorable=(0, 3)))
        print(f"{name:36s} {results[name]['new_integrals_by_degree']}  ({time.time() - start:.0f} s)", flush=True)

    sections, exponents, drifts = {}, {}, {}
    for key, (field, *setting) in SECTIONS.items():
        sections[key], exponents[key], drifts[key] = surface_of_section(FIELDS[field][0], *setting)
        print(
            f"section of {field}: {len(sections[key])} crossings, energy error {drifts[key]:.1e}, exponents "
            f"{np.round(exponents[key], 4).tolist()} ({time.time() - start:.0f} s)",
            flush=True,
        )
    np.savez_compressed(OUT.with_suffix(".npz"), **{k: v.astype(np.float32) for k, v in sections.items()})
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "code": {"kozmos": kozmos.__version__},
        "meaning": "integrals of motion that are polynomials of the given degree in the momenta and do not follow from the "
        "energy, L_z and integrals of lower degree; the search is numerical and local",
        "results": results,
        "sections": {
            k: {
                "field": f,
                "energy": e,
                "l_z": lz,
                "largest_energy_error": drifts[k],
                "starting_radii": [float(r) for r in starts],
                "lyapunov_exponents": [float(x) for x in exponents[k]],
            }
            for k, (f, e, lz, starts, *_) in SECTIONS.items()
        },
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
