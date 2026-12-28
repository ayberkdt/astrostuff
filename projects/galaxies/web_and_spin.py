"""How structure formation changes the topology of the density field, and the spin that its tides give to galaxies.

Three numerical experiments with the functions of ``kozmos.cosmology.random_field``, ``kozmos.topology`` and
``kozmos.galaxies``; no observational data.

1. Percolation of Gaussian fields with P(k) ~ k^n: the threshold at which the dense regions, or the empty ones, wind
   around the periodic box. Published values: [Colombi2000], page 2. They belong to another definition, see
   ``percolation.py``.
2. The cosmic web: a Gaussian field with the spectrum of cold dark matter before and after the matter has moved
   (Zel'dovich approximation). Betti numbers and percolation at equal filled volume, so that the change of the
   distribution of densities alone has no effect.
3. Proto-galaxies: around every peak of the smoothed field the connected region above the highest threshold that contains the
   mass of the galaxy, if it has not merged with a higher peak before. The angular momentum follows from the
   displacements of its cells ("direct") and from the tidal tensor (``tidal_angular_momentum``).

Usage:
    python projects/galaxies/web_and_spin.py

Output: ``projects/galaxies/web_and_spin.json`` and ``projects/galaxies/web_and_spin.npz`` (for the figure).
"""

from __future__ import annotations

import datetime as dt
import heapq
import json
import platform
import time
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter

import kozmos
from kozmos.cosmology.power_spectrum import linear_power, top_hat_sigma
from kozmos.cosmology.random_field import (
    displacement_field,
    gaussian_random_field,
    tidal_tensor,
    zeldovich_density,
)
from kozmos.galaxies.angular_momentum import second_moments, tidal_angular_momentum, turnaround_spin_parameter
from kozmos.galaxies.halo import disc_in_nfw_halo, virial_mass_msun, virial_radius_kpc
from kozmos.topology.cubical import betti_curves, betti_numbers, component_persistence, wrapping_rank

OUT_DIR = Path(__file__).resolve().parent
OMEGA_M, HUBBLE_H, OMEGA_B_H2, SPECTRAL_INDEX, SIGMA8 = 0.31, 0.68, 0.0224, 0.966, 0.81
MEAN_DENSITY = 2.775e11 * OMEGA_M * HUBBLE_H**2  # Msun / Mpc^3

# [Colombi2000] (arXiv:astro-ph/0011293 page 2): |delta_c / sigma| of Gaussian fields, 256^3 cells, Gaussian smoothing of
# 0.01 of the box, cells connected through faces. Read as a page image on 28 December 2026.
PUBLISHED_THRESHOLDS = {-2: [1.6, 0.1], -1: [1.4, 0.1], 0: [1.3, 0.1]}
# [Bullock2001] (arXiv:astro-ph/0011001 page 3): spin of simulated haloes, median 0.035 +- 0.005, scatter of ln(spin) 0.50 +- 0.03
PUBLISHED_SPIN = {"median": [0.035, 0.005], "ln_scatter": [0.50, 0.03]}


def threshold_of_percolation(field: np.ndarray, sign: int, needed: int = 1) -> float:
    """Highest nu for which {sign * field >= nu sigma} winds around the box in at least ``needed`` directions."""
    values = sign * field / field.std()
    low, high = 0.0, 3.0
    while high - low > 0.004:
        middle = 0.5 * (low + high)
        if wrapping_rank(values >= middle, corners=False) >= needed:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def filling_at_percolation(field: np.ndarray, sign: int) -> float:
    """Smallest volume fraction of the densest (sign = 1) or emptiest (-1) cells that winds around the box."""
    values = sign * field
    order = np.sort(values, axis=None)[::-1]
    low, high = 0, order.size - 1
    while high - low > order.size // 4000:
        middle = (low + high) // 2
        if wrapping_rank(values >= order[middle], corners=False) >= 1:
            high = middle
        else:
            low = middle
    return high / order.size


def percolation(seeds: int, n: int = 256) -> dict:
    out = {}
    for index, (published, error) in PUBLISHED_THRESHOLDS.items():
        nu, ratio = [], []
        for seed in range(seeds):
            rng = np.random.default_rng([1, seed])
            field = gaussian_random_field(
                lambda k, i=index: k**i * np.exp(-((0.01 * n * k) ** 2)), n, float(n), rng=rng
            )
            pair = [threshold_of_percolation(field, sign) for sign in (1, -1)]
            nu.extend(pair)
            b = betti_numbers(field >= pair[0] * field.std(), periodic=True)
            ratio.append((b[0] - b[1] + b[2]) / b[0])
        out[f"n = {index}"] = {
            "threshold": float(np.mean(nu)),
            "scatter_between_fields": float(np.std(nu, ddof=1)),
            "published": published,
            "published_error": error,
            "euler_characteristic_over_components_at_threshold": float(np.mean(ratio)),
        }
        print(
            f"n = {index}: {np.mean(nu):.3f} +- {np.std(nu, ddof=1):.3f}, published {published} +- {error}", flush=True
        )
    return out


def cosmic_web(power, seeds: int, arrays: dict, n: int = 128, box: float = 256.0, smoothing: float = 4.0) -> dict:
    fractions = np.concatenate([[0.005, 0.01, 0.02, 0.035], np.linspace(0.05, 0.95, 19), [0.965, 0.98, 0.99]])
    names = ("initial", "evolved")
    curves = {name: [] for name in names}
    filling = {name: [] for name in names}
    spread = {name: [] for name in names}
    for seed in range(seeds):
        rng = np.random.default_rng([2, seed])
        linear = gaussian_random_field(lambda k: power(k) * np.exp(-((k * smoothing) ** 2)), n, box, rng=rng)
        evolved = gaussian_filter(zeldovich_density(linear, box, 1.0), 1.0, mode="wrap")
        for name, field in zip(names, (linear, evolved), strict=True):
            curves[name].append(betti_curves(field, np.quantile(field, 1.0 - fractions), periodic=True)[:, :3])
            filling[name].append([filling_at_percolation(field, sign) for sign in (1, -1)])
            spread[name].append(field.std())
        if seed == 0:
            arrays |= {"slice_initial": linear[:, :, n // 2], "slice_evolved": evolved[:, :, n // 2]}
    arrays |= {"fractions": fractions, "web_box_mpc": box}
    arrays |= {f"betti_{name}": np.mean(curves[name], axis=0) / (box / 100.0) ** 3 for name in names}
    out = {"box_mpc": box, "cells": n, "smoothing_mpc": smoothing, "fields": seeds}
    for name in names:
        f = np.array(filling[name])
        out[name] = {
            "standard_deviation": float(np.mean(spread[name])),
            "filled_volume_when_dense_regions_percolate": [float(f[:, 0].mean()), float(f[:, 0].std(ddof=1))],
            "filled_volume_when_empty_regions_percolate": [float(f[:, 1].mean()), float(f[:, 1].std(ddof=1))],
        }
        print(name, out[name], flush=True)
    return out


NEIGHBOURS = [o for o in product((-1, 0, 1), repeat=3) if any(o)]


def grow(field: np.ndarray, peak: np.ndarray, floor: float, cells: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The ``cells`` cells that join a peak first when the threshold falls; None if it reaches ``floor`` before."""
    n = field.shape[0]
    start = tuple(int(x) for x in peak)
    queue, seen, taken, values = [(-field[start], start)], {start}, [], []
    while len(taken) < cells:
        negative, cell = heapq.heappop(queue)
        if -negative <= floor:
            return None
        taken.append(cell)
        values.append(-negative)
        for offset in NEIGHBOURS:
            other = (cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2])  # not folded back into the box
            inside = (other[0] % n, other[1] % n, other[2] % n)
            if inside not in seen:
                seen.add(inside)
                heapq.heappush(queue, (-field[inside], other))
    return np.array(taken).T, np.array(values)


def spins(power, seeds: int, arrays: dict, n: int = 160, box: float = 96.0, mass: float = 1e12) -> dict:
    volume = mass / MEAN_DENSITY
    cell = box / n
    cells, radius = round(volume / cell**3), (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    smoothing = (volume / (2.0 * np.pi) ** 1.5) ** (1.0 / 3.0)
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng([3, seed])
        field = gaussian_random_field(lambda k: power(k) * np.exp(-((k * smoothing) ** 2)), n, box, rng=rng)
        tides, displacements = tidal_tensor(field, box), displacement_field(field, box)
        peaks = component_persistence(field, periodic=True)
        for birth, death, peak in zip(peaks.birth, peaks.death, peaks.peak, strict=True):
            if birth < 1.5 * field.std():
                break
            region = grow(field, peak, death, cells)
            if region is None:
                continue
            index, values = region
            inside = (slice(None), *(index % n))
            q = index * cell
            tide = tides[(slice(None), *inside)].mean(axis=-1)
            moments = second_moments(q)
            predicted = tidal_angular_momentum(moments, tide)
            direct = np.cross(q - q.mean(axis=1, keepdims=True), displacements[inside], axis=0).mean(axis=1)
            _, axes = np.linalg.eigh(tide)
            size = np.linalg.norm(direct)
            rows.append(
                [
                    birth / field.std(),
                    values.mean(),
                    turnaround_spin_parameter(moments, tide, values.mean(), radius),
                    size / np.linalg.norm(predicted),
                    float(direct @ predicted) / (size * np.linalg.norm(predicted)),
                    *np.abs(axes.T @ direct) / size,
                ]
            )
        print(f"field {seed}: {len(rows)} proto-galaxies", flush=True)
    r = np.array(rows)
    spin = r[:, 2] * r[:, 3]
    low, median, high = np.percentile(np.log(spin), [15.865, 50.0, 84.135])
    by_height = {}
    for lower, upper in ((1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, np.inf)):
        chosen = spin[(r[:, 0] >= lower) & (r[:, 0] < upper)]
        name = f"{lower:g} to {upper:g} sigma" if np.isfinite(upper) else f"above {lower:g} sigma"
        by_height[name] = {"objects": len(chosen), "median_spin": float(np.median(chosen))}
    cos2 = r[:, 5:8] ** 2
    arrays |= {"spin": spin, "peak_height": r[:, 0], "cos_tidal_axes": r[:, 5:8]}
    v_200, hubble = 163.0, 100.0 * HUBBLE_H
    disc = {}
    for lam in (PUBLISHED_SPIN["median"][0], float(np.exp(median))):
        d = disc_in_nfw_halo(lam, 10.0, 0.05)
        disc[f"spin {lam:.3f}"] = {
            "scale_length_kpc": d.scale_length_ratio * float(virial_radius_kpc(v_200, hubble)),
            "velocity_at_3_scale_lengths_km_s": d.velocity_factor * v_200,
        }
    return {
        "mass_msun": mass,
        "box_mpc": box,
        "cells": n,
        "fields": seeds,
        "cells_per_object": cells,
        "smoothing_mpc": smoothing,
        "standard_deviation_in_spheres_of_this_mass": float(top_hat_sigma(radius, power)),
        "objects": len(r),
        "median_growth_factor_at_collapse": float(1.686 / np.median(r[:, 1])),
        "spin_at_turnaround": {
            "median": float(np.exp(median)),
            "ln_scatter_half_width_of_68_percent": float(0.5 * (high - low)),
            "published_haloes": PUBLISHED_SPIN,
            "by_height_of_the_peak": by_height,
        },
        "tidal_formula_against_direct_sum": {
            "median_cosine_of_the_angle": float(np.median(r[:, 4])),
            "fraction_within_30_degrees": float(np.mean(r[:, 4] > np.cos(np.pi / 6))),
            "median_ratio_of_lengths": float(np.median(r[:, 3])),
        },
        "mean_cos2_with_tidal_axes_from_smallest_to_largest_eigenvalue": {
            "values": cos2.mean(axis=0).tolist(),
            "errors": (cos2.std(axis=0, ddof=1) / np.sqrt(len(r))).tolist(),
            "without_a_preference": 1.0 / 3.0,
        },
        "correlation_of_peak_height_and_ln_spin": float(np.corrcoef(r[:, 0], np.log(spin))[0, 1]),
        "disc_example": {
            "halo_velocity_km_s": v_200,
            "halo_mass_msun": float(virial_mass_msun(v_200, hubble)),
            "concentration": 10.0,
            "disc_mass_fraction": 0.05,
            **disc,
        },
    }


def main() -> None:
    start = time.time()
    power = linear_power(OMEGA_M, HUBBLE_H, OMEGA_B_H2, SPECTRAL_INDEX, SIGMA8)
    arrays: dict = {}
    results = {
        "percolation_of_gaussian_fields": percolation(10),
        "cosmic_web": cosmic_web(power, 8, arrays),
        "proto_galaxies": spins(power, 4, arrays),
    }
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "cosmology": {
            "omega_m": OMEGA_M,
            "h": HUBBLE_H,
            "omega_b_h2": OMEGA_B_H2,
            "spectral_index": SPECTRAL_INDEX,
            "sigma8": SIGMA8,
        },
        "results": results,
    }
    (OUT_DIR / "web_and_spin.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUT_DIR / "web_and_spin.npz",
        **{k: np.asarray(v, dtype=np.float32) if np.ndim(v) == 2 else v for k, v in arrays.items()},
    )
    print(json.dumps(results["proto_galaxies"], indent=1))
    print(f"wrote {OUT_DIR / 'web_and_spin.json'} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
