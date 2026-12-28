"""Where do galaxies get their spin? N-body simulations against tidal torque theory and against published simulations.

``web_and_spin.py`` lets the tides act on idealized patches of matter and finds spins that are twice as large as those of
simulated haloes. Here the haloes themselves are made: particles move under their gravity from redshift 50 to today
(``kozmos.cosmology.particle_mesh``), haloes are found today, and their particles are traced back.

1. "tcdm": the cosmology and the mass resolution of [Porciani2002] (Omega_m = 1, Gamma = 0.21, 1e10 solar masses / h per
   particle). Compared are the growth of the angular momentum of the particles of a halo, its direction, and the prediction
   of tidal torque theory (Table 1 and Fig. 9 of that paper). As there, particles that are not bound to their group are
   removed, and haloes of 100 to 3000 bound particles are kept.
2. "tcdm, sigma_8 = 0.60": the same with another normalization. [Porciani2002] prints 0.51; papers on a simulation with the same
   box, the same number and the same mass of particles give 0.60 ([Kauffmann1999] Table 1).
3. "lcdm": the cosmology and the box of [Bullock2001] (Omega_m = 0.3, sigma_8 = 1). Compared is the distribution of the spin
   parameter lambda' = J / (sqrt(2) M V R) within the virial radius.

What the numbers depend on. The forces of a particle mesh are too weak inside two cells. The spin parameter is measured only
for haloes of more than 1000 particles, whose virial radii are 2.7 cells and more. For the growth, the simulation is
repeated in smaller boxes with cells twice as large ("resolution"), and haloes are also defined with a shorter linking
length ("linking"). ``spin_comparison.py`` repeats the simulations with a second code, whose forces are right down to the
softening of the papers, and finds why some numbers here differ from theirs.

Usage (about seven minutes per simulation with two cores, nine simulations; 3 GB of memory):
    python projects/galaxies/halo_spin.py [number of realizations of each cosmology] [folder]

With a folder, the simulations (300 MB each) are kept there and read again by the next run, for instance
``data/interim/halo_spin``, which git ignores.

Output: ``projects/galaxies/halo_spin.json`` and ``halo_spin.npz`` (one row per halo). Lengths are in Mpc / h and masses in solar
masses / h.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import kozmos
from kozmos.cosmology.particle_mesh import Particles, evolve, lagrangian_growth, lagrangian_start
from kozmos.cosmology.power_spectrum import no_wiggle_transfer, top_hat_sigma, top_hat_window
from kozmos.cosmology.random_field import gaussian_random_field
from kozmos.galaxies.angular_momentum import second_moments, tidal_angular_momentum
from kozmos.galaxies.halo_finder import bound_members, friends_of_friends, halo_angular_momentum, halo_multiplicity

OUT = Path(__file__).resolve().parent / "halo_spin.json"
CRITICAL_DENSITY = 2.77537e11  # solar masses / h per (Mpc / h)^3
G = 4.30091e-9  # Mpc (km/s)^2 / solar mass
PER_SIDE, CELLS = 128, 384
A_START = 1.0 / 51.0
REDSHIFTS = (50.0, 3.0, 1.2, 0.6, 0.2, 0.0)
SMALLEST, SMALLEST_RESOLVED = 100, 1000  # particles: for the first and the second comparison
LARGEST = 3000  # particles, for the first comparison
LARGEST_GROUP = 4000  # larger groups are not searched for unbound particles: they stay above LARGEST
MASS_BINS = ((100, 200), (200, 500), (500, 1000), (1000, 3000))
LINKING = 0.2  # mean separations


@dataclass(frozen=True)
class Cosmology:
    omega_m: float
    shape: float  # Gamma, wavenumbers in h / Mpc
    sigma8: float
    box: float

    def e_function(self, z):
        return np.sqrt(self.omega_m * (1.0 + np.asarray(z, dtype=float)) ** 3 + 1.0 - self.omega_m)

    def power(self):
        """k T^2(k) with the transfer function of cold dark matter without baryons, normalized to sigma_8."""

        def form(k):  # q depends on k / Gamma only: h = 1 and omega_m h^2 = Gamma
            return np.asarray(k, dtype=float) * no_wiggle_transfer(k, self.shape, 1e-8) ** 2

        amplitude = (self.sigma8 / float(top_hat_sigma(8.0, form))) ** 2
        return lambda k: amplitude * form(k)

    @property
    def particle_mass(self) -> float:
        return self.omega_m * CRITICAL_DENSITY * (self.box / PER_SIDE) ** 3

    @property
    def virial_overdensity(self) -> float:
        """Relative to the mean density today, [Bullock2001] section 2.1."""
        x = self.omega_m - 1.0
        return (18.0 * np.pi**2 + 82.0 * x - 39.0 * x**2) / (1.0 + x)


COSMOLOGIES = {
    "tcdm": Cosmology(1.0, 0.21, 0.51, 42.275),
    "tcdm, sigma_8 = 0.60": Cosmology(1.0, 0.21, 0.60, 42.275),
    "lcdm": Cosmology(0.3, 0.21, 1.0, 60.0),
}

# [Porciani2002] Table 1: 15.9, 50 and 84.2 per cent points of the ratios of angular momenta of the same particles
TABLE_1 = {
    "100 L(50) / L(0)": (0.52, 0.96, 1.72),
    "L(3) / L(0)": (0.23, 0.41, 0.72),
    "L(1.2) / L(0)": (0.55, 0.90, 1.45),
    "L(0.6) / L(0)": (0.75, 1.08, 1.53),
    "L(0.2) / L(0)": (0.90, 1.04, 1.23),
    "linear growth from z = 50 / L(3)": (0.87, 1.05, 1.25),
    "tidal torque theory / L(50)": (0.53, 0.83, 1.28),
    "tidal torque theory / L(3)": (0.53, 0.86, 1.39),
    "tidal torque theory at 0.35 t0 / L(0)": (0.51, 1.00, 1.92),
}


def simulate(
    c: Cosmology, seed: int, file: Path | None, per_side: int = PER_SIDE, cells: int = CELLS
) -> tuple[np.ndarray, list[Particles]]:
    """Linear field today and the particles at all redshifts, in single precision; read from the file if it exists."""
    if file is not None and file.exists():
        with np.load(file) as kept:
            states = zip(kept["a"], kept["positions"], kept["momenta"], strict=True)
            return kept["delta"], [Particles(float(a), x, p) for a, x, p in states]
    rng = np.random.default_rng(seed)
    delta = gaussian_random_field(c.power(), per_side, c.box, rng=rng)
    state = lagrangian_start(delta, c.box, A_START, c.e_function, c.omega_m)
    outputs = [state]
    for z in REDSHIFTS[1:]:
        end, edges = 1.0 / (1.0 + z), [state.a]
        while edges[-1] < end * (1.0 - 1e-9):
            edges.append(min(end, edges[-1] + min(0.08 * edges[-1], 0.0125)))
        state = evolve(state, edges[1:], c.e_function, c.omega_m, cells, c.box, single_precision=True)
        outputs.append(state)
    delta = delta.astype(np.float32)
    outputs = [Particles(s.a, s.positions.astype(np.float32), s.momenta.astype(np.float32)) for s in outputs]
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            file, delta=delta, a=[s.a for s in outputs], positions=[s.positions for s in outputs],
            momenta=[s.momenta for s in outputs],
        )  # fmt: skip
    return delta, outputs


class Tides:
    """Tidal tensor of the linear field, averaged over a sphere, at any point: a sum over the Fourier modes."""

    def __init__(self, delta: np.ndarray, box: float) -> None:
        full = 2.0 * np.pi * np.fft.fftfreq(PER_SIDE, box / PER_SIDE)
        half = 2.0 * np.pi * np.fft.rfftfreq(PER_SIDE, box / PER_SIDE)
        self.k = (full, full, half)
        self.size = np.sqrt(full[:, None, None] ** 2 + full[None, :, None] ** 2 + half[None, None, :] ** 2)
        self.size[0, 0, 0] = 1.0
        modes = np.fft.rfftn(delta) / PER_SIDE**3
        modes[..., 1:-1] *= 2.0  # the modes that a real transform does not store
        modes[0, 0, 0] = 0.0
        self.modes = modes / self.size**2

    def __call__(self, point: np.ndarray, radius: float) -> np.ndarray:
        x, y, z = (np.exp(1j * k * p) for k, p in zip(self.k, point, strict=True))
        values = np.real(self.modes * (x[:, None] * y[None, :])[:, :, None] * z) * top_hat_window(self.size * radius)
        out = np.empty((3, 3))
        kx, ky, kz = self.k
        plane, column = values.sum(axis=2), values.sum(axis=0)
        depth = values.sum(axis=1)
        out[0, 0], out[1, 1], out[2, 2] = (
            kx**2 @ plane.sum(axis=1),
            ky**2 @ plane.sum(axis=0),
            column.sum(axis=0) @ kz**2,
        )
        out[0, 1] = out[1, 0] = kx @ plane @ ky
        out[1, 2] = out[2, 1] = ky @ column @ kz
        out[0, 2] = out[2, 0] = kx @ depth @ kz
        return out


def bound_part(c: Cosmology, today: Particles, who: np.ndarray, per_side: int, cells: int) -> np.ndarray:
    return who[
        bound_members(
            today.positions[:, who], today.momenta[:, who], c.box, a=today.a, hubble_ratio=1.0,
            mass_strength=3.0 * c.omega_m * (c.box / per_side) ** 3 / (8.0 * np.pi), softening_length=c.box / cells,
        )
    ]  # fmt: skip


def momenta(c: Cosmology, outputs: list[Particles], who: np.ndarray) -> np.ndarray:
    """Angular momentum of these particles at all redshifts."""
    return np.array([halo_angular_momentum(s.positions[:, who], s.momenta[:, who], c.box)[1] for s in outputs])


def growth_only(c: Cosmology, outputs: list[Particles], linking: float, per_side: int, cells: int) -> list[np.ndarray]:
    """Angular momenta of the bound particles of all haloes in the range of [Porciani2002]."""
    groups = friends_of_friends(outputs[-1].positions, linking * c.box / per_side, c.box, minimum=SMALLEST)
    out = []
    for g in range(len(groups)):
        who = groups.members(g)
        if who.size <= LARGEST_GROUP:
            kept = bound_part(c, outputs[-1], who, per_side, cells)
            if SMALLEST <= kept.size <= LARGEST:
                out.append(momenta(c, outputs, kept))
    return out


def analyse(c: Cosmology, delta: np.ndarray, outputs: list[Particles]) -> tuple[list[dict], np.ndarray]:
    today = outputs[-1]
    groups = friends_of_friends(today.positions, LINKING * c.box / PER_SIDE, c.box, minimum=50)
    tides = Tides(delta, c.box)
    start_growth = lagrangian_growth(A_START, c.e_function, c.omega_m).first_momentum
    cell = c.box / PER_SIDE
    grid = np.stack(np.meshgrid(*[np.arange(PER_SIDE) * cell] * 3, indexing="ij")).reshape(3, -1)

    def predicted(who: np.ndarray) -> np.ndarray:
        """Tidal torque theory at the first redshift: second moments of the undisturbed particles, tide averaged over a
        sphere of the same mass."""
        q = grid[:, who]
        q = q - q[:, :1]
        q -= c.box * np.round(q / c.box)
        centre = q.mean(axis=1) + grid[:, who[0]]
        radius = cell * (3.0 * who.size / (4.0 * np.pi)) ** (1.0 / 3.0)
        return tidal_angular_momentum(second_moments(q), tides(centre, radius), start_growth)

    rows = []
    nothing = np.full((len(REDSHIFTS), 3), np.nan)
    for g in range(len(groups)):
        who = groups.members(g)
        if who.size < SMALLEST:
            break
        row = {
            "particles": int(who.size), "all": momenta(c, outputs, who), "bound": 0, "momentum": nothing,
            "theory": nothing[0], "virial_particles": 0, "virial_radius": 0.0, "lambda": np.nan,
        }  # fmt: skip
        rows.append(row)
        if who.size <= LARGEST_GROUP:
            kept = bound_part(c, today, who, PER_SIDE, CELLS)
            row["bound"] = int(kept.size)
            if kept.size >= SMALLEST:
                row |= {"momentum": momenta(c, outputs, kept), "theory": predicted(kept)}
        if who.size < SMALLEST_RESOLVED:
            continue

        # spin parameter inside the virial radius, around the densest region: the centre of mass of a shrinking sphere
        middle_of_mass = halo_angular_momentum(today.positions[:, who], today.momenta[:, who], c.box)[0]
        d = today.positions[:, who] - middle_of_mass[:, None]
        d -= c.box * np.round(d / c.box)
        middle, reach = np.zeros(3), np.max(np.linalg.norm(d, axis=0))
        while True:
            inside = np.linalg.norm(d - middle[:, None], axis=0) < reach
            if inside.sum() < 0.1 * who.size:
                break
            middle, reach = d[:, inside].mean(axis=1), 0.9 * reach
        everything = today.positions - (middle_of_mass + middle)[:, None]
        everything -= c.box * np.round(everything / c.box)
        distance = np.sqrt(np.sum(everything**2, axis=0))
        near = np.flatnonzero(distance < 4.0)
        near = near[np.argsort(distance[near])]
        mean_density = np.arange(1, near.size + 1) / (4.0 / 3.0 * np.pi * distance[near] ** 3) * cell**3
        dense = np.flatnonzero(mean_density >= c.virial_overdensity)
        count = int(dense[-1]) + 1 if dense.size else 0
        r_virial = float(distance[near[count - 1]]) if count else 0.0
        if count >= SMALLEST_RESOLVED:
            _, l_virial = halo_angular_momentum(today.positions[:, near[:count]], today.momenta[:, near[:count]], c.box)
            speed = np.sqrt(G * count * c.particle_mass / r_virial)
            spin = 100.0 * np.linalg.norm(l_virial) / (np.sqrt(2.0) * speed * r_virial)
            row |= {"virial_particles": count, "virial_radius": r_virial, "lambda": float(spin)}
    return rows, groups.sizes


def percentiles(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(values, [15.9, 50.0, 84.2])]


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cosine = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def median_ratios(momentum: np.ndarray) -> dict:
    """Medians of L(z) / L(0) with their errors; momentum has the shape (haloes, outputs, 3)."""
    size = np.linalg.norm(momentum, axis=2)
    rng = np.random.default_rng(0)
    out: dict = {"haloes": len(size)}
    for i, z in enumerate(REDSHIFTS[:-1]):
        values = size[:, i] / size[:, -1] * (100.0 if i == 0 else 1.0)
        spread = np.std([np.median(rng.choice(values, values.size)) for _ in range(400)])
        out[f"{'100 ' if i == 0 else ''}L({z:g}) / L(0)"] = [float(np.median(values)), float(spread)]
    return out


def compare_with_theory(c: Cosmology, haloes: list[dict]) -> dict:
    """The quantities of [Porciani2002] Table 1 and Fig. 9."""
    momentum = np.array([h["momentum"] for h in haloes])  # (haloes, outputs, 3)
    theory = np.array([h["theory"] for h in haloes])
    size = np.linalg.norm(momentum, axis=2)
    growth = np.array([lagrangian_growth(1.0 / (1.0 + z), c.e_function, c.omega_m).first_momentum for z in REDSHIFTS])
    growth /= growth[0]
    predicted = np.linalg.norm(theory, axis=1)
    stop = lagrangian_growth(0.35 ** (2.0 / 3.0), c.e_function, c.omega_m).first_momentum
    stop /= lagrangian_growth(A_START, c.e_function, c.omega_m).first_momentum
    ratios = {
        "100 L(50) / L(0)": 100.0 * size[:, 0] / size[:, -1],
        "L(3) / L(0)": size[:, 1] / size[:, -1],
        "L(1.2) / L(0)": size[:, 2] / size[:, -1],
        "L(0.6) / L(0)": size[:, 3] / size[:, -1],
        "L(0.2) / L(0)": size[:, 4] / size[:, -1],
        "linear growth from z = 50 / L(3)": size[:, 0] * growth[1] / size[:, 1],
        "tidal torque theory / L(50)": predicted / size[:, 0],
        "tidal torque theory / L(3)": predicted * growth[1] / size[:, 1],
        "tidal torque theory at 0.35 t0 / L(0)": predicted * stop / size[:, -1],
    }
    times = np.array([(1.0 + z) ** -1.5 for z in REDSHIFTS])  # t / t0 without dark energy
    rng = np.random.default_rng(0)

    def with_error(values):
        medians = [np.median(rng.choice(values, values.size)) for _ in range(400)]
        return {"percentiles_16_50_84": percentiles(values), "error_of_the_median": float(np.std(medians))}

    return {
        "ratios": {
            name: {"ours": with_error(v), "published_16_50_84": list(TABLE_1[name])} for name, v in ratios.items()
        },
        "directions_deg": {
            "z": list(REDSHIFTS),
            "mean angle to the spin today": [float(angle(momentum[:, i], momentum[:, -1]).mean()) for i in range(6)],
            "published fit 41 (1 - t/t0)^0.75": [float(41.0 * (1.0 - t) ** 0.75) for t in times],
            "mean angle to the spin at z = 50": [float(angle(momentum[:, i], momentum[:, 0]).mean()) for i in range(6)],
            "published fit 41 (t/t0)^0.55": [float(41.0 * t**0.55) for t in times],
            "tidal torque theory to the spin at z = 50": float(angle(theory, momentum[:, 0]).mean()),
            "published, haloes of 1000 particles or more": 33.0,
            "tidal torque theory to the spin today": float(angle(theory, momentum[:, -1]).mean()),
        },
    }


def number_of_haloes(c: Cosmology, sizes: np.ndarray, realizations: int) -> dict:
    """Haloes per bin of mass against [Jenkins2001] Eq. (9)."""
    power = c.power()
    edges = np.array([200, 500, 1000, 2000, 5000, 20000])
    out = {}
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        m = np.geomspace(low, high, 40) * c.particle_mass
        radius = (3.0 * m / (4.0 * np.pi * c.omega_m * CRITICAL_DENSITY)) ** (1.0 / 3.0)
        inverse = -np.log(top_hat_sigma(radius, power))
        density = halo_multiplicity(np.exp(-inverse)) * c.omega_m * CRITICAL_DENSITY / m
        expected = np.trapezoid(density, inverse) * c.box**3 * realizations
        found = int(np.sum((sizes >= low) & (sizes < high)))
        out[f"{low}-{high} particles"] = {"found": found, "expected": float(expected), "ratio": found / float(expected)}
    return out


def by_mass(c: Cosmology, haloes: list[dict]) -> dict:
    out = {}
    for low, high in MASS_BINS:
        chosen = [h for h in haloes if low <= h["bound"] < high]
        part = compare_with_theory(c, chosen)
        angles = part["directions_deg"]
        lost = [1.0 - h["bound"] / h["particles"] for h in chosen]
        out[f"{low}-{high} particles"] = {
            "haloes": len(chosen),
            "mean unbound share of the mass": float(np.mean(lost)),
            **{k: v["ours"]["percentiles_16_50_84"][1] for k, v in part["ratios"].items()},
            "angle to the spin at z = 50 [deg]": angles["mean angle to the spin at z = 50"][-1],
            "angle of theory at z = 50 [deg]": angles["tidal torque theory to the spin at z = 50"],
        }
    return out


def resolution(seeds: range) -> dict:
    """The growth of the angular momentum in boxes of half the size, with two sizes of the cells and the same start."""
    c = replace(COSMOLOGIES["tcdm"], box=0.5 * COSMOLOGIES["tcdm"].box)
    out = {}
    for cells in (CELLS // 4, CELLS // 2):
        found = []
        for seed in seeds:
            _, outputs = simulate(c, seed, None, PER_SIDE // 2, cells)
            found += growth_only(c, outputs, LINKING, PER_SIDE // 2, cells)
        out[f"cells of {c.box / cells:.3f} Mpc/h"] = median_ratios(np.array(found))
    return out


def main() -> None:
    start = time.time()
    realizations = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    record: dict = {
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "particles_per_side": PER_SIDE,
        "cells_per_side": CELLS,
        "smallest_halo_particles": [SMALLEST, SMALLEST_RESOLVED],
        "results": {},
    }
    arrays = {}
    for name, c in COSMOLOGIES.items():
        rows, sizes, shorter = [], [], []
        for seed in range(100, 100 + realizations):
            stem = name.replace(", sigma_8 = 0.", "_") + f"_{seed}.npz"
            delta, outputs = simulate(c, seed, None if folder is None else folder / stem)
            found, group_sizes = analyse(c, delta, outputs)
            rows += found
            sizes.append(group_sizes)
            if name == "tcdm":
                shorter += growth_only(c, outputs, 0.8 * LINKING, PER_SIDE, CELLS)
            print(f"{name}, seed {seed}: {len(found)} haloes ({time.time() - start:.0f} s)", flush=True)
            del delta, outputs
        spin = np.array([r["lambda"] for r in rows])
        good = np.isfinite(spin)
        logs = np.log(spin[good])
        result = {
            "omega_m": c.omega_m, "gamma": c.shape, "sigma8": c.sigma8, "box_mpc_h": c.box, "realizations": realizations,
            "particle_mass_msun_h": c.particle_mass, "cell_mpc_h": c.box / CELLS, "haloes": len(rows),
            "smallest_virial_radius_in_cells": float(min(r["virial_radius"] for r in rows if r["virial_particles"])
                                                     / (c.box / CELLS)),
            "spin_parameter": {
                "haloes": int(good.sum()), "median": float(np.exp(np.median(logs))),
                "error_of_the_median": float(np.exp(np.median(logs)) * 1.2533 * logs.std() / np.sqrt(good.sum())),
                "sigma_ln": float(logs.std(ddof=1)), "error_of_sigma_ln": float(logs.std() / np.sqrt(2.0 * good.sum())),
                "published": {"median": [0.035, 0.005], "sigma_ln": [0.50, 0.03]},
            },
            "number_of_haloes": number_of_haloes(c, np.concatenate(sizes), realizations),
        }  # fmt: skip
        if name != "lcdm":
            haloes = [r for r in rows if SMALLEST <= r["bound"] <= LARGEST]
            result["comparison_with_porciani_2002"] = {
                "haloes": len(haloes),
                **compare_with_theory(c, haloes),
                "medians_by_mass": by_mass(c, haloes),
                "medians with the unbound particles": median_ratios(
                    np.array([r["all"] for r in rows if r["particles"] <= LARGEST])
                ),
            }
            if shorter:
                result["comparison_with_porciani_2002"][f"medians with a linking length of {0.8 * LINKING:.2f}"] = (
                    median_ratios(np.array(shorter))
                )
        record["results"][name] = result
        short = name.replace(", sigma_8 = 0.", "_")
        arrays[f"{short}_particles"] = np.array(
            [[r[k] for k in ("particles", "bound", "virial_particles")] for r in rows]
        )
        for quantity in ("momentum", "theory", "lambda"):
            arrays[f"{short}_{quantity}"] = np.array([r[quantity] for r in rows], dtype=np.float32)
        print(json.dumps(result, indent=1), flush=True)
    record["resolution"] = resolution(range(1, 1 + realizations))
    record |= {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
    }
    np.savez_compressed(OUT.with_suffix(".npz"), **arrays)
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
