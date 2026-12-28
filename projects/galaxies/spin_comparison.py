"""Why the spins of ``halo_spin.py`` differ from published ones: every suspected cause changed alone.

``halo_spin.py`` found (1) angular momenta that grow less than in [Porciani2002], (2) a prediction of tidal torque theory
that is larger than theirs, (3) a distribution of the spin parameter that is wider than in [Bullock2001], and (4) more
massive haloes than [Jenkins2001]. Here the same initial conditions are followed with a second code, whose forces are right
down to the softening length of the papers (``tree_code``), and each measurement is repeated in the ways that differ
between the papers and ``halo_spin.py``:

1. growth: force resolution, and the normalization sigma_8, for which the papers on this simulation disagree;
2. theory: the window with which the tide is averaged, as wide as the halo in mass (top hat), or a Gaussian of the same mass;
3. spin parameter: all particles inside the sphere or only the bound ones, the noise of a finite number of particles, and
   haloes that have just merged. A simulation with the 256^3 particles of [Bullock2001] is added;
4. numbers of haloes with both codes and both numbers of particles, also with the correction for the number of particles and
   the later fit of [Warren2006].

Usage (needs a C compiler with OpenMP; two hours with two cores, 6 GB of memory, 5 GB on the disk):
    python projects/galaxies/spin_comparison.py folder [number of realizations]

The simulations are kept in the folder and read again by the next run; those of ``halo_spin.py`` are taken from the same
folder. ``data/interim/halo_spin`` is ignored by git.

Output: ``projects/galaxies/spin_comparison.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "tree_code"))
import halo_spin as first
import simulation

import kozmos
from kozmos.cosmology.particle_mesh import Particles, lagrangian_growth, lagrangian_start
from kozmos.cosmology.random_field import gaussian_random_field
from kozmos.galaxies.angular_momentum import second_moments, tidal_angular_momentum
from kozmos.galaxies.halo_finder import HaloMembers, corrected_halo_size, halo_multiplicity
from kozmos.galaxies.spherical_halo import halo_spin, spherical_haloes
from kozmos.statistics.scatter import intrinsic_scatter

OUT = Path(__file__).resolve().parent / "spin_comparison.json"
GAUSSIAN = (4.0 * np.pi / 3.0) ** (1.0 / 3.0) / np.sqrt(
    2.0 * np.pi
)  # width of the Gaussian window with the same volume
RELAXED = 0.07  # offset of the centre of mass in units of the virial radius
MASS_EDGES = np.array([2.2e11, 4.4e11, 8.8e11, 1.76e12, 4.4e12, 8.8e12, 1.76e13, 4.4e13, 1.76e14])  # solar masses / h
NAMES = {"tcdm": "tcdm", "tcdm, sigma_8 = 0.60": "tcdm_60", "lcdm": "lcdm"}
FINE = 256  # particles per side in [Bullock2001]
SOFTENING = {first.PER_SIDE: 0.02, FINE: 0.015}  # Mpc/h, in the box of [Bullock2001]


def with_tree(name: str, seed: int, folder: Path, per_side: int = first.PER_SIDE) -> list[Particles]:
    """Simulation with the tree code: the initial conditions of ``halo_spin.simulate`` for 128^3 particles."""
    c = first.COSMOLOGIES[name]
    fine = per_side > first.PER_SIDE
    file = folder / f"tree_{NAMES[name]}{'_fine' if fine else ''}_{seed}.npz"
    if not file.exists():
        a_start = 1.0 / 41.0 if fine else first.A_START
        softening = SOFTENING[per_side] if name == "lcdm" else 0.036
        delta = gaussian_random_field(c.power(), per_side, c.box, rng=np.random.default_rng(seed))
        start = lagrangian_start(delta, c.box, a_start, c.e_function, c.omega_m)
        del delta
        redshifts = (0.0,) if name == "lcdm" else first.REDSHIFTS
        steps = {"relative_step": 0.05, "largest_step": 0.0045} if fine else {}
        states = simulation.evolve(
            start.positions, start.momenta, start.a, [1.0 / (1.0 + z) for z in redshifts], c.e_function, c.omega_m, c.box,
            softening, mesh=2 * per_side, report=lambda line: print(f"  {file.name}: {line}", flush=True), **steps,
        )  # fmt: skip
        np.savez(file, a=[s[0] for s in states], x=np.array([s[1] for s in states]), p=np.array([s[2] for s in states]))
    with np.load(file) as kept:
        return [Particles(float(a), x, p) for a, x, p in zip(kept["a"], kept["x"], kept["p"], strict=True)]


def groups_of(c: first.Cosmology, x: np.ndarray, minimum: int) -> HaloMembers:
    """``friends_of_friends`` with the program of the tree code, which needs less memory."""
    label = simulation.friends_of_friends(x, c.box, first.LINKING * c.box / x.shape[1] ** (1.0 / 3.0))
    sizes = np.bincount(label)
    keep = np.flatnonzero(sizes >= minimum)
    keep = keep[np.argsort(-sizes[keep], kind="stable")]
    rank = np.full(sizes.size, keep.size, dtype=np.int32)
    rank[keep] = np.arange(keep.size)
    offsets = np.concatenate([[0], np.cumsum(sizes[keep])])
    return HaloMembers(np.argsort(rank[label], kind="stable")[: offsets[-1]], offsets)


class Windows(first.Tides):
    """Tides averaged with a top hat (width > 0, in radii) or a Gaussian (width < 0) instead of a sphere of the mass."""

    def __init__(self, delta: np.ndarray, box: float, width: float, gaussian: bool) -> None:
        super().__init__(delta, box)
        self.width, self.gaussian = width, gaussian

    def __call__(self, point: np.ndarray, radius: float) -> np.ndarray:
        if not self.gaussian:
            return super().__call__(point, self.width * radius)
        plain = self.modes
        self.modes = plain * np.exp(-0.5 * (self.size * self.width * radius) ** 2)
        try:
            return super().__call__(point, 1e-6)  # the window of a sphere without extent is 1
        finally:
            self.modes = plain


def growth_and_theory(name: str, delta: np.ndarray, outputs: list[Particles]) -> dict[str, np.ndarray]:
    """Angular momenta of the bound particles of every halo at all redshifts, and the predictions with three windows."""
    c = first.COSMOLOGIES[name]
    cell = c.box / first.PER_SIDE
    grid = np.stack(np.meshgrid(*[np.arange(first.PER_SIDE) * cell] * 3, indexing="ij")).reshape(3, -1)
    rate = lagrangian_growth(first.A_START, c.e_function, c.omega_m).first_momentum
    windows = {
        "top hat with the mass of the halo": Windows(delta, c.box, 1.0, False),
        "Gaussian with the mass of the halo": Windows(delta, c.box, GAUSSIAN, True),
        "top hat, 1.25 times as wide": Windows(delta, c.box, 1.25, False),
    }
    found: dict[str, list] = {"momentum": [], "particles": [], **{w: [] for w in windows}}
    groups = groups_of(c, outputs[-1].positions, first.SMALLEST)
    for g in range(len(groups)):
        who = groups.members(g)
        if who.size > first.LARGEST_GROUP:
            continue
        who = first.bound_part(c, outputs[-1], who, first.PER_SIDE, first.CELLS)
        if not first.SMALLEST <= who.size <= first.LARGEST:
            continue
        found["momentum"].append(first.momenta(c, outputs, who))
        found["particles"].append(who.size)
        q = grid[:, who] - grid[:, who[:1]]
        q -= c.box * np.round(q / c.box)
        centre = q.mean(axis=1) + grid[:, who[0]]
        radius = cell * (3.0 * who.size / (4.0 * np.pi)) ** (1.0 / 3.0)
        for window, tides in windows.items():
            found[window].append(tidal_angular_momentum(second_moments(q), tides(centre, radius), rate))
    return {k: np.array(v) for k, v in found.items()}


def summary_of_growth(found: list[dict[str, np.ndarray]], name: str) -> dict:
    """Medians of [Porciani2002] Table 1 with their errors, and the agreement of theory and simulation at z = 50."""
    c = first.COSMOLOGIES[name]
    all_ = {k: np.concatenate([f[k] for f in found]) for k in found[0]}
    momentum = all_.pop("momentum")
    particles = all_.pop("particles")
    size = np.linalg.norm(momentum, axis=2)
    out = {"haloes": len(size), "growth": first.median_ratios(momentum), "theory at z = 50": {}}
    del out["growth"]["haloes"]
    large = particles >= first.SMALLEST_RESOLVED
    start = lagrangian_growth(first.A_START, c.e_function, c.omega_m).first_momentum
    stop = lagrangian_growth(0.35 ** (2.0 / 3.0), c.e_function, c.omega_m).first_momentum / start
    for window, theory in all_.items():
        ratio = np.linalg.norm(theory, axis=1) / size[:, 0]
        angle = first.angle(theory, momentum[:, 0])
        out["theory at z = 50"][window] = {
            "theory / simulation: mean": float(ratio.mean()),
            "theory / simulation: 16, 50, 84 per cent": first.percentiles(ratio),
            "mean angle [deg]": float(angle.mean()),
            "above 1000 particles: mean, median, mean angle": [
                float(ratio[large].mean()), float(np.median(ratio[large])), float(angle[large].mean()),
            ],
            "theory at 0.35 t0 / simulation today: median": float(
                np.median(stop * np.linalg.norm(theory, axis=1) / size[:, -1])
            ),
        }  # fmt: skip
    return out


def spins(c: first.Cosmology, today: Particles, softening: float, minimum: int) -> list[tuple[float, ...]]:
    """(mass, spin of all, its error, spin of the bound, its error, bound share, offset) of every spherical halo."""
    x, p = today.positions, today.momenta
    n = x.shape[1]
    keys = {"a": 1.0, "hubble_ratio": 1.0, "softening_length": softening}
    keys["mass_strength"] = 3.0 * c.omega_m * c.box**3 / (8.0 * np.pi * n)
    haloes = spherical_haloes(x, c.box, c.virial_overdensity, groups_of(c, x, minimum // 2), minimum=minimum)
    unit = c.particle_mass * first.PER_SIDE**3 / n
    rows = []
    for halo in haloes:
        everything = halo_spin(x, p, halo, c.box, bound=False, **keys)
        bound = halo_spin(x, p, halo, c.box, **keys)
        rows.append((halo.members.size * unit, everything.spin, everything.error, bound.spin, bound.error,
                     bound.bound_share, bound.offset))  # fmt: skip
    return rows


def summary_of_spins(rows: np.ndarray) -> dict:
    """Median and width of the distribution of the spin parameter, for four ways to measure it."""

    def line(spin: np.ndarray, error: np.ndarray, noise_removed: bool) -> dict:
        logs = np.log(spin)
        if noise_removed:
            s = intrinsic_scatter(logs, error / spin)
            return {"median": float(np.exp(s.mean)), "sigma_ln": s.scatter, "error of sigma_ln": s.error_of_scatter}
        width = float(logs.std(ddof=1))
        return {
            "median": float(np.exp(np.median(logs))),
            "sigma_ln": width,
            "error of sigma_ln": width / np.sqrt(2.0 * logs.size),
        }

    _, spin, error, bound, bound_error, _, offset = rows.T
    calm = offset < RELAXED
    return {
        "haloes": len(rows),
        "all particles in the sphere": line(spin, error, False),
        "bound particles": line(bound, bound_error, False),
        "bound particles, noise removed": line(bound, bound_error, True),
        f"the same, haloes with an offset below {RELAXED}": {
            "haloes": int(calm.sum()),
            **line(bound[calm], bound_error[calm], True),
        },
    }


def numbers(c: first.Cosmology, x: np.ndarray, smallest: float) -> dict[str, dict[str, float]]:
    """Haloes per bin of mass, found and expected, with and without the correction for the number of particles."""
    sizes = groups_of(c, x, 100).sizes
    unit = c.particle_mass * first.PER_SIDE**3 / x.shape[1]
    out = {}
    for low, high in zip(MASS_EDGES[:-1], MASS_EDGES[1:], strict=True):
        if low >= smallest:
            found = [int(np.sum((m >= low) & (m < high))) for m in (sizes * unit, corrected_halo_size(sizes) * unit)]
            out[f"{low:.2e} to {high:.2e}"] = {
                "found": found[0],
                "expected, Jenkins et al. (2001)": expected(c, low, high, "jenkins"),
                "found, sizes corrected": found[1],
                "expected, Warren et al. (2006)": expected(c, low, high, "warren"),
            }
    return out


def expected(c: first.Cosmology, low: float, high: float, fit: str) -> float:
    m = np.geomspace(low, high, 40)
    radius = (3.0 * m / (4.0 * np.pi * c.omega_m * first.CRITICAL_DENSITY)) ** (1.0 / 3.0)
    inverse = -np.log(first.top_hat_sigma(radius, c.power()))
    density = halo_multiplicity(np.exp(-inverse), fit=fit) * c.omega_m * first.CRITICAL_DENSITY / m
    return float(np.trapezoid(density, inverse) * c.box**3)


def measure_growth(name: str, code: str, seed: int, folder: Path) -> dict[str, np.ndarray]:
    delta, outputs = first.simulate(first.COSMOLOGIES[name], seed, folder / f"{NAMES[name]}_{seed}.npz")
    return growth_and_theory(name, delta, outputs if code == "mesh" else with_tree(name, seed, folder))


def measure_spins(code: str, seed: int, folder: Path, per_side: int = first.PER_SIDE) -> tuple[list, dict]:
    c = first.COSMOLOGIES["lcdm"]
    if code == "mesh":
        today, softening = first.simulate(c, seed, folder / f"lcdm_{seed}.npz")[1][-1], c.box / first.CELLS
    else:
        today, softening = with_tree("lcdm", seed, folder, per_side)[-1], SOFTENING[per_side]
    smallest = 100 * c.particle_mass * (first.PER_SIDE / per_side) ** 3
    return spins(c, today, softening, 1000), numbers(c, today.positions, smallest)


def main() -> None:
    start = time.time()
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    seeds = range(100, 100 + (int(sys.argv[2]) if len(sys.argv) > 2 else 3))
    record: dict = {
        "code": {"kozmos": kozmos.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "forces of the tree code, relative errors": simulation.check_forces(),
        "growth and theory": {
            "published": {
                "growth": {k: v[1] for k, v in list(first.TABLE_1.items())[:5]},
                "theory at z = 50: mean; 16, 50, 84 per cent; mean angle": [0.95, [0.53, 0.83, 1.28], 37.0],
                "above 1000 particles: mean, median, mean angle": [0.90, 0.79, 33.0],
                "theory at 0.35 t0 / simulation today: median": 1.00,
            }
        },
        "spin parameter": {
            "published": {
                "Bullock et al. (2001)": {"median": [0.035, 0.005], "sigma_ln": [0.50, 0.03]},
                "Maccio et al. (2007), noise removed": {"median": [0.034, 0.001], "sigma_ln": [0.55, 0.01]},
            }
        },
        "numbers of haloes": {},
    }

    def say(text: str) -> None:
        print(f"[{time.time() - start:.0f} s] {text}", flush=True)

    runs = [(name, code) for name in ("tcdm", "tcdm, sigma_8 = 0.60") for code in ("mesh", "tree")]
    codes = ("mesh", "tree")
    for name in NAMES:  # first the simulations, one after the other: they use all cores
        for seed in seeds:
            first.simulate(first.COSMOLOGIES[name], seed, folder / f"{NAMES[name]}_{seed}.npz")
            with_tree(name, seed, folder)
    with_tree("lcdm", seeds[0], folder, FINE)
    say("simulations")
    with ProcessPoolExecutor(max_workers=2) as pool:
        growth = {run: [pool.submit(measure_growth, *run, seed, folder) for seed in seeds] for run in runs}
        haloes = {code: [pool.submit(measure_spins, code, seed, folder) for seed in seeds] for code in codes}
        for name, code in runs:
            found = [task.result() for task in growth[name, code]]
            sigma = first.COSMOLOGIES[name].sigma8
            record["growth and theory"][f"sigma_8 = {sigma:.2f}, {code}"] = summary_of_growth(found, name)
            say(f"{name}, {code}: {sum(len(f['particles']) for f in found)} haloes")
        measured = {code: [task.result() for task in haloes[code]] for code in codes}
    measured["tree, 256^3 particles"] = [measure_spins("tree", seeds[0], folder, FINE)]  # needs most of the memory
    for code, parts in measured.items():
        record["spin parameter"][code] = summary_of_spins(np.array([row for rows, _ in parts for row in rows]))
        counts = [n for _, n in parts]
        record["numbers of haloes"][code] = {
            mass: {k: sum(n[mass][k] for n in counts) for k in counts[0][mass]} for mass in counts[0]
        }
        say(f"lcdm, {code}: {record['spin parameter'][code]['haloes']} spherical haloes")
    record |= {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=1))
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
