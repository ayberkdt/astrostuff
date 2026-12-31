"""Do the numerical solutions approach the exact ones as fast as the methods promise?

For every solver one problem is computed with rising resolution and compared with an exact solution, or with a much finer one
where none is known. The error of a method of order p falls by 2^p when the steps are halved; a rule of Gauss gains digits in
proportion to its number of nodes; a solver that chooses its own steps should make an error that follows its tolerance.

    python verification/convergence.py            # five minutes; results/convergence.json and figures/convergence.png
    python verification/convergence.py leapfrog   # only the problems whose name contains this

The observed order is the slope between the two finest resolutions whose error is still more than ten times rounding (or than
the error of the reference); where no fixed order is promised it is the mean slope of all of them. A problem fails if the slope
is below the promise by more than 0.15 for a fixed order.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Problem:
    """One solver, one problem.

    ``errors()`` returns the resolutions, in the sense that more is finer, and the relative errors. ``order`` is the promised
    power of the resolution, or "digits per node" for rules whose error falls exponentially, or "tolerance" for a solver that is
    told an error: the resolution is then 1 / tolerance, and the slope must be at least 0.7.
    """

    name: str
    exact: str
    order: float | str
    errors: Callable[[], tuple[list[float], list[float]]]
    floor: float = 1e-13


# ---- mechanics ---------------------------------------------------------------------------------------------------------


def kepler_state(t: float, e: float) -> np.ndarray:
    """Position and velocity on an ellipse with a = GM = 1, from Kepler's equation; written here, not taken from the library."""
    u = t + e * math.sin(t)
    for _ in range(60):
        u -= (u - e * math.sin(u) - t) / (1.0 - e * math.cos(u))
    b, rate = math.sqrt(1.0 - e * e), 1.0 / (1.0 - e * math.cos(u))
    return np.array([math.cos(u) - e, b * math.sin(u), -math.sin(u) * rate, b * math.cos(u) * rate])


def orbit(scheme: str):
    def errors():
        from kozmos.mechanics import integrate

        e, end = 0.3, 1.37 * 2.0 * math.pi
        start, exact = kepler_state(0.0, e), kepler_state(end, e)
        steps, out = [100, 200, 400, 800, 1600], []
        for n in steps:
            _, q, v = integrate(lambda q, t: -q / np.sum(q * q) ** 1.5, start[:2], start[2:], end / n, n, scheme=scheme)
            out.append(float(np.linalg.norm(np.concatenate([q[-1], v[-1]]) - exact)))
        return steps, out

    return errors


def variational(stages: int):
    def errors():
        from kozmos.mechanics import variational_path

        e, end = 0.3, 1.37 * 2.0 * math.pi
        start, exact = kepler_state(0.0, e), kepler_state(end, e)

        def lagrangian(q, v, t):
            return 0.5 * (v[0] ** 2 + v[1] ** 2) + 1.0 / np.sqrt(q[0] ** 2 + q[1] ** 2)

        steps, out = [50, 100, 200, 400] if stages < 3 else [25, 50, 100, 200], []
        for n in steps:
            path = variational_path(lagrangian, start[:2], start[2:], end / n, n, stages=stages)
            out.append(float(np.linalg.norm(np.concatenate([path.q[-1], path.p[-1]]) - exact)))
        return steps, out

    return errors


def perihelion():
    """Angle between two perihelia around a black hole, against the exact integral over the orbit."""
    from scipy.integrate import quad

    from kozmos.relativity import integrate_geodesic
    from kozmos.relativity.metrics import schwarzschild_metric

    r1, r2 = 20.0, 40.0  # perihelion and aphelion in units of G M / c^2
    # E and L of the orbit with these turning points
    f1, f2 = 1.0 - 2.0 / r1, 1.0 - 2.0 / r2
    l2 = (f2 - f1) / (f1 / r1**2 - f2 / r2**2)
    e2 = f1 * (1.0 + l2 / r1**2)
    # d phi / d r with r = 1 / u and the three roots of the cubic: the third root follows from their sum
    u1, u2 = 1.0 / r1, 1.0 / r2
    u3 = 0.5 - u1 - u2

    def rate(chi):
        u = 0.5 * (u1 + u2) + 0.5 * (u1 - u2) * math.cos(chi)
        return 1.0 / math.sqrt(2.0 * (u3 - u))

    angle = 2.0 * quad(rate, 0.0, math.pi, epsabs=1e-13, epsrel=1e-13)[0]

    def metric(x):
        return schwarzschild_metric(x, 1.0)

    x0 = np.array([0.0, r1, 0.5 * math.pi, 0.0])
    u0 = np.array([math.sqrt(e2) / f1, 0.0, 0.0, math.sqrt(l2) / r1**2])
    tolerances, out = [1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10], []
    from scipy.interpolate import CubicHermiteSpline
    from scipy.optimize import brentq

    for rtol in tolerances:
        lam = np.linspace(0.0, 1500.0, 12001)
        x, u = integrate_geodesic(metric, x0, u0, lam, rtol=rtol, atol=1e-2 * rtol)
        radial = CubicHermiteSpline(lam, x[:, 1], u[:, 1]).derivative()
        i = [j for j in range(5, lam.size - 1) if u[j, 1] < 0.0 <= u[j + 1, 1]][0]
        at = brentq(radial, lam[i], lam[i + 1], xtol=1e-13)
        out.append(abs(float(CubicHermiteSpline(lam, x[:, 3], u[:, 3])(at)) / angle - 1.0))
    return [1.0 / t for t in tolerances], out


# ---- cosmology ---------------------------------------------------------------------------------------------------------


def mesh_force_of_a_wave():
    """The force of a plane density wave on particles between the grid points; the exact one is its integral."""
    from kozmos.cosmology.particle_mesh import mesh_force

    cells, out = [8, 16, 32, 64], []
    amplitude, n = 0.3, 1024
    q = (np.arange(n) + 0.5) / n
    x = q - amplitude / (2.0 * math.pi) * np.sin(2.0 * math.pi * q)  # one-dimensional, so the force is the displacement
    for c in cells:
        across = np.arange(c) / c
        grid = np.stack(np.meshgrid(x % 1.0, across, across, indexing="ij")).reshape(3, -1)
        exact = np.repeat(
            x - q, c * c
        )  # flows that have not crossed: a sheet is pulled by the mass that passed its old place
        g = mesh_force(grid, c, 1.0)[0]
        out.append(float(np.sqrt(np.mean((g - exact) ** 2) / np.mean(exact**2))))
    return cells, out


def growth():
    """Linear growth with a cosmological constant against its closed form with a hypergeometric function."""
    from scipy.special import hyp2f1

    from kozmos.cosmology.distances import Cosmology
    from kozmos.cosmology.growth import growth_factor

    m, z = 0.3, np.array([0.5, 1.0, 2.0, 5.0])

    def exact(z):
        a = 1.0 / (1.0 + z)
        return a * hyp2f1(1.0 / 3.0, 1.0, 11.0 / 6.0, -(a**3) * (1.0 - m) / m)

    truth = exact(z) / exact(0.0)
    tolerances, out = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8], []
    for rtol in tolerances:
        found = growth_factor(z, Cosmology(70.0, m, 1.0 - m), z_start=1e7, rtol=rtol)
        out.append(float(np.max(np.abs(found / truth - 1.0))))
    return [1.0 / t for t in tolerances], out


def modes():
    """Every variable of the perturbations of the early universe, against a run with a much smaller tolerance."""
    from kozmos.cmb import Universe, mode_functions

    u, k, times = Universe(), np.array([0.005, 0.03, 0.12]), np.array([150.0, 250.0, 285.0, 400.0])
    fields = ("temperature_monopole", "baryon_velocity", "phi", "psi", "polarization_source", "matter")
    best = mode_functions(u, k, times, tolerance=1e-8)
    tolerances, out = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5], []
    for t in tolerances:
        found = mode_functions(u, k, times, tolerance=t)
        out.append(max(float(np.max(np.abs(getattr(found, f) - getattr(best, f)) / np.max(np.abs(getattr(best, f)), axis=0)))
                       for f in fields))  # fmt: skip
    return [1.0 / t for t in tolerances], out


def microwave_spectrum():
    """Lensed temperature spectrum up to l = 1500: the largest error for each accuracy, against accuracy 4."""
    from kozmos.cmb import Universe, cmb_spectra

    u = Universe()
    best = np.asarray(cmb_spectra(u, l_max=1500, accuracy=4.0).tt)[30:1501]
    levels, out = [0.5, 0.75, 1.0, 1.5, 2.0], []
    for a in levels:
        found = np.asarray(cmb_spectra(u, l_max=1500, accuracy=a).tt)[30:1501]
        out.append(float(np.max(np.abs(found / best - 1.0))))
    return levels, out


def lensing_nodes():
    """Lensed spectra of a power law behind strong lenses, against four times as many nodes."""
    from kozmos.cmb import lens_spectra

    ell = np.arange(1301.0)
    tt = np.where(ell > 1, 1.0 / np.maximum(ell, 1.0) ** 2 * np.exp(-((ell / 900.0) ** 2)), 0.0)
    potential = np.where(ell > 1, 1e-7 / np.maximum(ell, 1.0) ** 4 / (1.0 + ell / 60.0) ** 2, 0.0)
    best = lens_spectra(tt, 0.3 * tt, 0.1 * tt, potential, 800, nodes=4000, largest_angle_rad=math.pi)[0]
    nodes, out = [600, 900, 1200, 1500, 1800], []
    for n in nodes:
        found = lens_spectra(tt, 0.3 * tt, 0.1 * tt, potential, 800, nodes=n, largest_angle_rad=math.pi)[0]
        out.append(float(np.max(np.abs(found[2:] / best[2:] - 1.0))))
    return nodes, out


def recombination():
    """Free electrons at z = 1100, 1000 and 800, against a tolerance of 1e-11."""
    from kozmos.cmb import ionization_history

    def hubble(z):
        a = 1.0 / (1.0 + z)
        return math.sqrt(0.143 / a**3 + 4.18e-5 / a**4 + 0.31) * 100.0 / 3.0857e19  # 1/s

    z = np.array([800.0, 1000.0, 1100.0])
    best = ionization_history(0.0224, hubble, rtol=1e-11).electrons(z)
    tolerances, out = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8], []
    for t in tolerances:
        out.append(float(np.max(np.abs(ionization_history(0.0224, hubble, rtol=t).electrons(z) / best - 1.0))))
    return [1.0 / t for t in tolerances], out


# ---- stars, waves and images -------------------------------------------------------------------------------------------


def equatorial_waves():
    """Waves on the equator of a planet: Matsuno's cubic equation, solved with numpy.roots."""
    from kozmos.waves import zonal_waves

    k = 0.8
    exact = np.concatenate([np.roots([1.0, 0.0, -(k**2 + 2 * n + 1), -k]).real for n in range(1, 5)])
    exact = exact[np.abs(exact) > 0.06]
    points, out = [100, 200, 400], []
    for m in points:
        waves = zonal_waves(k, lambda y: y, 9.0, points=m)
        near = waves.frequencies[waves.inside(6.0) > 0.99]
        out.append(float(max(np.min(np.abs(near - w)) for w in exact)))
    return points, out


def pulsating_star():
    """Lowest pressure mode of a star with n = 3 and degree 2, against extrapolation from 3200 and 6400 points."""
    from kozmos.waves import oscillation_frequencies, polytropic_wave_profile

    def lowest(points: int, near: float | None = None) -> float:
        found = oscillation_frequencies(polytropic_wave_profile(3.0, points=points), 2.0)
        return (
            float(found[np.argmin(np.abs(found - near))])
            if near
            else float(found[found > 0][len(found[found > 0]) // 2])
        )

    middle = lowest(100)
    fine = [lowest(p, middle) for p in (800, 1600)]
    best = fine[1] + (fine[1] - fine[0]) / 3.0
    points = [100, 200, 400]
    return points, [abs(lowest(p, best) / best - 1.0) for p in points]


def pixel_integral():
    """Light of a star in one pixel, against the double integral of scipy."""
    from scipy.integrate import dblquad

    from kozmos.photometry.psf import moffat_prf

    fwhm, beta = 2.2, 2.5
    alpha = fwhm / 2.0 / math.sqrt(2.0 ** (1.0 / beta) - 1.0)

    def light(y, x):
        return (beta - 1.0) / (math.pi * alpha**2) * (1.0 + (x * x + y * y) / alpha**2) ** -beta

    exact = dblquad(light, 0.2, 1.2, -0.7, 0.3, epsabs=1e-13, epsrel=1e-13)[0]
    nodes = [1, 2, 3, 4, 5, 6]
    return nodes, [abs(float(moffat_prf(0.7, -0.2, 0.0, 0.0, fwhm, beta, n_nodes=n)) / exact - 1.0) for n in nodes]


PROBLEMS = (
    Problem("leapfrog, kick first", "Kepler's equation", 2, orbit("kdk")),
    Problem("leapfrog, drift first", "Kepler's equation", 2, orbit("dkd")),
    Problem("Forest and Ruth", "Kepler's equation", 4, orbit("forest_ruth")),
    Problem("variational, one stage", "Kepler's equation", 2, variational(1)),
    Problem("variational, two stages", "Kepler's equation", 4, variational(2), 1e-12),
    Problem("variational, three stages", "Kepler's equation", 6, variational(3), 1e-12),
    Problem("geodesic around a black hole", "integral over the orbit", "tolerance", perihelion, 5e-11),
    Problem("gravity on a mesh", "displacement in one dimension", 2, mesh_force_of_a_wave),
    Problem("growth of structure", "hypergeometric function", "tolerance", growth, 1e-12),
    Problem("perturbations of the early universe", "tolerance 1e-8", "tolerance", modes, 1e-7),
    Problem("spectrum of the microwave background", "accuracy 4", 2, microwave_spectrum, 1e-5),
    Problem("lensing of the spectra", "4000 nodes", "digits per node", lensing_nodes, 1e-12),
    Problem("recombination", "tolerance 1e-11", "tolerance", recombination, 1e-10),
    Problem("waves on the equator", "Matsuno's cubic equation", 2, equatorial_waves),
    Problem("pulsations of a star", "extrapolation", 2, pulsating_star),
    Problem("light of a star in a pixel", "scipy.integrate.dblquad", "digits per node", pixel_integral, 1e-13),
)


def slope(problem: Problem, resolution: list[float], error: list[float]) -> float:
    """Observed order between the two finest useful resolutions; for the other two kinds the mean slope of all useful ones."""
    use = [i for i, e in enumerate(error) if e > 10.0 * problem.floor]
    x, y = np.array(resolution)[use], -np.log10(np.array(error)[use])
    if problem.order != "digits per node":
        x = np.log10(x)
    if isinstance(problem.order, str):
        return float(np.polyfit(x, y, 1)[0])
    return float((y[-1] - y[-2]) / (x[-1] - x[-2]))


def verdict(problem: Problem, seen: float) -> bool:
    if problem.order == "digits per node":
        return seen > 0.0
    return seen >= 0.7 if problem.order == "tolerance" else seen >= float(problem.order) - 0.15


def main() -> int:
    chosen = [p for p in PROBLEMS if not sys.argv[1:] or any(w in p.name for w in sys.argv[1:])]
    out = {}
    for problem in chosen:
        begin = time.time()
        resolution, error = problem.errors()
        seen = slope(problem, resolution, error)
        out[problem.name] = {
            "compared with": problem.exact, "promised": problem.order, "observed": round(seen, 4),
            "holds": verdict(problem, seen), "resolution": [float(f"{r:.6g}") for r in resolution],
            "relative error": [float(f"{e:.3g}") for e in error],
        }  # fmt: skip
        print(f"{problem.name:40s} promised {problem.order!s:16s} observed {seen:8.4f}  {'' if out[problem.name]['holds'] else 'FAILS'}"
              f"  errors {' '.join(f'{e:.1e}' for e in error)}  ({time.time() - begin:.0f} s)", flush=True)  # fmt: skip
    if len(chosen) == len(PROBLEMS):
        (ROOT / "verification" / "results").mkdir(exist_ok=True)
        path = ROOT / "verification" / "results" / "convergence.json"
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(not all(v["holds"] for v in out.values()))


if __name__ == "__main__":
    sys.exit(main())
