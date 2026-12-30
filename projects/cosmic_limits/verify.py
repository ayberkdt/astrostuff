"""The central numbers once more, by other means.

1. ``conic``: the best dark energy with -1 <= w <= 1 from a different formulation. The histories are values of 1 / H on
   a fine grid with conditions between neighbours, the distances are trapezoidal sums, and the problem is handed to a
   conic solver (Clarabel through CVXPY). Nothing of ``kozmos.limits`` is used apart from the densities at which the
   two are compared and the history at which the three slightly bent functions are replaced by tangents. The finer the
   grid the closer the two must come; that is the test of the exact reduction to finitely many numbers.
2. ``profile``: the minimum over the histories on a grid of baryon and matter densities. The search over these two
   numbers is local; the grid shows whether there is a second minimum.
3. ``camb``: distances, expansion rate, sound horizon and angle of the closest scalar field from the Boltzmann code
   CAMB, with the equation of state given as a table.
4. ``nodes``: all supernovae at their own redshifts are compared in ``systematics.py``; here the number of nodes is
   doubled.
5. ``tangents``: the proofs of ``certificate.py`` replace five slightly bent functions by their tangents. For histories
   as far from the best one as chi2 = minimum + 9 allows, chi-square with and without the tangents.

Needs cvxpy, clarabel and camb, which the library itself does not use.
Usage (about four minutes): python projects/cosmic_limits/verify.py
"""

from __future__ import annotations

import json
import warnings

import numpy as np
from common import CURRENT, NEUTRINO_MATTER, RESULTS, ModelFit, distance_fit, write

GRID = (150, 300, 600, 1200)


def conic(name: str, steps: int, best, tight, lcdm_density: float) -> float:
    """Smallest chi-square on a grid with the given number of steps, at the densities of ``best``."""
    import cvxpy as cp

    fit = distance_fit(name)
    setting = fit.setting(best.standardized)
    known_density = setting.region.known_density
    z_star = setting.region.last_redshift
    bao, sn = fit.bao, fit.supernovae
    # grid: the redshifts of the data and equal steps of ln(1 + z) between them
    data_z = np.unique(np.concatenate([[0.0], bao.z, sn.redshift if sn is not None else []]))
    x_data = np.log1p(data_z)
    pieces = [np.zeros(1)]
    for a, b in zip(x_data[:-1], x_data[1:], strict=True):
        m = max(int(np.ceil((b - a) / x_data[-1] * steps)), 1)
        pieces.append(np.linspace(a, b, m + 1)[1:])
    near = np.concatenate(pieces)
    far = np.linspace(near[-1], np.log1p(z_star), 2 * (steps // 4) + 1)[1:]
    x = np.concatenate([near, far])
    z = np.expm1(x)
    known = known_density(z)
    # unknowns are 1 / H in units of a reference history (the best LCDM universe), so that all of them are close to one
    reference = known + setting.unit * lcdm_density
    size = reference**-0.5
    u = cp.Variable(z.size)
    a, b = np.arange(z.size - 1), np.arange(1, z.size)
    growth = ((1.0 + z[b]) / (1.0 + z[a])) ** 6  # the density grows by this factor for w = 1, and stays for w = -1
    conditions = [u >= 0.1, cp.multiply(size * np.sqrt(known), u) <= 1.0]
    # u2 <= (A / u1^2 + B)^(-1/2) with A, B >= 0 is  A p + B q <= u2  with  p u1^2 >= u2^3,  q >= u2^3
    cube = cp.Variable(z.size)
    one_vector = np.ones(z.size)
    conditions.append(cp.PowCone3D(cube, one_vector, u, 1.0 / 3.0))
    for one, two, first, second in (
        (a, b, np.ones(a.size), known[b] - known[a]),
        (b, a, 1.0 / growth, known[a] - known[b] / growth),
    ):
        p = cp.Variable(a.size)
        first = first * (size[two] / size[one]) ** 2
        second = np.maximum(second, 0.0) * size[two] ** 2
        conditions += [
            cp.multiply(first, p) + cp.multiply(second, cube[two]) <= u[two],
            cp.PowCone3D(p, u[one], u[two], 1.0 / 3.0),
        ]
    # comoving distance: trapezoidal sum of (1 / H) (1 + z) d ln(1 + z); Simpson's rule where only matter counts
    weight = np.zeros((data_z.size + 1, z.size))
    half = 0.5 * np.diff(x)
    left, right = half * (1.0 + z[a]) * size[a], half * (1.0 + z[b]) * size[b]
    where = np.searchsorted(x, x_data - 1e-12)
    for i, last in enumerate([*where, z.size - 1]):
        last = min(last, near.size - 1)
        weight[i, :last] += left[:last]
        weight[i, 1 : last + 1] += right[:last]
    simpson = np.ones(far.size + 1)
    simpson[1:-1:2], simpson[2:-1:2] = 4.0, 2.0
    tail = slice(near.size - 1, None)
    weight[-1, tail] += simpson * (x[-1] - x[-2]) / 3.0 * (1.0 + z[tail]) * size[tail]
    distance = weight @ u
    hubble = cp.multiply(size, u)
    # tangents at the history of ``tight``: D_V, the magnitude, theta_*
    d0, r0, far0 = tight.tangent
    nodes = fit.redshift
    parts = []
    rows = []
    for k in range(len(bao)):
        i = int(np.argmin(np.abs(data_z - bao.z[k])))
        j = int(np.argmin(np.abs(nodes - bao.z[k])))
        if bao.quantity[k] == "DM":
            rows.append(distance[i])
        elif bao.quantity[k] == "DH":
            rows.append(hubble[int(where[i])])
        else:
            volume = np.cbrt(bao.z[k] * r0[j] ** 2 * d0[j])
            rows.append(volume * (2.0 / 3.0 * distance[i] / r0[j] + hubble[int(where[i])] / d0[j] / 3.0))
    root = np.linalg.inv(np.linalg.cholesky(bao.covariance))
    parts.append(root @ (cp.hstack(rows) - bao.ratio))
    if sn is not None:
        at = [int(np.argmin(np.abs(data_z - s))) for s in sn.redshift]
        there = np.array([r0[int(np.argmin(np.abs(nodes - s)))] for s in sn.redshift])
        magnitude = 5.0 / np.log(10.0) * (np.log(there / sn.reference) + cp.multiply(1.0 / there, distance[at]) - 1.0)
        value, vector = np.linalg.eigh(sn.precision)
        good = value > 1e-10 * value[-1]
        parts.append((vector[:, good] * np.sqrt(value[good])).T @ (magnitude - sn.difference_mag))
    ratio = setting.horizon_ratio
    angle = ratio / far0 * (2.0 - distance[-1] / far0)
    parts.append(cp.reshape((angle - setting.angle) / np.sqrt(fit._angle_variance), (1,), order="C"))
    problem = cp.Problem(cp.Minimize(cp.sum_squares(cp.hstack(parts))), conditions)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "may be inaccurate": the solver reaches 1e-5, not its goal of 1e-8
        for fraction in (0.9, 0.95, 0.99):
            try:
                problem.solve(
                    solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-7, max_step_fraction=fraction
                )
                return float(problem.value) + setting.chi2
            except cp.error.SolverError:
                continue
    return float("nan")


def profile(name: str, size: int = 17, reach: float = 4.0) -> dict:
    """Minimum over all histories on a grid of standardized densities, and the number of local minima on the grid."""
    fit = distance_fit(name)
    grid = np.linspace(-reach, reach, size)
    table = np.full((size, size), np.inf)
    from kozmos.limits import minimize_convex

    for i, p in enumerate(grid):
        for j, q in enumerate(grid):
            setting = fit.setting((p, q))
            table[i, j] = minimize_convex(
                fit.objective(setting), setting.region, fit._start(setting, None), gap=1e-4
            ).value
    padded = np.pad(table, 1, constant_values=np.inf)
    neighbours = np.min(
        [np.roll(np.roll(padded, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)], axis=0
    )
    minima = np.argwhere(padded < neighbours) - 1
    return {
        "smallest on the grid": float(table.min()),
        "local minima on the grid": len(minima),
        "at": [[float(grid[i]), float(grid[j])] for i, j in minima],
        "smallest at the edge": float(min(table[0].min(), table[-1].min(), table[:, 0].min(), table[:, -1].min())),
    }


def camb_check(name: str) -> dict:
    """The scalar field that stands closest to the data, computed with CAMB."""
    import camb
    from camb.dark_energy import DarkEnergyPPF

    record = json.loads((RESULTS / "twins.json").read_text())["potential"][name]
    z_table, w_table = np.array(record["redshift"]), np.array(record["w"])
    fit = distance_fit(name)
    best = fit.best()
    omega_b, omega_bc = best.densities
    h2_total = (omega_bc + NEUTRINO_MATTER) / record["today's density"]
    h = np.sqrt(h2_total)
    x = np.log1p(z_table)
    # density of the dark energy from the same table: integral of 3 (1 + w) d ln(1 + z), constant slope between points
    fine = np.linspace(0.0, x[-1], 20001)
    w_fine = np.interp(fine, x, w_table)
    growth = np.concatenate([[0.0], np.cumsum(1.5 * (2.0 + w_fine[1:] + w_fine[:-1]) * np.diff(fine))])
    setting = fit.setting(best.standardized)
    today = h * h - float(setting.region.known[0]) / setting.unit

    def dark(z):
        t = np.log1p(np.asarray(z, dtype=float))
        beyond = np.maximum(t - x[-1], 0.0)
        return today * np.exp(np.interp(t, fine, growth) + 3.0 * (1.0 + w_table[-1]) * beyond)

    point = fit.point_of(setting, dark)
    ours = fit.predicted(setting, point, best.standardized)
    a = np.concatenate([[1e-4], 1.0 / (1.0 + z_table[::-1]), [1.0]])
    w = np.concatenate([[w_table[-1]], w_table[::-1], [w_table[0]]])
    keep = np.concatenate([[True], np.diff(a) > 1e-9])
    fluid = DarkEnergyPPF()
    fluid.set_w_a_table(a[keep], w[keep])
    params = camb.CAMBparams(DarkEnergy=fluid)
    params.set_cosmology(
        H0=100.0 * h, ombh2=omega_b, omch2=omega_bc - omega_b, mnu=0.06, omk=0.0, nnu=3.044, num_massive_neutrinos=1
    )
    background = camb.get_background(params)
    derived = background.get_derived_params()
    region = setting.region
    z = region.redshift[1:]
    r_d = setting.sound_horizon
    distance = region.comoving_distances(point)[1:] * r_d
    hubble = region.hubble_distances(point)[1:] * r_d
    theirs = background.comoving_radial_distance(z)
    theirs_hubble = 299792.458 / background.hubble_parameter(z)
    return {
        "H0": 100.0 * h,
        "largest relative difference of the comoving distance [Mpc] to CAMB": float(
            np.max(np.abs(distance / theirs - 1.0))
        ),
        "largest relative difference of c / H": float(np.max(np.abs(hubble / theirs_hubble - 1.0))),
        "r_d here and in CAMB [Mpc]": [r_d, float(derived["rdrag"])],
        "theta_* here and in CAMB": [float(ours.cmb[0]), float(derived["thetastar"]) / 100.0],
    }


def bend(name: str) -> list[list[float]]:
    """Chi-square above the minimum, exact and with tangents, for histories at the border of chi2 <= minimum + 9."""
    import certificate

    from kozmos.limits import EmptyRegionError

    fit = distance_fit(name)
    best = certificate.polished(fit)
    tight = fit.straightened(best)
    matrix, offset, _ = certificate.linear_chi_square(
        fit, tight, tight.setting(best.standardized), best.point, np.array(best.densities)
    )
    quantities = [fit.mean_w_between(0.51, 2.33), fit.mean_w_between(0.51, 0.934), fit.dark_share_at(1.321)]
    quantities += [fit.expansion_rate_at(z) for z in (0.0, 0.51, 2.33)]
    rows = []
    for quantity in quantities:
        for side in (-1, 1):
            try:
                end = fit.extreme(quantity, best.chi2 + 9.0, side, best=best)
            except EmptyRegionError:
                continue
            unit = fit.setting(end.standardized).unit
            x = np.concatenate([end.point, [(unit * end.densities[1]) ** -0.5, unit**-0.5]])
            rows.append([end.chi2 - best.chi2, float(np.sum((matrix @ x - offset) ** 2)) - best.chi2])
    return rows


def main() -> None:
    out: dict = {
        "conic solver": {},
        "minimum over the densities on a grid": {},
        "CAMB": {},
        "nodes": {},
        "tangents": {},
    }
    for name in CURRENT:
        fit = distance_fit(name)
        best = fit.best()
        tight = fit.straightened(best)
        exact = tight.best()
        setting = tight.setting(best.standardized)
        # the same problem at the same densities with the certified solver
        from kozmos.limits import minimize_convex

        found = minimize_convex(tight.objective(setting), setting.region, tight._start(setting, None), gap=1e-9)
        p0 = ModelFit(fit).best(0)[1]
        lcdm_setting = fit.setting(p0[:2])
        lcdm_density = p0[2] ** 2 - float(lcdm_setting.region.known[0]) / lcdm_setting.unit
        rows = {}
        for steps in GRID:
            rows[str(steps)] = conic(name, steps, best, tight, lcdm_density)
        a, b = (rows[str(steps)] for steps in GRID[-2:])
        out["conic solver"][name] = {
            "certified value": found.value,
            "conic solver, extrapolated to infinitely many steps": b + (b - a) / 3.0,
            "certified lower bound": found.lower_bound,
            "after the search over the densities": exact.chi2,
            "conic solver by number of steps": rows,
        }
        print(name, found.value, found.lower_bound, rows, b + (b - a) / 3.0, flush=True)
        out["minimum over the densities on a grid"][name] = profile(name)
        print(name, best.chi2, out["minimum over the densities on a grid"][name], flush=True)
        more = distance_fit(name, nodes=60)
        lcdm = ModelFit(more).best(0)[0] - ModelFit(fit).best(0)[0]
        out["nodes"][name] = {
            "improvement over LCDM with 30 nodes": best.chi2 - ModelFit(fit).best(0)[0],
            "with 60 nodes": more.best().chi2 - ModelFit(more).best(0)[0],
            "chi2 of LCDM changes by": lcdm,
        }
        print(name, out["nodes"][name], flush=True)
        out["CAMB"][name] = camb_check(name)
        print(name, out["CAMB"][name], flush=True)
        rows = bend(name)
        out["tangents"][name] = {
            "chi2 above the minimum, exact and with tangents": rows,
            "largest difference": max(abs(a - b) for a, b in rows),
        }
        print(name, "tangents", out["tangents"][name]["largest difference"], flush=True)
    write("verify", out)


if __name__ == "__main__":
    main()
