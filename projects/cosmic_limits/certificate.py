"""A certificate that anyone can check: no dark energy of a class fits the data better than a stated number.

    python projects/cosmic_limits/certificate.py export     writes results/certificates/*.json
    python projects/cosmic_limits/certificate.py check      proves the lower bounds from these files alone

Classes: w >= -1, and -1 <= w <= 1 (every canonical scalar field with V >= 0). The statement covers all histories *and*
all densities of baryons and matter at once. Theorem 1 of the plan ``cosmic-limits`` allows that: with s_m = (r_d^2
omega_bc)^(-1/2) and s_r = 1 / r_d, up to units, the known density in units of the sound horizon is (1 + z)^3 / s_m^2 +
g(z) / s_r^2, matter and radiation, and every condition of theorem 2 is of the form

    one unknown <= sum_q g_q (A_q / v^2 + B_q / s_m^2 + C_q / s_r^2)^(-1/2),   A, B, C >= 0    (concave right side), or
    one unknown >= the same sum with B, C <= 0                                                 (convex right side),

jointly in x = (1 / H at the nodes, comoving distances between them, distance to last scattering, s_m, s_r). Where the
extreme history changes from one slope to the other inside an interval, the place of the change is held fixed; the
condition then still holds for every history of the class, and it is exact at the best one. Chi-square is |M x - m|^2:
D_V, the magnitudes, and theta_*, omega_b and omega_bc as functions of x are replaced by their tangents at the best
history. Integrals are Gauss sums with eight points. For any multipliers l >= 0 and any point y theorem 7 gives

    chi-square(x) >= chi-square(y) - sum_j l_j c_j(y) - sum_i |r_i| (largest |x_i| + |y_i|)     for every allowed x.

The check evaluates the right side with interval arithmetic, so that rounding is included in the proof. It uses the
intervals of uncertis (https://github.com/ayberkdt/uncertis, ``uncertis.numerics.verified``) and plain Python; it shares
no code with the search that found y and l. All numbers are stored as hexadecimal floats, that is, exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results" / "certificates"
SAMPLES = ("none", "Pantheon+", "Union3.1", "DES-Dovekie")
CLASSES = {"nec": None, "field": 1.0}  # upper limit on w; the lower one is -1
STATEMENT = {"nec": "w >= -1", "field": "-1 <= w <= 1"}


def path_of(name: str, kind: str) -> Path:
    return RESULTS / f"{name.replace('+', '_plus').replace('.', '_').replace('-', '_').lower()}_{kind}.json"


# ---- making the files --------------------------------------------------------------------------------------------------


def polished(fit):
    """The best history, with the densities determined to about 1e-7 of their errors."""
    import numpy as np
    from scipy.optimize import root

    from kozmos.limits import minimize_convex

    def slope(y):
        setting = fit.setting(y)
        found = minimize_convex(fit.objective(setting), setting.region, fit._start(setting, None), gap=1e-10)

        def lagrangian(other):
            chi2 = fit.objective(other)(found.point, False)[0]
            return chi2 - float(found.multipliers @ other.region.values(found.point))

        # a small step: the place where the extreme histories change their slope moves with the densities
        shifts = 1e-5 * np.eye(2)
        return np.array([(lagrangian(fit.setting(y + d)) - lagrangian(fit.setting(y - d))) / 2e-5 for d in shifts])

    y = root(slope, fit.best().standardized, tol=1e-10).x
    setting = fit.setting(y)
    found = minimize_convex(fit.objective(setting), setting.region, fit._start(setting, None), gap=1e-10)
    return fit._result(y, setting, found, found.value)


def linear_chi_square(fit, tight, setting, x, omega):
    """M and m with chi-square = |M x - m|^2, and the point (x, s_m, s_r)."""
    import numpy as np

    from kozmos.limits.distance_limits import _horizons, _radiation

    region, n, size = setting.region, setting.region.n, setting.region.size
    radiation, _ = _radiation(fit.masses_ev)
    far = float(x[-1])

    def scales(w):
        r_d, r_star, z_star = _horizons(float(w[0]), float(w[1]), fit.masses_ev)
        unit = (100.0 * r_d / 299792.458) ** 2
        here = (unit * (w[1] * (1.0 + z_star) ** 3 + float(radiation(np.array([z_star]))[0]))) ** -0.5
        # the unknown is the distance to the redshift of last scattering of the best densities; theirs moves with them
        return np.array(
            [(unit * w[1]) ** -0.5, unit**-0.5, r_star / r_d / (far + here * (z_star - region.last_redshift))]
        )

    step = np.array([1e-6, 1e-5])
    slope = np.array([(scales(omega + d) - scales(omega - d)) / 2.0 for d in np.diag(step)]).T / step
    s0 = scales(omega)
    point = np.concatenate([x, s0[:2]])
    inverse = np.linalg.inv(slope[:2])  # d(omega_b, omega_bc) / d(s_m, s_r)
    change = np.zeros((3, size + 2))  # theta_*, omega_b, omega_bc by the unknowns
    change[1:, size:], change[0, size:] = inverse, slope[2] @ inverse
    change[0, size - 1] = -setting.horizon_ratio / far**2
    parts = [(np.linalg.inv(np.linalg.cholesky(fit.cmb[1])), change, fit.cmb[0] - np.array([s0[2], *omega]))]
    path = np.zeros((n + 1, size + 2))
    for i in range(n):
        path[i + 1, n + 1 : n + 2 + i] = 1.0
    d, r = region.hubble_distances(x), region.comoving_distances(x)
    predicted, by_d, by_r = tight._bao_model(d, r, True)
    rows = by_d.T @ np.eye(n + 1, size + 2) + by_r.T @ path
    parts.append((np.linalg.inv(np.linalg.cholesky(fit.bao.covariance)), rows, fit.bao.ratio - predicted))
    if fit.supernovae is not None:
        value, vector = np.linalg.eigh(fit.supernovae.precision)
        good = value > 1e-10 * value[-1]
        magnitude, by, _ = tight._magnitudes(r)
        whitening = (vector[:, good] * np.sqrt(value[good])).T
        parts.append((whitening, by[:, None] * path[tight._sn_at], fit.supernovae.difference_mag - magnitude))
    matrix = np.vstack([root @ rows for root, rows, _ in parts])
    offset = np.concatenate([root @ (rest + rows @ point) for root, rows, rest in parts])
    return matrix, offset, point


def export() -> None:
    import numpy as np
    from common import ModelFit, distance_fit

    from kozmos.limits import minimize_convex
    from kozmos.limits.distance_limits import _radiation

    def hexed(a):
        a = np.asarray(a, dtype=float)
        return float(a).hex() if a.ndim == 0 else [hexed(v) for v in a]

    gauss, weight = np.polynomial.legendre.leggauss(8)

    def rule(a: float, b: float, light) -> dict:
        """Abscissae, weights and radiation for the integral between two redshifts."""
        if not b > a:
            return {"z": [], "g": [], "radiation": []}
        z = a + (b - a) * 0.5 * (gauss + 1.0)
        return {"z": hexed(z), "g": hexed((b - a) * 0.5 * weight), "radiation": hexed(light(z))}

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in SAMPLES:
        for kind, highest in CLASSES.items():
            fit = distance_fit(name, highest_w=highest)
            best = polished(fit)
            tight = fit.straightened(best)
            setting = tight.setting(best.standardized)
            region = setting.region
            found = minimize_convex(tight.objective(setting), region, tight._start(setting, None), gap=1e-10)
            light, _ = _radiation(fit.masses_ev)
            matrix, offset, point = linear_chi_square(fit, tight, setting, found.point, np.array(best.densities))
            chi2 = float(np.sum((matrix @ point - offset) ** 2))
            z, n = region.redshift, region.n
            density = region.hubble_distances(found.point) ** -2 - region.known
            intervals = []
            for i in range(n):
                a, b = z[i], z[i + 1]
                if highest is None:
                    long, short = b, a  # the longest history steps up at the end, the shortest one at once
                else:
                    x1, x2, rise = np.log1p(a), np.log1p(b), np.log(density[i + 1] / density[i])
                    long = float(np.clip(np.expm1((6.0 * x2 - rise) / 6.0), a, b))
                    short = float(np.clip(np.expm1((6.0 * x1 + rise) / 6.0), a, b))
                intervals.append(
                    {
                        "longest": [rule(a, long, light), rule(long, b, light)],
                        "shortest": [rule(a, short, light), rule(short, b, light)],
                    }
                )
            edges = np.linspace(np.log1p(z[-1]), np.log1p(region.last_redshift), 41)
            y = (edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (gauss + 1.0)).ravel()
            behind = (np.diff(edges)[:, None] * 0.5 * weight).ravel() * np.exp(y)
            content = {
                "statement": f"smallest chi-square over every history with {STATEMENT[kind]} and all densities of baryons and "
                "matter for which s_m and s_r lie within 20 per cent of the point",
                "highest w": highest,
                "omega_b, omega_bc of the point": best.densities.tolist(),
                "chi2 of the best LCDM universe": ModelFit(fit).best(0)[0],
                "claimed lower bound": chi2 - 1e-3,
                "value at the point": chi2,
                "redshift of the nodes": hexed(z),
                "radiation at the nodes": hexed(light(z)),
                "intervals": intervals,
                "behind": {"z": hexed(np.expm1(y)), "g": hexed(behind), "radiation": hexed(light(np.expm1(y)))},
                "M": hexed(matrix),
                "m": hexed(offset),
                "point": hexed(point),
                "multipliers": hexed(np.maximum(found.multipliers, 0.0)),
            }
            path_of(name, kind).write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")
            print(f"{name:12s} {STATEMENT[kind]:12s} chi2 {chi2:.9f}, by the search {best.chi2:.9f}", flush=True)


# ---- checking them -----------------------------------------------------------------------------------------------------


def proved_bound(content: dict):
    """The right side of theorem 7 as an interval; its lower end is the proved bound."""
    from uncertis.numerics.verified.interval import Interval

    def number(text):
        return [number(v) for v in text] if isinstance(text, list) else Interval(float.fromhex(text))

    zero, one = Interval(0.0), Interval(1.0)

    def total(values):
        out = zero
        for v in values:
            out = out + v
        return out

    def cube(v):
        return v * v * v

    z, light = number(content["redshift of the nodes"]), number(content["radiation at the nodes"])
    y, multipliers = number(content["point"]), number(content["multipliers"])
    n, capped = len(z) - 1, content["highest w"] is not None
    if content["highest w"] not in (None, 1.0) or len(y) != 2 * n + 4:
        raise ValueError("unknown class or a point of the wrong size")
    if any(v.lo < 0.0 for v in multipliers):
        raise ValueError("a multiplier is negative")
    u, s_m, s_r = y[: n + 1], y[2 * n + 2], y[2 * n + 3]

    def points(rule: dict, low, high):
        """Abscissae with weights and radiation; they must lie between two redshifts."""
        out = [
            (number(a), number(g), number(r)) for a, g, r in zip(rule["z"], rule["g"], rule["radiation"], strict=True)
        ]
        if not all(g.lo > 0.0 and a.lo >= low.lo and a.hi <= high.hi for a, g, _ in out):
            raise ValueError("a weight is not positive or a point lies outside its interval")
        return out

    def branch(node: int, steep: bool, rule, sign: int):
        """The sum over a rule for a dark energy that has the density of a node and w = 1 (steep) or w = -1.

        Returns the value and the derivatives by 1 / H at the node, s_m and s_r. ``sign`` is +1 where the coefficients of
        matter and radiation must not be negative (concave) and -1 where they must not be positive (convex).
        """
        out = [zero, zero, zero, zero]
        for a, g, r in rule:
            ratio = cube(cube((one + a) / (one + z[node]))) / cube((one + a) / (one + z[node])) if steep else one
            by_matter = cube(one + a) - ratio * cube(one + z[node])
            by_light = r - ratio * light[node]
            for c, size in ((by_matter, cube(one + a)), (by_light, r)):
                if (c.lo if sign > 0 else -c.hi) < -1e-13 * size.hi:
                    raise ValueError("a condition does not have the sign that makes it convex")
            q = ratio / (u[node] * u[node]) + by_matter / (s_m * s_m) + by_light / (s_r * s_r)
            value = g / q**0.5
            f = value / q
            terms = (value, f * ratio / cube(u[node]), f * by_matter / cube(s_m), f * by_light / cube(s_r))
            out = [p + t for p, t in zip(out, terms, strict=True)]
        return out

    # chi-square and its gradient
    matrix, offset = number(content["M"]), number(content["m"])
    rest = [total(a * b for a, b in zip(row, y, strict=True)) - c for row, c in zip(matrix, offset, strict=True)]
    value = total(r * r for r in rest)
    slope = [Interval(2.0) * total(row[j] * r for row, r in zip(matrix, rest, strict=True)) for j in range(len(y))]
    k, at_m, at_r = 0, 2 * n + 2, 2 * n + 3

    def use(sign: int, linear: list, branches: list) -> None:
        """Subtract l c and l grad c for the condition c = sign * (sum of branches - linear combination) >= 0."""
        nonlocal value, k
        factor = multipliers[k] * Interval(float(sign))
        for node, (v, a, b, c) in branches:
            value = value - factor * v
            for j, d in ((node, a), (at_m, b), (at_r, c)):
                slope[j] = slope[j] - factor * d
        for j, coefficient in linear:
            value = value + factor * coefficient * y[j]
            slope[j] = slope[j] + factor * coefficient
        k += 1

    def at_node(i: int):
        return [(z[i], one, light[i])]

    inner = content["intervals"]
    long = [[points(r, z[i], z[i + 1]) for r in inner[i]["longest"]] for i in range(n)]
    short = [[points(r, z[i], z[i + 1]) for r in inner[i]["shortest"]] for i in range(n)]
    if not capped and any(p[1] for p in long) or not capped and any(p[0] for p in short):
        raise ValueError("without an upper limit on w the extreme histories have one branch")
    path = [(j, one) for j in range(n + 1, 2 * n + 1)]
    for i in range(n):  # the density does not fall
        use(+1, [(i + 1, one)], [(i, branch(i, False, at_node(i + 1), +1))])
    for i in range(n):  # longest: constant density, then the steepest rise to the next node
        first, second = long[i]
        use(+1, [(n + 1 + i, one)], [(i, branch(i, False, first, +1)), (i + 1, branch(i + 1, True, second, +1))])
    for i in range(n):  # shortest: the steepest rise from the node, then a constant density
        first, second = short[i]
        use(-1, [(n + 1 + i, one)], [(i, branch(i, True, first, -1)), (i + 1, branch(i + 1, False, second, -1))])
    # a positive density today: 1 / H is not above that of matter and radiation alone
    q = one / (s_m * s_m) + light[0] / (s_r * s_r)
    v = one / q**0.5
    use(+1, [(0, one)], [(0, (v, zero, v / q / cube(s_m), v / q * light[0] / cube(s_r)))])
    behind = [
        (number(a), number(g), number(r))
        for a, g, r in zip(*(content["behind"][c] for c in ("z", "g", "radiation")), strict=True)
    ]
    if not all(g.lo > 0.0 and a.lo >= z[n].hi for a, g, _ in behind):
        raise ValueError("a weight is not positive or a point lies before the last node")
    minus_path = [(j, -one) for j, _ in path]
    use(+1, [(2 * n + 1, one), *minus_path], [(n, branch(n, False, behind, +1))])
    use(-1, [(2 * n + 1, one), *minus_path], [(n, branch(n, True, behind, -1))] if capped else [])
    if capped:
        for i in range(n):  # the density does not rise faster than for w = 1
            use(-1, [(i + 1, one)], [(i, branch(i, True, at_node(i + 1), -1))])
    if k != len(multipliers):
        raise ValueError("the number of multipliers does not fit")

    # largest values: s_m and s_r at most 20 per cent above the point, and the history without dark energy there
    most = [Interval(1.2) * v for v in (s_m, s_r)]

    def alone(a, r):
        return one / (cube(one + a) / (most[0] * most[0]) + r / (most[1] * most[1])) ** 0.5

    reach = [alone(a, r) for a, r in zip(z, light, strict=True)]
    reach += [(z[i + 1] - z[i]) * reach[i] for i in range(n)]
    reach.append(total(reach[n + 1 :]) + total(g * alone(a, r) for a, g, r in behind))
    reach += most
    return value - total(abs(r) * (x + abs(v)) for r, x, v in zip(slope, reach, y, strict=True))


def check() -> None:
    for kind, words in STATEMENT.items():
        for name in SAMPLES:
            content = json.loads(path_of(name, kind).read_text(encoding="utf-8"))
            bound = proved_bound(content)
            lcdm = content["chi2 of the best LCDM universe"]
            verdict = "PROVED" if bound.lo >= content["claimed lower bound"] else "NOT PROVED"
            print(
                f"{verdict}: {name:12s} chi2 >= {bound.lo:.7f} for every history with {words}, all densities; "
                f"reached {content['value at the point']:.7f}; relative to LCDM {bound.lo - lcdm:+.4f}"
            )
            if verdict != "PROVED":
                raise SystemExit(1)


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
