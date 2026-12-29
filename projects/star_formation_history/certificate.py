"""Proof that no history of star formation closes the gap between the stars that are seen and those that were formed.

    python projects/star_formation_history/certificate.py export     writes results/certificates/*.json
    python projects/star_formation_history/certificate.py check      proves the statements from these files alone

Let psi(z) >= 0 be any history, y the measured rates and masses, and f the share of the formed mass that is seen. The data
predicted by psi are integrals of psi with kernels K_i(z) >= 0; those of the masses are proportional to f. For every vector
u of numbers, with everything in units of the errors,

    chi^2 = |y - K psi|^2  >=  2 u . (y - K psi) - |u|^2  >=  2 u . y - |u|^2     if  S(z) = sum_i u_i K_i(z) <= 0          (1)

for all z, because then u . K psi = integral S psi dz <= 0. If the part of S that comes from the masses is not positive
either, S falls with f, and one vector covers every f above a given one. It then also covers stars that the rates have
missed. This is weak duality, the argument of ``kozmos.inversion`` ([Stark1990] section 3). Here it is carried out for
functions of a continuous z, not for cells of a grid; narrow bursts between the measurements are allowed.

``check`` uses the interval arithmetic of uncertis (https://github.com/ayberkdt/uncertis) and plain Python, and nothing of
the search. It cuts the redshift axis into cells, encloses volume and time in each of them by sums of monotone
functions, and proves S <= 0 on every cell. The chi-square of an explicit history with another f is enclosed in the same way.
The difference is a lower limit of the price of the statement "every star that was formed is seen".
"""

from __future__ import annotations

import json
import sys
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "certificates"
SURVEYS = ("Perez-Gonzalez 2008", "Ilbert 2013", "Muzzin 2013", "Moustakas 2013")
OMEGA_M, RETURNED = "0.3", "0.27"
HUBBLE_TIME_YEARS = (
    "30856775814913673",
    "2209032",
)  # megaparsec / (70 km/s) = 30856775814913673e3 km / 70 / 31557600 s
FIRST, STEP = 1e-3, 1.25e-4  # the cells: relative width above the first redshift
ROOM = 1e-3  # share by which the multipliers are lowered, so that S <= 0 can be proved on cells


def path_of(survey: str) -> Path:
    return RESULTS / (survey.lower().replace(" ", "_").replace("-", "_") + ".json")


# ---- the search ----------------------------------------------------------------------------------------------------------


def _export(survey: str) -> None:
    """Search for one survey: the multipliers for two shares, and an explicit history with the best share."""
    import numpy as np
    from limits import EXPECTED, RATES, mean_over, measurements
    from scipy.optimize import nnls
    from tables import STELLAR_MASS

    x, w = np.polynomial.legendre.leggauss(12)
    years = float(HUBBLE_TIME_YEARS[0]) / float(HUBBLE_TIME_YEARS[1]) * (1.0 - float(RETURNED))

    def slowness(z):
        return (float(OMEGA_M) * (1.0 + z) ** 3 + 1.0 - float(OMEGA_M)) ** -0.5

    def distance(z):
        z = np.asarray(z, dtype=float)
        return np.sum(slowness(0.5 * z[..., None] * (x + 1.0)) * 0.5 * w, axis=-1) * z

    def volume_rate(z):
        return distance(z) ** 2 * slowness(z)

    def volume(a, b):
        """Integral of the volume rate, exact to rounding for the ranges that occur."""
        a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        z = a[..., None] + (b - a)[..., None] * 0.5 * (x + 1.0)
        return np.sum(volume_rate(z) * 0.5 * w, axis=-1) * (b - a)

    rates = RATES["infrared"]
    _, rate, rate_error = measurements(rates, mean_over, EXPECTED)
    masses = STELLAR_MASS[survey]
    mass = 10.0 ** np.array([r[2] for r in masses])
    mass_error = np.log(10.0) * np.array([0.5 * (r[3] + r[4]) for r in masses]) * mass
    edges = sorted({v for r in (*rates, *masses) for v in r[:2]})
    tiny = [0.0, 1e-6]  # near z = 0 the condition concerns the rates alone, whose kernels fall more slowly
    points = np.concatenate([tiny, edges, np.geomspace(FIRST, edges[-1], 1500), np.linspace(edges[-1], 6.0, 40)])
    points = np.unique(points)

    def kernels(z, side):
        """Kernels just above (side = 1) or just below (side = -1) a redshift, in units of the errors."""
        inside = [(z >= a) & (z < b) if side > 0 else (z > a) & (z <= b) for a, b, *_ in rates]
        top = [volume_rate(z) * i / volume(a, b) for i, (a, b, *_) in zip(inside, rates, strict=True)]
        share = [volume(a, np.clip(z, a, b)) / volume(a, b) for a, b, *_ in masses]
        low = [years * slowness(z) / (1.0 + z) * s for s in share]
        return np.array(top) / rate_error[:, None], np.array(low) / mass_error[:, None]

    above, below = kernels(points[1:], 1), kernels(points[1:], -1)
    k_rate, k_mass = (np.hstack([p, q]) for p, q in zip(above, below, strict=True))
    target = np.concatenate([rate / rate_error, mass / mass_error])

    def fit(factor):
        """Smallest chi-square over all histories, for every share from ``factor`` on, and its residuals."""
        matrix = np.vstack([np.hstack([k_rate, 0.0 * k_rate]), np.hstack([factor * k_mass, k_mass])])
        size = np.linalg.norm(matrix, axis=0)
        seen = size > 0.0
        found, rest = nnls(matrix[:, seen] / size[seen], target, maxiter=100000)
        return target - matrix[:, seen] @ (found / size[seen]), rest**2

    # an explicit history: constant between redshifts, with the best share of the stars that are seen
    steps = np.unique(np.concatenate([edges, np.geomspace(0.02, 6.0, 180)]))
    fine = np.linspace(0.0, 1.0, 41)
    middle = 0.5 * (fine[1:] + fine[:-1])
    cells_rate, cells_mass = [], []
    for a, b in zip(steps[:-1], steps[1:], strict=True):
        top, low = kernels(a + (b - a) * middle, 1)
        cells_rate.append(top.mean(axis=1) * (b - a))
        cells_mass.append(low.mean(axis=1) * (b - a))
    cells_rate, cells_mass = np.stack(cells_rate, axis=1), np.stack(cells_mass, axis=1)

    def explicit(factor):
        matrix = np.vstack([cells_rate, factor * cells_mass])
        size = np.linalg.norm(matrix, axis=0)
        found, rest = nnls(matrix / size, target, maxiter=100000)
        return found / size, rest**2

    shares = np.linspace(0.3, 1.0, 141)
    best = float(shares[np.argmin([explicit(v)[1] for v in shares])])
    history, reached = explicit(best)

    def price(factor):
        return fit(factor)[1] - reached - 4.15  # the proof loses about a tenth

    low, high = best, 1.0
    while high - low > 1e-4:
        middle_factor = 0.5 * (low + high)
        low, high = (low, middle_factor) if price(middle_factor) > 0.0 else (middle_factor, high)
    claims = []
    for factor in (1.0, float(np.ceil(100.0 * high) / 100.0)):
        residuals, chi2 = fit(factor)
        multipliers = residuals - ROOM * (np.abs(residuals) + 1e-3 * np.max(np.abs(residuals)))
        bound = float(2.0 * multipliers @ target - multipliers @ multipliers)
        claims.append(
            {
                "share of the stars that are seen, at least": factor,
                "smallest chi-square of the search": chi2,
                "claimed lower bound": np.floor(1e3 * bound) / 1e3 - 1e-3,
                "multipliers": [float(v).hex() for v in multipliers],
            }
        )
    content = {
        "statement": "smallest chi-square over every non-negative history, for every share above the given one",
        "survey": survey,
        "rates": [[float(v).hex() for v in (a, b, y, s)] for (a, b, *_), y, s in zip(rates, rate, rate_error, strict=True)],
        "masses": [[float(v).hex() for v in (a, b, y, s)] for (a, b, *_), y, s in zip(masses, mass, mass_error, strict=True)],
        "claims": claims,
        "explicit history": {
            "share of the stars that are seen": best,
            "redshift": [float(v).hex() for v in steps],
            "rate": [float(v).hex() for v in history],
            "claimed chi-square": float(np.ceil(1e3 * reached) / 1e3 + 0.02),
        },
    }  # fmt: skip
    path_of(survey).write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    print(f"{survey}: chi2 {reached:.3f} for a share of {best:.3f}; " + ", ".join(
        f"{c['smallest chi-square of the search']:.3f} at {c['share of the stars that are seen, at least']:.2f} "
        f"(claimed {c['claimed lower bound']:.3f})" for c in claims))  # fmt: skip


def export() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for survey in SURVEYS:
        _export(survey)


# ---- the proof -----------------------------------------------------------------------------------------------------------


class Cells:
    """Enclosures of volume and time on cells of the redshift axis, for a flat universe with matter and a constant."""

    def __init__(self, edges: list[float]) -> None:
        from uncertis.numerics.verified.interval import Interval

        self.Interval = Interval
        nodes = set(edges) | {0.0}
        z = FIRST
        while z < max(edges):
            nodes.add(z)
            z *= 1.0 + STEP
        self.nodes = sorted(nodes)
        one, matter = Interval(1.0), Interval.parse(OMEGA_M)
        z = [Interval(v) for v in self.nodes]
        slow = [one / (matter * (one + v) * (one + v).square() + (one - matter)) ** 0.5 for v in z]  # 1 / E, falls
        self.volume_rate, self.volume, self.time = [], [], []
        distance = Interval(0.0)
        for k in range(len(z) - 1):
            width = z[k + 1] - z[k]
            farther = distance + width * slow[k + 1].hull(slow[k])
            rate = (distance.square() * slow[k + 1]).hull(farther.square() * slow[k])
            self.volume_rate.append(rate)
            self.volume.append(rate * width)
            self.time.append((slow[k + 1] / (one + z[k + 1])).hull(slow[k] / (one + z[k])))
            distance = farther
        self.width = [z[k + 1] - z[k] for k in range(len(z) - 1)]
        megaparsec, seconds = (Interval.parse(v).inflate(1e-15) for v in HUBBLE_TIME_YEARS)
        self.years = megaparsec / seconds * (one - Interval.parse(RETURNED))

    def between(self, a: float, b: float) -> range:
        i, j = bisect_left(self.nodes, a), bisect_left(self.nodes, b)
        if self.nodes[i] != a or self.nodes[j] != b:
            raise ValueError("an edge is not a node of the cells")
        return range(i, j)

    def shares(self, a: float, b: float) -> tuple[object, list]:
        """Volume of a range of redshift, and for each of its cells the part of the volume that lies below."""
        inside = self.between(a, b)
        total = self.Interval(0.0)
        for k in inside:
            total = total + self.volume[k]
        part, out = self.Interval(0.0), []
        for k in inside:
            more = part + self.volume[k]
            out.append((part / total).hull(more / total))
            part = more
        return total, out


def _numbers(rows: list[list[str]]) -> list[list[float]]:
    return [[float.fromhex(v) for v in row] for row in rows]


def proved_bound(content: dict, claim: dict, cells: Cells):
    """The enclosure of 2 u . y - |u|^2, after S(z) <= 0 has been proved for every z >= 0."""
    interval = cells.Interval
    rates, masses = _numbers(content["rates"]), _numbers(content["masses"])
    u = [float.fromhex(v) for v in claim["multipliers"]]
    if len(u) != len(rates) + len(masses):
        raise ValueError("one multiplier is needed for every measurement")
    of_rates, of_masses = u[: len(rates)], u[len(rates) :]
    count = len(cells.nodes) - 1
    zero = interval(0.0)
    share = interval(claim["share of the stars that are seen, at least"])
    first = [zero] * count  # sum of u_i / sigma_i / volume_i over the rates that see the cell
    for (a, b, _, sigma), v in zip(rates, of_rates, strict=True):
        total, _ = cells.shares(a, b)
        weight = interval(v) / interval(sigma) / total
        for k in cells.between(a, b):
            first[k] = first[k] + weight
    second = [zero] * count  # sum of u_j / sigma_j G_j(z) over the masses
    for (a, b, _, sigma), v in zip(masses, of_masses, strict=True):
        _, part = cells.shares(a, b)
        weight = interval(v) / interval(sigma)
        inside = cells.between(a, b)
        for k in range(inside.start, count):
            second[k] = second[k] + (weight * part[k - inside.start] if k < inside.stop else weight)
    for k in range(count):
        s = cells.volume_rate[k] * first[k] + share * cells.years * cells.time[k] * second[k]
        if s.hi > 0.0 or second[k].hi > 0.0:
            raise ValueError(
                f"S <= 0 is not proved between redshifts {cells.nodes[k]:.5f} and {cells.nodes[k + 1]:.5f}"
            )
    # beyond the last node no rate is measured, and all stars of that time are in every mass: the last sum stays the same
    if max(row[1] for row in (*rates, *masses)) >= cells.nodes[-1]:
        raise ValueError("the cells end before the measurements")
    out = zero
    for (_, _, y, sigma), v in zip((*rates, *masses), u, strict=True):
        v = interval(v)
        out = out + interval(2.0) * v * interval(y) / interval(sigma) - v.square()
    return out


def explicit_chi_square(content: dict, cells: Cells):
    """The enclosure of the chi-square of the history that is written in the file."""
    interval = cells.Interval
    history = content["explicit history"]
    redshift, rate = ([float.fromhex(v) for v in history[name]] for name in ("redshift", "rate"))
    if min(rate) < 0.0:
        raise ValueError("a history must not be negative")
    height = [interval(0.0)] * (len(cells.nodes) - 1)
    for a, b, h in zip(redshift[:-1], redshift[1:], rate, strict=True):
        for k in cells.between(a, b):
            height[k] = interval(h)
    out = interval(0.0)
    for a, b, y, sigma in _numbers(content["rates"]):
        total, _ = cells.shares(a, b)
        formed = interval(0.0)
        for k in cells.between(a, b):
            formed = formed + height[k] * cells.volume[k]
        out = out + ((interval(y) - formed / total) / interval(sigma)).square()
    seen = interval(history["share of the stars that are seen"]) * cells.years
    for a, b, y, sigma in _numbers(content["masses"]):
        _, part = cells.shares(a, b)
        inside = cells.between(a, b)
        stars = interval(0.0)
        for k in range(inside.start, len(height)):
            grown = height[k] * cells.width[k] * cells.time[k]
            stars = stars + (grown * part[k - inside.start] if k < inside.stop else grown)
        out = out + ((interval(y) - seen * stars) / interval(sigma)).square()
    return out


def cells_of(content: dict) -> Cells:
    edges = {v for row in _numbers(content["rates"] + content["masses"]) for v in row[:2]}
    return Cells(sorted(edges | {float.fromhex(v) for v in content["explicit history"]["redshift"]}))


def check() -> None:
    for survey in SURVEYS:
        content = json.loads(path_of(survey).read_text(encoding="utf-8"))
        cells = cells_of(content)
        reached = explicit_chi_square(content, cells)
        history = content["explicit history"]
        good = reached.hi <= history["claimed chi-square"]
        print(
            f"{survey}: a history with a share of {history['share of the stars that are seen']:.3f} has chi2 <= {reached.hi:.3f}"
        )
        for claim in content["claims"]:
            bound = proved_bound(content, claim, cells)
            good = good and bound.lo >= claim["claimed lower bound"]
            print(f"   {'PROVED' if good else 'NOT PROVED'}: if at least {claim['share of the stars that are seen, at least']:.2f} "
                  f"of the formed mass is seen, chi2 >= {bound.lo:.3f} for every history: a rise of {bound.lo - reached.hi:.2f}")  # fmt: skip
        if not good:
            raise SystemExit(1)


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
