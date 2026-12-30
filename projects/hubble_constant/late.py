"""The late universe: the smallest chi-square of DESI DR2 and Pantheon+ after an early universe given by three numbers.

``LateUniverse(name, calibrated)(q)`` is a function of q = (ln D_M(1090) / Mpc, omega_bc, r_d / Mpc). For the two models
with a formula it is a least-squares fit; for the two classes it is a convex problem over every expansion history, with
a lower bound that proves the minimum.

With ``own_lensing`` there is a fourth number, the strength of the lensing that the spectra need, relative to a
cosmological constant after the same early universe. The history then has to bend the light that much (``lensing.py``). The
strength is not a linear function of the history, so it is made linear at the best one until that does not move. It is
nearly a convex function of the Hubble distances: a step never makes the lenses weaker than its linear model says.

The derivative of a minimum over histories is that of the Lagrange function at the best history, so it costs no second
minimization. It is continuous, but the second derivative jumps where a condition of the class begins to act. That is
why the curvature for a step of the joint fit comes from derivatives close by and not from a wide parabola.
"""

from __future__ import annotations

import sys

import numpy as np
from common import acoustic_oscillations, supernovae
from lensing import GRID, bulges, strength
from scipy.optimize import brentq, least_squares

from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.limits import DistanceFit, EarlyNumbers, EmptyRegionError, minimize_convex, ramp_history
from kozmos.limits.distance_limits import _radiation

REDSHIFT = 1090.0
LATE = {
    "LCDM": None,
    "w0wa": None,
    "every |w| <= 1": {"lowest_w": -1.0, "highest_w": 1.0},
    "every -3 < w < 1": {"lowest_w": -3.0, "highest_w": 1.0},
}
STEP = np.array([2e-4, 3e-4, 0.15, 0.02])  # natural size of a change of q, about a fifth of its error from Planck
# nodes beyond the data, where a dark energy still weakens the lenses and shortens the distance to last scattering
BEYOND = (2.7, 3.2, 3.9, 4.8, 6.0, 8.0, 11.0, 16.0, 25.0, 45.0, 100.0, 250.0, 600.0, 1000.0)
ACCURACY = 0.005  # of ln of the strength of the lensing


def _root(matrix: np.ndarray) -> np.ndarray:
    value, vector = np.linalg.eigh(matrix)
    good = value > 1e-10 * value[-1]
    return (vector[:, good] * np.sqrt(value[good])).T


class LateUniverse:
    """Smallest chi-square of one model or class as a function of the early numbers."""

    def __init__(
        self, name: str, calibrated: bool, *, own_lensing: bool = False, bao: bool = True, sn: bool = True
    ) -> None:
        self.name, self.options, self.own_lensing = name, LATE[name], own_lensing
        self.step = STEP if own_lensing else STEP[:3]
        self.fit = DistanceFit(
            bao=acoustic_oscillations() if bao else None,
            supernovae=supernovae(calibrated) if sn else None,
            early=EarlyNumbers(147.1, 0.1424, 13870.0, REDSHIFT),
            extra_redshift=BEYOND if own_lensing and self.options else (),
            **(self.options or {}),
        )
        self.light = _radiation(self.fit.masses_ev)[0](np.expm1(GRID))
        self.bao_root = _root(np.linalg.inv(self.fit.bao.covariance)) if bao else None
        self.sn_root = _root(self.fit.supernovae.precision) if sn else None
        self.guess = (-0.85, -0.5)
        self.baryons = 0.0224  # shape of the lenses; the ratio to a cosmological constant hardly depends on it
        self.last: dict = {}
        self.before = None  # setting and point of the last history that bends the light, a start for the next one

    def _at(self, q) -> DistanceFit:
        return self.fit.changed(early=EarlyNumbers(float(q[2]), float(q[1]), float(np.exp(q[0])), REDSHIFT))

    def __call__(self, q) -> float:
        if self.own_lensing and q[3] <= 0.0:
            return float("inf")  # no history makes lenses that weak
        if self.options is None:
            return self._model(self._at(q), q)
        return self._lensed(q)[0] if self.own_lensing else self._class(self._at(q))

    def slope(self, q) -> np.ndarray:
        """Derivatives of the smallest chi-square with respect to q; not a number where no history exists."""
        q = np.asarray(q, dtype=float)
        if self.options is None:
            return np.array([(self(q + d) - self(q - d)) / (2.0 * d.sum()) for d in 0.1 * np.diag(self.step)])
        if self.own_lensing:
            return self._lensed_slope(q)
        fit = self._at(q)
        setting = fit.setting()
        try:
            best = minimize_convex(fit.objective(setting), setting.region, fit._start(setting, None), gap=1e-7)
        except EmptyRegionError:
            return np.full(3, np.nan)

        def lagrangian(p) -> float:
            other = self._at(p)
            there = other.setting()
            held = there.region.values(best.point)
            if held is None:
                return float("nan")
            return other.objective(there)(best.point, False)[0] - float(best.multipliers @ held)

        return np.array([(lagrangian(q + d) - lagrangian(q - d)) / (2.0 * d.sum()) for d in 1e-3 * np.diag(self.step)])

    def best(self, q):
        """Setting and point of the best history of a class."""
        if self.own_lensing:
            point = self._lensed(q)[1]
            return self._at(q).setting(), point
        fit = self._at(q)
        return fit.setting(), np.asarray(fit.best(gap=1e-6).point)

    def parts(self, q) -> dict:
        """chi-square of the oscillations, of the supernovae and of the strength of the lensing in the best history."""
        total, fit = self(q), self._at(q)
        setting = fit.setting()
        if self.options is not None:
            point = self._lensed(q)[1] if self.own_lensing else self.best(q)[1]
        else:
            h, w0, wa = self.last["hubble_constant"] / 100.0, self.last["w0"], self.last["wa"]
            today = h * h - float(setting.region.known_density(0.0)) / setting.unit
            point = fit.point_of(
                setting, lambda t: today * (1.0 + t) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * t / (1.0 + t))
            )
        expected = fit.predicted(setting, point)
        out = {"oscillations": 0.0, "supernovae": 0.0}
        if self.bao_root is not None:
            out["oscillations"] = float(np.sum((self.bao_root @ (expected.bao - fit.data.bao)) ** 2))
        if self.sn_root is not None:
            out["supernovae"] = float(np.sum((self.sn_root @ (expected.supernovae - fit.data.supernovae)) ** 2))
        out["strength of the lenses"] = total - out["oscillations"] - out["supernovae"]
        return out

    def dark_energy(self, q, z) -> tuple[np.ndarray, np.ndarray]:
        """Density of the dark energy over that of today, and its share of all energy, in the best history of a class."""
        setting, point = self.best(q)
        history = ramp_history(setting.region, point)
        dark = history.dark_density(np.asarray(z, dtype=float))
        return dark / history.dark_density(0.0), dark * history.hubble_distance(np.asarray(z, dtype=float)) ** 2

    # ---- histories that have to bend the light ---------------------------------------------------------------------

    def known(self, q) -> np.ndarray:
        """All densities but that of the dark energy at the redshifts of ``GRID``, in units of (100 km/s/Mpc)^2."""
        return float(q[1]) * np.exp(3.0 * GRID) + self.light

    def _constant(self, q, known: np.ndarray) -> float:
        """ln of the cosmological constant for the distance to last scattering, in units of (100 km/s/Mpc)^2."""
        target = float(np.exp(q[0])) * 100.0 / SPEED_OF_LIGHT_KM_S
        weight = np.exp(GRID) * (GRID[1] - GRID[0]) / 3.0 * np.where(np.arange(GRID.size) % 2 == 1, 4.0, 2.0)
        weight[[0, -1]] *= 0.5

        def off(ln_dark: float) -> float:
            return float(np.sum(weight * (known + np.exp(ln_dark)) ** -0.5)) - target

        return float(brentq(off, -8.0, 2.0, xtol=1e-13))

    def _excess(self, q, setting, point, derivatives: bool) -> tuple[float, np.ndarray | None]:
        """ln of the strength of a history over the one that the spectra need.

        With derivatives also its slope in the coordinates of the point: the Hubble distances at the nodes and the comoving
        distances between them.
        """
        region = setting.region
        known, nodes = self.known(q), np.log1p(region.redshift)
        d, segments = region.hubble_distances(point), np.diff(region.comoving_distances(point))
        dark = (d**-2 - region.known) / setting.unit
        rows, distances = np.maximum(dark, 1e-12)[None], segments[None]
        shift = 1e-4 * d**-2 / setting.unit
        if derivatives:
            n = segments.size
            rows = np.vstack([rows, rows + np.diag(shift), np.repeat(rows, n, axis=0)])
            distances = np.vstack([np.repeat(distances, d.size + 1, axis=0), segments * (1.0 + 1e-5 * np.eye(n))])
        base = float(strength(np.array([0.0]), np.array([[self._constant(q, known)]]), known, q[1], self.baryons)[0])
        rows = np.log(rows)
        bulge = bulges(nodes, rows, known, distances, setting.unit**-0.5)
        found = strength(nodes, rows, known, q[1], self.baryons, bulge)
        value = float(found[0]) - base - float(np.log(q[3]))
        if not derivatives:
            return value, None
        change = found[1:] - found[0]
        return value, np.concatenate(
            [change[: d.size] / shift * (-2.0 * d**-3 / setting.unit), change[d.size :] / (1e-5 * segments)]
        )

    @staticmethod
    def _same_history(setting, point: np.ndarray, other) -> np.ndarray:
        """The point with the same density of dark energy for other densities of matter and another sound horizon."""
        old, new = setting.region, other.region
        d, s = old.hubble_distances(point), np.diff(old.comoving_distances(point))
        there = (new.known + (d**-2 - old.known) * other.unit / setting.unit) ** -0.5
        ratio = there / d
        segments = s * 0.5 * (ratio[1:] + ratio[:-1])
        far = float(point[-1] - np.sum(s)) * float(ratio[-1])
        return np.concatenate([there, segments, [float(np.sum(segments)) + far]])

    def _lensed(self, q, gap: float = 1e-6):
        """Smallest chi-square of a class whose histories have to bend the light as the spectra need."""
        fit = self._at(q)
        setting = fit.setting()
        region, plain, n = setting.region, fit.objective(setting), 2 * setting.region.n + 1  # all but the last distance

        def exact(x: np.ndarray) -> float:
            inside = region.values(x)
            if inside is None or inside.min() < 0.0:
                return float("inf")
            return plain(x, False)[0] + (self._excess(q, setting, x, False)[0] / ACCURACY) ** 2

        try:
            start = fit._start(setting, None)
            point = None if self.before is None else self._same_history(*self.before, setting)
            if point is None or not np.isfinite(exact(point)):
                point = minimize_convex(plain, region, start, gap=1e-4).point

            def solved(here: np.ndarray):
                """The best history if the strength of the lensing were linear around ``here``."""
                value, slope = self._excess(q, setting, here, True)

                def bent(x, derivatives):
                    chi2, gradient, hessian = plain(x, derivatives)
                    rest = (value + float(slope @ (x[:n] - here[:n]))) / ACCURACY
                    if derivatives:
                        gradient, hessian = gradient.copy(), hessian.copy()
                        gradient[:n] += 2.0 * rest / ACCURACY * slope
                        hessian[:n, :n] += 2.0 / ACCURACY**2 * np.outer(slope, slope)
                    return chi2 + rest**2, gradient, hessian

                return minimize_convex(bent, region, start, gap=gap)

            here, total, waited = point, exact(point), 0
            for _ in range(60):  # a step may lead uphill; the best point is kept
                step = np.asarray(solved(here).point) - here
                near, far = exact(here + step), exact(here + 2.0 * step)
                here = here + (2.0 if far < near else 1.0) * step
                new, waited = min(near, far), waited + 1
                if new < total - 1e-4:
                    waited = 0
                if new < total:
                    total, point = new, here
                if waited == 2:
                    break
            found = solved(point)  # for the multipliers
            if exact(np.asarray(found.point)) < total + 1e-3:
                point = np.asarray(found.point)
                total = exact(point)
        except EmptyRegionError:
            return float("inf"), None, None
        self.before = (setting, point)
        self.last = {
            "hubble_constant": fit.expansion_rate_at(0.0)(setting, point)[0],
            "missing strength of the lensing": self._excess(q, setting, point, False)[0],
        }
        return total, point, found.multipliers

    def _lensed_slope(self, q) -> np.ndarray:
        _, best, multipliers = self._lensed(q, 1e-7)
        if best is None:
            return np.full(4, np.nan)
        here = self.before[0]

        def lagrangian(p) -> float:
            # any point close to the best one gives the same derivative, because the Lagrange function is flat there;
            # that of the same dark energy exists for all densities
            other = self._at(p)
            there = other.setting()
            point = self._same_history(here, best, there)
            held = there.region.values(point)
            if held is None:
                return float("nan")
            value = self._excess(p, there, point, False)[0]
            return other.objective(there)(point, False)[0] - float(multipliers @ held) + (value / ACCURACY) ** 2

        # where hardly any dark energy is left its density is the small difference of two large numbers, so three
        # distances are used and the middle value counts
        found = [
            [(lagrangian(q + d) - lagrangian(q - d)) / (2.0 * d.sum()) for d in size * np.diag(self.step)]
            for size in (1e-3, 3e-3, 1e-2)
        ]
        return np.median(found, axis=0)

    def _class(self, fit: DistanceFit) -> float:
        try:
            best = fit.best(gap=1e-6)
        except EmptyRegionError:
            return float("inf")
        self.last = {
            "lower_bound": best.lower_bound,
            "hubble_constant": fit.expansion_rate_at(0.0)(fit.setting(), best.point)[0],
        }
        return best.chi2

    def _model(self, fit: DistanceFit, q) -> float:
        setting = fit.setting()
        known = setting.region.known_density
        x = np.linspace(0.0, np.log1p(REDSHIFT), 4001)
        z = np.expm1(x)
        before = np.asarray(known(z)) / setting.unit
        target = fit.early.distance_mpc / (SPEED_OF_LIGHT_KM_S / 100.0)
        densities = self.known(q)

        def history(w0: float, wa: float):
            grow = (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))

            def off(h: float) -> float:
                total = before + (h * h - before[0]) * grow
                return float(np.trapezoid((1.0 + z) / np.sqrt(np.maximum(total, 1e-9)), x)) - target

            h = brentq(off, before[0] ** 0.5 + 1e-3, 3.0, xtol=1e-10)
            today = h * h - before[0]
            return h, lambda t: today * (1.0 + t) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * t / (1.0 + t))

        def residuals(w) -> np.ndarray:
            self.h, dark = history(*w)
            expected = fit.predicted(setting, fit.point_of(setting, dark))
            parts = []
            if self.bao_root is not None:
                parts.append(self.bao_root @ (expected.bao - fit.data.bao))
            if self.sn_root is not None:
                parts.append(self.sn_root @ (expected.supernovae - fit.data.supernovae))
            if self.own_lensing:
                need = -float(np.log(q[3]))
                if tuple(w) != (-1.0, 0.0):
                    both = np.stack([np.full(GRID.size, self._constant(q, densities)), np.log(dark(np.expm1(GRID)))])
                    base, here = strength(GRID, both, densities, q[1], self.baryons)
                    need += here - base
                parts.append(np.array([need / ACCURACY]))
            return np.concatenate(parts)

        try:
            if self.name == "LCDM":
                rest = residuals((-1.0, 0.0))
                w = (-1.0, 0.0)
            else:
                found = least_squares(
                    residuals, self.guess, bounds=([-3.0, -6.0], [1.0, 3.0]), x_scale=[0.1, 0.5], xtol=1e-9, ftol=1e-11
                )
                self.guess = w = tuple(float(v) for v in found.x)
                rest = residuals(w)
        except ValueError:
            return float("inf")
        self.last = {"hubble_constant": 100.0 * self.h, "w0": w[0], "wa": w[1]}
        return float(rest @ rest)

    def quadratic(self, slopes) -> tuple[np.ndarray, np.ndarray]:
        """Gradient and second derivatives from ``slope`` at q and at q + step_i e_i; no negative curvature."""
        step = self.step
        first, *moved = (np.asarray(v, dtype=float) for v in slopes)
        rows = np.array([(v - first) / h for v, h in zip(moved, step, strict=True)]) * step * step[:, None]
        value, vector = np.linalg.eigh(0.5 * (rows + rows.T))
        hessian = (vector * np.maximum(value, 1e-9)) @ vector.T
        return first, hessian / np.outer(step, step)


if __name__ == "__main__":
    start = np.array([np.log(13870.0), 0.1424, 147.1])
    small = np.array([np.log(13870.0 * 138.0 / 147.1), 0.1424 * (147.1 / 138.0) ** 2, 138.0])
    for name in LATE:
        for calibrated in (False, True):
            late = LateUniverse(name, calibrated)
            values = f"r_d = 147.1: {late(start):8.3f}   r_d = 138: {late(small):8.3f}"
            print(f"{name:18s} ladder {calibrated!s:5s}  {values}")
            direct = [(late(start + 0.1 * d) - late(start - 0.1 * d)) / (0.2 * d.sum()) for d in np.diag(late.step)]
            print(
                "   slope times step", np.round(late.slope(start) * late.step, 4), "or", np.round(direct * late.step, 4)
            )
    sys.exit()
