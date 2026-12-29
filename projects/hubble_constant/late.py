"""The late universe: the smallest chi-square of DESI DR2 and Pantheon+ after an early universe given by three numbers.

``LateUniverse(name, calibrated)(q)`` is a function of q = (ln D_M(1090) / Mpc, omega_bc, r_d / Mpc). For the two models
with a formula it is a least-squares fit; for the two classes it is a convex problem over every expansion history, with
a lower bound that proves the minimum.
"""

from __future__ import annotations

import sys

import numpy as np
from common import acoustic_oscillations, supernovae
from scipy.optimize import brentq, least_squares

from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.limits import DistanceFit, EarlyNumbers, EmptyRegionError

REDSHIFT = 1090.0
LATE = {
    "LCDM": None,
    "w0wa": None,
    "every |w| <= 1": {"lowest_w": -1.0, "highest_w": 1.0},
    "every -3 < w < 1": {"lowest_w": -3.0, "highest_w": 1.0},
}
STEP = np.array([4e-4, 6e-4, 0.3])  # of q, for derivatives


def _root(matrix: np.ndarray) -> np.ndarray:
    value, vector = np.linalg.eigh(matrix)
    good = value > 1e-10 * value[-1]
    return (vector[:, good] * np.sqrt(value[good])).T


class LateUniverse:
    """Smallest chi-square of one model or class as a function of the early numbers."""

    def __init__(self, name: str, calibrated: bool, *, bao: bool = True, sn: bool = True) -> None:
        self.name, self.options = name, LATE[name]
        self.fit = DistanceFit(
            bao=acoustic_oscillations() if bao else None,
            supernovae=supernovae(calibrated) if sn else None,
            early=EarlyNumbers(147.1, 0.1424, 13870.0, REDSHIFT),
            **(self.options or {}),
        )
        self.bao_root = _root(np.linalg.inv(self.fit.bao.covariance)) if bao else None
        self.sn_root = _root(self.fit.supernovae.precision) if sn else None
        self.guess = (-0.85, -0.5)
        self.last: dict = {}

    def __call__(self, q) -> float:
        fit = self.fit.changed(early=EarlyNumbers(float(q[2]), float(q[1]), float(np.exp(q[0])), REDSHIFT))
        return self._model(fit) if self.options is None else self._class(fit)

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

    def _model(self, fit: DistanceFit) -> float:
        setting = fit.setting()
        known = setting.region.known_density
        x = np.linspace(0.0, np.log1p(REDSHIFT), 4001)
        z = np.expm1(x)
        before = np.asarray(known(z)) / setting.unit
        target = fit.early.distance_mpc / (SPEED_OF_LIGHT_KM_S / 100.0)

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

    def points(self, q) -> list[np.ndarray]:
        """Where the function is needed for ``quadratic``."""
        q = np.asarray(q, dtype=float)
        out = [q]
        for i in range(3):
            out += [q + STEP * np.eye(3)[i], q - STEP * np.eye(3)[i]]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            out.append(q + STEP * (np.eye(3)[i] + np.eye(3)[j]))
        return out

    @staticmethod
    def quadratic(values) -> tuple[float, np.ndarray, np.ndarray]:
        """Value, gradient and second derivatives from the values at ``points``; negative curvature is set to zero."""
        v = np.asarray(values, dtype=float)
        up, down = v[1:7:2], v[2:7:2]
        gradient = 0.5 * (up - down)
        hessian = np.diag(up + down - 2.0 * v[0])
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            mixed = v[7 + k] - up[i] - up[j] + v[0]
            hessian[i, j] = hessian[j, i] = mixed
        value, vector = np.linalg.eigh(hessian)
        hessian = (vector * np.maximum(value, 1e-9)) @ vector.T
        return float(v[0]), gradient / STEP, hessian / np.outer(STEP, STEP)


if __name__ == "__main__":
    start = np.array([np.log(13870.0), 0.1424, 147.1])
    small = np.array([np.log(13870.0 * 138.0 / 147.1), 0.1424 * (147.1 / 138.0) ** 2, 138.0])
    for name in LATE:
        for calibrated in (False, True):
            late = LateUniverse(name, calibrated)
            print(
                f"{name:18s} ladder {calibrated!s:5s}  r_d = 147.1: {late(start):8.3f}   r_d = 138: {late(small):8.3f}"
            )
    sys.exit()
