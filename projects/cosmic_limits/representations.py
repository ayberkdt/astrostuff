"""How many parameters does a form of w(z) need before it stops deciding the answer?

The best dark energy with -1 <= w <= 1 is searched with four families of functions of ln(1 + z), all of them inside the
class, with more and more parameters:

    steps         w constant in N intervals
    lines         straight lines between N points
    cubic         cubic B-splines with N coefficients, all between -1 and 1 (which keeps w between -1 and 1)
    Chebyshev     polynomials of degree N - 1, with the limits imposed at 80 redshifts

Each of them can only give a chi-square above the minimum over *all* functions, which ``DistanceFit.best`` certifies.
The distance to it is the part of the answer that comes from the form and not from the data. It is also a check of the
certified number by an ordinary least-squares search that knows nothing of its convexity.

Usage (about five minutes): python projects/cosmic_limits/representations.py
"""

from __future__ import annotations

import numpy as np
from common import CURRENT, ModelFit, distance_fit, write
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, minimize

NUMBERS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
LAST = np.log(3.33)  # ln(1 + z) of the last tracer; behind it w keeps its last value


def spline(count: int, degree: int):
    """Basis of B-splines on [0, LAST]: functions of ln(1 + z) that return the values and the integrals."""
    degree = min(degree, count - 1)
    inner = np.linspace(0.0, LAST, count - degree + 1)
    knots = np.concatenate([np.zeros(degree), inner, np.full(degree, LAST)])
    basis = BSpline(knots, np.eye(count), degree)
    whole = basis.antiderivative()

    def integral(x):
        inside = np.clip(x, 0.0, LAST)
        beyond = np.maximum(x - LAST, 0.0)
        end = np.zeros(count)
        end[-1] = 1.0
        return whole(inside) - whole(0.0) + np.multiply.outer(beyond, end)

    return integral


def chebyshev(count: int):
    """Chebyshev polynomials of 2 x / LAST - 1 and their integrals."""
    shape = np.polynomial.chebyshev

    def integral(x):
        inside = np.clip(x, 0.0, LAST)
        beyond = np.maximum(x - LAST, 0.0)
        t = 2.0 * inside / LAST - 1.0
        out = []
        for k in range(count):
            whole = shape.chebint(np.eye(count)[k])
            out.append((shape.chebval(t, whole) - shape.chebval(-1.0, whole)) * LAST / 2.0 + beyond)
        return np.stack(out, axis=-1)

    return integral


class Family:
    """Fit of one family to the data of one sample."""

    def __init__(self, name: str) -> None:
        self.fit = distance_fit(name)
        self.model = ModelFit(self.fit)

    def residuals(self, p, integral) -> np.ndarray:
        fit, model = self.fit, self.model
        setting = fit.setting(p[:2])
        today = p[2] ** 2 - float(setting.region.known[0]) / setting.unit

        def dark(z):
            x = np.log1p(z)
            return today * np.exp(3.0 * (x + integral(x) @ p[3:]))

        expected = fit.predicted(setting, fit.point_of(setting, dark), p[:2])
        parts = [model.bao_root @ (expected.bao - fit.data.bao), model.cmb_root @ (expected.cmb - fit.data.cmb)]
        if model.sn_root is not None:
            parts.append(model.sn_root @ (expected.supernovae - fit.data.supernovae))
        return np.concatenate(parts)

    def bounded(self, integral, starts) -> tuple[float, np.ndarray]:
        """Least squares with all coefficients between -1 and 1."""
        count = len(starts[0]) - 3
        low, high = np.r_[-8.0, -8.0, 0.45, np.full(count, -1.0)], np.r_[8.0, 8.0, 0.95, np.full(count, 1.0)]
        best = (np.inf, starts[0])
        for start in starts:
            start = np.clip(start, low + 1e-6, high - 1e-6)
            found = least_squares(
                self.residuals, start, args=(integral,), bounds=(low, high), x_scale=np.r_[1.0, 1.0, 0.01, np.full(count, 0.1)],
                xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=400,
            )  # fmt: skip
            if 2.0 * found.cost < best[0]:
                best = (2.0 * float(found.cost), found.x)
        return best

    def polynomial(self, count: int, start) -> tuple[float, np.ndarray]:
        """The same for polynomials, with the limits at 80 redshifts."""
        integral = chebyshev(count)
        t = np.linspace(-1.0, 1.0, 80)
        values = np.polynomial.chebyshev.chebvander(t, count - 1)
        zero = np.zeros((80, 3))
        rows = np.vstack([np.hstack([zero, values]), np.hstack([zero, -values])])

        def function(p):
            r = self.residuals(p, integral)
            return float(r @ r)

        found = minimize(
            function, start, method="SLSQP", bounds=[(-8, 8), (-8, 8), (0.45, 0.95), *[(-4.0, 4.0)] * count],
            constraints={"type": "ineq", "fun": lambda p: rows @ p + 1.0, "jac": lambda p: rows},
            options={"maxiter": 500, "ftol": 1e-10},
        )  # fmt: skip
        inside = float(np.min(rows @ found.x + 1.0)) > -1e-6
        return (float(found.fun) if inside else np.inf), found.x


def main() -> None:
    out: dict = {"number of parameters of w": list(NUMBERS), "samples": {}}
    for name in CURRENT:
        family = Family(name)
        lcdm, p0 = family.model.best(0)
        exact = family.fit.best().chi2
        entry: dict = {"every function": exact - lcdm, "w0wa": family.model.best(2)[0] - lcdm}
        for label, degree in (("steps", 0), ("lines", 1), ("cubic", 3)):
            values, last = [], None
            for count in NUMBERS:
                integral = spline(count, degree)
                centers = (np.arange(count) + 0.5) / count * LAST
                starts = [np.r_[p0, np.full(count, -0.97)], np.r_[p0, np.linspace(-0.6, -0.99, count)]]
                if last is not None:
                    old, q = last
                    starts.append(np.r_[q[:3], np.interp(centers, (np.arange(old) + 0.5) / old * LAST, q[3:])])
                value, q = family.bounded(integral, starts)
                last = (count, q)
                values.append(value - lcdm)
            entry[label] = values
            print(name, label, np.round(values, 3), "every function", round(exact - lcdm, 3), flush=True)
        values, q = [], np.r_[p0, -0.97]
        for count in NUMBERS[:7]:
            start = np.r_[q, np.zeros(count - (q.size - 3))]
            value, found = family.polynomial(count, start)
            if np.isfinite(value) and (not values or value <= values[-1] + lcdm + 1e-6):
                q = found
            values.append(value - lcdm if np.isfinite(value) else None)
        entry["Chebyshev"] = values
        print(name, "Chebyshev", values, flush=True)
        out["samples"][name] = entry
    write("representations", out)


if __name__ == "__main__":
    main()
