"""The linear part of the problem: which combinations of w(z) do the data measure, and how many?

Around a reference universe the data are a linear map of a small change of w. With x = ln(1 + z) and f = ln X, where X is
the density of the dark energy,

    df(x) = a + 3 int_0^x dw dx',   d(1/H) = -(1/H)^3 X df / 2,   dD_M = int d(1/H) dz,

and every observable is a weighted sum of D_H and D_M. These are the Frechet derivatives; they are written down here
and compared with finite differences of the complete calculation. The singular values depend on the way in which the
size of a function is measured. Here it is int dw^2 dx for 0 < z < 2.33; the present density (the constant a), the
baryon and matter densities and the magnitude of the supernovae are nuisance parameters. In the density itself the
question has no answer that is independent of the grid: a measurement of D_H is the value of X at one point, which is
not a bounded functional in the mean square.

This is the principal component analysis of [Huterer2003]; nothing about it is new. It is here because it answers three
questions about the data: how many numbers are measured, whether the samples of supernovae measure the same ones, and
which of them carry the preference for an evolving dark energy.

Usage (seconds): python projects/cosmic_limits/spectrum.py
"""

from __future__ import annotations

import numpy as np
from common import CURRENT, ModelFit, distance_fit, model_point, write
from scipy.linalg import subspace_angles

LAST = float(np.log(3.33))
SIZES = (50, 100, 200, 400, 800)


class Linear:
    """Whitened derivatives of the data at the best LCDM universe of a sample."""

    def __init__(self, name: str) -> None:
        self.fit = distance_fit(name)
        self.model = ModelFit(self.fit)
        self.p = self.model.best(0)[1]
        self.setting, self.point = model_point(self.fit, self.p)
        region = self.setting.region
        self.z = region.redshift
        self.known = region.known_density
        self.dark = self.setting.unit * (self.p[2] ** 2) - float(region.known[0])
        self.d = region.hubble_distances(self.point)
        self.r = region.comoving_distances(self.point)
        self.far = float(self.point[-1])
        self.root_cmb = self.model.cmb_root

    def white(self, d: np.ndarray, r: np.ndarray, far: float) -> np.ndarray:
        """Whitened change of all data for changes of D_H, D_M at the nodes and of the distance to last scattering."""
        fit = self.fit
        _, by_d, by_r = fit._bao_model(self.d, self.r, True)
        parts = [self.model.bao_root @ (d @ by_d + r @ by_r)]
        if fit.supernovae is not None:
            at = fit._sn_at
            parts.append(self.model.sn_root @ (5.0 / np.log(10.0) * r[at] / self.r[at]))
        parts.append(self.root_cmb @ np.array([-self.setting.horizon_ratio / self.far**2 * far, 0.0, 0.0]))
        return np.concatenate(parts)

    def response(self, low: float, high: float | None) -> np.ndarray:
        """Whitened change of the data for dw = 1 between two values of ln(1 + z), or for df = 1 (``high`` None)."""

        def change(z):
            x = np.log1p(z)
            f = np.ones_like(x) if high is None else 3.0 * np.clip(x - low, 0.0, high - low)
            return -0.5 * (self.known(z) + self.dark) ** -1.5 * self.dark * f

        edges = np.unique(np.concatenate([self.z, [] if high is None else np.expm1([low, high])]))
        edges = edges[edges <= self.z[-1] + 1e-12]
        x, w = np.polynomial.legendre.leggauss(10)
        t = edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (x + 1.0)
        pieces = np.sum(np.diff(edges)[:, None] * 0.5 * w * change(t), axis=1)
        path = np.concatenate([[0.0], np.cumsum(pieces)])
        r = path[np.searchsorted(edges, self.z - 1e-12)]
        s = np.linspace(np.log1p(self.z[-1]), np.log1p(self.setting.region.last_redshift), 41)
        t = s[:-1, None] + np.diff(s)[:, None] * 0.5 * (x + 1.0)
        tail = float(np.sum(np.diff(s)[:, None] * 0.5 * w * change(np.expm1(t)) * np.exp(t)))
        return self.white(change(self.z), r, path[-1] + tail)

    def nuisance(self) -> np.ndarray:
        """Whitened derivatives with respect to the baryon and matter densities and the present density."""
        columns = [self.response(0.0, None)]
        for i in range(2):
            step = np.zeros(self.p.size)
            step[i] = 1e-3
            up, down = (self.model.residuals(self.p + s * step, self.fit.data) for s in (1.0, -1.0))
            columns.append((up - down) / 2e-3)
        return np.array(columns).T

    def data(self) -> np.ndarray:
        """Whitened difference between the data and the reference."""
        return -self.model.residuals(self.p, self.fit.data)

    def checks(self) -> float:
        """Largest relative error of the derivatives against finite differences of the whole calculation."""
        worst = 0.0
        for low, high in ((0.0, 0.1), (0.2, 0.5), (0.5, 0.9), (0.9, LAST)):
            step = 1e-3

            def residual(size, low=low, high=high):
                def dark(z):
                    x = np.log1p(z)
                    f = 3.0 * size * np.clip(x - low, 0.0, high - low)
                    return self.dark / self.setting.unit * np.exp(f)

                # Gauss points must not straddle the corners of f: name them as nodes
                fit = self.fit.changed(extra_redshift=tuple(np.expm1([low, high])))
                setting = fit.setting(self.p[:2])
                expected = fit.predicted(setting, fit.point_of(setting, dark), self.p[:2])
                parts = [self.model.bao_root @ expected.bao]
                if self.model.sn_root is not None:
                    parts.append(self.model.sn_root @ expected.supernovae)
                parts.append(self.root_cmb @ expected.cmb)
                return np.concatenate(parts)

            numerical = (
                (8.0 * (residual(step) - residual(-step)) - (residual(2 * step) - residual(-2 * step))) / 12.0 / step
            )
            exact = self.response(low, high)
            worst = max(worst, float(np.max(np.abs(numerical - exact)) / np.max(np.abs(exact))))
        return worst


def modes(linear: Linear, size: int, rows: slice | None = None):
    """Singular values and modes of dw for an equal grid of ln(1 + z), with the nuisance parameters projected out."""
    edges = np.linspace(0.0, LAST, size + 1)
    width = LAST / size
    matrix = np.array([linear.response(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]).T / np.sqrt(width)
    q, _ = np.linalg.qr(linear.nuisance())
    left = matrix - q @ (q.T @ matrix)
    u, s, vt = np.linalg.svd(left, full_matrices=False)
    return u, s, vt / np.sqrt(width), 0.5 * (edges[1:] + edges[:-1])


def main() -> None:
    out: dict = {
        "measure": "int dw^2 d ln(1 + z) over 0 < z < 2.33; errors are for a mode whose root mean square over this range is one",
        "samples": {},
    }
    spaces = {}
    for name in CURRENT:
        linear = Linear(name)
        entry: dict = {"largest relative error of the derivatives": linear.checks(), "errors of the modes by grid": {}}
        for size in SIZES:
            u, s, v, x = modes(linear, size)
            entry["errors of the modes by grid"][str(size)] = (1.0 / (s[:8] * np.sqrt(LAST))).tolist()
        errors = 1.0 / (s * np.sqrt(LAST))
        entry["number of modes with an error below 0.1, 0.3 and 1"] = [int(np.sum(errors < e)) for e in (0.1, 0.3, 1.0)]
        # evidence: the part of the difference between the data and LCDM along every mode
        q, _ = np.linalg.qr(linear.nuisance())
        rest = linear.data()
        rest = rest - q @ (q.T @ rest)
        amplitude = u[:, :10].T @ rest
        entry["evidence for every mode, in standard deviations"] = np.abs(amplitude).tolist()
        entry["improvement of chi2 with the first k modes"] = np.cumsum(amplitude**2).tolist()
        entry["improvement of the mode in w (rms one)"] = (amplitude[:5] / s[:5] / np.sqrt(LAST)).tolist()
        entry["ln(1 + z)"], entry["modes"] = x[::4].tolist(), v[:4, ::4].tolist()
        spaces[name] = v[:4].T * np.sqrt(LAST / SIZES[-1])
        out["samples"][name] = entry
        print(
            name, f"derivatives {entry['largest relative error of the derivatives']:.1e}", "errors", np.round(errors[:6], 3),
            "evidence", np.round(amplitude[:6], 2), "cumulative", np.round(np.cumsum(amplitude[:8] ** 2), 2), flush=True,
        )  # fmt: skip
        for size in SIZES:
            print("   ", size, np.round(entry["errors of the modes by grid"][str(size)][:6], 4))
    out["cosines of the principal angles between the first k modes"] = {}
    names = CURRENT[1:]
    for k in (1, 2, 3, 4):
        table = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                table[f"{a}, {b}"] = np.cos(subspace_angles(spaces[a][:, :k], spaces[b][:, :k])).tolist()
        out["cosines of the principal angles between the first k modes"][str(k)] = table
        print(k, {key: np.round(v, 3).tolist() for key, v in table.items()})
    write("spectrum", out)


if __name__ == "__main__":
    main()
