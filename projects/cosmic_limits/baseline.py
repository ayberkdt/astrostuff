"""First benchmark: the published fits of DESI DR2, best points and posterior distributions, with the code of this project.

The published numbers were read as page images of arXiv:2503.14738 on 28 and 29 December 2026: Table V (page 20, means and
68 per cent intervals of the posterior) and Table VI (page 24, chi-square at the best point relative to a cosmological
constant). The priors are those of the source: flat in Omega_m (or omega_b, omega_bc and H0), w0 in [-3, 1], wa in [-3, 2],
w0 + wa < 0. The published numbers with the microwave background are recovered with its prior as printed there, not with
the corrected third entry (see ``common.CMB``); both are reported.

Usage (about four minutes): python projects/cosmic_limits/baseline.py
"""

from __future__ import annotations

import numpy as np
from common import CURRENT, SAMPLES, ModelFit, _root, distance_fit, write

from kozmos.statistics import autocorrelation_time, ensemble_sample

# mean, and half the width of the 68 per cent interval (the mean of the two sides where the source gives two)
PUBLISHED = {
    "Pantheon+": {"omega_m": (0.298, 0.018), "w0": (-0.888, 0.060), "wa": (-0.17, 0.46), "delta_chi2": -4.9},
    "Union3": {"omega_m": (0.328, 0.017), "w0": (-0.70, 0.11), "wa": (-0.99, 0.57), "delta_chi2": -10.1},
    "DES-SN5YR": {"omega_m": (0.319, 0.014), "w0": (-0.781, 0.072), "wa": (-0.72, 0.47), "delta_chi2": -13.6},
    "with the microwave background": {
        "omega_m": (0.353, 0.022),
        "w0": (-0.43, 0.22),
        "wa": (-1.72, 0.64),
        "delta_chi2": -8.0,
    },
}


class WithoutCMB:
    """BAO and supernovae: Omega_m, the scale c / (H0 r_d), w0 and wa."""

    def __init__(self, name: str) -> None:
        self.fit = distance_fit(name, prior=None, highest_w=None)
        self.setting = self.fit.setting()
        self.bao = np.linalg.inv(np.linalg.cholesky(self.fit.bao.covariance))
        self.sn = _root(self.fit.supernovae.precision)

    def residuals(self, p) -> np.ndarray:
        omega_m, scale, w0, wa = p

        def square(z):
            dark = (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))
            return (omega_m * (1.0 + z) ** 3 + (1.0 - omega_m) * dark) / scale**2

        expected = self.fit.predicted(self.setting, self.fit.point_of(self.setting, square))
        data = self.fit.data
        return np.concatenate([self.bao @ (expected.bao - data.bao), self.sn @ (expected.supernovae - data.supernovae)])


def posterior(log_p, start: np.ndarray, rng: np.random.Generator, steps: int = 3000) -> np.ndarray:
    """Independent-enough samples from the ensemble sampler of the library."""
    chain = ensemble_sample(log_p, start, steps, rng)
    tau = float(np.max(autocorrelation_time(chain.samples[steps // 4 :])))
    print(f"   autocorrelation time {tau:.0f} steps of {steps}", flush=True)
    return chain.flatten(discard=steps // 4)


def compare(samples: dict[str, np.ndarray], published: dict) -> dict:
    out = {}
    for name, values in samples.items():
        low, high = np.quantile(values, [0.1587, 0.8413])
        mean, sigma = published[name]
        half = 0.5 * float(high - low)
        out[name] = {
            "mean": float(np.mean(values)),
            "half of the 68 per cent interval": half,
            "published mean": mean,
            "published half interval": sigma,
            "difference in published sigma": (float(np.mean(values)) - mean) / sigma,
            "ratio of the intervals": half / sigma,
        }
        print(f"   {name}: {np.mean(values):+.3f} +- {half:.3f}   published {mean:+.3f} +- {sigma:.3f}", flush=True)
    return out


def main() -> None:
    from scipy.optimize import least_squares

    rng = np.random.default_rng(20261229)
    out: dict = {"posterior": {}, "best points": {}}
    for name in ("Pantheon+", "Union3", "DES-SN5YR"):
        print(name)
        model = WithoutCMB(name)
        lcdm = least_squares(lambda p, m=model: m.residuals([p[0], p[1], -1.0, 0.0]), [0.3, 29.5], x_scale=[0.01, 0.1])
        start = [0.31, 29.5, -0.85, -0.4]
        best = least_squares(model.residuals, start, x_scale=[0.01, 0.1, 0.1, 0.5])

        def log_p(p, m=model):
            if not (0.01 < p[0] < 0.99 and 5.0 < p[1] < 300.0 and -3.0 < p[2] < 1.0 and -3.0 < p[3] < 2.0):
                return -np.inf
            if p[2] + p[3] >= 0.0:
                return -np.inf
            r = m.residuals(p)
            # the source is flat in h r_d, which is proportional to 1 / scale
            return -0.5 * float(r @ r) - 2.0 * np.log(p[1])

        first = np.array([0.31, 29.6, -0.85, -0.5]) + rng.normal(size=(24, 4)) * [0.01, 0.2, 0.04, 0.2]
        chain = posterior(log_p, first, rng)
        difference = 2.0 * (best.cost - lcdm.cost)
        published = PUBLISHED[name]["delta_chi2"]
        print(f"   chi2 of w0wa minus LCDM {difference:.2f}, published {published}")
        out["posterior"][f"BAO and {name}"] = {
            **compare({"omega_m": chain[:, 0], "w0": chain[:, 2], "wa": chain[:, 3]}, PUBLISHED[name]),
            "delta_chi2": difference,
            "published delta_chi2": published,
        }

    neutrinos = 0.000645
    for prior in ("as printed", "corrected"):
        print("with the microwave background, prior", prior)
        fit = distance_fit("none", prior=prior)
        model = ModelFit(fit)

        def log_p(p, model=model, fit=fit):
            if not (0.45 < p[2] < 0.95 and -3.0 < p[3] < 1.0 and -3.0 < p[4] < 2.0 and p[3] + p[4] < 0.0):
                return -np.inf
            if abs(p[0]) > 7.0 or abs(p[1]) > 7.0:
                return -np.inf
            r = model.residuals(p, fit.data)
            return -0.5 * float(r @ r)

        first = np.array([0.2, -0.5, 0.64, -0.45, -1.6]) + rng.normal(size=(30, 5)) * [0.5, 0.5, 0.01, 0.1, 0.3]
        chain = posterior(log_p, first, rng, 4000)
        omega_bc = fit.cmb[0][2] + chain[:, :2] @ np.linalg.cholesky(fit.cmb[1][1:, 1:])[1]
        samples = {"omega_m": (omega_bc + neutrinos) / chain[:, 2] ** 2, "w0": chain[:, 3], "wa": chain[:, 4]}
        out["posterior"][f"BAO and microwave background, {prior}"] = compare(
            samples, PUBLISHED["with the microwave background"]
        )

    print("best points")
    for prior in ("as printed", "corrected"):
        out["best points"][prior] = {}
        for name in SAMPLES:
            fit = distance_fit(name, prior=prior)
            model = ModelFit(fit)
            lcdm, p0 = model.best(0)
            w, p1 = model.best(1)
            w0wa, p2 = model.best(2)
            h = 1e-3 * np.array([1.0, 1.0, 0.1, 1.0, 1.0])
            slope = np.array(
                [
                    (model.residuals(p2 + s, fit.data) - model.residuals(p2 - s, fit.data)) / (2.0 * d)
                    for s, d in zip(np.diag(h), h, strict=True)
                ]
            ).T
            covariance = np.linalg.inv(slope.T @ slope)
            out["best points"][prior][name] = {
                "chi2 of LCDM": lcdm,
                "chi2 that no history can remove": fit.supernovae.chi2_rest if fit.supernovae else 0.0,
                "H0 of LCDM": 100.0 * p0[2],
                "constant w": {"delta_chi2": w - lcdm, "w": p1[3]},
                "w0wa": {
                    "delta_chi2": w0wa - lcdm,
                    "w0": p2[3],
                    "wa": p2[4],
                    "H0": 100.0 * p2[2],
                    "sigma w0": np.sqrt(covariance[3, 3]),
                    "sigma wa": np.sqrt(covariance[4, 4]),
                    "correlation": covariance[3, 4] / np.sqrt(covariance[3, 3] * covariance[4, 4]),
                    "parameters": p2.tolist(),
                },
                "current sample": name in CURRENT,
            }
            print(f"   {prior:10s} {name:12s} w0wa {w0wa - lcdm:+.2f}  w0 {p2[3]:+.3f} wa {p2[4]:+.3f}", flush=True)
    published = PUBLISHED["with the microwave background"]["delta_chi2"]
    out["best points"]["published, BAO and microwave background"] = published
    write("baseline", out)


if __name__ == "__main__":
    main()
