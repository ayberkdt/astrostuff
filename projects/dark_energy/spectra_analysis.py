"""The symmetric dark energy against the full Planck spectra, acoustic oscillations, supernovae and the growth of structure.

``symmetric_analysis.py`` compresses the microwave background to three numbers. Here the 613 bandpowers of the Planck 2018
spectra are used instead (``kozmos.cosmology.cmb_likelihood``), with the two temperature bins below multipole 30 and a
prior on the optical depth from the polarization at low multipoles. The theoretical spectra come from CAMB, which gets the equation of
state w(a) of the field as a table; a canonical field is a fluid whose sound speed is that of light.

All likelihoods are sums of squares, so the best fit is found by Gauss-Newton steps on the vector of residuals. The matrix of
derivatives is computed once per model and then updated from the steps taken (Broyden), which keeps the number of
calls of CAMB small.

Models: the cosmological constant ("lcdm"), the pure symmetric exponential ("symmetric"), constant plus symmetric exponential
("family") and w0-wa ("w0wa"). The family is fitted in f^2, the square of the fraction of the exponential: close to the
cosmological constant 1 + w grows as f^2, so that a step in f itself would not feel any slope at f = 0.

Usage (needs ``pip install -e ".[oracles]"``; 20 minutes with two cores):
    python projects/dark_energy/spectra_analysis.py

Output: ``projects/dark_energy/spectra_result.json``. CAMB asks that publications which use its results go to arXiv no later
than to a journal.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from pathlib import Path

import camb
import numpy as np
from scipy.linalg import cholesky, solve_triangular

import kozmos
from kozmos.archives.distance_data import SUPERNOVA_SAMPLES, load_desi_bao, load_supernovae
from kozmos.archives.growth_data import load_sdss_growth
from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cosmology.cmb_likelihood import bandpower_residuals
from kozmos.cosmology.growth_likelihood import growth_residuals
from kozmos.cosmology.noether_dark_energy import thawing_eos

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "raw"
OUT = Path(__file__).resolve().parent / "spectra_result.json"

TAU = (0.0506, 0.0086)  # [Planck2020] Eq. (4), arXiv:1807.06209 page 11: polarization at low multipoles
CALIBRATION = (1.0, 0.0025)  # prior on A_planck in the likelihood files of Cobaya (planck_calib.yaml)
NEUTRINO_MASS_EV = 0.06
NAMES = ("h", "omega_b_h2", "omega_c_h2", "tau", "ln_amplitude", "n_s", "calibration")
STEPS = np.array([0.003, 1e-4, 1e-3, 4e-3, 8e-3, 3e-3, 1e-3])
START = {
    "lcdm": [0.683, 0.02245, 0.1183, 0.058, 3.05, 0.968, 1.0],
    "symmetric": [0.648, 0.02253, 0.1172, 0.062, 3.055, 0.971, 1.0, 1.0],
    "family": [0.673, 0.02246, 0.1183, 0.058, 3.05, 0.968, 1.0, 0.25],
    "w0wa": [0.672, 0.02240, 0.1193, 0.056, 3.045, 0.966, 1.0, -0.8, -0.65],
}
EXTRA = {"lcdm": (), "symmetric": (), "family": ("f_squared",), "w0wa": ("w0", "wa")}
EXTRA_STEPS = {"family": [0.06], "w0wa": [0.05, 0.2]}

# [Planck2020] Table 2 (arXiv:1807.06209 page 16), TT,TE,EE+lowE: mean and standard deviation
PLANCK = {
    "h": (0.6727, 0.0060), "omega_b_h2": (0.02236, 0.00015), "omega_c_h2": (0.1202, 0.0014), "ln_amplitude": (3.045, 0.016),
    "n_s": (0.9649, 0.0044), "tau": (0.0544, 0.0076), "sigma8": (0.8120, 0.0073), "omega_m": (0.3166, 0.0084),
}  # fmt: skip
# [DESI2025DR2] Table VI (arXiv:2503.14738 page 24): gain of w0-wa, with the CamSpec likelihood of Planck PR4
DESI = {"cmb+bao": -9.7}


def _fraction(model: str, theta: np.ndarray) -> float:
    """Fraction f of the exponential in the dark energy."""
    return 1.0 if model == "symmetric" else float(np.sqrt(theta[7]))


class Theory:
    """Spectra, distances and growth of one model from CAMB."""

    def __init__(self, model: str, redshifts: np.ndarray, accuracy: float = 1.0) -> None:
        self.model, self.accuracy, self.calls = model, accuracy, 0
        self.redshifts = redshifts

    def __call__(self, theta: np.ndarray) -> dict:
        h, wb, wc, tau, ln_a, n_s = (float(x) for x in theta[:6])
        extra = [float(x) for x in theta[7:]]
        p = camb.CAMBparams()
        p.set_cosmology(H0=100.0 * h, ombh2=wb, omch2=wc, mnu=NEUTRINO_MASS_EV, omk=0.0, tau=tau)
        p.InitPower.set_params(As=np.exp(ln_a) * 1e-10, ns=n_s)
        if self.model in ("symmetric", "family"):
            omega_m = (wb + wc + p.omnuh2) / h**2
            a = np.geomspace(1e-4, 1.0, 500)
            w = np.asarray(thawing_eos(1.0 / a - 1.0, omega_m, _fraction(self.model, theta)))
            p.DarkEnergy = camb.dark_energy.DarkEnergyFluid()
            p.DarkEnergy.set_w_a_table(a, np.maximum(w, -1.0))
        elif self.model == "w0wa":
            p.set_dark_energy(w=extra[0], wa=extra[1], dark_energy_model="ppf")
        p.set_matter_power(redshifts=sorted({0.0, *self.redshifts}, reverse=True), kmax=2.0)
        p.set_for_lmax(2600, lens_potential_accuracy=self.accuracy)
        if self.accuracy > 1.0:
            p.set_accuracy(AccuracyBoost=1.3, lSampleBoost=1.3)
        results = camb.get_results(p)
        self.calls += 1
        cls = results.get_cmb_power_spectra(p, CMB_unit="muK", spectra=("total",))["total"]
        derived = results.get_derived_params()
        return {
            "tt": cls[:, 0], "ee": cls[:, 1], "te": cls[:, 3], "results": results, "r_d": derived["rdrag"],
            "age": derived["age"], "f_sigma8": results.get_fsigma8()[:-1][::-1], "sigma8": results.get_sigma8()[-1],
            "omega_m": (wb + wc + p.omnuh2) / h**2,
        }  # fmt: skip


class Data:
    def __init__(self) -> None:
        self.cmb = load_planck_lite(CACHE / "planck_lite")
        self.bao = load_desi_bao(CACHE / "distance_data")
        self.growth = load_sdss_growth(CACHE / "distance_data")
        self.bao_lower = cholesky(self.bao.covariance, lower=True)
        self.supernovae = {
            name: load_supernovae(name, CACHE if name == "pantheon_plus" else CACHE / "distance_data")
            for name in SUPERNOVA_SAMPLES
        }

    def residuals(self, parts: tuple[str, ...], theta: np.ndarray, theory: dict) -> dict[str, np.ndarray]:
        """Whitened residuals of every data set in use; their squares add up to the chi-square."""
        out = {
            "prior": np.array([(theta[3] - TAU[0]) / TAU[1], (theta[6] - CALIBRATION[0]) / CALIBRATION[1]]),
            "cmb": bandpower_residuals(self.cmb, theory["tt"], theory["te"], theory["ee"], calibration=float(theta[6])),
        }
        results = theory["results"]
        if "bao" in parts:
            dm = results.comoving_radial_distance(self.bao.z)
            dh = 1.0 / results.h_of_z(self.bao.z)
            table = {"DM": dm, "DH": dh, "DV": np.cbrt(self.bao.z * dm**2 * dh)}
            model = np.array([table[q][i] for i, q in enumerate(self.bao.quantity)]) / theory["r_d"]
            out["bao"] = solve_triangular(self.bao_lower, self.bao.ratio - model, lower=True)
        if "growth" in parts:
            out["growth"] = growth_residuals(self.growth, theory["f_sigma8"])
        for name, sample in self.supernovae.items():
            if name in parts:
                modulus = 5.0 * np.log10((1.0 + sample.z_heliocentric) * results.comoving_radial_distance(sample.z))
                r = sample.whitening @ (sample.magnitude - modulus)
                offset = sample.whitening.sum(axis=1)
                out[name] = r - offset * (offset @ r) / (offset @ offset)
        return out


def fit(data: Data, theory: Theory, parts: tuple[str, ...], start: np.ndarray, jacobian: dict | None) -> tuple:
    """Gauss-Newton with a derivative matrix that is updated from the steps; f^2 stays between 0 and 1."""
    model = theory.model
    free = np.arange(7 + len(EXTRA[model]))
    steps = np.concatenate([STEPS, EXTRA_STEPS.get(model, [])])

    def evaluate(theta):
        return theory(theta)

    def stack(theta, th):
        return np.concatenate(list(data.residuals(parts, theta, th).values()))

    theta = np.array(start, dtype=float)
    th = evaluate(theta)
    if jacobian is None:
        shifted = []
        for i in free:
            moved = theta.copy()
            sign = -1.0 if model == "family" and i == 7 and theta[7] > 0.9 else 1.0  # stay inside 0 <= f^2 <= 1
            moved[i] += sign * steps[i]
            shifted.append((sign * steps[i], moved, evaluate(moved)))
        jacobian = {"theta": theta.copy(), "base": th, "shifted": shifted}
    base = stack(jacobian["theta"], jacobian["base"])
    j = np.column_stack([(stack(moved, t) - base) / step for step, moved, t in jacobian["shifted"]])

    r = stack(theta, th)
    best = float(r @ r)
    for _ in range(14):
        active = free.copy()
        update = np.zeros(theta.size)
        move = -np.linalg.lstsq(j, r, rcond=None)[0]
        if model == "family" and not 0.0 <= theta[7] + move[7] <= 1.0:  # hold f^2 at the end of its range
            target = float(np.clip(theta[7] + move[7], 0.0, 1.0)) - theta[7]
            active = free[:7]
            move = np.append(-np.linalg.lstsq(j[:, :7], r + j[:, 7] * target, rcond=None)[0], target)
        update[free] = move
        for _ in range(4):
            trial = theta + update
            t_trial = evaluate(trial)
            r_trial = stack(trial, t_trial)
            value = float(r_trial @ r_trial)
            if value <= best + 1e-3:
                break
            update *= 0.4
        d = update[free] / steps[free]
        j = j + np.outer((r_trial - r) - j @ update[free], d / (d @ d) / steps[free])
        gain = best - value
        if value < best:
            theta, th, r, best = trial, t_trial, r_trial, value
        if abs(gain) < 3e-3:
            break
    covariance = np.linalg.inv(j[:, active].T @ j[:, active])
    return theta, th, best, np.sqrt(np.diag(covariance)), jacobian


def describe(data: Data, parts, model, theta, th, chi2, sigma) -> dict:
    out = {"chi2": chi2}
    names = (*NAMES, *EXTRA[model])
    for i, name in enumerate(names):
        out[name] = float(theta[i])
        if i < sigma.size:
            out[name + "_sigma"] = float(sigma[i])
    pieces = data.residuals(parts, theta, th)
    out["chi2_parts"] = {k: float(v @ v) for k, v in pieces.items()}
    growth = growth_residuals(data.growth, th["f_sigma8"])
    out |= {
        "omega_m": float(th["omega_m"]), "sigma8": float(th["sigma8"]), "r_d_mpc": float(th["r_d"]),
        "age_gyr": float(th["age"]), "f_sigma8": [float(x) for x in th["f_sigma8"]],
        "growth_chi2_not_fitted" if "growth" not in parts else "growth_chi2": float(growth @ growth),
    }  # fmt: skip
    if model in ("symmetric", "family"):
        out["f"] = _fraction(model, theta)
        out["w_today"] = float(thawing_eos(0.0, out["omega_m"], out["f"]))
    return out


def main() -> None:
    start = time.time()
    data = Data()
    combinations = {"cmb": (), "cmb+bao": ("bao",)}
    combinations |= {f"cmb+bao+{n}": ("bao", n) for n in SUPERNOVA_SAMPLES}
    combinations |= {"cmb+bao+des_dovekie+growth": ("bao", "des_dovekie", "growth")}
    results: dict[str, dict] = {name: {} for name in combinations}
    calls = 0
    for model in EXTRA:
        theory = Theory(model, data.growth.z)
        jacobian, guess = None, np.array(START[model])
        for name, parts in combinations.items():
            if name == "cmb" and model != "lcdm":
                continue  # distances alone leave the late expansion open
            theta, th, chi2, sigma, jacobian = fit(data, theory, parts, guess, jacobian)
            results[name][model] = describe(data, parts, model, theta, th, chi2, sigma)
            delta = chi2 - results[name]["lcdm"]["chi2"]
            results[name][model]["delta_chi2"] = delta
            extra = "  ".join(f"{k} = {results[name][model][k]:.3f}" for k in EXTRA[model])
            print(
                f"{model:10s} {name:28s} chi2 {chi2:9.2f}  delta {delta:+7.2f}  h {theta[0]:.4f}  "
                f"omega_m {th['omega_m']:.4f}  sigma8 {th['sigma8']:.4f}  {extra}  ({theory.calls} calls, "
                f"{time.time() - start:.0f} s)",
                flush=True,
            )
            if name != "cmb":
                guess = theta
        calls += theory.calls

    # the same points with higher numerical accuracy: does the difference between the models change?
    precise = {}
    for model in ("lcdm", "symmetric"):
        entry = results["cmb+bao+des_dovekie"][model]
        theta = np.array([entry[k] for k in (*NAMES, *EXTRA[model])] + ([1.0] if model == "symmetric" else []))
        pieces = data.residuals(("bao", "des_dovekie"), theta, Theory(model, data.growth.z, accuracy=2.0)(theta))
        precise[model] = sum(float(v @ v) for v in pieces.values())
    reference = results["cmb+bao+des_dovekie"]
    checks = {
        "lcdm, cmb alone, (ours - Planck Table 2) / published sigma": {
            k: (results["cmb"]["lcdm"][k] - m) / s for k, (m, s) in PLANCK.items()
        },
        "lcdm, cmb alone, our sigma / published sigma": {
            k: results["cmb"]["lcdm"][k + "_sigma"] / s
            for k, (_, s) in PLANCK.items()
            if k + "_sigma" in results["cmb"]["lcdm"]
        },
        "w0wa delta_chi2, ours minus published": {k: results[k]["w0wa"]["delta_chi2"] - v for k, v in DESI.items()},
        "symmetric minus lcdm with higher accuracy of CAMB": precise["symmetric"] - precise["lcdm"],
        "symmetric minus lcdm with the usual accuracy": reference["symmetric"]["chi2"] - reference["lcdm"]["chi2"],
    }
    record = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - start, 1),
        "calls_of_camb": calls,
        "code": {"kozmos": kozmos.__version__, "camb": camb.__version__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "data": {
            "cmb": f"Planck 2018 plik-lite TT, TE, EE and two low-l TT bins ({len(data.cmb)} numbers), tau = {TAU}",
            "bao": len(data.bao),
            "growth": "Sloan Digital Sky Survey, six redshifts [Alam2021]",
            **{name: len(s) for name, s in data.supernovae.items()},
        },
        "results": results,
        "published": {"planck": PLANCK, "desi": DESI},
        "checks": checks,
    }
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=1))
    print(f"wrote {OUT} ({record['duration_s']} s)")


if __name__ == "__main__":
    main()
