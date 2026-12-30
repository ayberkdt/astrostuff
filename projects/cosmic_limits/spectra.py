"""The same questions with the spectra of the microwave background in place of three numbers.

The angle theta_* and the densities omega_b and omega_bc hold what the early universe says. The spectra of temperature and
polarization know more: the late expansion decides how strongly structures grow, and with that how much gravitational
lensing smooths the peaks. Used here are the 613 bandpowers of Planck 2018 ("plik-lite"), two temperature bins below
multipole 30, a prior on the optical depth from the polarization at low multipoles; then also the nine bandpowers of the
reconstructed lensing and six measurements of the growth rate from the Sloan Digital Sky Survey. In two variants the
smoothing of the peaks has a free strength: the Planck 2018 spectra are smoother than LCDM allows (A_L = 1.18 +- 0.065),
and nobody knows why.

Method. CAMB gives the residuals of all these data for one universe and their derivatives with respect to the parameters
and to the density of the dark energy at eleven redshifts. The parameters that do not touch distances are projected out.
What remains of chi-square is a Gaussian in theta_*, omega_b and omega_bc, which ``DistanceFit`` takes as before, and
eleven measured combinations of these three and of the dark energy density, which ``SpectraFit`` adds. The best history of
a class is then found as before, and goes back into CAMB. This is repeated until the approximation and CAMB agree, and once
more with derivatives taken at the solution. All numbers quoted for fits are those of CAMB. Perturbations of the
dark energy use the PPF prescription, like the fits of DESI; for a scalar field it stands for a fluid with the sound speed
of light, and the two are compared where the fluid equations can be integrated.

Because the histories come from an approximated chi-square, the gains of the classes are lower limits (there may be a
history that is better still), unlike the proved numbers of ``price.py``.

Needs camb. Usage (about 45 minutes on two cores):
    python projects/cosmic_limits/spectra.py
    python projects/cosmic_limits/spectra.py chance      # the simulations alone, for the fits on record
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import NamedTuple

import camb
import numpy as np
from camb.dark_energy import DarkEnergyFluid, DarkEnergyPPF
from common import (
    CACHE,
    CMB,
    CURRENT,
    NEUTRINO_MATTER,
    RAW,
    RESULTS,
    ModelFit,
    model_point,
    supernovae,
    w0wa_density,
    write,
)
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2_law

from kozmos.archives.cache import download
from kozmos.archives.distance_data import load_desi_bao
from kozmos.archives.growth_data import load_sdss_growth
from kozmos.archives.planck_lite import load_planck_lite
from kozmos.cosmology.cmb_likelihood import bandpower_residuals
from kozmos.cosmology.early_universe import photon_density_h2
from kozmos.cosmology.growth_likelihood import growth_residuals
from kozmos.limits import DistanceFit, largest_power, ramp_history

LENSING_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/planck_supp_data_and_covmats/"
    "621f4c5db33b08f4d28527e3459a922476f49618/lensing/2018/smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8_"
)
TAU = (0.0506, 0.0086)  # [Planck2020] Eq. (4): polarization at low multipoles
CALIBRATION = (1.0, 0.0025)
NODES = np.array([0.0, 0.1, 0.2, 0.295, 0.4, 0.51, 0.706, 0.934, 1.321, 1.8, 2.33])
REFERENCE = (0.02247, 0.14075, 0.0575, 3.047, 0.969)  # omega_b, omega_bc, tau, ln amplitude, n_s: between LCDM and w0wa
STEPS = {"omega_b": 1e-4, "omega_bc": 1e-3, "tau": 4e-3, "ln_amplitude": 8e-3, "n_s": 3e-3}
SMOOTHING = 0.012  # in ln(1 + z): the best histories have steps, a Boltzmann code wants a smooth w(a)
X = np.linspace(0.0, np.log(40.0), 6001)
Kind = str | tuple[float, float]  # "LCDM", "w0wa", or the limits of w


# ---- data ---------------------------------------------------------------------------------------------------------------


class Lensing(NamedTuple):
    """Bandpowers of the lensing potential, their windows, and the linear corrections of the normalization."""

    value: np.ndarray
    root: np.ndarray
    window: np.ndarray  # [bin, L] for [L (L + 1)]^2 C_L / (2 pi)
    correction: np.ndarray  # [bin, (TT, EE, TE, PP), L]
    fiducial: np.ndarray


def load_lensing() -> Lensing:
    folder = RAW / "planck_lensing"
    note = "Planck Collaboration, Planck 2018 results VIII (arXiv:1807.06210); based on observations obtained with Planck (ESA)"

    def table(name: str) -> np.ndarray:
        return np.loadtxt(download(LENSING_URL + name, folder / name.replace("/", "_"), attribution=note), ndmin=2)

    band = table("bandpowers.dat")
    bins, size = len(band), 2501
    window, correction = np.zeros((bins, size)), np.zeros((bins, 4, size))
    for b in range(bins):
        rows = table(f"window/window{b + 1}.dat")
        window[b, rows[:, 0].astype(int)] = rows[:, 1]
        rows = table(f"lens_delta_window/window{b + 1}.dat")
        correction[b][:, rows[:, 0].astype(int)] = rows[:, 1:].T
    covariance = table("cov.dat")
    return Lensing(
        band[:, 4],
        np.linalg.inv(np.linalg.cholesky(covariance)),
        window,
        correction,
        table("lensing_fiducial_correction.dat")[:, 1],
    )


# ---- CAMB ---------------------------------------------------------------------------------------------------------------


class Universe(NamedTuple):
    """Parameters of the early universe and the density of the dark energy on the grid ``X`` of ln(1 + z)."""

    omega_b: float
    omega_bc: float
    tau: float
    ln_amplitude: float
    n_s: float
    ln_dark: np.ndarray  # logarithm of the density in units of (100 km/s/Mpc)^2
    fluid: bool = False  # perturbations of a fluid with the sound speed of light in place of the PPF prescription


class Boltzmann:
    """CAMB for a flat universe with any density of the dark energy.

    Nonlinear growth changes the lensing by a few per cent. The formulas for it take w and its slope today for the whole
    history. That is right for w0wa and wrong for a history with steps, so the correction is calculated once, for the
    cosmological constant ``reference``, and used for all universes.
    """

    def __init__(self, growth_redshift: np.ndarray, reference: Universe) -> None:
        self.calls, self.growth_redshift = 0, growth_redshift
        relativistic = float(photon_density_h2()) * (1.0 + 3.044 * 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0) * 2.0 / 3.0)
        self.known = NEUTRINO_MATTER + relativistic
        linear, full = self.raw(reference), self.raw(reference, nonlinear=True)
        self.added = {name: full[name] - linear[name] for name in ("TT", "EE", "TE")}
        self.factor = np.ones(linear["PP"].size)
        self.factor[2:] = full["PP"][2:] / linear["PP"][2:]

    def __call__(self, u: Universe, lensing_strength: float = 1.0) -> dict[str, np.ndarray]:
        out = self.raw(u, lensing_strength)
        for name, added in self.added.items():
            out[name] = out[name] + lensing_strength * added
        out["PP"] = out["PP"] * self.factor
        return out

    def raw(self, u: Universe, lensing_strength: float = 1.0, nonlinear: bool = False) -> dict[str, np.ndarray]:
        w = np.gradient(u.ln_dark, X) / 3.0 - 1.0
        a = np.exp(-X[::-1])
        a, w = np.concatenate([[1e-4], a]), np.concatenate([[w[-1]], w[::-1]])
        dark = DarkEnergyFluid() if u.fluid else DarkEnergyPPF()
        dark.set_w_a_table(a, np.maximum(w, -1.0) if u.fluid else w)
        h = float(np.sqrt(u.omega_bc + self.known + np.exp(u.ln_dark[0])))
        p = camb.CAMBparams(DarkEnergy=dark)
        p.set_cosmology(
            H0=100.0 * h, ombh2=u.omega_b, omch2=u.omega_bc - u.omega_b, mnu=0.06, omk=0.0, tau=u.tau, Alens=lensing_strength
        )  # fmt: skip
        p.InitPower.set_params(As=np.exp(u.ln_amplitude) * 1e-10, ns=u.n_s)
        p.set_matter_power(redshifts=sorted({0.0, *self.growth_redshift}, reverse=True), kmax=2.0)
        p.set_for_lmax(2600, lens_potential_accuracy=1)
        p.NonLinear = camb.model.NonLinear_lens if nonlinear else camb.model.NonLinear_none
        results = camb.get_results(p)
        self.calls += 1
        total = results.get_cmb_power_spectra(p, CMB_unit="muK", spectra=("total",))["total"]
        # the strength is meant for the smoothing of the peaks; CAMB scales the potential too
        potential = results.get_lens_potential_cls(2600)[:, 0] / lensing_strength
        growth = results.get_fsigma8()[:-1][::-1]
        return {"TT": total[:, 0], "EE": total[:, 1], "TE": total[:, 3], "PP": potential, "growth": growth}


# ---- residuals and their derivatives ------------------------------------------------------------------------------------

VARIANTS = {  # with the reconstructed lensing, with the growth rate, with a free strength of the smoothing
    "spectra": (False, False, False),
    "spectra, lensing": (True, False, False),
    "spectra, lensing, growth": (True, True, False),
    "spectra, free smoothing": (False, False, True),
    "spectra, lensing, growth, free smoothing": (True, True, True),
}
_BASE = DistanceFit(bao=load_desi_bao(CACHE), cmb=CMB["corrected"], extra_redshift=tuple(NODES))


def smooth(table: np.ndarray) -> np.ndarray:
    return gaussian_filter1d(table, SMOOTHING / (X[1] - X[0]), mode="nearest")


def on_grid(table: np.ndarray):
    """X(z) from ln X on the grid; constant beyond redshift 39, where the dark energy no longer matters."""
    return lambda z: np.exp(np.interp(np.log1p(z), X, table))


def angle(omega_b: float, omega_bc: float, ln_dark: np.ndarray) -> float:
    """theta_* of a universe."""
    y = np.linalg.solve(_BASE._lower, np.array([omega_b, omega_bc]) - _BASE.cmb[0][1:])
    setting = _BASE.setting(y)
    return float(_BASE.predicted(setting, _BASE.point_of(setting, on_grid(ln_dark)), y).cmb[0])


class Residuals:
    """All residuals beyond the distances in units of their errors: spectra, two priors, lensing, growth."""

    def __init__(self) -> None:
        self.spectra, self.lensing = load_planck_lite(RAW / "planck_lite"), load_lensing()
        self.growth = load_sdss_growth(CACHE)
        first, second = len(self.spectra) + 2, len(self.spectra) + 2 + len(self.lensing.value)
        row = np.arange(second + len(self.growth.z))
        self.in_use = {
            k: (row < first) | (v[0] & (row >= first) & (row < second)) | (v[1] & (row >= second))
            for k, v in VARIANTS.items()
        }

    def __call__(self, theory: dict[str, np.ndarray], tau: float, calibration: float) -> np.ndarray:
        spectra = bandpower_residuals(self.spectra, theory["TT"], theory["TE"], theory["EE"], calibration=calibration)
        prior = [(tau - TAU[0]) / TAU[1], (calibration - CALIBRATION[0]) / CALIBRATION[1]]
        lens, size = self.lensing, self.lensing.window.shape[1]
        band = lens.window @ theory["PP"][:size] - lens.fiducial
        for i, name in enumerate(("TT", "EE", "TE", "PP")):
            band = band + lens.correction[:, i] @ theory[name][:size]
        growth = growth_residuals(self.growth, theory["growth"])
        return np.concatenate([spectra, prior, lens.root @ (lens.value - band), growth])


@dataclass(frozen=True)
class Late:
    """Chi-square of the microwave background as a function of what a history changes, in the linear approximation.

    chi2 = constant + (t - mean)^T covariance^-1 (t - mean) + |by_dark (ln X - ln_dark) + by_main (t' - at) + rest|^2 with
    t = (theta_*, omega_b, omega_bc) and t' = (ln theta_*, omega_b, omega_bc).
    """

    constant: float
    cmb: tuple[np.ndarray, np.ndarray]
    by_dark: np.ndarray
    by_main: np.ndarray
    rest: np.ndarray
    at: np.ndarray
    ln_dark: np.ndarray


@dataclass(frozen=True)
class Response:
    """Residuals at one universe and derivatives with respect to everything that a flat universe can change."""

    rest: np.ndarray
    nuisance: np.ndarray  # [row, (tau, ln amplitude, n_s, calibration, strength of the lensing)]
    main: np.ndarray  # [row, (ln theta_*, omega_b, omega_bc)]
    late: np.ndarray  # [row, node]
    values: np.ndarray  # of the nuisance parameters
    at: np.ndarray
    ln_dark: np.ndarray  # at the nodes

    def compressed(self, rows: np.ndarray, free: bool) -> Late:
        """Only some of the rows, and the nuisance parameters projected out; ``free``: the smoothing is one of them."""
        nuisance = self.nuisance[rows][:, : 5 if free else 4]
        q, _ = np.linalg.qr(nuisance)
        columns = np.hstack([self.late, self.main])[rows]
        columns = columns - q @ (q.T @ columns)
        rest = self.rest[rows] - q @ (q.T @ self.rest[rows])
        basis, r = np.linalg.qr(columns)
        b = basis.T @ rest
        k = NODES.size
        inverse = np.linalg.inv(r[k:, k:])
        scale = np.array([np.exp(self.at[0]), 1.0, 1.0])  # theta_* in place of its logarithm
        mean = np.array([np.exp(self.at[0]), *self.at[1:]]) - scale * (inverse @ b[k:])
        covariance = (inverse @ inverse.T) * np.outer(scale, scale)
        constant = float(rest @ rest - b @ b)
        return Late(constant, (mean, covariance), r[:k, :k], r[:k, k:], b[:k], self.at, self.ln_dark)

    def shift(self, main: np.ndarray, ln_dark: np.ndarray) -> np.ndarray:
        """Change of the residuals for other values of (ln theta_*, omega_b, omega_bc) and ln X at the nodes."""
        return self.main @ (main - self.at) + self.late @ (ln_dark - self.ln_dark)

    def rebased(self, rest: np.ndarray, values: np.ndarray, main: np.ndarray, ln_dark: np.ndarray) -> Response:
        """The same derivatives, but the exact residuals ``rest`` at another universe."""
        back = rest - self.nuisance @ (values - self.values) - self.shift(main, ln_dark)
        return Response(back, self.nuisance, self.main, self.late, self.values, self.at, self.ln_dark)


def tilted(theory: dict[str, np.ndarray], change: float) -> dict[str, np.ndarray]:
    """The spectra with all angles multiplied by exp(change), to first order."""
    out = dict(theory)
    for name in ("TT", "TE", "EE"):
        multipole = np.arange(theory[name].size)
        out[name] = theory[name] + change * multipole * np.gradient(theory[name])
    return out


def constant() -> Universe:
    """A cosmological constant with the measured theta_*, close to all solutions."""
    omega_b, omega_bc, *_ = REFERENCE
    level = brentq(
        lambda v: angle(omega_b, omega_bc, np.full(X.size, v)) - CMB["corrected"][0][0], np.log(0.2), np.log(0.5)
    )
    return Universe(*REFERENCE, np.full(X.size, level))


def respond(boltzmann: Boltzmann, residuals: Residuals, at: Universe, calibration: float = 1.0) -> Response:
    """Differentiate everything at one universe; 35 calls of CAMB."""

    def row(universe: Universe, strength: float = 1.0) -> np.ndarray:
        return residuals(boltzmann(universe, strength), universe.tau, calibration)

    def slope(name: str) -> np.ndarray:
        up, down = (at._replace(**{name: getattr(at, name) + s * STEPS[name]}) for s in (1.0, -1.0))
        return (row(up) - row(down)) / (2.0 * STEPS[name])

    def ln_angle(universe: Universe) -> float:
        return float(np.log(angle(universe.omega_b, universe.omega_bc, universe.ln_dark)))

    theory = boltzmann(at)
    rest = residuals(theory, at.tau, calibration)
    ends = [residuals(theory, at.tau, calibration + s * 1e-3) for s in (1.0, -1.0)]
    nuisance = [slope("tau"), slope("ln_amplitude"), slope("n_s"), (ends[0] - ends[1]) / 2e-3]
    nuisance.append((row(at, 1.05) - row(at, 0.95)) / 0.1)
    by_angle = (residuals(tilted(theory, 1e-4), at.tau, calibration) - rest) / 1e-4
    main = [by_angle]
    for name in ("omega_b", "omega_bc"):
        h = STEPS[name]
        up, down = (at._replace(**{name: getattr(at, name) + s * h}) for s in (1.0, -1.0))
        main.append(slope(name) - by_angle * (ln_angle(up) - ln_angle(down)) / (2.0 * h))
    late = []
    for k in range(NODES.size):
        tent = smooth(np.interp(X, np.log1p(NODES), np.eye(NODES.size)[k]))
        up, down = (at._replace(ln_dark=at.ln_dark + s * 0.04 * tent) for s in (1.0, -1.0))
        late.append((row(up) - row(down) - by_angle * (ln_angle(up) - ln_angle(down))) / 0.08)
    return Response(
        rest,
        np.column_stack(nuisance),
        np.column_stack(main),
        np.column_stack(late),
        np.array([at.tau, at.ln_amplitude, at.n_s, calibration, 1.0]),
        np.array([ln_angle(at), at.omega_b, at.omega_bc]),
        np.interp(np.log1p(NODES), X, at.ln_dark),
    )


# ---- fits ---------------------------------------------------------------------------------------------------------------


class _Setting(NamedTuple):
    region: object
    unit: float
    sound_horizon: float
    horizon_ratio: float
    angle: float
    chi2: float
    densities: np.ndarray


class Numbers(NamedTuple):
    """The numbers that are compared with a history: those of ``DistanceData``, and the late combinations."""

    bao: np.ndarray
    supernovae: np.ndarray
    cmb: np.ndarray
    late: np.ndarray


class SpectraFit(DistanceFit):
    """``DistanceFit`` with the linearized spectra: three numbers as before, and one more combination per node."""

    def __init__(self, *, late: Late, **options) -> None:
        super().__init__(**{**options, "cmb": late.cmb, "extra_redshift": tuple(NODES)})
        self.late = late
        self._at = np.array([self.node(z) for z in NODES])
        self.data = Numbers(*self.data, -late.rest)

    def changed(self, **options) -> SpectraFit:
        late = options.pop("late", self.late)
        return SpectraFit(late=late, **{**self.options, **options})

    def with_data(self, data: Numbers) -> SpectraFit:
        late = replace(
            self.late, constant=0.0, cmb=(np.asarray(data.cmb), self.late.cmb[1]), rest=-np.asarray(data.late)
        )
        options = {"bao": replace(self.bao, ratio=np.asarray(data.bao)), "late": late}
        if self.supernovae is not None:
            options["supernovae"] = replace(self.supernovae, difference_mag=np.asarray(data.supernovae))
        return self.changed(**options)

    def noise(self, rng: np.random.Generator) -> Numbers:
        return Numbers(*super().noise(rng), rng.standard_normal(NODES.size))

    def setting(self, standardized=()) -> _Setting:
        densities = self.cmb[0][1:] + self._lower @ np.asarray(standardized, dtype=float)
        return _Setting(*super().setting(standardized), densities)

    def late_part(self, setting: _Setting, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The late combinations that a history predicts, and their derivatives with respect to the point."""
        d = x[self._at]
        dark = d**-2 - setting.region.known[self._at]
        main = np.array([np.log(setting.horizon_ratio / x[-1]), *setting.densities]) - self.late.at
        value = self.late.by_dark @ (np.log(dark / setting.unit) - self.late.ln_dark) + self.late.by_main @ main
        slope = np.zeros((NODES.size, x.size))
        slope[:, self._at] = self.late.by_dark * (-2.0 * d**-3 / dark)
        slope[:, -1] = -self.late.by_main[:, 0] / x[-1]
        return value, slope

    def predicted(self, setting: _Setting, point: np.ndarray, standardized=()) -> Numbers:
        return Numbers(*super().predicted(setting, point, standardized), self.late_part(setting, point)[0])

    def objective(self, setting: _Setting):
        plain = super().objective(setting)

        def evaluate(x: np.ndarray, derivatives: bool):
            value, gradient, hessian = plain(x, derivatives)
            late, slope = self.late_part(setting, x)
            rest = late - self.data.late
            value += float(rest @ rest)
            if derivatives:
                gradient = gradient + 2.0 * rest @ slope
                hessian = hessian + 2.0 * slope.T @ slope
            return value, gradient, hessian

        return evaluate


class SpectraModelFit(ModelFit):
    """Fits of LCDM and w0wa to the same numbers."""

    def residuals(self, p, data: Numbers) -> np.ndarray:
        setting, point = model_point(self.fit, p)
        expected = self.fit.predicted(setting, point, p[:2])
        parts = [self.bao_root @ (expected.bao - data.bao), self.cmb_root @ (expected.cmb - data.cmb)]
        if self.sn_root is not None:
            parts.append(self.sn_root @ (expected.supernovae - data.supernovae))
        return np.concatenate([*parts, expected.late - data.late])


class Solution(NamedTuple):
    """The best universe of a kind: what is needed for its spectra, and its chi-square."""

    universe: Universe
    calibration: float
    smoothing: float  # strength of the lensing in the spectra
    distances: float  # chi-square of the acoustic oscillations and the supernovae
    rest: float  # chi-square of everything else, from CAMB
    linear: float  # the same in the linear approximation
    numbers: Numbers
    residuals: np.ndarray
    details: dict

    @property
    def chi2(self) -> float:
        return self.distances + self.rest


class Truth(NamedTuple):
    """A universe whose predictions take the place of the data."""

    numbers: Numbers
    residuals: np.ndarray


class Study:
    """Finds the best universe of a kind for a sample of supernovae and a variant of the other data."""

    def __init__(self) -> None:
        self.residuals = Residuals()
        self.boltzmann = Boltzmann(self.residuals.growth.z, constant())
        self.reference = respond(self.boltzmann, self.residuals, constant())

    def fit(self, sample: str, late: Late, truth: Truth | None = None, **options) -> SpectraFit:
        bao, sn = load_desi_bao(CACHE), supernovae(sample)
        if truth is not None:
            bao = replace(bao, ratio=truth.numbers.bao)
            sn = None if sn is None else replace(sn, difference_mag=truth.numbers.supernovae)
        return SpectraFit(bao=bao, supernovae=sn, late=late, **options)

    def candidate(self, sample: str, late: Late, kind: Kind, truth: Truth | None):
        """The best universe in the linear approximation: densities, ln X, numbers, chi-square of distances and rest."""
        if isinstance(kind, str):
            fit = self.fit(sample, late, truth)
            _, p = SpectraModelFit(fit).best(0 if kind == "LCDM" else 2)
            y = p[:2]
            setting, point = model_point(fit, p)
            w0, wa = (float(p[3]), float(p[4])) if len(p) == 5 else (-1.0, 0.0)
            density = w0wa_density(float(setting.region.known[0]) / setting.unit, p[2], w0, wa)
            ln_dark, details = np.log(density(np.expm1(X))), {"w0": w0, "wa": wa}
        else:
            fit = self.fit(sample, late, truth, lowest_w=kind[0], highest_w=kind[1])
            best = fit.best()
            y, setting, point = best.standardized, fit.setting(best.standardized), best.point
            history = ramp_history(best.region, point)
            ln_dark = smooth(np.log(history.dark_density(np.expm1(X)) / setting.unit))
            corners = np.round([history.redshift, np.log(history.density / setting.unit)], 6)
            details = {"corners of the history, z": corners[0].tolist(), "ln X there": corners[1].tolist()}
        numbers = fit.predicted(setting, point, y)
        rest = numbers.bao - fit.data.bao
        distances = float(rest @ np.linalg.solve(fit.bao.covariance, rest))
        if fit.supernovae is not None:
            rest = numbers.supernovae - fit.data.supernovae
            distances += float(rest @ fit.supernovae.precision @ rest)
        details |= {"H0": 100.0 / float(np.sqrt(setting.unit) * point[0]), "omega_bc": float(setting.densities[1])}
        linear = fit.objective(setting)(point, False)[0] - distances + late.constant
        return setting.densities, ln_dark, numbers, distances, linear, details

    def spectra(
        self,
        densities: np.ndarray,
        ln_dark: np.ndarray,
        response: Response,
        variant: str,
        truth: Truth | None,
        fluid=False,
    ) -> tuple[float, np.ndarray, np.ndarray, Response]:
        """Chi-square of all but the distances from CAMB, smallest over the nuisance parameters; and a new response."""
        rows, k = self.residuals.in_use[variant], 5 if VARIANTS[variant][2] else 4
        nuisance = response.nuisance[rows][:, :k]
        main = np.array([np.log(angle(*densities, ln_dark)), *densities])
        at_nodes = np.interp(np.log1p(NODES), X, ln_dark)
        values = response.values.copy()
        rest = response.rest + response.shift(main, at_nodes)
        for _ in range(4):
            values[:k] -= np.linalg.lstsq(nuisance, rest[rows], rcond=None)[0]
            universe = Universe(*densities, *values[:3], ln_dark, fluid)
            rest = self.residuals(self.boltzmann(universe, values[4]), values[0], values[3])
            rest = rest if truth is None else rest - truth.residuals
            left = nuisance @ np.linalg.lstsq(nuisance, rest[rows], rcond=None)[0]
            if float(left @ left) < 0.01:
                break
        chi2 = float(rest[rows] @ rest[rows] - left @ left)
        return chi2, values, rest, response.rebased(rest, values, main, at_nodes)

    def solve(
        self, sample: str, variant: str, kind: Kind, response: Response, truth: Truth | None = None, rounds: int = 4
    ) -> tuple[Solution, Response]:
        """Repeat fit and CAMB until the two agree; the best universe found, and the response that belongs to it."""
        rows, free = self.residuals.in_use[variant], VARIANTS[variant][2]
        if truth is not None:
            response = replace(response, rest=response.rest - truth.residuals)
        found = None
        for _ in range(rounds):
            late = response.compressed(rows, free)
            densities, ln_dark, numbers, distances, linear, details = self.candidate(sample, late, kind, truth)
            chi2, values, rest, response = self.spectra(densities, ln_dark, response, variant, truth)
            if found is None or distances + chi2 < found[0].chi2:
                universe = Universe(*(float(v) for v in densities), *values[:3], ln_dark)
                s = Solution(
                    universe, values[3], values[4], distances, chi2, linear, numbers, rest, details
                )  # fmt: skip
                found = s, response
            if abs(chi2 - linear) < 0.02:
                break
        return found

    def near(self, s: Solution) -> Response:
        """Derivatives at a solution."""
        return respond(self.boltzmann, self.residuals, s.universe, s.calibration)


# ---- chance -------------------------------------------------------------------------------------------------------------


def simulate(task: tuple[str, Late, str, int, int]) -> list[tuple[float, float]]:
    """chi2(LCDM) - chi2(best field) and chi2(best field) - chi2(w0wa) for simulated data, in the linear approximation."""
    sample, late, truth, seed, count = task
    fit = SpectraFit(bao=load_desi_bao(CACHE), supernovae=supernovae(sample), late=late, highest_w=None)
    model = SpectraModelFit(fit)
    if truth == "LCDM":
        p = model.best(0)[1]
        clean = fit.predicted(*model_point(fit, p), p[:2])
    else:
        best = fit.changed(highest_w=1.0).best()
        clean = fit.predicted(fit.setting(best.standardized), best.point, best.standardized)
    rng = np.random.default_rng([20261229, 5, seed])
    out = []
    for _ in range(count):
        data = Numbers(*(a + b for a, b in zip(clean, fit.noise(rng), strict=True)))
        try:
            lcdm = model.best(0, data)[0]
            form, field = min(model.best(2, data)[0], lcdm), fit.with_data(data).best().chi2
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        out.append((lcdm - field, field - form))
    return out


# ---- the study ----------------------------------------------------------------------------------------------------------

ALL = "spectra, lensing, growth"
FIELD: Kind = (-1.0, 1.0)


def described(s: Solution, reference: float) -> dict:
    out = {
        "gain over LCDM": reference - s.chi2, "chi2": s.chi2, "of the distances": s.distances, "of all else, from CAMB": s.rest,
        "of all else, linear approximation": s.linear, **s.details, "omega_b": s.universe.omega_b, "tau": s.universe.tau,
        "n_s": s.universe.n_s, "strength of the smoothing": s.smoothing,
    }  # fmt: skip
    return {k: v if isinstance(v, list) else float(v) for k, v in out.items()}


def floor(study: Study, sample: str, variant: str, response: Response, target: float) -> float:
    """The limit w_- at which the class w_- <= w <= 1 does as well as the best w0wa universe."""
    rows, free = study.residuals.in_use[variant], VARIANTS[variant][2]

    def excess(w: float) -> float:
        late = response.compressed(rows, free)
        _, _, _, distances, linear, _ = study.candidate(sample, late, (w, 1.0), None)
        return distances + linear - target

    if excess(-1.0) <= 0.0:
        return -1.0
    w = -1.0
    for _ in range(2):  # the second time with the exact chi-square at the first result
        w = brentq(excess, -1.6, -1.0, xtol=5e-4)
        densities, ln_dark, _, _, _, _ = study.candidate(sample, response.compressed(rows, free), (w, 1.0), None)
        response = study.spectra(densities, ln_dark, response, variant, None)[3]
    return float(w)


def chance(study: Study, out: dict, say, total: int = 1000, chunk: int = 20) -> None:
    """How often simulated data give the two statistics; the class is w >= -1 without an upper limit, which is faster."""
    late = study.reference.compressed(study.residuals.in_use[ALL], False)
    with ProcessPoolExecutor(2) as pool:
        for sample in CURRENT:
            seen = out["fits"][ALL][sample]
            # what lifting the upper limit gains, in the linear approximation, comes off the statistic from CAMB
            limited, free = (study.fit(sample, late, highest_w=w).best().chi2 for w in (1.0, None))
            observed = {
                "phantom": seen["phantom statistic"] - (limited - free),
                "evolution": seen["best field"]["gain over LCDM"] + (limited - free),
            }
            entry: dict = {"observed, without an upper limit on w": observed}
            for truth in ("LCDM", "best field"):
                tasks = [(sample, late, truth, k, chunk) for k in range(total // chunk)]
                rows = np.array([r for part in pool.map(simulate, tasks) for r in part])
                entry[truth] = {"simulations": len(rows), "failed": total - len(rows)}
                for i, name in enumerate(("evolution", "phantom")):
                    entry[truth] |= {
                        f"{name}: share at least as large as observed": float(np.mean(rows[:, i] >= observed[name])),
                        f"{name}: quantiles 50, 95, 99.73": np.quantile(rows[:, i], [0.5, 0.95, 0.9973]).tolist(),
                    }
                entry[truth]["phantom statistic"] = np.round(np.sort(rows[:, 1]), 3).tolist()
                shares = [entry[truth][f"{n}: share at least as large as observed"] for n in ("evolution", "phantom")]
                say(sample, truth, observed, "shares", shares)
            out["chance"][sample] = entry
            write("spectra", out)


def main() -> None:
    start = time.time()
    study = Study()
    out: dict = {"camb": camb.__version__, "fits": {v: {} for v in VARIANTS}, "twins": {}, "chance": {}}

    def say(*text) -> None:
        print(f"[{time.time() - start:6.0f} s]", *text, flush=True)

    # the microwave background alone, with a free strength of the smoothing, against the numbers of Planck
    r = study.reference
    rows = study.residuals.in_use["spectra, free smoothing"]
    columns = np.hstack([r.nuisance, r.main])[rows]
    covariance = np.linalg.inv(columns.T @ columns)
    shift = -covariance @ columns.T @ r.rest[rows]
    out["checks"] = {
        "LCDM, spectra alone: strength of the smoothing and its error": [
            float(1.0 + shift[4]),
            float(covariance[4, 4] ** 0.5),
        ],
        "published": [1.180, 0.065],
    }
    say(out["checks"])
    if "chance" in sys.argv[1:]:  # the simulations alone, for the fits on record
        chance(study, json.loads((RESULTS / "spectra.json").read_text(encoding="utf-8")), say)
        return

    fields = {}
    for sample in CURRENT:
        lcdm = {v: study.solve(sample, v, "LCDM", study.reference)[0] for v in VARIANTS}
        near = {}
        for label, kind in (("w0wa", "w0wa"), ("best field", FIELD)):
            first, _ = study.solve(sample, ALL, kind, study.reference)
            near[label] = study.near(first)
            for v in VARIANTS:
                s, response = study.solve(sample, v, kind, near[label])
                entry = out["fits"][v].setdefault(sample, {"LCDM": described(lcdm[v], lcdm[v].chi2)})
                entry[label] = described(s, lcdm[v].chi2)
                if v == ALL:
                    fields[sample, label] = s, response
        for v in VARIANTS:
            entry = out["fits"][v][sample]
            statistic = entry["best field"]["chi2"] - entry["w0wa"]["chi2"]
            entry["phantom statistic"] = statistic
            entry["bound with three degrees of freedom"] = float(chi2_law.sf(max(statistic, 0.0), 3))
            say(
                f"{sample:12s} {v:42s} w0wa {entry['w0wa']['gain over LCDM']:6.2f} field {entry['best field']['gain over LCDM']:6.2f} "
                f"statistic {statistic:6.2f} smoothing {entry['LCDM']['strength of the smoothing']:.3f} "
                f"{entry['w0wa']['strength of the smoothing']:.3f} {entry['best field']['strength of the smoothing']:.3f}"
            )
        form, field = fields[sample, "w0wa"], fields[sample, "best field"]
        lowest = floor(study, sample, ALL, field[1], form[0].chi2)
        out["fits"][ALL][sample]["least w that does as well as w0wa"] = lowest
        # the twins: predictions of the best w0wa universe in place of the data
        truth = Truth(form[0].numbers, form[0].residuals)
        entry = {"w0, wa": [form[0].details["w0"], form[0].details["wa"]]}
        for label, kind in (("LCDM", "LCDM"), ("the closest field", FIELD)):
            twin, _ = study.solve(sample, ALL, kind, near["best field"] if kind == FIELD else study.reference, truth)
            entry[f"distance from {label}"] = float(np.sqrt(twin.chi2))
        delta = entry["distance from the closest field"]
        entry["largest power at 5 per cent false alarms"] = float(largest_power(delta, 0.05))
        entry["largest power at 0.27 per cent false alarms"] = float(largest_power(delta, 0.0027))
        out["twins"][sample] = entry
        say(sample, "floor", lowest, entry)
        write("spectra", out)
    # where the equations of a fluid can be integrated: does the prescription for the perturbations matter?
    s, response = fields["none", "best field"]
    ppf, fluid = (
        study.spectra(np.array(s.universe[:2]), s.universe.ln_dark, response, ALL, None, fluid=f)[0]
        for f in (False, True)
    )
    out["checks"]["chi2 of the best field without supernovae, PPF and fluid"] = [ppf, fluid]
    say("PPF and fluid", ppf, fluid, "calls of CAMB", study.boltzmann.calls)
    out["calls of CAMB"] = study.boltzmann.calls
    write("spectra", out)

    chance(study, out, say)


if __name__ == "__main__":
    main()
