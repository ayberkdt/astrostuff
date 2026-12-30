"""Data, reference models and small tools shared by the scripts of this project."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import kozmos
from kozmos.archives.distance_data import load_desi_bao, load_supernovae
from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE, CMB_PRIOR_MEAN, neutrino_density_h2
from kozmos.limits import DistanceData, DistanceFit, supernova_nodes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw"
CACHE = RAW / "distance_data"
RESULTS = HERE / "results"

NEUTRINO_MATTER = float(neutrino_density_h2(0.0) - 2.0 / 3.0 * neutrino_density_h2(0.0, (0.0, 0.0, 0.0)))
# The third mean of the compressed prior of DESI is Omega_m h^2 with neutrinos: 0.02223 + 0.1192 = 0.1414 in table I of
# [Lemos2023], against 0.14208 as printed. The class of histories needs baryons and dark matter alone.
CMB = {
    "corrected": (CMB_PRIOR_MEAN - np.array([0.0, 0.0, NEUTRINO_MATTER]), CMB_PRIOR_COVARIANCE),
    "as printed": (CMB_PRIOR_MEAN, CMB_PRIOR_COVARIANCE),
}
SAMPLES = {
    "none": None,
    "Pantheon+": "pantheon_plus",
    "Union3.1": "union3_1",
    "DES-Dovekie": "des_dovekie",
    "Union3": "union3",
    "DES-SN5YR": "des_y5",
}
CURRENT = ("none", "Pantheon+", "Union3.1", "DES-Dovekie")  # the other two are superseded by their authors
_NODES: dict[tuple[str, int], object] = {}


def supernovae(name: str, nodes: int = 30):
    """A supernova sample reduced to its nodes, or None."""
    if SAMPLES[name] is None:
        return None
    if (name, nodes) not in _NODES:
        key = SAMPLES[name]
        _NODES[name, nodes] = supernova_nodes(load_supernovae(key, RAW if key == "pantheon_plus" else CACHE), nodes)
    return _NODES[name, nodes]


def distance_fit(name: str = "none", *, prior: str | None = "corrected", nodes: int = 30, **options) -> DistanceFit:
    """DESI DR2, a supernova sample and the compressed microwave background with a class of histories."""
    return DistanceFit(
        bao=load_desi_bao(CACHE), supernovae=supernovae(name, nodes), cmb=CMB[prior] if prior else None, **options
    )


# ---- models with a formula ---------------------------------------------------------------------------------------------


def w0wa_density(known_today: float, h: float, w0: float, wa: float):
    """X(z) of w = w0 + wa z / (1 + z) in units of (100 km/s/Mpc)^2."""
    today = h * h - known_today
    return lambda z: today * (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))


def model_point(fit: DistanceFit, p) -> tuple[object, np.ndarray]:
    """Setting and point of the flat model p = (y1, y2, h, w0, wa); w0 = -1 and wa = 0 if absent."""
    setting = fit.setting(p[:2])
    w0, wa = (p[3], p[4]) if len(p) == 5 else (p[3], 0.0) if len(p) == 4 else (-1.0, 0.0)
    known_today = float(setting.region.known[0]) / setting.unit
    return setting, fit.point_of(setting, w0wa_density(known_today, p[2], w0, wa))


def _root(precision: np.ndarray) -> np.ndarray:
    value, vector = np.linalg.eigh(precision)
    good = value > 1e-10 * value[-1]
    return (vector[:, good] * np.sqrt(value[good])).T


class ModelFit:
    """Least-squares fits of flat models with constant w0 and wa to the data of a ``DistanceFit``."""

    def __init__(self, fit: DistanceFit) -> None:
        self.fit = fit
        self.bao_root = np.linalg.inv(np.linalg.cholesky(fit.bao.covariance)) if fit.bao is not None else None
        self.sn_root = _root(fit.supernovae.precision) if fit.supernovae is not None else None
        self.cmb_root = np.linalg.inv(np.linalg.cholesky(fit.cmb[1])) if fit.cmb is not None else None

    def residuals(self, p, data: DistanceData) -> np.ndarray:
        setting, point = model_point(self.fit, p)
        expected = self.fit.predicted(setting, point, p[:2])
        parts = []
        if self.bao_root is not None:
            parts.append(self.bao_root @ (expected.bao - data.bao))
        if self.sn_root is not None:
            parts.append(self.sn_root @ (expected.supernovae - data.supernovae))
        parts.append(self.cmb_root @ (expected.cmb - data.cmb))
        return np.concatenate(parts)

    def best(self, extra: int, data: DistanceData | None = None, starts=None) -> tuple[float, np.ndarray]:
        """Smallest chi-square and parameters with 0 (LCDM), 1 (constant w) or 2 (w0, wa) extra parameters."""
        data = self.fit.data if data is None else data
        starts = starts or {0: [[]], 1: [[-0.95]], 2: [[-0.85, -0.5], [-0.5, -1.5]]}[extra]
        low, high = [-8.0, -8.0, 0.45, -3.0, -5.0][: 3 + extra], [8.0, 8.0, 0.95, 1.0, 2.5][: 3 + extra]
        best = None
        for start in starts:
            found = least_squares(
                self.residuals, [0.0, -0.5, 0.68, *start], args=(data,), bounds=(low, high),
                x_scale=[1.0, 1.0, 0.01, 0.1, 0.5][: 3 + extra], xtol=1e-9, ftol=1e-9, gtol=1e-9,
            )  # fmt: skip
            if best is None or 2.0 * found.cost < best[0]:
                best = (2.0 * float(found.cost), found.x)
        return best


def write(name: str, content: dict) -> None:
    """Store a result with the versions it was made with."""
    RESULTS.mkdir(exist_ok=True)
    record = {
        "made with": {
            "kozmos": kozmos.__version__, "python": platform.python_version(), "numpy": np.__version__,
            "sha256 of the library modules": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                for p in sorted((ROOT / "src" / "kozmos" / "limits").glob("*.py"))
            },
        },
        **content,
    }  # fmt: skip
    text = json.dumps(record, indent=1, ensure_ascii=False, default=float) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8")
