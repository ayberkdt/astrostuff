"""Data and small tools shared by the scripts of this project."""

from __future__ import annotations

import json
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np

import kozmos
from kozmos.archives import pantheon
from kozmos.archives.distance_data import load_desi_bao
from kozmos.archives.ground_cmb import load_act_dr6, load_act_dr6_lensing, load_spt3g_d1
from kozmos.archives.planck_lite import load_planck_lite
from kozmos.archives.sh0es import load_sh0es_ladder
from kozmos.cosmology.cmb_likelihood import Bandpowers, LensingBandpowers, WindowedBandpowers, bandpowers
from kozmos.limits import SupernovaNodes, calibrated_supernova_nodes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = HERE / "results"


@lru_cache
def acoustic_oscillations():
    """The 13 distances of DESI DR2."""
    return load_desi_bao(RAW / "distance_data")


@lru_cache
def supernovae(calibrated: bool, nodes: int = 30) -> SupernovaNodes:
    """Pantheon+ above z = 0.01 with the 77 supernovae in galaxies with Cepheids, as distances in Mpc.

    Without the ladder the same supernovae give ratios of distances, because all Cepheid distances may then be wrong by
    one common factor. So the two versions differ by one measured number and by nothing else. The 77 must not be left out:
    they share errors with the others, and chi-square would change by 1.2 for that reason alone.
    """
    if not calibrated:
        return supernovae(True, nodes).with_unknown_luminosity()
    table = pantheon.load(RAW / "pantheon")
    c = table.columns
    near = c["IS_CALIBRATOR"] == 1
    keep = np.flatnonzero(near | (c["zHD"] > 0.01))
    known = np.where(near, c["CEPH_DIST"], np.nan)
    return calibrated_supernova_nodes(
        c["zHD"][keep], c["m_b_corr"][keep], table.covariance[np.ix_(keep, keep)], known[keep],
        z_heliocentric=c["zHEL"][keep], nodes=nodes,
    )  # fmt: skip


@lru_cache
def planck(large_scales_only: bool = False) -> Bandpowers:
    """The 613 bandpowers of Planck 2018 above multipole 30, or those up to l = 1000 (TT) and 600 (TE, EE)."""
    data = load_planck_lite(RAW / "planck_lite", low_multipoles=False)
    if not large_scales_only:
        return data
    names = np.array(data.spectrum)
    keep = np.flatnonzero(data.last <= np.where(names == "TT", 1000, 600))
    root = np.linalg.inv(data.whitening)
    covariance = (root @ root.T)[np.ix_(keep, keep)]
    return bandpowers(tuple(names[keep].tolist()), data.first[keep], data.last[keep], data.value[keep], covariance)


@lru_cache
def ground() -> tuple[WindowedBandpowers, WindowedBandpowers]:
    """The bandpowers of ACT DR6 and SPT-3G D1 up to l = 3000, where the lensing by small structures does not matter yet."""
    limits = dict.fromkeys(("TT", "TE", "EE"), (0.0, 3000.0))
    return load_act_dr6(RAW / "act_dr6").select(**limits), load_spt3g_d1(RAW / "spt3g_d1").select(**limits)


@lru_cache
def lensing_map() -> LensingBandpowers:
    """The spectrum of the lenses in the map of ACT DR6, ten bandpowers between the multipoles 40 and 763."""
    return load_act_dr6_lensing(RAW / "act_dr6_lensing")


@lru_cache
def ladder():
    """The SH0ES distance ladder of 2022."""
    return load_sh0es_ladder(RAW / "sh0es")


def write(name: str, content: dict) -> None:
    """Store a result with the versions it was made with."""
    RESULTS.mkdir(exist_ok=True)
    made = {"kozmos": kozmos.__version__, "python": platform.python_version(), "numpy": np.__version__}

    def plain(value):
        return value.tolist() if isinstance(value, np.ndarray) else float(value)

    text = json.dumps({"made with": made, **content}, indent=1, ensure_ascii=False, default=plain) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8")


def read(name: str) -> dict:
    """Read a stored result."""
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
