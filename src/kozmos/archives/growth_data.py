"""Growth of structure measured by the Sloan Digital Sky Survey, 0.15 <= z <= 1.48.

The four most precise measurements come with the covariance matrix of the distances from the same galaxies; the files are
downloaded from the repository in which the likelihood code Cobaya keeps them, at a fixed commit. Two weaker ones, whose
likelihoods are not Gaussian, are taken from the table of the paper.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kozmos._sources import source
from kozmos.archives.cache import download
from kozmos.cosmology.growth_likelihood import GrowthData

SDSS_URL = "https://raw.githubusercontent.com/CobayaSampler/bao_data/bb0c1c9009dc76d1391300e169e8df38fd1096db/"
SDSS_FILES = (
    ("sdss_DR16_BAOplus_LRG_FSBAO_DMDHfs8.dat", "sdss_DR16_BAOplus_LRG_FSBAO_DMDHfs8_covtot.txt"),
    ("sdss_DR16_BAOplus_QSO_FSBAO_DMDHfs8.dat", "sdss_DR16_BAOplus_QSO_FSBAO_DMDHfs8_covtot.txt"),
)
_FROM_TABLE = ((0.15, 0.53, 0.16), (0.85, 0.315, 0.095))  # main galaxy sample and emission-line galaxies


@source(
    "Alam2021",
    where="files sdss_DR16_BAOplus_*_FSBAO_DMDHfs8 of the release: redshift, value, name of the quantity",
    status="read",
    note="the block of the covariance matrix that belongs to f sigma_8 is the covariance after marginalizing over the distances",
)
def read_growth_table(table: Path, covariance: Path) -> GrowthData:
    """Read the growth measurements of a file that holds distances and f sigma_8 with a common covariance matrix.

    Parameters
    ----------
    table, covariance : Path
        Text files; the quantity in the third column is "f_sigma8" for the rows used here.

    Returns
    -------
    GrowthData
        The rows with f sigma_8, marginalized over the distances.

    Raises
    ------
    ValueError
        If the file has no such row.

    References
    ----------
    [Alam2021] Table III.

    Validity
    --------
    Gaussian likelihoods.

    Verification
    ------------
    tests/unit/test_growth_likelihood.py
    """
    rows = [line.split() for line in Path(table).read_text(encoding="utf-8").splitlines() if line.strip()]
    keep = [i for i, row in enumerate(rows) if row[2] == "f_sigma8"]
    if not keep:
        raise ValueError(f"no f_sigma8 in {Path(table).name}")
    matrix = np.loadtxt(covariance, ndmin=2)
    return GrowthData(
        z=np.array([float(rows[i][0]) for i in keep]),
        f_sigma8=np.array([float(rows[i][1]) for i in keep]),
        covariance=matrix[np.ix_(keep, keep)],
    )


@source("Alam2021", where="Table III, BAO+RSD measurements (arXiv:2007.08991 page 13)", status="read")
def load_sdss_growth(cache: Path) -> GrowthData:
    """Read six measurements of f sigma_8 from the Sloan Digital Sky Survey, downloading the files if needed.

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).

    Returns
    -------
    GrowthData
        At z = 0.15, 0.38, 0.51, 0.698, 0.85 and 1.48.

    References
    ----------
    [Alam2021] Table III.

    Validity
    --------
    The galaxies overlap in volume with those of DESI: do not combine the distances of both. The values at z = 0.15 and 0.85
    are Gaussian approximations to wider likelihoods, treated as independent.

    Verification
    ------------
    tests/unit/test_growth_likelihood.py (with the network).
    """
    parts = []
    for names in SDSS_FILES:
        paths = [download(SDSS_URL + n, Path(cache) / n, attribution="Alam et al. 2021 [Alam2021]") for n in names]
        parts.append(read_growth_table(*paths))
    parts += [GrowthData(np.array([z]), np.array([v]), np.array([[s**2]])) for z, v, s in _FROM_TABLE]
    z = np.concatenate([p.z for p in parts])
    values = np.concatenate([p.f_sigma8 for p in parts])
    covariance = np.zeros((z.size, z.size))
    start = 0
    for p in parts:
        covariance[start : start + len(p), start : start + len(p)] = p.covariance
        start += len(p)
    order = np.argsort(z)
    return GrowthData(z[order], values[order], covariance[np.ix_(order, order)])
