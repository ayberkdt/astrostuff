"""Distance measurements for cosmology: DESI DR2 acoustic oscillations and five supernova samples.

The numbers are not redistributed. They are downloaded from the repositories in which the likelihood code Cobaya
keeps them, or from that of the authors (Union3.1), at fixed commits, and stored in a local cache with their SHA-256
digests. The DESI collaboration names the supernova repository as the source of its own analysis ([DESI2025DR2] Section
IV.C). The file formats were read from the files and from the likelihood code on 28 and 29 December 2026.

Two samples exist in two versions: Union3.1 replaces Union3, and DES-Dovekie replaces the original DES 5-year sample.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kozmos._sources import source
from kozmos.archives import pantheon
from kozmos.archives.cache import download
from kozmos.cosmology.distance_likelihood import BaoData, SupernovaData, supernova_data
from kozmos.io.fits import read_fits

Array = NDArray[np.float64]

BAO_URL = (
    "https://raw.githubusercontent.com/CobayaSampler/bao_data/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2/"
)
SUPERNOVA_URL = "https://raw.githubusercontent.com/CobayaSampler/sn_data/61d96434cafc2770928322c38e5a750e686368ae/"
UNION_URL = "https://raw.githubusercontent.com/rubind/union3_release/f5c387349b68f3535fdabf0fbc4f45cd407f9084/"
SUPERNOVA_FILES = {
    "union3": ("Union3/lcparam_full.txt", "Union3/mag_covmat.txt"),
    "union3_1": ("mu_mat_union3.1_UNITY1.7_template_cosmo=2_0_mu.fits",),
    "des_y5": ("DESY5/DES-SN5YR_HD.csv", "DESY5/covsys_000.txt"),
    "des_dovekie": ("DES-Dovekie/DES-Dovekie_HD.csv", "DES-Dovekie/covtot_inv_000.npz"),
}
SUPERNOVA_ATTRIBUTION = {
    "union3": "Rubin et al. 2023 [Rubin2023]",
    "union3_1": "Hoyt et al. 2026 [Hoyt2026]",
    "des_y5": "DES Collaboration 2024 [DES2024SN5YR]",
    "des_dovekie": "Popovic et al. 2025 [Popovic2025]",
}
SUPERNOVA_SAMPLES = ("pantheon_plus", *SUPERNOVA_FILES)


@source(
    "DESI2025DR2",
    where="Table IV (arXiv:2503.14738 page 14) and the machine-readable file desi_gaussian_bao_ALL_GCcomb",
    status="read",
    note="columns: redshift, value, name of the quantity (DV_over_rs, DM_over_rs, DH_over_rs)",
)
def load_desi_bao(cache: Path) -> BaoData:
    """Read the 13 acoustic-scale measurements of DESI DR2, downloading them if needed.

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).

    Returns
    -------
    BaoData

    References
    ----------
    [DESI2025DR2] Table IV.

    Validity
    --------
    All tracers combined, 0.295 <= z <= 2.33.

    Verification
    ------------
    tests/unit/test_distance_data.py: parser on synthetic files; with the network, the values of Table IV.
    """
    table, covariance = (
        download(BAO_URL + name, Path(cache) / name, attribution="DESI Collaboration 2025 [DESI2025DR2]")
        for name in ("desi_gaussian_bao_ALL_GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt")
    )
    return read_bao_table(table, covariance)


@source("DESI2025DR2", where="file format of desi_gaussian_bao_ALL_GCcomb_mean.txt", status="read")
def read_bao_table(table: Path, covariance: Path) -> BaoData:
    """Read a table with the columns redshift, value, quantity and its covariance matrix.

    Parameters
    ----------
    table, covariance : Path
        Text files; lines that start with # are comments.

    Returns
    -------
    BaoData

    References
    ----------
    [DESI2025DR2] data files.

    Validity
    --------
    Quantities named DV_over_rs, DM_over_rs and DH_over_rs.

    Verification
    ------------
    tests/unit/test_distance_data.py
    """
    rows = [
        line.split()
        for line in Path(table).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return BaoData(
        z=np.array([float(r[0]) for r in rows]),
        quantity=tuple(r[2].removesuffix("_over_rs") for r in rows),
        ratio=np.array([float(r[1]) for r in rows]),
        covariance=np.loadtxt(covariance, ndmin=2),
    )


def _square(path: Path) -> Array:
    """A covariance file: the size N, then N x N numbers."""
    flat = np.loadtxt(path).ravel()
    n = int(flat[0])
    if flat.size != n * n + 1:
        raise ValueError(f"expected {n * n + 1} numbers in {path.name}, read {flat.size}")
    return flat[1:].reshape(n, n)


def _csv_columns(path: Path, names: tuple[str, ...]) -> list[Array]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [np.array([float(row[name]) for row in rows]) for name in names]


@source("Rubin2023", where="files Union3/lcparam_full.txt and mag_covmat.txt of the sample", status="read")
def read_union3(table: Path, covariance: Path) -> SupernovaData:
    """Read the Union3 compressed Hubble diagram: 22 redshift nodes with their covariance.

    Parameters
    ----------
    table, covariance : Path
        ``lcparam_full.txt`` (columns name, zcmb, zhel, dz, mb, ...) and ``mag_covmat.txt``.

    Returns
    -------
    SupernovaData

    References
    ----------
    [Rubin2023] data files.

    Validity
    --------
    The nodes are the result of the hierarchical model of the source, not single supernovae.

    Verification
    ------------
    tests/unit/test_distance_data.py
    """
    rows = [
        line.split()
        for line in Path(table).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    column = [np.array([float(r[i]) for r in rows]) for i in (1, 2, 4)]
    return supernova_data(column[0], column[2], z_heliocentric=column[1], covariance=_square(Path(covariance)))


@source(
    "Hoyt2026",
    where="file mu_mat_union3.1_UNITY1.7_template_cosmo=2_0_mu.fits; its layout is described in the README of the "
    "repository rubind/union3_release",
    status="read",
)
def read_union3_1(table: Path) -> SupernovaData:
    """Read the Union3.1 compressed Hubble diagram: 22 redshift nodes and their inverse covariance in one image.

    Parameters
    ----------
    table : Path
        FITS image: the first row holds the redshifts, the first column the distance moduli, the rest C^-1.

    Returns
    -------
    SupernovaData

    Raises
    ------
    ValueError
        If the image is not square.

    References
    ----------
    [Hoyt2026] data file.

    Validity
    --------
    Replaces ``read_union3``. The nodes are the result of the hierarchical model of the source, not single supernovae.

    Verification
    ------------
    tests/unit/test_distance_data.py
    """
    image, _ = read_fits(table)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"expected a square image, read {image.shape}")
    return supernova_data(image[0, 1:], image[1:, 0], inverse_covariance=image[1:, 1:])


@source("DES2024SN5YR", where="files DESY5/DES-SN5YR_HD.csv and covsys_000.txt of the sample", status="read")
def read_des_y5(table: Path, covariance: Path) -> SupernovaData:
    """Read the DES 5-year sample: C = C_sys + diag(MUERR_FINAL^2).

    Parameters
    ----------
    table, covariance : Path
        ``DES-SN5YR_HD.csv`` (columns zHD, zHEL, MU, MUERR_FINAL) and ``covsys_000.txt``.

    Returns
    -------
    SupernovaData

    References
    ----------
    [DES2024SN5YR] data files.

    Validity
    --------
    The original calibration; ``read_des_dovekie`` is the recalibrated sample that replaces it.

    Verification
    ------------
    tests/unit/test_distance_data.py
    """
    z, z_hel, mu, sigma = _csv_columns(Path(table), ("zHD", "zHEL", "MU", "MUERR_FINAL"))
    return supernova_data(z, mu, z_heliocentric=z_hel, covariance=_square(Path(covariance)) + np.diag(sigma**2))


@source("Popovic2025", where="files DES-Dovekie_HD.csv and covtot_inv_000.npz of the sample", status="read")
def read_des_dovekie(table: Path, inverse_covariance: Path) -> SupernovaData:
    """Read the recalibrated DES sample: the inverse of the total covariance is stored as its upper triangle.

    Parameters
    ----------
    table, inverse_covariance : Path
        ``DES-Dovekie_HD.csv`` (columns zHD, zHEL, MU) and ``covtot_inv_000.npz`` (arrays nsn and cov).

    Returns
    -------
    SupernovaData

    References
    ----------
    [Popovic2025] data files.

    Validity
    --------
    Statistical and systematic errors combined.

    Verification
    ------------
    tests/unit/test_distance_data.py
    """
    z, z_hel, mu = _csv_columns(Path(table), ("zHD", "zHEL", "MU"))
    with np.load(inverse_covariance) as stored:
        triangle = np.asarray(stored["cov"], dtype=float)
    n = z.size
    if triangle.shape != (n * (n + 1) // 2,):
        raise ValueError(f"expected the {n * (n + 1) // 2} numbers of an upper triangle, read {triangle.shape}")
    matrix = np.zeros((n, n))
    matrix[np.triu_indices(n)] = triangle
    matrix += np.triu(matrix, 1).T
    return supernova_data(z, mu, z_heliocentric=z_hel, inverse_covariance=matrix)


@source(
    "DESI2025DR2",
    where="Section IV.C: the samples Pantheon+, Union3 and DESY5 (arXiv:2503.14738 page 18)",
    status="read",
    note="des_dovekie [Popovic2025] and union3_1 [Hoyt2026] appeared after the source. Pantheon+ is cut at z > 0.01 and keeps the Cepheid hosts "
    "above that redshift, as the likelihood code Cobaya does",
)
def load_supernovae(sample: str, cache: Path) -> SupernovaData:
    """Read a supernova sample, downloading it if needed.

    Parameters
    ----------
    sample : str
        "pantheon_plus", "union3", "union3_1", "des_y5" or "des_dovekie".
    cache : Path
        Directory for the files; Pantheon+ goes to its subdirectory ``pantheon``.

    Returns
    -------
    SupernovaData

    References
    ----------
    [DESI2025DR2] Section IV.C.

    Validity
    --------
    The samples share supernovae; they must not be combined with each other.

    Verification
    ------------
    tests/unit/test_distance_data.py (with the network: number of rows); projects/dark_energy/symmetric_analysis.py:
    the published fits of the source.
    """
    cache = Path(cache)
    if sample == "pantheon_plus":
        raw = pantheon.load(cache / "pantheon")
        keep = raw.columns["zHD"] > 0.01
        return supernova_data(
            raw.columns["zHD"][keep],
            raw.columns["m_b_corr"][keep],
            z_heliocentric=raw.columns["zHEL"][keep],
            covariance=raw.covariance[np.ix_(keep, keep)],
        )
    if sample not in SUPERNOVA_FILES:
        raise ValueError(f"unknown sample {sample!r}; expected one of {SUPERNOVA_SAMPLES}")
    url = UNION_URL if sample == "union3_1" else SUPERNOVA_URL
    files = [
        download(url + name, cache / name, attribution=SUPERNOVA_ATTRIBUTION[sample])
        for name in SUPERNOVA_FILES[sample]
    ]
    if sample == "union3_1":
        return read_union3_1(*files)
    reader = {"union3": read_union3, "des_y5": read_des_y5, "des_dovekie": read_des_dovekie}[sample]
    return reader(*files)
