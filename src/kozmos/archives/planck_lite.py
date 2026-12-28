"""The compressed likelihood of the Planck 2018 spectra: 613 bandpowers, foregrounds already marginalized.

The files are those of the public Planck likelihood ("plik-lite", release PR3), taken from the repository of
Prince and Dunkley at a fixed commit, together with their two Gaussian bins for the temperature below multipole 30. Nothing
is redistributed: the files are downloaded into a local cache with their SHA-256 digests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kozmos._sources import source
from kozmos.archives.cache import download
from kozmos.cosmology.cmb_likelihood import Bandpowers, bandpowers

Array = NDArray[np.float64]

PLANCK_LITE_URL = (
    "https://raw.githubusercontent.com/heatherprince/planck-lite-py/2c0d0f67e59ce781654cf62dd7fb10757b0e60be/data/"
)
PLANCK_LITE_FILES = (
    "planck2018_plik_lite/cl_cmb_plik_v22.dat",
    "planck2018_plik_lite/c_matrix_plik_v22.dat",
    "planck2018_plik_lite/blmin.dat",
    "planck2018_plik_lite/blmax.dat",
    "planck2018_low_ell/CTT_bin_low_ell_2018.dat",
)
_LOWEST = 30  # multipole of index 0 in the bin files
_BINS = {"TT": 215, "TE": 199, "EE": 199}
_LOW_BINS = ((2, 15), (16, 29))


@source(
    "PrinceDunkley2019",
    where="Section II.A: two low-l temperature bins, 2 <= l <= 15 and 16 <= l <= 29 (arXiv:1909.05869 page 2); file layout "
    "from planck_lite_py.py of the same authors",
    status="read",
    note="the covariance matrix is a Fortran record of 613 x 613 double-precision numbers of which one triangle is filled",
)
def read_planck_lite(
    folder: Path, spectra: tuple[str, ...] = ("TT", "TE", "EE"), low_multipoles: bool = True
) -> Bandpowers:
    """Read the bandpowers and their covariance matrix from the files of the Planck 2018 release.

    Parameters
    ----------
    folder : Path
        Directory that holds ``PLANCK_LITE_FILES``.
    spectra : tuple of str, optional
        Which of "TT", "TE", "EE" to use; default all.
    low_multipoles : bool, optional
        Add the two temperature bins below multipole 30 (default). They need "TT".

    Returns
    -------
    Bandpowers

    Raises
    ------
    ValueError
        If the covariance file does not have the expected size or an unknown spectrum is named.

    References
    ----------
    [PrinceDunkley2019] Section II.A.

    Validity
    --------
    Release PR3 (2018), 30 <= l <= 2508 for TT and 30 <= l <= 1996 for TE and EE. The polarization below l = 30 is not
    included; it is commonly replaced by a prior on the optical depth.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: a synthetic folder in the same layout; with the network, the log-likelihoods
    quoted by the source's code.
    """
    if not spectra or not set(spectra) <= set(_BINS):
        raise ValueError(f"spectra must be chosen from {tuple(_BINS)}")
    path = {Path(name).name: Path(folder) / name for name in PLANCK_LITE_FILES}
    values = np.loadtxt(path["cl_cmb_plik_v22.dat"])[:, 1]
    raw = path["c_matrix_plik_v22.dat"].read_bytes()
    n = values.size
    if n != sum(_BINS.values()) or len(raw) != 8 * n * n + 8 or int.from_bytes(raw[:4], "little") != 8 * n * n:
        raise ValueError("the covariance file is not a record of 613 x 613 double-precision numbers")
    lower = np.tril(np.frombuffer(raw[4:-4], dtype="<f8").reshape(n, n))
    covariance = lower + np.tril(lower, -1).T
    low = np.loadtxt(path["blmin.dat"]).astype(np.int64) + _LOWEST
    high = np.loadtxt(path["blmax.dat"]).astype(np.int64) + _LOWEST

    names = np.repeat(list(_BINS), list(_BINS.values()))
    first = np.concatenate([low[:count] for count in _BINS.values()])
    last = np.concatenate([high[:count] for count in _BINS.values()])
    keep = np.isin(names, spectra)
    names, first, last, values, covariance = (
        names[keep], first[keep], last[keep], values[keep], covariance[np.ix_(keep, keep)]
    )  # fmt: skip
    if low_multipoles and "TT" in spectra:
        table = np.loadtxt(path["CTT_bin_low_ell_2018.dat"])
        extended = np.zeros((values.size + 2, values.size + 2))
        extended[:2, :2] = np.diag(table[:, 2] ** 2)
        extended[2:, 2:] = covariance
        names = np.concatenate([["TT", "TT"], names])
        first = np.concatenate([[a for a, _ in _LOW_BINS], first])
        last = np.concatenate([[b for _, b in _LOW_BINS], last])
        values, covariance = np.concatenate([table[:, 1], values]), extended
    return bandpowers(tuple(str(x) for x in names), first, last, values, covariance)


@source(
    "PrinceDunkley2019",
    where="text after Eq. (1): the plik-lite spectra are estimates of the CMB bandpowers with the foregrounds already marginalized "
    "(arXiv:1909.05869 page 2), and the data directory of the authors' repository",
    status="read",
)
def load_planck_lite(
    cache: Path, spectra: tuple[str, ...] = ("TT", "TE", "EE"), low_multipoles: bool = True
) -> Bandpowers:
    """Read the compressed Planck 2018 bandpowers, downloading the files if needed.

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).
    spectra, low_multipoles
        As in ``read_planck_lite``.

    Returns
    -------
    Bandpowers

    References
    ----------
    [PrinceDunkley2019] text after Eq. (1).

    Validity
    --------
    As ``read_planck_lite``.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py (with the network).
    """
    for name in PLANCK_LITE_FILES:
        download(PLANCK_LITE_URL + name, Path(cache) / name, attribution="Planck Collaboration 2020 [Planck2020]")
    return read_planck_lite(cache, spectra, low_multipoles)
