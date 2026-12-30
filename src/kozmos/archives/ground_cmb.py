"""Spectra of the microwave background from telescopes on the ground: ACT DR6 and SPT-3G D1, foregrounds already marginalized.

``load_act_dr6_lensing`` reads the spectrum of the lenses from the map that ACT made of them.

Both collaborations publish a "lite" likelihood: bandpowers of the temperature and the polarization, their covariance
matrix and a window function for every bandpower. The files are downloaded at fixed commits from two public
repositories, those of the likelihood code candl, and stored in a local cache with their SHA-256 digests. Nothing is
redistributed.

How to combine them. The two fields hardly overlap, and the collaborations treat them as independent. Planck saw both
fields; to avoid counting the same sky twice, its spectra are used only below multipole 1000 (TT) and 600 (TE, EE) in
such combinations ([Louis2025] section 6.3, [Camphuis2025] section VII.A).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kozmos._sources import source
from kozmos.archives.cache import download
from kozmos.cosmology.cmb_likelihood import (
    SPECTRA,
    LensingBandpowers,
    WindowedBandpowers,
    lensing_bandpowers,
    windowed_bandpowers,
)

_RAW = "https://raw.githubusercontent.com/"
_CANDL = _RAW + "Lbalkenhol/candl_data/c4eb8fbc5b0eb259ba487494b3cff918eac5c47a/candl_data/"
ACT_DR6_URL = _CANDL + "ACT_DR6_CMB_only_v0/"
ACT_DR6_LENSING_URL = _CANDL + "ACT_DR6_Lens_v1/"
SPT3G_D1_URL = (
    _RAW
    + "SouthPoleTelescope/spt_candl_data/f22611a9671d50af6135f048a2ea3f43ef4c2f62/spt_candl_data/SPT3G_D1_TnE_v0/lite/"
)
_WINDOWS = "windows/{}_lxl_window_functions.txt"


def _read(folder: Path, name: str, windows: dict[str, str], **options: float) -> WindowedBandpowers:
    """Bandpowers from a folder with ``<name>_bdp.txt``, ``<name>_cov.txt`` and one table of windows for each spectrum."""
    tables, names = [], []
    for spectrum in SPECTRA:
        table = np.loadtxt(folder / windows[spectrum])
        multipole = table[:, 0].astype(np.int64)
        block = np.zeros((table.shape[1] - 1, int(multipole[-1]) + 1))
        block[:, multipole] = table[:, 1:].T
        tables.append(block)
        names += [spectrum] * block.shape[0]
    return windowed_bandpowers(
        tuple(names), np.vstack(tables), np.loadtxt(folder / f"{name}_bdp.txt"), np.loadtxt(folder / f"{name}_cov.txt"),
        **options,
    )  # fmt: skip


@source(
    "Louis2025",
    where="section 6.2: 45 bandpowers in each of TT, TE and EE (arXiv:2503.14452 page 26); the files and the prior "
    "A = 1 +- 0.003 from ACT_DR6_CMB_only.yaml in the repository Lbalkenhol/candl_data (MIT licence)",
    status="read",
    note="the tables of the windows for TT, TE and EE are the same file there, so it is downloaded once",
)
def load_act_dr6(cache: Path) -> WindowedBandpowers:
    """Read the bandpowers of the Atacama Cosmology Telescope, data release 6, downloading them if needed (10 MB).

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).

    Returns
    -------
    WindowedBandpowers
        135 bandpowers between multipoles 600 and 6126.

    References
    ----------
    [Louis2025] section 6.2.

    Validity
    --------
    A quarter of the sky. With Planck, use Planck below multipole 1000 (TT) and 600 (TE, EE) only. Beyond multipole 3000
    the lensed spectra depend on how matter clusters on small scales.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: with the network, the chi-square of the test spectrum that is published with the data.
    """
    folder, name = Path(cache), "ACT_DR6_CMB_only"
    windows = _WINDOWS.format("TT")
    for file in (f"{name}_bdp.txt", f"{name}_cov.txt", windows):
        download(ACT_DR6_URL + file, folder / file, attribution="Louis et al. 2025 [Louis2025]")
    return _read(folder, name, dict.fromkeys(SPECTRA, windows), calibration_error=0.003)


@source(
    "Camphuis2025",
    where="section V.D: the CMB-only likelihood with 196 bandpowers; Eq. (42): beta = -0.0004826 (arXiv:2506.20707 "
    "pages 26, 28); the files and the prior T = 1 +- 0.0036 from SPT3G_D1_TnE_lite.yaml in the repository "
    "SouthPoleTelescope/spt_candl_data",
    status="read",
)
def load_spt3g_d1(cache: Path) -> WindowedBandpowers:
    """Read the bandpowers of the South Pole Telescope, SPT-3G seasons 2019 and 2020, downloading them if needed (22 MB).

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).

    Returns
    -------
    WindowedBandpowers
        52 bandpowers of TT between multipoles 400 and 3000, 72 each of TE and EE between 400 and 4000.

    References
    ----------
    [Camphuis2025] section V.D, Eq. (42).

    Validity
    --------
    Four per cent of the sky. The compressed data are meant to be used whole; for one of the three spectra alone the
    collaboration recommends its likelihood of the single frequencies.

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: with the network, the likelihood of the test spectrum that is published with the data.
    """
    folder, name = Path(cache), "SPT3G_D1_TnE_lite"
    windows = {spectrum: _WINDOWS.format(spectrum) for spectrum in SPECTRA}
    for file in (f"{name}_bdp.txt", f"{name}_cov.txt", *windows.values()):
        download(SPT3G_D1_URL + file, folder / file, attribution="SPT-3G Collaboration 2025 [Camphuis2025]")
    return _read(folder, name, windows, aberration=-0.0004826, calibration_error=0.0036)


@source(
    "Qu2024",
    where="table 4: ten bandpowers between the multipoles 40 and 763 (arXiv:2304.05202 page 36); section 9.1: the errors include "
    "those of the spectra that calibrate the map (page 37)",
    status="read",
    note="version 1.2 of the data as in the repository Lbalkenhol/candl_data (MIT licence); 792 simulations according to "
    "ACT_DR6_KK_lens_only.yaml there",
)
def load_act_dr6_lensing(cache: Path) -> LensingBandpowers:
    """Read the spectrum of the lensing map of the Atacama Cosmology Telescope, data release 6, downloading it if needed.

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control).

    Returns
    -------
    LensingBandpowers
        Ten bandpowers of C_L^kappa between multipoles 40 and 763.

    References
    ----------
    [Qu2024] table 4, section 9.1.

    Validity
    --------
    A quarter of the sky, 2.3 % in the amplitude. The covariance matrix is the one for use without corrections of the
    calibration; it is slightly wider than needed if spectra of the microwave background are fitted at the same time.
    The lensing spectrum of SPT-3G D1 is not offered here: its authors have withdrawn the likelihood because of an error in
    it (repository spt_candl_data, version 3.0.1 of 28 September 2026).

    Verification
    ------------
    tests/unit/test_cmb_likelihood.py: with the network, the numbers of table 4 and the amplitude of Eq. (46).
    """
    folder, windows = Path(cache), "windows/kk_window_functions.txt"
    names = ("ACT_DR6_kk_bdp.txt", "ACT_DR6_kk_cov_lens_only.txt", windows)
    for file in names:
        download(ACT_DR6_LENSING_URL + file, folder / file, attribution="Qu et al. 2024 [Qu2024]")
    value, covariance, table = (np.loadtxt(folder / file) for file in names)
    multipole = table[:, 0].astype(np.int64)
    window = np.zeros((table.shape[1] - 1, int(multipole[-1]) + 1))
    window[:, multipole] = table[:, 1:].T
    return lensing_bandpowers(window, value, covariance, simulations=792)
