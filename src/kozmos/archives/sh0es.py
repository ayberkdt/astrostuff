"""The distance ladder of the SH0ES team in the form of its equations: 3130 Cepheids, 77 supernovae in 37 galaxies, 277 beyond.

The three files of the release (data vector, equation matrix, covariance matrix) are downloaded from the repository
of the authors at a fixed commit and stored in a local cache with their SHA-256 digests. Nothing is redistributed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kozmos._sources import source
from kozmos.archives.cache import download
from kozmos.cosmology.distance_ladder import CEPHEIDS, HUBBLE, SLOPE, DistanceLadder
from kozmos.io.fits import read_fits

_COMMIT = "82af1443540fa9e046c317545c9b93cbbad573f8"
SH0ES_FILES = {
    "ally_shoes_ceph_topantheonwt6.0_112221.fits": "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/",
    "alll_shoes_ceph_topantheonwt6.0_112221.fits": "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/",
    "allc_shoes_ceph_topantheonwt6.0_112221.fits": "https://media.githubusercontent.com/media/PantheonPlusSH0ES/DataRelease/",
}
# order of the first 37 columns: that of the galaxies in table 2 of the source
SH0ES_HOSTS = (
    "M101 M1337 N0691 N1015 N0105 N1309 N1365 N1448 N1559 N2442 N2525 N2608 N3021 N3147 N3254 N3370 N3447 N3583 N3972 "
    "N3982 N4038 N4424 N4536 N4639 N4680 N5468 N5584 N5643 N5728 N5861 N5917 N7250 N7329 N7541 N7678 N0976 U9391"
).split()
_OTHERS = ("N4258", CEPHEIDS, "LMC", "M31", SLOPE, "supernova", "metallicity", "unused", "zero point", HUBBLE)


@source(
    "Riess2022",
    where="section 2.1: the vector q (arXiv:2112.04510 page 12); README.md in the directory SH0ES_Data of the release: "
    "the three files, and the slope of -3.285 that was subtracted",
    status="read",
    note="the distances of NGC 4258 and the LMC are differences from their values from geometry",
)
def load_sh0es_ladder(cache: Path) -> DistanceLadder:
    """Read the equations of the SH0ES distance ladder, downloading them if needed.

    Parameters
    ----------
    cache : Path
        Directory for the files (kept out of version control); 49 MB.

    Returns
    -------
    DistanceLadder

    References
    ----------
    [Riess2022] section 2.1 and data release.

    Validity
    --------
    The release of May 2022, baseline fit. Later photometry with the James Webb Space Telescope is not included.

    Verification
    ------------
    tests/unit/test_distance_ladder.py: with the network, the Hubble constant and the anchors of the source.
    """
    parts = []
    for name, base in SH0ES_FILES.items():
        url = f"{base}{_COMMIT}/SH0ES_Data/{name}"
        parts.append(read_fits(download(url, Path(cache) / name, attribution="Riess et al. 2022 [Riess2022]"))[0])
    data, design, covariance = (np.asarray(p, dtype=float) for p in parts)
    if design.shape[0] < design.shape[1]:
        design = design.T
    return DistanceLadder(data.ravel(), design, covariance, (*SH0ES_HOSTS, *_OTHERS), removed_slope=-3.285)
