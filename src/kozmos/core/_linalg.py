"""Singular values that do not depend on the luck of one LAPACK driver."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray


def svd(a: NDArray, *, full_matrices: bool = True, compute_uv: bool = True) -> Any:
    """``numpy.linalg.svd``, and the QR iteration (LAPACK gesvd) where its divide and conquer (gesdd) does not converge.

    gesdd gives up on some finite matrices with many singular values at the level of rounding, which is what a search for a
    null space produces; whether it does depends on the BLAS and on its number of threads. gesvd is slower and solves them.
    A matrix with a number that is not finite has no singular values: the error of numpy stays.
    """
    try:
        return np.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        if not np.all(np.isfinite(a)):
            raise
        return scipy.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")
