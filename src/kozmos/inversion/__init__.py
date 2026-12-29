"""Inverse problems: what indirect measurements say about an unknown function, with and without smoothing.

Start with ``linear_data``. ``strict_range`` and ``confidence_limit`` answer a question about a function that is only
known to be positive, monotone or unimodal; ``tikhonov`` and ``backus_gilbert`` make a picture of it.
"""

from kozmos.inversion.smooth_solutions import SmoothSolution, backus_gilbert, tikhonov
from kozmos.inversion.strict_limits import (
    Limit,
    LinearData,
    confidence_limit,
    linear_data,
    smallest_chi_square,
    strict_range,
    uncovered,
)

__all__ = [
    "Limit",
    "LinearData",
    "SmoothSolution",
    "backus_gilbert",
    "confidence_limit",
    "linear_data",
    "smallest_chi_square",
    "strict_range",
    "tikhonov",
    "uncovered",
]
