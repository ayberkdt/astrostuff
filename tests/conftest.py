"""A comparison that cannot fail is an error.

``pytest.approx(x, rel=1e-4)`` also allows an absolute difference of 1e-12. For the density of a halo in kg/m^3 or a cross
section in m^2 that is more than the number itself, and the test passes whatever the function returns. More than a hundred
comparisons in these tests were of that kind, some of them written by people who knew about it. So whoever writes a relative
tolerance has to write the absolute one too wherever it would decide; ``abs=0.0`` if none is meant.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

_Scalar = type(pytest.approx(1.0))
_UNWRITTEN = getattr(_Scalar, "DEFAULT_ABSOLUTE_TOLERANCE", 0.0)
_compare = _Scalar.__eq__


def _equal(self, actual) -> bool:
    """The comparison of pytest, after a look at who decides."""
    if self.rel is not None and self.abs is None and isinstance(self.expected, int | float | complex | np.number):
        size = abs(self.expected)
        if 0.0 < size < math.inf and float(self.rel) * size < _UNWRITTEN:
            raise AssertionError(
                f"approx({self.expected}, rel={self.rel}) also allows a difference of {_UNWRITTEN}, which is more; "
                "write abs=0.0, or the absolute tolerance that is meant"
            )
    return _compare(self, actual)


_Scalar.__eq__ = _equal
