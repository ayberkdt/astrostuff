"""What no analysis can do better, whatever method it uses.

Two universes g and f that predict data K g and K f are told apart by Gaussian data no better than their distance
delta = |K (g - f)| in standard deviations allows. From this follow, for a class of universes,

* the largest probability with which any test can recognize g and reject every member of the class (the distance is then
  the one to the closest member, the criterion of T-optimality in the design of experiments, [Dette2009]);
* the smallest expected length of any confidence set for a property L that is right with a given probability for
  *every* member of the class ([Armstrong2018]).

Both need only the function "how far can L move within a distance delta of g", which ``DistanceFit.extreme`` computes
for data without errors.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

from kozmos._sources import source

Array = NDArray[np.float64]


@source(
    "Dette2009",
    where="Eq. (2.4) and the text below it: the distance to the closest member of the other model governs the power "
    "(arXiv:0908.1912 page 4)",
    status="read",
    note="the power of the best test of two simple hypotheses at the distance delta (Neyman and Pearson)",
)
def largest_power(distance: ArrayLike, false_alarm: float = 0.05) -> Array:
    """Compute the largest probability to reject a class of universes when the truth lies outside at a given distance.

    P = Phi(delta - z),  Phi(z) = 1 - false_alarm.

    Parameters
    ----------
    distance : float or ndarray
        Distance delta of the truth from the closest member of the class, in standard deviations of the data.
    false_alarm : float
        Probability to reject that is accepted for a member of the class.

    Returns
    -------
    float or ndarray
        No test that keeps the false alarms below their limit for every member of the class exceeds this probability.

    Raises
    ------
    ValueError
        If the probability is not between 0 and 1 or a distance is negative.

    References
    ----------
    [Dette2009] Eq. (2.4).

    Validity
    --------
    Gaussian errors with a known covariance.

    Verification
    ------------
    tests/unit/test_information_limits.py: simulated likelihood-ratio tests of two hypotheses.
    """
    delta = np.asarray(distance, dtype=float)
    if not 0.0 < false_alarm < 1.0 or np.any(delta < 0.0):
        raise ValueError("the distance must not be negative and the false alarm rate must lie between 0 and 1")
    return norm.cdf(delta - norm.isf(false_alarm))[()]


@source(
    "Armstrong2018",
    where="Theorem 3.2: expected length of the shortest confidence set at a given member of a convex class "
    "(arXiv:1511.06028v4 page 20)",
    status="read",
    note="the formula of the source after one integration by parts; as a lower bound it holds for any class and any "
    "property, because it rests on pairs of members only",
)
def smallest_expected_length(distance: ArrayLike, width: ArrayLike, coverage: float = 0.95) -> float:
    """Bound from below the expected length of any confidence set that is right for every member of a class.

    E[length] >= int_0^inf phi(z - delta) W(delta) d delta,  Phi(z) = coverage.

    Parameters
    ----------
    distance : ndarray (N,)
        Distances delta > 0 from the assumed truth, in standard deviations of the data, in rising order.
    width : ndarray (N,)
        W(delta), the range of the property among the members of the class within this distance.
    coverage : float
        Probability to contain the true value that the set guarantees for every member.

    Returns
    -------
    float
        Smallest expected length, in the units of ``width``. For a property that data measure with the error sigma and
        a class without limits it is 3.33 sigma for a coverage of 95 per cent; the usual interval has 3.92 sigma.

    Raises
    ------
    ValueError
        If the arrays do not match, are not in rising order or do not reach far enough to decide the integral.

    References
    ----------
    [Armstrong2018] Theorem 3.2.

    Validity
    --------
    Gaussian errors with a known covariance. Between the given distances W is interpolated; beyond the last one it is
    kept constant, which can only lower the bound.

    Verification
    ------------
    tests/unit/test_information_limits.py: closed forms for a property without and with a limit; the sampled length of
    the usual interval.
    """
    delta, w = np.asarray(distance, dtype=float), np.asarray(width, dtype=float)
    if (
        delta.ndim != 1
        or delta.shape != w.shape
        or delta.size < 3
        or delta[0] <= 0.0
        or not np.all(np.diff(delta) > 0.0)
    ):
        raise ValueError("distance and width must be rising arrays of the same length")
    if np.any(np.diff(w) < -1e-6 * np.max(np.abs(w))):
        raise ValueError("the width cannot fall with the distance")
    if not 0.0 < coverage < 1.0:
        raise ValueError("the coverage must lie between 0 and 1")
    z = float(norm.ppf(coverage))
    if delta[-1] < z + 1.0:
        raise ValueError("the distances must reach at least one standard deviation beyond the quantile of the coverage")
    curve = PchipInterpolator(np.append(0.0, delta), np.append(0.0, w))
    x, weight = np.polynomial.legendre.leggauss(200)
    t = 0.5 * delta[-1] * (x + 1.0)
    inside = 0.5 * delta[-1] * float(np.sum(weight * norm.pdf(z - t) * curve(t)))
    return inside + float(w[-1]) * float(norm.sf(delta[-1] - z))
