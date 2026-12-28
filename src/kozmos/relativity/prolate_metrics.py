"""Vacuum spacetimes of deformed bodies: the Zipoy-Voorhees and the Tomimatsu-Sato metric.

The Kerr metric is the only regular black hole in vacuum. Other stationary, axisymmetric solutions of the vacuum equations
exist; they have naked singularities but the fields of bodies with other multipole moments, and serve as test cases for the
statement that a compact object is a Kerr black hole. In the prolate spheroidal coordinates x > 1, -1 < y < 1 they are
rational functions:

- ``zipoy_voorhees_metric``: static, deformation delta; delta = 1 is Schwarzschild with r = M (x + 1), cos(theta) = y;
- ``tomimatsu_sato_metric``: rotating, delta = 2, parameters p^2 + q^2 = 1; q = 0 is Zipoy-Voorhees with delta = 2.

Coordinates (t, x, y, phi), geometric units, signature (-, +, +, +). Because the components are rational functions of
rational numbers, they are the natural test cases of ``kozmos.relativity.killing_exact``.
"""

from __future__ import annotations

from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.relativity.metrics import _coordinates, _zeros


@source(
    "KruglikovMatveev2012",
    where="the family of metrics in section 3 (arXiv:1111.4690 page 6); Eq. (1.1) is delta = 2",
    status="read",
    note="there with (x, y, phi, t) and M = 1, that is lengths in units of the half distance of the foci",
)
def zipoy_voorhees_metric(x: ArrayLike, delta: float = 2) -> NDArray:
    """Return the Zipoy-Voorhees metric (static, axisymmetric, vacuum) in prolate spheroidal coordinates.

    ds^2 = u^delta [(x^2 - y^2) ((x^2 - 1) / (x^2 - y^2))^(delta^2) (dx^2 / (x^2 - 1) + dy^2 / (1 - y^2))
           + (x^2 - 1) (1 - y^2) dphi^2] - u^-delta dt^2,   u = (x + 1) / (x - 1)

    Parameters
    ----------
    x : array_like, shape (4,)
        Event (t, x, y, phi); lengths in units of M / delta.
    delta : float, optional
        Deformation, default 2. 0 is flat space, 1 the Schwarzschild metric.

    Returns
    -------
    ndarray, shape (4, 4)
        Covariant components.

    References
    ----------
    [KruglikovMatveev2012] section 3.

    Validity
    --------
    x > 1, |y| < 1. x = 1 is singular unless delta is 0 or 1.

    Verification
    ------------
    tests/unit/test_prolate_metrics.py: the Ricci tensor vanishes; the invariants of Schwarzschild for delta = 1; no
    curvature for delta = 0.
    """
    arr = _coordinates(x)
    a, b = arr[1], arr[2]
    u = ((a + 1) / (a - 1)) ** delta
    radial, polar, difference = a**2 - 1, 1 - b**2, a**2 - b**2
    conformal = u * difference * (radial / difference) ** (delta * delta)
    g = _zeros(arr)
    g[0, 0] = -1 / u
    g[1, 1] = conformal / radial
    g[2, 2] = conformal / polar
    g[3, 3] = u * radial * polar
    return g


@source(
    "Vollmer2016",
    where="Eq. (8), (9a)-(9g): the metric of Tomimatsu and Sato for delta = 2 (arXiv:1602.08968 pages 8, 9)",
    status="read",
)
def tomimatsu_sato_metric(x: ArrayLike, p: float, q: float, kappa: float = 2) -> NDArray:
    """Return the Tomimatsu-Sato metric with delta = 2 (rotating, axisymmetric, vacuum).

    ds^2 = kappa^2 / f [e^(2 gamma) (x^2 - y^2) (dx^2 / (x^2 - 1) + dy^2 / (1 - y^2)) + (x^2 - 1) (1 - y^2) dphi^2]
           - f (dt - omega dphi)^2

    with f, e^(2 gamma), omega rational functions of x, y, p, q.

    Parameters
    ----------
    x : array_like, shape (4,)
        Event (t, x, y, phi).
    p, q : float
        p^2 + q^2 = 1 (checked). q is the angular momentum in units of the square of the mass.
    kappa : float, optional
        Scale of lengths, default 2.

    Returns
    -------
    ndarray, shape (4, 4)
        Covariant components.

    Raises
    ------
    ValueError
        If p^2 + q^2 is not 1.

    References
    ----------
    [Vollmer2016] Eq. (8), (9).

    Validity
    --------
    x > 1, |y| < 1, away from the ring singularity.

    Verification
    ------------
    tests/unit/test_prolate_metrics.py: the Ricci tensor vanishes; for q = 0 the components of ``zipoy_voorhees_metric``.
    """
    if abs(float(p) ** 2 + float(q) ** 2 - 1.0) > 1e-12:
        raise ValueError("p^2 + q^2 must be 1")
    arr = _coordinates(x)
    a, b = arr[1], arr[2]
    radial, polar, difference = a**2 - 1, 1 - b**2, a**2 - b**2
    mu = p**2 * radial**2 + q**2 * polar**2
    nu = 4 * a * (p * a**2 + 2 * a + p)
    sigma = 2 * p * q * difference
    tau = -4 * q / p * polar * (p * a + 1)
    top = mu**2 - radial * polar * sigma**2
    f = top / (mu**2 + mu * nu - polar * (radial * sigma**2 - sigma * tau))
    conformal = kappa**2 / f * top / (p**4 * difference**4) * difference
    omega = -kappa * polar * (radial * sigma * nu + mu * tau) / top
    g = _zeros(arr)
    g[0, 0] = -f
    g[0, 3] = g[3, 0] = f * omega
    g[1, 1] = conformal / radial
    g[2, 2] = conformal / polar
    g[3, 3] = kappa**2 / f * radial * polar - f * omega**2
    return g
