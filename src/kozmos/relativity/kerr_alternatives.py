"""Rotating black holes that are not Kerr black holes, for tests of general relativity.

The metric of a rotating black hole in general relativity is the Kerr metric. To test this, observations are compared with
metrics that differ from it by a parameter. Geodesics of the Kerr metric are regular because of a fourth conserved quantity,
Carter's constant; whether an alternative still has one decides if its orbits can be chaotic and how its shadow and the
waves from a small companion can be computed.

- ``johannsen_metric``: built so that the Hamilton-Jacobi equation separates;
- ``johannsen_psaltis_metric``: an earlier one, built without this requirement;
- ``kerr_sen_metric``: the charged black hole of low-energy string theory;
- ``rotating_bounce_metric``: a regular black hole or a wormhole, the rotating form of the Simpson-Visser metric.

All use Boyer-Lindquist coordinates (t, r, theta, phi), geometric units, signature (-, +, +, +), and return the covariant
components as the functions of ``kozmos.relativity.metrics`` do. ``kozmos.relativity.killing`` counts their conserved
quantities; ``projects/black_holes/carter_constant_survey.py`` compares them.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.relativity.metrics import _coordinates, _zeros


@source(
    "Johannsen2013",
    where="Eq. (51)-(56) at the lowest order of each function (arXiv:1501.02809 page 7)",
    status="read",
)
def johannsen_metric(
    x: ArrayLike,
    mass_geometric_m: float,
    spin_a_m: float,
    *,
    alpha_13: float = 0.0,
    alpha_22: float = 0.0,
    alpha_52: float = 0.0,
    epsilon_3: float = 0.0,
) -> NDArray:
    """Return the metric of Johannsen, a rotating black hole with four free functions and a Carter constant.

    A_1 = 1 + alpha_13 (M/r)^3,  A_2 = 1 + alpha_22 (M/r)^2,  A_5 = 1 + alpha_52 (M/r)^2,  f = epsilon_3 M^3 / r,
    S = r^2 + a^2 cos^2(theta) + f,  N = (r^2 + a^2) A_1 - a^2 A_2 sin^2(theta),  Delta = r^2 - 2 M r + a^2:
    g_tt = -S (Delta - a^2 A_2^2 sin^2) / N^2,  g_t_phi = -a ((r^2 + a^2) A_1 A_2 - Delta) S sin^2 / N^2,
    g_rr = S / (Delta A_5),  g_theta_theta = S,  g_phi_phi = S sin^2 ((r^2 + a^2)^2 A_1^2 - a^2 Delta sin^2) / N^2

    Parameters
    ----------
    x : ndarray, shape (4,)
        Coordinates (t, r, theta, phi).
    mass_geometric_m : float
        Geometric mass G M / c^2 [m].
    spin_a_m : float
        a = J / (M c) [m].
    alpha_13, alpha_22, alpha_52, epsilon_3 : float, optional
        Deviations from the Kerr metric, dimensionless; all zero is the Kerr metric.

    Returns
    -------
    ndarray, shape (4, 4)
        g_{mu nu}.

    References
    ----------
    [Johannsen2013] Eq. (51)-(56).

    Validity
    --------
    Outside the horizon of the Kerr metric with the same mass and spin, for deviations within Eq. (73)-(76) of the source.
    Not a solution of the field equations of general relativity.

    Verification
    ------------
    tests/unit/test_kerr_alternatives.py: the determinant of Eq. (71), the inverse of Eq. (10), Kerr for zero deviations,
    the constant of Eq. (32) along a geodesic and in the space that ``killing_tensors`` finds.
    """
    arr = _coordinates(x)
    r, theta = arr[1], arr[2]
    m, a = mass_geometric_m, spin_a_m
    sin2 = np.sin(theta) ** 2
    ratio = m / r
    a_1, a_2, a_5 = 1.0 + alpha_13 * ratio**3, 1.0 + alpha_22 * ratio**2, 1.0 + alpha_52 * ratio**2
    delta = r**2 - 2.0 * m * r + a**2
    s = r**2 + a**2 * np.cos(theta) ** 2 + epsilon_3 * m**3 / r
    wide = (r**2 + a**2) * a_1
    n2 = (wide - a**2 * a_2 * sin2) ** 2
    g = _zeros(arr)
    g[0, 0] = -s * (delta - a**2 * a_2**2 * sin2) / n2
    g[0, 3] = g[3, 0] = -a * (wide * a_2 - delta) * s * sin2 / n2
    g[1, 1] = s / (delta * a_5)
    g[2, 2] = s
    g[3, 3] = s * sin2 * (wide**2 - a**2 * delta * sin2) / n2
    return g


@source(
    "JohannsenPsaltis2011",
    where="Eq. (44) (arXiv:1105.3191 page 4) with Eq. (55), h = epsilon_3 M^3 r / Sigma^2 (page 5)",
    status="read",
)
def johannsen_psaltis_metric(x: ArrayLike, mass_geometric_m: float, spin_a_m: float, epsilon_3: float) -> NDArray:
    """Return the metric of Johannsen and Psaltis, a rotating black hole that depends on one function h(r, theta).

    h = epsilon_3 M^3 r / Sigma^2:
    g_tt = -(1 + h) (1 - 2 M r / Sigma),  g_t_phi = -2 a M r sin^2 (1 + h) / Sigma,
    g_rr = Sigma (1 + h) / (Delta + a^2 sin^2 h),  g_theta_theta = Sigma,
    g_phi_phi = sin^2 (r^2 + a^2 + 2 a^2 M r sin^2 / Sigma) + h a^2 (Sigma + 2 M r) sin^4 / Sigma

    Parameters
    ----------
    x : ndarray, shape (4,)
        Coordinates (t, r, theta, phi).
    mass_geometric_m : float
        Geometric mass G M / c^2 [m].
    spin_a_m : float
        a = J / (M c) [m].
    epsilon_3 : float
        Deviation from the Kerr metric, dimensionless; zero is the Kerr metric.

    Returns
    -------
    ndarray, shape (4, 4)
        g_{mu nu}.

    References
    ----------
    [JohannsenPsaltis2011] Eq. (44), (55).

    Validity
    --------
    Outside the horizon, where Delta + a^2 sin^2(theta) h is positive. Not a solution of the field equations of general
    relativity.

    Verification
    ------------
    tests/unit/test_kerr_alternatives.py: Kerr for epsilon_3 = 0, the spherical metric f (1 + h) for a = 0.
    """
    arr = _coordinates(x)
    r, theta = arr[1], arr[2]
    m, a = mass_geometric_m, spin_a_m
    sin2 = np.sin(theta) ** 2
    sigma = r**2 + a**2 * np.cos(theta) ** 2
    delta = r**2 - 2.0 * m * r + a**2
    h = epsilon_3 * m**3 * r / sigma**2
    g = _zeros(arr)
    g[0, 0] = -(1.0 + h) * (1.0 - 2.0 * m * r / sigma)
    g[0, 3] = g[3, 0] = -2.0 * a * m * r * sin2 / sigma * (1.0 + h)
    g[1, 1] = sigma * (1.0 + h) / (delta + a**2 * sin2 * h)
    g[2, 2] = sigma
    g[3, 3] = (
        sin2 * (r**2 + a**2 + 2.0 * a**2 * m * r * sin2 / sigma) + h * a**2 * (sigma + 2.0 * m * r) * sin2**2 / sigma
    )
    return g


@source(
    "Houri2010",
    where="Eq. (3.2), (3.3): the black hole of Sen in the string frame and in the Einstein frame (arXiv:1004.1032 page 12)",
    status="read",
)
def kerr_sen_metric(
    x: ArrayLike,
    mass_geometric_m: float,
    spin_a_m: float,
    twist_b_m: float,
    frame: Literal["einstein", "string"] = "einstein",
) -> NDArray:
    """Return the metric of the rotating charged black hole of low-energy string theory (Kerr-Sen).

    ds^2 = e^Phi { -Delta / R (dt - a sin^2 dphi)^2 + sin^2 / R (a dt - (r^2 + 2 b r + a^2) dphi)^2 + R (dr^2 / Delta
    + dtheta^2) },  R = r^2 + a^2 cos^2 + 2 b r,  Delta = r^2 - 2 (M - b) r + a^2,  e^Phi = (r^2 + a^2 cos^2) / R;
    without the factor e^Phi in the Einstein frame

    Parameters
    ----------
    x : ndarray, shape (4,)
        Coordinates (t, r, theta, phi).
    mass_geometric_m : float
        Geometric mass G M / c^2 [m].
    spin_a_m : float
        a = J / (M c) [m].
    twist_b_m : float
        b = Q^2 / (2 M) for the charge Q [m]; zero is the Kerr metric.
    frame : {"einstein", "string"}, optional
        Particles without charge follow the geodesics of the string frame if they are strings, and those of the Einstein
        frame if only gravity acts on them.

    Returns
    -------
    ndarray, shape (4, 4)
        g_{mu nu}.

    References
    ----------
    [Houri2010] Eq. (3.2), (3.3).

    Validity
    --------
    Outside the outer horizon, Delta > 0; |a| + b <= M for a black hole.

    Verification
    ------------
    tests/unit/test_kerr_alternatives.py: Kerr for b = 0, the charged black hole of Gibbons and Maeda for a = 0, the printed
    Killing tensor of Eq. (3.10).
    """
    if frame not in ("einstein", "string"):
        raise ValueError("frame must be 'einstein' or 'string'")
    arr = _coordinates(x)
    r, theta = arr[1], arr[2]
    a, b = spin_a_m, twist_b_m
    sin2 = np.sin(theta) ** 2
    rho2 = r**2 + a**2 * np.cos(theta) ** 2
    big = rho2 + 2.0 * b * r
    wide = r**2 + 2.0 * b * r + a**2
    delta = r**2 - 2.0 * (mass_geometric_m - b) * r + a**2
    factor = rho2 / big if frame == "string" else 1.0 + 0.0 * r
    g = _zeros(arr)
    g[0, 0] = factor * (-delta + a**2 * sin2) / big
    g[0, 3] = g[3, 0] = factor * a * sin2 * (delta - wide) / big
    g[1, 1] = factor * big / delta
    g[2, 2] = factor * big
    g[3, 3] = factor * sin2 * (wide**2 - delta * a**2 * sin2) / big
    return g


@source(
    "Mazza2021",
    where="Eq. (2.16) (arXiv:2102.01105 page 5)",
    status="read",
)
def rotating_bounce_metric(x: ArrayLike, mass_geometric_m: float, spin_a_m: float, bounce_length_m: float) -> NDArray:
    """Return the rotating form of the Simpson-Visser metric: a regular black hole or a wormhole that can be crossed.

    The Kerr metric with r replaced by R = sqrt(r^2 + l^2) in all components, but not in dr:
    Sigma = R^2 + a^2 cos^2(theta),  Delta = R^2 - 2 M R + a^2

    Parameters
    ----------
    x : ndarray, shape (4,)
        Coordinates (t, r, theta, phi); r may be negative.
    mass_geometric_m : float
        Geometric mass G M / c^2 [m].
    spin_a_m : float
        a = J / (M c) [m].
    bounce_length_m : float
        l [m]; zero is the Kerr metric, l > M + sqrt(M^2 - a^2) a wormhole without a horizon.

    Returns
    -------
    ndarray, shape (4, 4)
        g_{mu nu}.

    References
    ----------
    [Mazza2021] Eq. (2.16).

    Validity
    --------
    Where Delta is not zero. Not a vacuum solution of the field equations of general relativity.

    Verification
    ------------
    tests/unit/test_kerr_alternatives.py: Kerr for l = 0, finite curvature at r = 0 for l > 0.
    """
    arr = _coordinates(x)
    r, theta = arr[1], arr[2]
    m, a = mass_geometric_m, spin_a_m
    sin2 = np.sin(theta) ** 2
    big_r = np.sqrt(r**2 + bounce_length_m**2)
    sigma = big_r**2 + a**2 * np.cos(theta) ** 2
    delta = big_r**2 - 2.0 * m * big_r + a**2
    g = _zeros(arr)
    g[0, 0] = -(1.0 - 2.0 * m * big_r / sigma)
    g[0, 3] = g[3, 0] = -2.0 * m * a * sin2 * big_r / sigma
    g[1, 1] = sigma / delta
    g[2, 2] = sigma
    g[3, 3] = ((big_r**2 + a**2) ** 2 - delta * a**2 * sin2) * sin2 / sigma
    return g
