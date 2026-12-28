"""Light rings of a stationary, axisymmetric spacetime and their topological charge, in geometric units (G = c = 1).

A light ring is a closed circular orbit of light. The two Killing symmetries d/dt and d/dphi give a photon the
conserved quantities E and Phi (the Noether charges of the geodesic Lagrangian), and with them the null condition
becomes a condition on two functions of position alone,

    H_pm(r, theta) = (-g_t_phi pm sqrt(D)) / g_phi_phi,      D = g_t_phi^2 - g_tt g_phi_phi,

[CunhaHerdeiro2020] Eq. (1). A light ring is a critical point of H_+ or of H_-, and there E / Phi = H_pm. The sign
is the sense of the orbit: + is co-rotating with a Kerr black hole. The normalised gradient

    v = (d_r H / sqrt(g_rr), d_theta H / sqrt(g_theta_theta))

(Eq. (2)) is a planar vector field, and its winding number along a closed curve in the (r, theta) half plane is the
total topological charge of the light rings inside (Eq. (3)): -1 for a saddle point of H (the usual, unstable ring),
+1 for a maximum or minimum. The number cannot change under any smooth deformation of the metric that lets no ring
cross the curve, and this gives existence theorems without field equations: outside a non-extremal, asymptotically
flat black hole the total is -1 for each sense, so at least one unstable ring exists ([CunhaHerdeiro2020]); for a
smooth horizonless object the total is 0, so rings come in pairs, one of them stable in the spherical case
([CunhaBertiHerdeiro2017]).

The metric is a function of the coordinates (t, r, theta, phi), as in ``kozmos.relativity.geodesics``; it must be
circular (the only off-diagonal component is g_t_phi, and g_r_theta = 0), complex safe and independent of t and
phi. Boyer-Lindquist and Schwarzschild coordinates qualify, horizon-penetrating coordinates do not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kozmos._sources import source
from kozmos.core._differentiation import jacobian, jacobian_with_error
from kozmos.relativity.geodesics import Metric
from kozmos.topology.degree import Winding, find_zeros, winding_number

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LightRing:
    """A light ring.

    Attributes
    ----------
    r, theta : float
        Position in the coordinates of the metric; theta in radians.
    sense : int
        +1 for a critical point of H_+, -1 for one of H_-.
    charge : int
        Topological charge: -1 for a saddle point of H, +1 for an extremum.
    impact_parameter : float
        Phi / E = 1 / H at the ring, in the unit of length of the metric. Negative for ``sense = -1``.
    stable : bool
        True if the orbit is stable against displacements in r and in theta.
    """

    r: float
    theta: float
    sense: int
    charge: int
    impact_parameter: float
    stable: bool


@dataclass(frozen=True, slots=True)
class LightRingCensus:
    """The light rings of one sense found in a region and the total charge of the region.

    Attributes
    ----------
    rings : tuple of LightRing
        The rings, ordered by radius.
    total : Winding
        Winding number of the boundary of the region.
    balanced : bool
        True if the charges of the rings add up to the total. False proves that a ring is missing.
    """

    rings: tuple[LightRing, ...]
    total: Winding
    balanced: bool


def _sense(sense: int) -> int:
    if sense not in (1, -1):
        raise ValueError("sense must be +1 (H_+, co-rotating) or -1 (H_-, counter-rotating)")
    return sense


def _potential(metric: Metric, r, theta, sense: int):  # type: ignore[no-untyped-def]
    """Eq. (1); accepts complex coordinates."""
    g = metric(np.array([0.0, r, theta, 0.0], dtype=np.result_type(r, theta, float)))
    d = g[0, 3] ** 2 - g[0, 0] * g[3, 3]
    if not np.real(d) > 0.0:
        raise ValueError(f"D = g_tphi^2 - g_tt g_phiphi is not positive at r = {np.real(r):.6g}: inside a horizon")
    return (-g[0, 3] + sense * np.sqrt(d)) / g[3, 3]


@source(
    "CunhaHerdeiro2020",
    where="Eq. (1): H_pm = (-g_t_phi pm sqrt(D)) / g_phi_phi, D = g_t_phi^2 - g_tt g_phi_phi",
    status="read",
)
def light_ring_potential(metric: Metric, r: float, theta: float, sense: int = 1) -> float:
    """Evaluate the potential whose critical points are the light rings: H_pm = (-g_t_phi pm sqrt(D)) / g_phi_phi.

    Parameters
    ----------
    metric : callable
        metric(x) -> (4, 4) covariant components for x = (t, r, theta, phi).
    r : float
        Radial coordinate, outside the horizon.
    theta : float
        Polar angle [rad], off the axis.
    sense : {1, -1}, optional
        Which of the two potentials: +1 for H_+.

    Returns
    -------
    float
        H_pm, the inverse of a length: E / Phi of a photon at a turning point there.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (1).

    Validity
    --------
    Needs D > 0, which holds outside the horizon and off the axis; ValueError otherwise.

    Verification
    ------------
    tests/unit/test_light_rings.py: sqrt(1 - 2M/r) / (r sin theta) for Schwarzschild; 1/sqrt(27) M at r = 3 M.
    """
    return float(np.real(_potential(metric, float(r), float(theta), _sense(sense))))


def _field(metric: Metric, r: float, theta: float, sense: int, check: bool) -> Array:
    gradient = jacobian(lambda y: _potential(metric, y[0], y[1], sense), np.array([r, theta]), "complex", check=check)
    g = np.asarray(metric(np.array([0.0, r, theta, 0.0])), dtype=float)
    if not (g[1, 1] > 0.0 and g[2, 2] > 0.0):
        raise ValueError(f"g_rr and g_thetatheta must be positive, got them at r = {r:.6g} inside a horizon")
    return gradient / np.sqrt([g[1, 1], g[2, 2]])


@source(
    "CunhaHerdeiro2020",
    where="Eq. (2): v_r = d_r H / sqrt(g_rr), v_theta = d_theta H / sqrt(g_theta_theta)",
    status="read",
)
def light_ring_field(metric: Metric, r: float, theta: float, sense: int = 1, check: bool = True) -> Array:
    """Compute the normalised gradient of the light-ring potential: v = (d_r H / sqrt(g_rr), d_theta H / sqrt(g_thth)).

    Parameters
    ----------
    metric : callable
        metric(x) -> (4, 4) covariant components, complex safe, with g_r_theta = 0.
    r : float
        Radial coordinate, outside the horizon.
    theta : float
        Polar angle [rad].
    sense : {1, -1}, optional
        +1 for H_+, -1 for H_-.
    check : bool, optional
        Compare the complex-step derivative with finite differences, as in ``christoffel_symbols``.

    Returns
    -------
    ndarray, shape (2,)
        (v_r, v_theta); it vanishes exactly at the light rings.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (2).

    Validity
    --------
    Outside the horizon, off the axis.

    Verification
    ------------
    tests/unit/test_light_rings.py: closed form for Schwarzschild.
    """
    return _field(metric, float(r), float(theta), _sense(sense), check)


def _region(metric: Metric, r_range: tuple[float, float], axis_margin: float, sense: int):  # type: ignore[no-untyped-def]
    inner, outer = (float(r) for r in r_range)
    if not 0.0 < inner < outer:
        raise ValueError("r_range must be (inner, outer) with 0 < inner < outer")
    if not 0.0 < axis_margin < 0.5 * np.pi:
        raise ValueError("axis_margin must lie between 0 and pi/2")
    for fraction in (0.3, 0.5, 0.7):  # the metric must be analytic; not tested at the ends, where sqrt(D) of a
        # black hole has its branch point, the horizon, next to the inner radius
        _field(metric, inner * (outer / inner) ** fraction, 0.4 * np.pi, sense, True)
    # The radial coordinate of the search is ln r: rings lie at a few M in regions that extend to hundreds of M.
    # The change of coordinate preserves the orientation, hence every winding number.
    box = (float(np.log(inner)), float(np.log(outer))), (axis_margin, float(np.pi) - axis_margin)
    return box, lambda y: _field(metric, float(np.exp(y[0])), float(y[1]), sense, False)


@source(
    "CunhaHerdeiro2020",
    where="Eq. (3) and the contour of Eq. (4)-(6): r_0 <= r <= R, delta <= theta <= pi - delta",
    status="read",
    note="the limits delta -> 0, r_0 -> r_H, R -> infinity of Eq. (6) are not taken: the number is that of the region",
)
def light_ring_charge(
    metric: Metric, r_range: tuple[float, float], sense: int = 1, *, axis_margin: float = 0.05
) -> Winding:
    """Compute the total topological charge of the light rings between two radii.

    Parameters
    ----------
    metric : callable
        metric(x) -> (4, 4) covariant components, complex safe, circular.
    r_range : tuple of float
        Inner and outer radius of the region. For a black hole the inner one lies just outside the horizon.
    sense : {1, -1}, optional
        +1 for H_+, -1 for H_-.
    axis_margin : float, optional
        Distance of the contour from the axis theta = 0 and theta = pi [rad].

    Returns
    -------
    Winding
        ``number`` is the total charge: -1 outside an asymptotically flat, non-extremal black hole.

    Raises
    ------
    ContourError
        If a light ring lies on the boundary of the region.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (3)-(6).

    Validity
    --------
    The field is sampled along the contour (see ``winding_number``); a feature of the metric narrower than about
    1/64 of a side of the contour can be missed.

    Verification
    ------------
    tests/unit/test_light_rings.py: -1 for Schwarzschild, Kerr, Reissner-Nordstrom and Kottler, 0 for a star of
    constant density more compact than R = 3 M and for flat space; unchanged by a deformation of the metric that
    creates two more rings.
    """
    ((x0, x1), (y0, y1)), field = _region(metric, r_range, axis_margin, _sense(sense))
    return winding_number(field, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], samples_per_edge=32)


@source(
    "CunhaHerdeiro2020",
    where="Eq. (1)-(3): light rings are the zeros of v; the total charge is the sum of the charges inside",
    status="read",
)
@source(
    "CunhaBertiHerdeiro2017",
    where="Eq. (8): the second derivatives of the effective potential V have the sign of pm d^2 H_pm; Eq. (9)",
    status="read",
    note="stable along a direction if d^2 V > 0 there (text after Eq. (5)); hence stable means a minimum of H_+ or a "
    "maximum of H_-",
)
def find_light_rings(
    metric: Metric, r_range: tuple[float, float], sense: int = 1, *, axis_margin: float = 0.05
) -> LightRingCensus:
    """Find the light rings between two radii and check their number against the topological charge of the region.

    Parameters
    ----------
    metric, r_range, sense, axis_margin
        As in ``light_ring_charge``.

    Returns
    -------
    LightRingCensus
        The rings with their charge, impact parameter and stability, the total charge of the region, and whether
        the two agree.

    Raises
    ------
    ContourError
        If a light ring lies on the boundary of the region.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (1)-(3). [CunhaBertiHerdeiro2017] Eq. (8), (9).

    Validity
    --------
    ``balanced = True`` leaves open a pair of rings of opposite charge that lie close together.

    Verification
    ------------
    tests/unit/test_light_rings.py: r = 3 M and the closed forms for Kerr, Reissner-Nordstrom (one ring outside a
    black hole, two for a naked singularity with 1 < Q^2/M^2 < 9/8) and Kottler; the stable ring inside a star of
    constant density.
    """
    (x_range, y_range), field = _region(metric, r_range, axis_margin, _sense(sense))
    census = find_zeros(field, x_range, y_range, method="finite")
    rings = []
    for (log_r, theta), charge in zip(census.zeros, census.indices, strict=True):
        r = float(np.exp(log_r))
        # derivatives of v at a zero: d_i v_j = d_i d_j H / sqrt(g_jj), so the diagonal has the signs of d^2 H
        slopes = jacobian_with_error(lambda y: _field(metric, y[0], y[1], sense, False), np.array([r, theta]), "finite")
        curvature = sense * np.diagonal(slopes[0])
        rings.append(
            LightRing(
                r=r,
                theta=float(theta),
                sense=sense,
                charge=charge,
                impact_parameter=1.0 / light_ring_potential(metric, r, float(theta), sense),
                stable=bool(charge == 1 and np.all(curvature > 0.0)),
            )
        )
    return LightRingCensus(tuple(sorted(rings, key=lambda ring: ring.r)), census.boundary, census.balanced)
