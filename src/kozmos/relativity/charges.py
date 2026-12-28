"""Charges of a spacetime that can be read off from any surface around it: mass, angular momentum, electric charge.

Noether's theorem for a field theory gives a conserved current for every symmetry. In general relativity the symmetry is a Killing
vector xi, and the current is more: outside matter it is the divergence of an antisymmetric tensor, so that the charge
is a surface integral,

    Q[xi] ~ oint_S * d xi,      d * d xi ~ * Ric(xi) = 0 in vacuum.

The integrand is a closed 2-form there. By Stokes' theorem the integral does not change when the surface is deformed or moved, as
long as it does not cross matter: the charge depends only on how the surface winds around the source, on its homology class. This
is how a mass measured far away can be read off near the horizon, and it is the same reasoning that makes the Chern numbers
of ``kozmos.topology`` integers of a closed surface. Where there is an electromagnetic field, the difference between two
surfaces is the contribution of the field between them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.geometry.forms import (
    DifferentialForm,
    FormIntegral,
    exterior_derivative,
    hodge_star,
    integrate_form,
)

Array = NDArray[np.float64]
Metric = Callable[[NDArray], ArrayLike]


def _vector(xi: ArrayLike | Callable[[NDArray], ArrayLike]) -> Callable[[NDArray], ArrayLike]:
    if callable(xi):
        return xi
    fixed = np.asarray(xi, dtype=float)
    return lambda x: fixed


@source(
    "Gourgoulhon2007",
    where="Eq. (7.90), (7.100): the integrand nabla^m xi^n dS_mn (arXiv:gr-qc/0703035 pages 119, 121)",
    status="read",
    note="written as the dual of the 2-form d xi; nabla_m xi_n = (d xi)_mn / 2 for a Killing vector",
)
def killing_flux_form(metric: Metric, killing_vector: ArrayLike | Callable[[NDArray], ArrayLike]) -> DifferentialForm:
    """Return the 2-form whose integral over a closed surface is the charge of a Killing vector.

    F = * d xi,   xi_m = g_mn xi^n;   dF = 0 in vacuum

    Parameters
    ----------
    metric : callable
        ``metric(x)`` returns g_mn, signature (-, +, +, +), coordinates in the order (time, radius, polar angle, azimuth)
        for the usual orientation.
    killing_vector : array_like, shape (4,), or callable
        Components xi^m, constant or as a function of x.

    Returns
    -------
    DifferentialForm
        Degree 2.

    References
    ----------
    [Gourgoulhon2007] Eq. (7.71), (7.100).

    Validity
    --------
    xi must be a Killing vector for the integral to be a conserved quantity.

    Verification
    ------------
    tests/unit/test_charges.py: closed for a rotating black hole in vacuum, not closed for a charged one.
    """
    xi = _vector(killing_vector)

    def lowered(x: NDArray) -> NDArray:
        g, v = np.asarray(metric(x), dtype=object), np.asarray(xi(x), dtype=object)
        return g @ v

    return hodge_star(exterior_derivative(DifferentialForm(4, 1, lowered)), metric)


@source(
    "Gourgoulhon2007",
    where="Eq. (7.71) as used in (7.86)-(7.91): M_K = -(1 / 8 pi) oint nabla^m k^n dS_mn (arXiv:gr-qc/0703035 page 119)",
    status="read",
)
def komar_mass(
    metric: Metric,
    surface: Callable[[NDArray], ArrayLike],
    limits: Sequence[tuple[float, float]] = ((0.0, math.pi), (0.0, 2.0 * math.pi)),
    *,
    time_vector: ArrayLike | Callable[[NDArray], ArrayLike] = (1.0, 0.0, 0.0, 0.0),
    rtol: float = 1e-9,
) -> FormIntegral:
    """Compute the mass inside a closed surface of a stationary spacetime.

    M = -(1 / 8 pi) oint_S * d k

    Parameters
    ----------
    metric : callable
        ``metric(x)`` returns g_mn in coordinates (t, r, theta, phi) or others of the same orientation, geometric units.
    surface : callable
        ``surface(u)`` returns the event for the two parameters u; their order must be that of (theta, phi).
    limits : sequence of (float, float), optional
        Ranges of the parameters, default (0, pi), (0, 2 pi).
    time_vector : array_like or callable, optional
        Killing vector k, default d/dt, normalized to -1 far away.
    rtol : float, optional
        Relative accuracy, default 1e-9.

    Returns
    -------
    FormIntegral
        ``value`` is the mass in geometric units.

    References
    ----------
    [Gourgoulhon2007] Eq. (7.71), (7.86).

    Validity
    --------
    Stationary spacetimes. The surface may have any shape and need not lie at constant time.

    Verification
    ------------
    tests/unit/test_charges.py: M for a rotating black hole on spheres and on a dented surface that is not at constant time;
    M - Q^2 / r for a charged one.
    """
    flux = killing_flux_form(metric, time_vector)
    found = integrate_form(flux, surface, limits, rtol=rtol)
    factor = -1.0 / (8.0 * math.pi)
    return FormIntegral(factor * found.value, abs(factor) * found.error, found.nodes)


@source(
    "Gourgoulhon2007",
    where="Eq. (7.100): J_K = (1 / 16 pi) oint nabla^m phi^n dS_mn (arXiv:gr-qc/0703035 page 121)",
    status="read",
)
def komar_angular_momentum(
    metric: Metric,
    surface: Callable[[NDArray], ArrayLike],
    limits: Sequence[tuple[float, float]] = ((0.0, math.pi), (0.0, 2.0 * math.pi)),
    *,
    axial_vector: ArrayLike | Callable[[NDArray], ArrayLike] = (0.0, 0.0, 0.0, 1.0),
    rtol: float = 1e-9,
) -> FormIntegral:
    """Compute the angular momentum inside a closed surface of an axisymmetric spacetime.

    J = (1 / 16 pi) oint_S * d phi

    Parameters
    ----------
    metric, surface, limits, rtol
        As in ``komar_mass``.
    axial_vector : array_like or callable, optional
        Killing vector whose orbits are closed with period 2 pi, default d/dphi.

    Returns
    -------
    FormIntegral
        ``value`` is the angular momentum in geometric units (a M for a rotating black hole).

    References
    ----------
    [Gourgoulhon2007] Eq. (7.100).

    Validity
    --------
    Axisymmetric spacetimes.

    Verification
    ------------
    tests/unit/test_charges.py: a M for a rotating black hole, zero for one that does not rotate.
    """
    flux = killing_flux_form(metric, axial_vector)
    found = integrate_form(flux, surface, limits, rtol=rtol)
    factor = 1.0 / (16.0 * math.pi)
    return FormIntegral(factor * found.value, factor * found.error, found.nodes)


@source(
    "Carroll1997",
    where="Eq. (1.77): partial_m F^{n m} = 4 pi J^n (arXiv:gr-qc/9712019 page 21), integrated with Eq. (1.87), (2.49)",
    status="read",
)
def electric_charge(
    metric: Metric,
    potential: Callable[[NDArray], ArrayLike],
    surface: Callable[[NDArray], ArrayLike],
    limits: Sequence[tuple[float, float]] = ((0.0, math.pi), (0.0, 2.0 * math.pi)),
    *,
    rtol: float = 1e-9,
) -> FormIntegral:
    """Compute the electric charge inside a closed surface.

    Q = (1 / 4 pi) oint_S * F,   F = dA

    Parameters
    ----------
    metric, surface, limits, rtol
        As in ``komar_mass``.
    potential : callable
        ``potential(x)`` returns A_m, with A_t = -Q / r for a charge at rest.

    Returns
    -------
    FormIntegral
        ``value`` is the charge in units with a Coulomb field Q / r^2.

    References
    ----------
    [Carroll1997] Eq. (1.77), (1.87).

    Validity
    --------
    Any metric. The result depends on the surface only through the charges it encloses.

    Verification
    ------------
    tests/unit/test_charges.py: a charged black hole on a dented surface; two charges in flat space, each alone and both.
    """
    field = exterior_derivative(DifferentialForm(4, 1, potential))
    found = integrate_form(hodge_star(field, metric), surface, limits, rtol=rtol)
    factor = 1.0 / (4.0 * math.pi)
    return FormIntegral(factor * found.value, factor * found.error, found.nodes)
