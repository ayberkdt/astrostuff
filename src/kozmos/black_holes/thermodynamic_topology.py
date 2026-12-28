"""Black holes as defects of a thermodynamic field: which of them are stable, and what cannot change.

Put a black hole into a cavity of temperature 1 / tau. For given angular momentum and charge its free energy F = M - S / tau
is stationary exactly where the temperature of the horizon is that of the cavity. Every such state is a zero of the field

    phi = (dF/dS, - cot(Theta) / sin(Theta))

in the plane of the entropy S and an auxiliary angle Theta, and has a winding number: +1 if F has a minimum there, so that
the black hole is stable (positive heat capacity), -1 if it has a maximum ([WeiLiuMann2022]). States appear and disappear in
pairs of opposite sign when tau changes; the sum W depends only on what F does for very small and very large black holes. In
four dimensions there are three classes: W = -1 (Schwarzschild), 0 (with rotation or charge, or in anti-de Sitter space)
and 1 (with both).

Units: G = c = hbar = k = 1; the entropy is a quarter of the area of the horizon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.topology.degree import Winding, winding_number

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ThermodynamicState:
    """A black hole in equilibrium with its surroundings.

    Attributes
    ----------
    entropy, mass : float
    winding : int
        +1 for a minimum of the free energy, -1 for a maximum, 0 where two states meet.
    heat_capacity : float
        T dS/dT at constant angular momentum and charge; it has the sign of the winding number.
    """

    entropy: float
    mass: float
    winding: int
    heat_capacity: float


def _parameters(angular_momentum: float, charge: float, curvature: float) -> tuple[float, float, float]:
    if not curvature >= 0.0:
        raise ValueError("the curvature 1 / l^2 must not be negative")
    return float(angular_momentum), float(charge), float(curvature)


@source(
    "Caldarelli1999",
    where="Eq. (43): generalized Smarr formula (arXiv:hep-th/9908022 page 11)",
    status="read",
    note="1 / l^2 = 8 pi P / 3 for the pressure P = -Lambda / (8 pi)",
)
def kerr_newman_ads_mass(
    entropy: ArrayLike, angular_momentum: float = 0.0, charge: float = 0.0, curvature: float = 0.0
) -> Array:
    """Compute the mass of a black hole from its entropy, angular momentum and charge.

    M^2 = S/(4 pi) + pi (4 J^2 + Q^4)/(4 S) + Q^2/2 + J^2/l^2 + S/(2 pi l^2) (Q^2 + S/pi + S^2/(2 pi^2 l^2))

    Parameters
    ----------
    entropy : float or ndarray
        S, a quarter of the area of the horizon, positive.
    angular_momentum, charge : float
        J and Q.
    curvature : float
        1 / l^2 = -Lambda / 3, zero without a cosmological constant.

    Returns
    -------
    float or ndarray
        M in geometric units.

    References
    ----------
    [Caldarelli1999] Eq. (43).

    Validity
    --------
    Four dimensions, a cosmological constant that is negative or zero.

    Verification
    ------------
    tests/unit/test_thermodynamic_topology.py: closed cases; the derivative is the temperature.
    """
    j, q, k = _parameters(angular_momentum, charge, curvature)
    s = np.asarray(entropy, dtype=float)
    pi = np.pi
    square = s / (4 * pi) + pi * (4 * j**2 + q**4) / (4 * s) + q**2 / 2 + j**2 * k
    square = square + s * k / (2 * pi) * (q**2 + s / pi + s**2 * k / (2 * pi**2))
    return np.sqrt(square)[()]


@source("Caldarelli1999", where="Eq. (44) (arXiv:hep-th/9908022 page 11)", status="read")
def kerr_newman_ads_temperature(
    entropy: ArrayLike, angular_momentum: float = 0.0, charge: float = 0.0, curvature: float = 0.0
) -> Array:
    """Compute the temperature of a black hole, T = dM/dS at constant angular momentum and charge.

    T = [1 - pi^2 (4 J^2 + Q^4)/S^2 + (2/l^2) (Q^2 + 2 S/pi) + 3 S^2/(pi^2 l^4)] / (8 pi M)

    Parameters
    ----------
    entropy, angular_momentum, charge, curvature
        As in ``kerr_newman_ads_mass``.

    Returns
    -------
    float or ndarray
        T in geometric units. Negative values belong to entropies below that of the extreme black hole, which do not occur.

    References
    ----------
    [Caldarelli1999] Eq. (44).

    Validity
    --------
    As ``kerr_newman_ads_mass``.

    Verification
    ------------
    tests/unit/test_thermodynamic_topology.py: 1 / (8 pi M); the derivative of the mass; the surface gravity of the Kerr metric.
    """
    j, q, k = _parameters(angular_momentum, charge, curvature)
    s = np.asarray(entropy, dtype=float)
    pi = np.pi
    top = 1 - pi**2 * (4 * j**2 + q**4) / s**2 + 2 * k * (q**2 + 2 * s / pi) + 3 * s**2 * k**2 / pi**2
    return (top / (8 * pi * kerr_newman_ads_mass(s, j, q, k)))[()]


@source(
    "WeiLiuMann2022",
    where="Eq. (4)-(6), (10), (14)-(17), table I (arXiv:2208.01932 pages 2-4)",
    status="read",
    note="the entropy takes the place of the horizon radius. [Wu2023] keeps the rotation parameter a constant instead of the "
    "angular momentum; the zeros of its field are then not at the temperature 1 / tau, but the sum of the windings is the same",
)
def thermodynamic_states(
    inverse_temperature: float, angular_momentum: float = 0.0, charge: float = 0.0, curvature: float = 0.0
) -> list[ThermodynamicState]:
    """Find all black holes with a given temperature, angular momentum and charge, and their winding numbers.

    Parameters
    ----------
    inverse_temperature : float
        tau = 1 / T, positive.
    angular_momentum, charge, curvature : float
        As in ``kerr_newman_ads_mass``.

    Returns
    -------
    list of ThermodynamicState
        In ascending order of the entropy; empty if there is none.

    Raises
    ------
    ValueError
        If the inverse temperature is not positive or the curvature is negative.

    References
    ----------
    [WeiLiuMann2022] Eq. (4)-(6).

    Validity
    --------
    The states are the roots of a polynomial of degree at most eight, so none is missed. Two states closer together than
    about 1e-5 of their entropy may be taken for one.

    Verification
    ------------
    tests/unit/test_thermodynamic_topology.py: radii, heat capacities and critical temperatures of the source, table I, and
    ``thermodynamic_number``.
    """
    if not inverse_temperature > 0.0:
        raise ValueError("the inverse temperature must be positive")
    j, q, k = _parameters(angular_momentum, charge, curvature)
    # x = S / pi:  x^2 (8 pi M T) = b(x) and x (4 M^2) = m(x), so that b^2 = x^3 (4 pi / tau)^2 m
    c = 4.0 * j**2 + q**4
    b = np.array([3.0 * k**2, 4.0 * k, 1.0 + 2.0 * k * q**2, 0.0, -c])
    m = np.array([k**2, 2.0 * k, 1.0 + 2.0 * k * q**2, 2.0 * q**2 + 4.0 * k * j**2, c])
    right = np.polymul((4.0 * np.pi / inverse_temperature) ** 2 * m, [1.0, 0.0, 0.0, 0.0])
    polynomial = np.trim_zeros(np.polysub(np.polymul(b, b), right), "f")
    roots = np.roots(np.trim_zeros(polynomial, "b"))
    out: list[ThermodynamicState] = []
    for root in sorted(roots[(roots.real > 0.0) & (np.abs(roots.imag) < 1e-5 * np.abs(roots.real))].real):
        x = float(root)
        if np.polyval(b, x) <= 0.0:  # the root belongs to the temperature - 1 / tau
            continue
        s = np.pi * x
        if out and abs(s / out[-1].entropy - 1.0) < 1e-5:
            continue
        # d ln T / d ln x = d ln b / d ln x - 2 - (d ln m / d ln x - 1) / 2
        slope = x * np.polyval(np.polyder(b), x) / np.polyval(b, x) - 1.5
        slope -= 0.5 * x * np.polyval(np.polyder(m), x) / np.polyval(m, x)
        winding = 0 if abs(slope) < 1e-5 else int(np.sign(slope))
        capacity = float(s / slope) if winding else float("inf")
        out.append(ThermodynamicState(s, float(kerr_newman_ads_mass(s, j, q, k)), winding, capacity))
    return out


@source(
    "WeiLiuMann2022",
    where="Eq. (6), (10): total winding number of the whole plane (arXiv:2208.01932 pages 2-3)",
    status="read",
    note="counted along a contour, independently of the zeros",
)
def thermodynamic_number(
    inverse_temperature: float,
    angular_momentum: float = 0.0,
    charge: float = 0.0,
    curvature: float = 0.0,
    *,
    entropy_range: tuple[float, float] = (1e-6, 1e8),
) -> Winding:
    """Compute the topological number W of a black hole: how often the field phi winds along the border of its plane.

    Parameters
    ----------
    inverse_temperature, angular_momentum, charge, curvature : float
        As in ``thermodynamic_states``.
    entropy_range : tuple of float
        Entropies between which the zeros are counted.

    Returns
    -------
    Winding
        ``number`` is W, the sum of the winding numbers of all states in the range.

    Raises
    ------
    ContourError
        If a state lies on the border of the range.

    References
    ----------
    [WeiLiuMann2022] Eq. (6), (10).

    Validity
    --------
    The number is that of the class of the black hole if the range contains all of its states.

    Verification
    ------------
    tests/unit/test_thermodynamic_topology.py: table I of the source and that of [Wu2023]; the sum over
    ``thermodynamic_states``.
    """
    if not inverse_temperature > 0.0:
        raise ValueError("the inverse temperature must be positive")
    low, high = entropy_range
    if not 0.0 < low < high:
        raise ValueError("the entropies must be positive and in ascending order")

    def field(point: Array) -> Array:
        u, angle = point
        slope = inverse_temperature * kerr_newman_ads_temperature(np.exp(u), angular_momentum, charge, curvature) - 1.0
        # the length of the first component does not matter; bounded, so that the direction changes evenly
        return np.array([slope / np.sqrt(1.0 + slope**2), -np.cos(angle) / np.sin(angle) ** 2])

    x0, x1, margin = np.log(low), np.log(high), 0.3
    corners = [(x0, margin), (x1, margin), (x1, np.pi - margin), (x0, np.pi - margin)]
    return winding_number(field, corners, samples_per_edge=64)
