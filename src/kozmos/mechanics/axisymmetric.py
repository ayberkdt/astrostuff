"""Motion around an axisymmetric body: is there a third integral besides the energy and the angular momentum?

A satellite of an oblate planet and a star in a disc galaxy move in a potential Phi(R, z) and conserve their energy and the
component L_z of the angular momentum. Whether a third quantity is conserved decides whether their orbits are regular.
For the field of an isolated body in vacuum the answer for quantities quadratic in the momentum is a theorem
([Markakis2014] sections 2.4 and 2.5): there is one if and only if the multipole moments satisfy
M_{L+2} = a^2 M_L, as those of a rotating black hole do. For real a that is the field of two fixed centres, for imaginary a
Vinti's field of an oblate planet.

``axisymmetric_integrals`` answers it for any potential and for polynomials of any degree with
``hidden_symmetry.polynomial_integrals``. All functions work in any consistent set of units.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.mechanics.hidden_symmetry import PolynomialIntegrals, polynomial_integrals

Array = NDArray[np.float64]
AxisymmetricPotential = Callable[[ArrayLike, ArrayLike], ArrayLike]


@source(
    "Markakis2014",
    where="Eq. (29): Phi = -sum_L M_L P_L(z/r) / r^(L+1) (arXiv:1202.5228 page 5)",
    status="read",
    note="written with the usual zonal coefficients, M_L = -G M a^L J_L",
)
def zonal_potential(
    radius: ArrayLike, height: ArrayLike, gm: float, reference_radius: float, coefficients: dict[int, float]
) -> Array:
    """Compute the potential of a body with zonal harmonics J_L.

    Phi = -(GM / r) [1 - sum_L J_L (a / r)^L P_L(z / r)],  r^2 = R^2 + z^2

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm : float
        Gravitational constant times mass.
    reference_radius : float
        Radius a to which the coefficients refer.
    coefficients : dict
        Degree L (at least 1) -> J_L.

    Returns
    -------
    float or ndarray
        Potential per unit mass, in the units of ``gm`` / ``radius``.

    References
    ----------
    [Markakis2014] Eq. (29).

    Validity
    --------
    Outside the smallest sphere that contains the body.

    Verification
    ------------
    tests/unit/test_axisymmetric.py: Laplace's equation, two fixed centres expanded in multipoles.
    """
    if any(degree < 1 for degree in coefficients):
        raise ValueError("the zonal degrees must be at least 1")
    r2 = radius**2 + height**2
    inverse = 1.0 / np.sqrt(r2)
    x, ratio = height * inverse, reference_radius * inverse
    total = 1.0
    previous, current = 1.0, x  # P_0, P_1
    for degree in range(1, max(coefficients, default=0) + 1):
        if degree > 1:
            previous, current = current, ((2 * degree - 1) * x * current - (degree - 1) * previous) / degree
        if degree in coefficients:
            total = total - coefficients[degree] * ratio**degree * current
    return -gm * inverse * total


@source(
    "Markakis2014",
    where="Eq. (32): two masses at z = a and z = -a (arXiv:1202.5228 page 5), and [Cariglia2014] Eq. (77) for unequal ones",
    status="read",
)
def two_centre_potential(radius: ArrayLike, height: ArrayLike, gm_1: float, gm_2: float, half_distance: float) -> Array:
    """Compute the potential of two fixed point masses on the axis.

    Phi = -GM_1 / sqrt(R^2 + (z - a)^2) - GM_2 / sqrt(R^2 + (z + a)^2)

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm_1, gm_2 : float
        Gravitational constant times mass, for the mass at z = +a and at z = -a.
    half_distance : float
        a, half the distance of the two masses.

    Returns
    -------
    float or ndarray
        Potential per unit mass.

    References
    ----------
    [Markakis2014] Eq. (32); [Cariglia2014] Eq. (77).

    Validity
    --------
    Away from the two masses.

    Verification
    ------------
    tests/unit/test_axisymmetric.py: the third integral printed in both sources.
    """
    return -gm_1 / np.sqrt(radius**2 + (height - half_distance) ** 2) - gm_2 / np.sqrt(
        radius**2 + (height + half_distance) ** 2
    )


@source(
    "Markakis2014",
    where="Eq. (33), (34): the oblate case, Vinti's potential of a planet (arXiv:1202.5228 page 5)",
    status="read",
)
def vinti_potential(radius: ArrayLike, height: ArrayLike, gm: float, focal_radius: float) -> Array:
    """Compute the potential of an oblate planet for which the motion of a satellite can be solved.

    Phi = -GM / (rho + c^2 z^2 / rho^3),  R^2 / (rho^2 + c^2) + z^2 / rho^2 = 1

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm : float
        Gravitational constant times mass.
    focal_radius : float
        c. The zonal coefficients are J_2 = c^2 / a^2, J_4 = -J_2^2, J_6 = J_2^3, ... for the reference radius a.

    Returns
    -------
    float or ndarray
        Potential per unit mass.

    References
    ----------
    [Markakis2014] Eq. (33), (34), (31).

    Validity
    --------
    Outside the disc R <= c, z = 0. A real planet has another J_4.

    Verification
    ------------
    tests/unit/test_axisymmetric.py: Laplace's equation, the zonal coefficients, the third integral.
    """
    c2, z2 = focal_radius**2, height**2
    difference = radius**2 + z2 - c2
    root = np.sqrt(difference**2 + 4.0 * c2 * z2)
    rho2 = 0.5 * (difference + root)
    return -gm / (np.sqrt(rho2) * (1.0 + c2 * z2 / rho2**2))


@source(
    "Markakis2014",
    where="Sections 2.1-2.5: H = p^2 / 2 + Phi, invariants K^{ij} p_i p_j + K that commute with L_z (arXiv:1202.5228 pages 3-5)",
    status="read",
    note="the source solves the equations by hand for degree 2 and 4 and for vacuum fields; here any potential and any degree",
)
def axisymmetric_integrals(
    potential: AxisymmetricPotential, radius: float, height: float, degree: int = 2, *, extra: int = 0
) -> PolynomialIntegrals:
    """Count the integrals of motion in an axisymmetric potential that are polynomials in the momenta.

    Without a hidden symmetry the only ones are the polynomials in the energy and L_z: 4 of degree up to 2 (1, L_z,
    L_z^2, H), 9 of degree up to 4. ``irreducible`` counts what comes on top.

    Parameters
    ----------
    potential : callable
        ``potential(radius, height)``, written with operations that ``kozmos.core.taylor`` supports.
    radius, height : float
        Position around which the potential is expanded; not in the plane of symmetry and not on the axis.
    degree : int, optional
        Highest degree in the momenta, default 2.
    extra : int, optional
        As in ``killing.killing_tensors``.

    Returns
    -------
    PolynomialIntegrals
        Integrals that commute with L_z. Coordinates of ``value``: q = (R, z, phi), p = (p_R, p_z, L_z).

    References
    ----------
    [Markakis2014] sections 2 and 3.

    Validity
    --------
    As ``hidden_symmetry.polynomial_integrals``. Degrees up to 5 to 8 can be decided in double precision, depending on
    the potential.

    Verification
    ------------
    tests/unit/test_axisymmetric.py: the two theorems of the source, for potentials that satisfy M_{L+2} = a^2 M_L and
    for others.
    """

    def kinetic(q: NDArray) -> NDArray:
        out = np.zeros((3, 3), dtype=np.result_type(q, float))
        out[0, 0] = out[1, 1] = 1.0
        out[2, 2] = q[0] ** 2
        return out

    return polynomial_integrals(
        lambda q: potential(q[0], q[1]),
        [radius, height, 0.0],
        degree,
        kinetic_metric=kinetic,
        ignorable=(2,),
        extra=extra,
    )
