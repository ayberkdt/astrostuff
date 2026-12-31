"""Potentials of disc galaxies, and which of them have an exact third integral of motion.

A star in an axisymmetric galaxy conserves its energy and L_z. Its orbits look as if they conserved a third quantity as well,
and in models of Staeckel's type, separable in spheroidal coordinates, they do: the Kuzmin-Kutuzov model is one. For the
models in use for the Milky Way (a Miyamoto-Nagai disc, a bulge, a logarithmic halo) a third integral is known only
approximately ([VieiraRamosCaro2014]). ``kozmos.mechanics.axisymmetric.axisymmetric_integrals`` counts the exact ones that are
polynomials in the velocities; ``projects/galaxies/third_integral.py`` does it for all models below.

Except for ``milky_way_potential_km2_s2`` the functions work in any consistent set of units. They are written with arithmetic
alone, so that radius and height may be numbers, arrays, series (``kozmos.core.taylor``) or exact numbers, but not lists.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.galaxies.angular_momentum import G_KPC_KM2_S2_MSUN

Array = NDArray[np.float64]


@source(
    "Helmi2004",
    where="Eq. (2): disc of Miyamoto and Nagai (arXiv:astro-ph/0309579 page 2); also [VieiraRamosCaro2014] Eq. (4)",
    status="read",
)
def miyamoto_nagai_potential(radius: ArrayLike, height: ArrayLike, gm: float, a: float, b: float) -> Array:
    """Compute the potential of a thick disc: Phi = -GM / sqrt(R^2 + (a + sqrt(z^2 + b^2))^2).

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm : float
        Gravitational constant times mass.
    a, b : float
        Scale lengths: b = 0 is a razor-thin disc (Kuzmin's), a = 0 a sphere (Plummer's).

    Returns
    -------
    float or ndarray
        Potential per unit mass.

    References
    ----------
    [Helmi2004] Eq. (2).

    Validity
    --------
    Everywhere for b > 0.

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: far field, Plummer and Kuzmin limits, the rotation curve of [Helmi2004].
    """
    return -gm / np.sqrt(radius**2 + (a + np.sqrt(height**2 + b**2)) ** 2)


@source(
    "Helmi2004",
    where="Eq. (3): spherical bulge of Hernquist (arXiv:astro-ph/0309579 page 2)",
    status="read",
)
def hernquist_potential(radius: ArrayLike, height: ArrayLike, gm: float, c: float) -> Array:
    """Compute the potential of a bulge: Phi = -GM / (r + c), r^2 = R^2 + z^2.

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm : float
        Gravitational constant times mass.
    c : float
        Scale length.

    Returns
    -------
    float or ndarray
        Potential per unit mass.

    References
    ----------
    [Helmi2004] Eq. (3).

    Validity
    --------
    Everywhere; not smooth at the centre.

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: far field, the rotation curve of [Helmi2004].
    """
    return -gm / (np.sqrt(radius**2 + height**2) + c)


@source(
    "Helmi2004",
    where="Eq. (1): Phi = v^2 ln(R^2 + z^2 / q^2 + d^2) (arXiv:astro-ph/0309579 page 2)",
    status="read",
)
def logarithmic_potential(radius: ArrayLike, height: ArrayLike, v: float, d: float, q: float = 1.0) -> Array:
    """Compute the potential of a halo with a flat rotation curve: Phi = v^2 ln(R^2 + z^2 / q^2 + d^2).

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    v : float
        Velocity; the circular velocity far out is sqrt(2) v.
    d : float
        Core radius.
    q : float, optional
        Axis ratio of the surfaces of equal potential, default 1 (spherical).

    Returns
    -------
    float or ndarray
        Potential per unit mass. The logarithm is taken of the number of squared length units.

    References
    ----------
    [Helmi2004] Eq. (1).

    Validity
    --------
    Everywhere for d > 0. The density becomes negative near the axis if q is too small.

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: the rotation curve of [Helmi2004].
    """
    return v**2 * np.log(radius**2 + height**2 / q**2 + d**2)


@source(
    "VieiraRamosCaro2014",
    where="Eq. (5) (arXiv:1305.7078 page 4)",
    status="read",
)
def kuzmin_kutuzov_potential(radius: ArrayLike, height: ArrayLike, gm: float, a: float, c: float) -> Array:
    """Compute the potential of a disc galaxy with an exact third integral.

    Phi = -GM / sqrt(R^2 + z^2 + a^2 + c^2 + 2 sqrt(a^2 c^2 + c^2 R^2 + a^2 z^2))

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    gm : float
        Gravitational constant times mass.
    a, c : float
        Scale lengths in the plane and perpendicular to it; a = c is Henon's isochrone sphere.

    Returns
    -------
    float or ndarray
        Potential per unit mass.

    References
    ----------
    [VieiraRamosCaro2014] Eq. (5).

    Validity
    --------
    Everywhere for c > 0.

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: the isochrone limit, its third integral, the orbits of [VieiraRamosCaro2014] Fig. 4.
    """
    inner = np.sqrt(a**2 * c**2 + c**2 * radius**2 + a**2 * height**2)
    return -gm / np.sqrt(radius**2 + height**2 + a**2 + c**2 + 2.0 * inner)


@source(
    "VieiraRamosCaro2014",
    where="Eq. (6) and (7), without the factor 2 on their left sides: coordinate hyperbolae and ellipses "
    "(arXiv:1305.7078 page 4)",
    status="read",
)
def spheroidal_coordinates(radius: ArrayLike, height: ArrayLike, a: float, c: float) -> tuple[Array, Array]:
    """Compute the coordinates in which the Kuzmin-Kutuzov model separates.

    lambda_-, lambda_+ = [a^2 + c^2 + R^2 + z^2 -+ sqrt((a^2 - c^2 + R^2)^2 - 2 (a^2 - c^2 - R^2) z^2 + z^4)] / 2

    An orbit fills a box in these coordinates: it is bounded above and below by hyperbolae of constant lambda_- and
    inside and outside by ellipses of constant lambda_+.

    Parameters
    ----------
    radius, height : float or ndarray
        Cylindrical coordinates R and z.
    a, c : float
        Scale lengths, as in ``kuzmin_kutuzov_potential``.

    Returns
    -------
    lower, upper : float or ndarray
        lambda_- (between c^2 and a^2 for a > c) and lambda_+ (at least a^2), in squared units of length. The potential is
        -GM / (sqrt(lambda_-) + sqrt(lambda_+)).

    References
    ----------
    [VieiraRamosCaro2014] Eq. (6), (7).

    Validity
    --------
    a > c > 0 (oblate).

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: the potential, the box of an integrated orbit.
    """
    total = a**2 + c**2 + radius**2 + height**2
    root = np.sqrt((a**2 - c**2 + radius**2) ** 2 - 2.0 * (a**2 - c**2 - radius**2) * height**2 + height**4)
    upper = 0.5 * (total + root)
    # the product of the two is a^2 c^2 + c^2 R^2 + a^2 z^2: no cancellation
    return (a**2 * c**2 + c**2 * radius**2 + a**2 * height**2) / upper, upper


@source(
    "Helmi2004",
    where="Eq. (1)-(3) and the parameters below them (arXiv:astro-ph/0309579 page 2)",
    status="read",
    note="the gravitational constant times a solar mass is that of kozmos.core.constants. The source states a circular "
    "velocity of 229 km/s at the Sun; its parameters give 224 km/s at 8 kpc and 225 km/s at 8.5 kpc",
)
def milky_way_potential_km2_s2(radius_kpc: ArrayLike, height_kpc: ArrayLike, halo_flattening: float = 1.0) -> Array:
    """Compute the potential of a simple model of the Milky Way: disc, bulge and halo.

    Parameters
    ----------
    radius_kpc, height_kpc : float or ndarray
        Cylindrical coordinates R and z [kpc].
    halo_flattening : float, optional
        Axis ratio q of the halo potential, default 1; the source uses 0.8 to 1.25.

    Returns
    -------
    float or ndarray
        Potential [km^2 s^-2]; it grows without limit outwards, so that its zero has no meaning.

    References
    ----------
    [Helmi2004] Eq. (1)-(3): disc of 1e11 solar masses (a = 6.5 kpc, b = 0.26 kpc), bulge of 3.4e10 (0.7 kpc), halo with
    v = 131.5 km/s and d = 12 kpc.

    Validity
    --------
    A model of the year 2004, made for the orbit of a satellite galaxy between 10 and 60 kpc; no bar, no spiral arms.

    Verification
    ------------
    tests/unit/test_galaxy_potentials.py: a circular velocity of 186 km/s far out, as the source states.
    """
    disc = miyamoto_nagai_potential(radius_kpc, height_kpc, 1e11 * G_KPC_KM2_S2_MSUN, 6.5, 0.26)
    bulge = hernquist_potential(radius_kpc, height_kpc, 3.4e10 * G_KPC_KM2_S2_MSUN, 0.7)
    return disc + bulge + logarithmic_potential(radius_kpc, height_kpc, 131.5, 12.0, halo_flattening)
