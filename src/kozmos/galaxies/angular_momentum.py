"""Where the spin of a galaxy comes from: the tides of its surroundings.

In an isolated cloud the rotation of the whole is a symmetry of the Lagrangian and the angular momentum is conserved
(Noether's theorem, ``kozmos.mechanics.noether``). The gravity of the matter around it breaks this symmetry. To lowest
order the tidal field Psi_ij exerts the torque that turns the cloud, and the angular momentum grows as

    L_a = -a^2 dD/dt e_abc I_bs Psi_sc,

where I is the tensor of second moments of the matter that will form the galaxy, D the growth factor and a the scale
factor. L vanishes if the cloud is a sphere, or if its axes coincide with those of the tide.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.constants import GM_SUN, PARSEC

Array = NDArray[np.float64]

_LEVI_CIVITA = np.zeros((3, 3, 3))
_LEVI_CIVITA[[0, 1, 2], [1, 2, 0], [2, 0, 1]] = 1.0
_LEVI_CIVITA[[0, 1, 2], [2, 0, 1], [1, 2, 0]] = -1.0

G_KPC_KM2_S2_MSUN = GM_SUN.value / (1e3 * PARSEC.value) / 1e6  # G in kpc (km/s)^2 / Msun


@source(
    "Schaefer2009",
    where="Eq. (28): I_bs = rho_0 a^3 integral d^3q (q - q_mean)_b (q - q_mean)_s (arXiv:0808.0203 page 4)",
    status="read",
)
def second_moments(positions: ArrayLike, weights: ArrayLike | None = None) -> Array:
    """Compute the tensor of second moments of a cloud about its centre of mass, per unit mass.

    I_ij = sum_k m_k (q_k - q_mean)_i (q_k - q_mean)_j / sum_k m_k.

    Parameters
    ----------
    positions : ndarray (3, n)
        Initial (Lagrangian) coordinates of the matter.
    weights : ndarray (n,), optional
        Masses; equal by default.

    Returns
    -------
    ndarray (3, 3)
        Second moments in the square of the unit of ``positions``.

    References
    ----------
    [Schaefer2009] Eq. (28), divided by the mass.

    Validity
    --------
    This is not the inertia tensor of a rigid body, tr(I) 1 - I; the antisymmetric product with a tide is the same up to
    the sign.

    Verification
    ------------
    tests/unit/test_angular_momentum.py: a box.
    """
    q = np.asarray(positions, dtype=float)
    if q.ndim != 2 or q.shape[0] != 3 or q.shape[1] == 0:
        raise ValueError("positions must have the shape (3, n)")
    m = np.ones(q.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    if m.shape != (q.shape[1],) or np.any(m < 0.0) or not np.sum(m) > 0.0:
        raise ValueError("weights must be n numbers that are not negative")
    d = q - (q @ m / np.sum(m))[:, None]
    return (d * m) @ d.T / np.sum(m)


@source(
    "Schaefer2009",
    where="Eq. (23)-(29) (arXiv:0808.0203 page 4)",
    status="read",
    note="Eq. (29) of the source is printed without the minus sign that follows from its Eq. (24)-(28); direct sums over "
    "particles confirm the sign used here",
)
def tidal_angular_momentum(moments: ArrayLike, tidal_tensor: ArrayLike, rate: float = 1.0) -> Array:
    """Compute the angular momentum per unit mass that the tides give to a cloud: l_a = -rate e_abc I_bs Psi_sc.

    Parameters
    ----------
    moments : ndarray (3, 3)
        Second moments per unit mass, from ``second_moments`` (comoving length^2).
    tidal_tensor : ndarray (3, 3)
        d_i d_j Psi at the cloud, with Laplace Psi = delta, for growth factor 1; from ``random_field.tidal_tensor``.
    rate : float
        a^2 dD/dt, in 1 / time.

    Returns
    -------
    ndarray (3,)
        Angular momentum per unit mass about the centre of mass.

    References
    ----------
    [Schaefer2009] Eq. (29).

    Validity
    --------
    First order in the displacement; the tidal field is taken as constant over the cloud. The growth stops when the
    cloud turns around and collapses.

    Verification
    ------------
    tests/unit/test_angular_momentum.py: direct sums over particles; the torque is the violation of the rotation
    symmetry that ``mechanics.noether.symmetry_defect`` measures.
    """
    i, psi = np.asarray(moments, dtype=float), np.asarray(tidal_tensor, dtype=float)
    if i.shape != (3, 3) or psi.shape != (3, 3):
        raise ValueError("both tensors must have the shape (3, 3)")
    return -rate * np.einsum("abc,bs,sc->a", _LEVI_CIVITA, i, psi)


@source(
    "Schaefer2009",
    where="Eq. (62): lambda = L sqrt|E| / (G M^(5/2)) (arXiv:0808.0203 page 8)",
    status="read",
    note="also [MoMaoWhite1998] Eq. (9)",
)
def spin_parameter(specific_angular_momentum: ArrayLike, specific_energy: ArrayLike, mass_msun: ArrayLike) -> Array:
    """Compute the spin parameter: lambda = L sqrt|E| / (G M^(5/2)) = l sqrt|e| / (G M).

    It compares the rotation with the rotation that would support the object against gravity: about 0.4 for a disc
    held by rotation, about 0.05 for haloes of dark matter.

    Parameters
    ----------
    specific_angular_momentum : float or ndarray
        l = L / M [kpc km/s].
    specific_energy : float or ndarray
        e = E / M, total energy per unit mass [km^2/s^2]; the sign is ignored.
    mass_msun : float or ndarray
        Mass [Msun].

    Returns
    -------
    float or ndarray
        lambda, dimensionless.

    References
    ----------
    [Schaefer2009] Eq. (62).

    Validity
    --------
    Bound objects.

    Verification
    ------------
    tests/unit/test_angular_momentum.py: singular isothermal sphere, [MoMaoWhite1998] Eq. (11), (12).
    """
    e = np.abs(np.asarray(specific_energy, dtype=float))
    spin = np.asarray(specific_angular_momentum, dtype=float) * np.sqrt(e)
    return (spin / (G_KPC_KM2_S2_MSUN * np.asarray(mass_msun, dtype=float)))[()]


@source(
    "Bullock2001",
    where="Eq. (5): lambda' = J / (sqrt 2 M V R) (arXiv:astro-ph/0011001 page 3)",
    status="read",
)
def halo_spin_parameter(specific_angular_momentum: ArrayLike, velocity_km_s: ArrayLike, radius_kpc: ArrayLike) -> Array:
    """Compute the spin parameter that needs no energy: lambda' = l / (sqrt 2 V R).

    Parameters
    ----------
    specific_angular_momentum : float or ndarray
        Angular momentum per unit mass within R [kpc km/s].
    velocity_km_s : float or ndarray
        Circular velocity at R, V^2 = G M / R [km/s].
    radius_kpc : float or ndarray
        Radius of the halo [kpc].

    Returns
    -------
    float or ndarray
        lambda', dimensionless.

    References
    ----------
    [Bullock2001] Eq. (5).

    Validity
    --------
    Equal to ``spin_parameter`` for a truncated singular isothermal sphere.

    Verification
    ------------
    tests/unit/test_angular_momentum.py
    """
    product = np.asarray(velocity_km_s, dtype=float) * np.asarray(radius_kpc, dtype=float)
    return (np.asarray(specific_angular_momentum, dtype=float) / (np.sqrt(2.0) * product))[()]


@source(
    "Schaefer2009",
    where="Eq. (29), (62), and the text after Eq. (29): the torque works until turnaround (arXiv:0808.0203 pages 4, 8)",
    status="read",
    note="the closed form is a derivation of this project: matter-dominated universe (D = a), uniform sphere at turnaround "
    "with E = -(3/5) G M^2 / R, mean density (3 pi / 4)^2 times the background and linear overdensity "
    "(3/5) (3 pi / 4)^(2/3) = 1.06, from [CooraySheth2002] Eq. (50), (51)",
)
def turnaround_spin_parameter(
    moments: ArrayLike, tidal_tensor: ArrayLike, overdensity: float, lagrangian_radius: float
) -> float:
    """Estimate the spin parameter of a cloud when it stops expanding.

    lambda = (6/5)^(1/2) (3/5) (3 pi / 4) |e_abc I_bs Psi_sc| / (delta R^2).

    Parameters
    ----------
    moments : ndarray (3, 3)
        Second moments per unit mass, from ``second_moments``.
    tidal_tensor : ndarray (3, 3)
        d_i d_j Psi at the cloud, at any one time of the linear regime.
    overdensity : float
        Mean linear overdensity delta of the cloud at the same time.
    lagrangian_radius : float
        Radius R of the sphere of mean density that contains the mass of the cloud, in the unit of ``moments``^(1/2).

    Returns
    -------
    float
        lambda, dimensionless. It does not depend on the time at which the arguments are given.

    References
    ----------
    [Schaefer2009] Eq. (29), (62). [CooraySheth2002] Eq. (50), (51).

    Validity
    --------
    An order-of-magnitude estimate: linear theory is used up to turnaround, the collapse is that of a sphere, and what
    happens later (mergers, loss of matter) is left out.

    Verification
    ------------
    tests/unit/test_angular_momentum.py: the definition evaluated with numbers in physical units.
    """
    if not (overdensity > 0.0 and lagrangian_radius > 0.0):
        raise ValueError("overdensity and lagrangian_radius must be positive")
    torque = float(np.linalg.norm(tidal_angular_momentum(moments, tidal_tensor)))
    return float(np.sqrt(1.2) * 0.6 * (0.75 * np.pi) * torque / (overdensity * lagrangian_radius**2))
