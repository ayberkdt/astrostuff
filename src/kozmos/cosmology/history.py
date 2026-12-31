"""Distances and the growth of structure for any expansion history given as a function E(z) = H(z) / H0.

``kozmos.cosmology.distances`` computes distances for the class ``Cosmology`` (w0-wa dark energy with curvature and
radiation). A model that is defined by its own equations, such as a scalar field, has no place there. The functions
here take E(z) itself, for a flat universe, and return dimensionless distances in units of the Hubble distance
c / H0: what supernovae and baryon acoustic oscillations measure does not depend on H0 separately. The growth of
structure needs E(z) and the matter density, as long as the dark energy itself does not cluster.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from kozmos._sources import source

Array = NDArray[np.float64]
EFunction = Callable[[Array], ArrayLike]

_STEP = 0.02  # longest interval of the quadrature in ln(1 + z)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)


def _redshifts(z: ArrayLike) -> Array:
    arr = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("redshifts must be finite and not negative")
    return arr


def _evaluate(e_function: EFunction, z: Array) -> Array:
    e = np.asarray(e_function(z), dtype=float)
    if e.shape != z.shape:
        raise ValueError("e_function must return one value for every redshift")
    if not np.all(np.isfinite(e)) or np.any(e <= 0.0):
        raise ValueError("E(z) must be finite and positive")
    return e


@source(
    "DESI2025DR2",
    where="Eq. (4): D_M(z) = (c / H0) integral_0^z dz' / (H(z') / H0) in a flat universe (arXiv:2503.14738 page 4)",
    status="read",
    note="returned in units of c / H0; the quadrature (Gauss-Legendre, 6 points per interval of at most 0.02 in "
    "ln(1 + z)) is this project's",
)
def comoving_distance_hubble_units(z: ArrayLike, e_function: EFunction) -> Array:
    """Compute the comoving distance of a flat universe in units of c / H0: d(z) = integral_0^z dz' / E(z').

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    e_function : callable
        ``e_function(z) -> H(z) / H0``, accepting an array.

    Returns
    -------
    float or ndarray
        D_M H0 / c, dimensionless.

    References
    ----------
    [DESI2025DR2] Eq. (4).

    Validity
    --------
    Flat universe. E(z) must be smooth on the scale 0.02 in ln(1 + z).

    Verification
    ------------
    tests/unit/test_history.py: against ``distances.comoving_distance_mpc`` and the closed form of the
    Einstein-de Sitter universe, 2 (1 - 1 / sqrt(1 + z)).
    """
    arr = _redshifts(z)
    flat = arr.ravel()
    if flat.size == 0:
        return np.zeros_like(arr)
    top = float(flat.max())
    if top == 0.0:
        return np.zeros_like(arr)[()]
    log_top = float(np.log1p(top))
    grid = np.expm1(np.linspace(0.0, log_top, max(2, int(np.ceil(log_top / _STEP)) + 1)))
    points = np.unique(np.concatenate([np.minimum(grid, top), flat]))
    half = 0.5 * np.diff(points)
    middle = 0.5 * (points[1:] + points[:-1])
    nodes = middle[:, None] + half[:, None] * _NODES[None, :]
    values = 1.0 / _evaluate(e_function, nodes.ravel()).reshape(nodes.shape)
    cumulative = np.concatenate([[0.0], np.cumsum(half * (values @ _WEIGHTS))])
    return cumulative[np.searchsorted(points, flat)].reshape(arr.shape)[()]


@source(
    "DESI2025DR2",
    where="text after Eq. (5) and Section I (arXiv:2503.14738 page 5): D_L(z) = (1 + z) D_M(z)",
    status="read",
    note="the modulus is 5 log10 of it up to a constant; the factor (1 + z_hel) in place of (1 + z) is the convention of "
    "the likelihood code distributed with the samples (Cobaya, base_classes/sn.py, read on 28 December 2026)",
)
def distance_modulus_shape(z: ArrayLike, e_function: EFunction, z_heliocentric: ArrayLike | None = None) -> Array:
    """Compute the distance modulus up to an additive constant: 5 log10[(1 + z_hel) D_M(z) H0 / c].

    The constant, 5 log10(c / H0 / 10 pc) plus the absolute magnitude of the supernovae, is fitted.

    Parameters
    ----------
    z : float or ndarray
        Redshift in the CMB frame, corrected for peculiar velocities.
    e_function : callable
        ``e_function(z) -> H(z) / H0``.
    z_heliocentric : float or ndarray, optional
        Heliocentric redshift; default ``z``.

    Returns
    -------
    float or ndarray
        Modulus in magnitudes, up to a constant; -inf at z = 0.

    References
    ----------
    [DESI2025DR2] Section I.

    Validity
    --------
    Flat universe.

    Verification
    ------------
    tests/unit/test_history.py: constant difference from ``distances.distance_modulus``.
    """
    z_hel = z if z_heliocentric is None else z_heliocentric
    distance = comoving_distance_hubble_units(z, e_function)
    with np.errstate(divide="ignore"):
        return 5.0 * np.log10((1.0 + _redshifts(z_hel)) * distance)


class LinearGrowth(NamedTuple):
    """Growth of the matter density contrast delta.

    Attributes
    ----------
    factor : float or ndarray
        D(z) = delta(z) / delta(0).
    rate : float or ndarray
        f(z) = d ln delta / d ln a.
    since_matter_era : float
        delta(0) / [delta(z_start) (1 + z_start)]: the growth until today in units of the growth that a universe of
        matter alone would have had since z_start.
    """

    factor: Array
    rate: Array
    since_matter_era: float


@source(
    "Demianski2004",
    where="Eq. (28): delta'' + 2 H delta' - 4 pi G rho_m delta = 0, and Eq. (33): f = d ln delta / d ln a "
    "(arXiv:astro-ph/0410445 pages 6-7)",
    status="read",
    note="integrated here in ln a for delta and P = a^2 E d(delta)/d ln a, dP/d ln a = (3/2) Omega_m delta / (a E), a "
    "form without the derivative of E (this project)",
)
def linear_growth(
    z: ArrayLike, e_function: EFunction, omega_m: float, *, z_start: float = 1000.0, rtol: float = 1e-10
) -> LinearGrowth:
    """Compute the linear growth of matter perturbations for a flat universe with the expansion rate E(z).

    Parameters
    ----------
    z : float or ndarray
        Redshift, between 0 and ``z_start``.
    e_function : callable
        ``e_function(z) -> H(z) / H0``, accepting an array.
    omega_m : float
        Density parameter today of the matter that clusters.
    z_start : float, optional
        Redshift of the initial condition delta ~ a, default 1000.
    rtol : float, optional
        Relative tolerance of the integration, default 1e-10.

    Returns
    -------
    LinearGrowth
        D(z), f(z) and the growth since the matter era.

    Raises
    ------
    ValueError
        If a redshift is outside [0, z_start], ``omega_m`` is not positive or E(z) is not finite and positive.
    RuntimeError
        If the integration fails.

    References
    ----------
    [Demianski2004] Eq. (28), (33).

    Validity
    --------
    General relativity, matter without pressure, scales far inside the horizon. The dark energy must not cluster: true for
    the cosmological constant, and for a scalar field below the horizon, where its sound speed is that of light.
    Matter must dominate at ``z_start``. Radiation may be part of E(z); starting at z = 1000 it leaves an error of
    about 1e-6 in D.

    Verification
    ------------
    tests/unit/test_history.py: Einstein-de Sitter universe, D = a and f = 1; ``growth.growth_factor`` for w0-wa dark
    energy. tests/unit/test_noether_dark_energy.py: the hypergeometric solution of the source.
    """
    arr = _redshifts(z)
    if np.any(arr > z_start):
        raise ValueError(f"redshifts must not exceed z_start = {z_start:g}")
    if not omega_m > 0.0 or not rtol > 0.0:
        raise ValueError("omega_m and the tolerance must be positive")

    def e_at(n: float) -> float:
        return float(_evaluate(e_function, np.array([np.expm1(-min(n, 0.0))]))[0])

    def rhs(n: float, y: Array) -> list[float]:
        a, e = np.exp(min(n, 0.0)), e_at(n)
        return [y[1] / (a * a * e), 1.5 * omega_m * y[0] / (a * e)]

    n_start = -float(np.log1p(z_start))
    a_start = np.exp(n_start)
    _evaluate(e_function, np.expm1(np.linspace(0.0, -n_start, 1001)))  # an expansion that stops on the way is refused
    solution = solve_ivp(
        rhs,
        (n_start, 0.0),
        [1.0, a_start**2 * e_at(n_start)],  # delta in units of its value at z_start
        method="DOP853",
        rtol=rtol,
        atol=0.0,
        dense_output=True,
        first_step=min(0.01, -n_start) if n_start < 0.0 else None,
    )
    if not solution.success:
        raise RuntimeError(f"the growth equation could not be integrated: {solution.message}")
    flat = arr.ravel()
    delta, momentum = solution.sol(-np.log1p(flat))
    today = float(solution.y[0, -1])
    a = 1.0 / (1.0 + flat)
    rate = momentum / (a**2 * (_evaluate(e_function, flat) if flat.size else 1.0)) / delta
    return LinearGrowth((delta / today).reshape(arr.shape)[()], rate.reshape(arr.shape)[()], today * a_start)
