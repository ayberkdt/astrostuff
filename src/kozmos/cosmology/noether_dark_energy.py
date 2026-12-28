"""Dark energy from a Noether symmetry: the potential, its exact expansion history, and nothing left to choose.

For a flat universe with dust and a scalar field, the Einstein equations follow from a point-particle Lagrangian for
the scale factor a and the field phi (units 8 pi G = 1),

    L = -3 a a'^2 + a^3 (phi'^2 / 2 - V(phi)),

[TsamparlisPaliathanasis2018] Eq. (116). The dust enters only through the value of the energy function. For most
potentials this Lagrangian has one symmetry, the translation in time. ``mechanics.symmetry.point_symmetries`` finds
more for exponentials, and most of all for one slope,

    V ~ exp(-sqrt(3/2) phi)      (lambda^2 = 3/2),

where their number jumps from two to six (tests/unit/test_symmetry.py). The equations of motion are then linear in
suitable variables and the general solution is elementary: Rubano and Scudellaro [RubanoScudellaro2002]. The same
holds when a constant is added to the potential (derivation below), which contains the cosmological constant as a
special case:

    V(phi) = V_L + V_1 exp(-sqrt(3/2) phi).

Of the solutions this module takes the one in which the field starts at rest ("thawing"): both variables of the
source vanish at the big bang, its choice u_2 = v_2 = 0. Then the expansion history has the matter density Omega_m
and the fraction f = V_1 / (V_L + V_1) as its only parameters (V_1 taken at the initial field value). f = 0 is the
cosmological constant; f = 1 is the pure exponential, a dark energy that evolves and has no more free parameters than
the cosmological constant has.

Derivation (this project; for f = 1 it repeats Eq. (10)-(35) of the source). With a^3 = u w and
phi = ln(u / w) / sqrt(3/2) the Lagrangian becomes L = -(4/3) u' w' - V_L u w - V_1 w^2, hence w'' = (3/4) V_L w and
u'' = (3/4)(V_L u + 2 V_1 w). In units of H0 with the potential in units of the critical density, V = 3 v, and the
time s = sqrt(v_L + v_1) H0 t, the solution that vanishes at s = 0 is, up to constant factors,

    S(s) = sinh(k s) / k,   R(s) = (s cosh(k s) - S(s)) / (2 k^2),   k = (3/2) sqrt(1 - f),
    a^3 = (Omega_m / v) G(s),   G = (9/4) [S^2 + (9/2) f S R],   v = v_L + v_1,

where the factor in front follows from the Friedmann equation at early times. Today a = 1 and H = H0, which gives
Omega_m = 9 G / G'^2 at s_0 and v = 9 G^2 / G'^2.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import hyp2f1

from kozmos._sources import source
from kozmos.core.constants import JULIAN_YEAR_SECONDS, MEGAPARSEC
from kozmos.cosmology.history import LinearGrowth

Array = NDArray[np.float64]
Potential = Callable[[ArrayLike], ArrayLike]

SLOPE = float(np.sqrt(1.5))  # lambda = -V_phi / V of the symmetric potential, in units 8 pi G = 1

_SERIES = 1.0  # below this k s the differences of hyperbolic functions are summed as power series


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (116) with epsilon = 1 (arXiv:1806.05888 page 25)",
    status="read",
    note="the source prints a^2 phidot^2 in Eq. (113) and (116); its own field equation (115), phi'' + 3 (a'/a) phi' + V_phi "
    "= 0, and its transformation (117)-(121) hold for a^3 phidot^2, which is used here",
)
def minisuperspace_lagrangian(potential: Potential) -> Callable[[Array, Array, float], ArrayLike]:
    """Build the Lagrangian of a flat universe with a scalar field: L = -3 a a'^2 + a^3 (phi'^2 / 2 - V(phi)).

    Parameters
    ----------
    potential : callable
        V(phi) in units 8 pi G = 1; complex safe.

    Returns
    -------
    callable
        ``lagrangian(q, v, t)`` with q = (a, phi), for the functions of ``kozmos.mechanics``.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (116).

    Validity
    --------
    Flat Friedmann universe, minimally coupled canonical field, lapse 1. Dust of density rho_m0 / a^3 does not appear in L;
    it fixes the energy function: h = p . v - L = -rho_m0 (the Friedmann equation).

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: the Euler-Lagrange equations are the second Friedmann equation and the
    Klein-Gordon equation; h is constant along ``integrate_quintessence``.
    """

    def lagrangian(q: Array, v: Array, t: float) -> ArrayLike:
        a, phi = q
        return -3.0 * a * v[0] ** 2 + a**3 * (0.5 * v[1] ** 2 - potential(phi))

    return lagrangian


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (120), Eq. (121) with Eq. (117)-(119), epsilon = 1 (arXiv:1806.05888 pages 25-26)",
    status="read",
)
def flat_minisuperspace_lagrangian(potential: Potential) -> Callable[[Array, Array, float], ArrayLike]:
    """Build the same Lagrangian in flat coordinates: L = (y'^2 - x'^2) / 2 - (3/8)(x^2 - y^2) V(phi(x, y)).

    In these coordinates the kinetic part is that of a flat plane with one time-like direction, so that
    symmetries are polynomials and ``point_symmetries`` finds them.

    Parameters
    ----------
    potential : callable
        V(phi) in units 8 pi G = 1; complex safe.

    Returns
    -------
    callable
        ``lagrangian(q, v, t)`` with q = (x, y), x > |y|.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (117)-(121).

    Validity
    --------
    As ``minisuperspace_lagrangian``.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: equal to ``minisuperspace_lagrangian`` under the change of coordinates.
    """

    def lagrangian(q: Array, v: Array, t: float) -> ArrayLike:
        x, y = q
        theta = 0.5 * np.log((x + y) / (x - y))
        return 0.5 * (v[1] ** 2 - v[0] ** 2) - 0.375 * (x**2 - y**2) * potential(theta / np.sqrt(0.375))

    return lagrangian


@source(
    "TsamparlisPaliathanasis2018",
    where="Eq. (117), Eq. (118): r = sqrt(8/3) a^(3/2), theta = sqrt(3/8) phi, x = r cosh theta, y = r sinh theta",
    status="read",
)
def minisuperspace_coordinates(a: ArrayLike, phi: ArrayLike) -> tuple[Array, Array]:
    """Transform (a, phi) to the flat coordinates: x = sqrt(8/3) a^(3/2) cosh(sqrt(3/8) phi), y with sinh.

    Parameters
    ----------
    a : float or ndarray
        Scale factor, positive.
    phi : float or ndarray
        Field in units 8 pi G = 1.

    Returns
    -------
    x, y : float or ndarray
        Flat coordinates, x > |y|.

    References
    ----------
    [TsamparlisPaliathanasis2018] Eq. (117), (118).

    Validity
    --------
    Any a > 0.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: Eq. (119), a = [3 (x^2 - y^2) / 8]^(1/3).
    """
    r = np.sqrt(8.0 / 3.0) * np.asarray(a, dtype=float) ** 1.5
    theta = np.sqrt(0.375) * np.asarray(phi, dtype=float)
    return (r * np.cosh(theta))[()], (r * np.sinh(theta))[()]


@source(
    "RubanoScudellaro2002",
    where="Eq. (8), Eq. (9): V = B^2 exp(-sigma phi), sigma^2 = 12 pi G / c^2 (arXiv:astro-ph/0103335 page 3)",
    status="read",
    note="sigma^2 = 3/2 in units 8 pi G = 1; the constant term is this project's addition (module docstring)",
)
def symmetric_potential(phi: ArrayLike, omega_lambda: float, omega_exponential: float) -> Array:
    """Evaluate the potential with the largest symmetry: v = omega_lambda + omega_exponential exp(-sqrt(3/2) phi).

    Parameters
    ----------
    phi : float or ndarray
        Field in units 8 pi G = 1.
    omega_lambda, omega_exponential : float
        Constant and exponential part at phi = 0, in units of the critical density today, as ``integrate_quintessence``
        expects its potential.

    Returns
    -------
    float or ndarray
        v(phi). Complex input gives a complex result.

    References
    ----------
    [RubanoScudellaro2002] Eq. (8), (9).

    Validity
    --------
    For omega_lambda = 0 the potential of the source.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py
    """
    return omega_lambda + omega_exponential * np.exp(-SLOPE * np.asarray(phi))


# --------------------------------------------------------------------------------------
# the thawing solution
# --------------------------------------------------------------------------------------


def _parts(s: Array, f: float) -> tuple[Array, Array, Array, Array]:
    """S, S', R, R' of the module docstring, without cancellation for small k s."""
    k = 1.5 * np.sqrt(1.0 - f)
    x = k * s
    small = x < _SERIES
    xs = np.where(small, x, 1.0) ** 2
    # sinh(x)/x and (cosh x - sinh(x)/x) / (2 x^2) = sum_n n x^(2n-2) / (2n+1)!
    sinhc, r, factorial = np.zeros_like(xs), np.zeros_like(xs), 1.0
    for n in range(12):
        sinhc += xs**n / factorial
        if n > 0:
            r += n * xs ** (n - 1) / factorial
        factorial *= (2 * n + 2) * (2 * n + 3)
    xl = np.where(small, 1.0, x)
    sinhc = np.where(small, sinhc, np.sinh(xl) / xl)
    r = np.where(small, r, (np.cosh(xl) - np.sinh(xl) / xl) / (2.0 * xl**2))
    return s * sinhc, np.cosh(x), s**3 * r, 0.5 * s**2 * sinhc


def _g(s: Array, f: float) -> tuple[Array, Array]:
    """G(s) and dG/ds."""
    big_s, ds, big_r, dr = _parts(s, f)
    u, du = big_s + 4.5 * f * big_r, ds + 4.5 * f * dr
    return 2.25 * big_s * u, 2.25 * (ds * u + big_s * du)


def _check(omega_m: float, fraction: float) -> None:
    if not 0.0 < omega_m < 1.0:
        raise ValueError("omega_m must lie between 0 and 1")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("exponential_fraction must lie between 0 and 1")


def _today(omega_m: float, f: float) -> tuple[float, float]:
    """The time s_0 at which a = 1, and v = v_L + v_1."""

    def excess(log_s: float) -> float:
        g, dg = _g(np.array(np.exp(log_s)), f)
        return float(np.log(9.0 * g / dg**2) - np.log(omega_m))

    low, high = -12.0, 0.0
    while excess(high) > 0.0:
        high += 0.5
        if high > 8.0:
            raise ValueError(f"omega_m = {omega_m:.3g} is too small for this model")
    s0 = float(np.exp(brentq(excess, low, high, xtol=1e-15, rtol=8.9e-16)))
    g, dg = _g(np.array(s0), f)
    return s0, float((3.0 * g / dg) ** 2)


def _times(z: ArrayLike, omega_m: float, f: float) -> tuple[Array, float, float]:
    """Solve a(s) = 1 / (1 + z) for s (Newton in the logarithms); return s, s_0 and v."""
    zp1 = 1.0 + np.asarray(z, dtype=float)
    if not np.all(np.isfinite(zp1)) or np.any(zp1 <= 0.0):
        raise ValueError("the redshift must be finite and larger than -1")
    s0, v = _today(omega_m, f)
    target = float(np.log(_g(np.array(s0), f)[0])) - 3.0 * np.log(zp1)
    # early times: G = (9/4) s^2; the logarithmic slope of G is between 2 and large values, the iteration is monotonic
    log_s = np.minimum(0.5 * (target - np.log(2.25)), np.log(s0) + np.maximum(0.0, -np.log(zp1)) * 3.0)
    for _ in range(100):
        s = np.exp(log_s)
        g, dg = _g(s, f)
        step = (target - np.log(g)) / (s * dg / g)
        log_s = log_s + step
        if np.all(np.abs(step) < 1e-15 * np.maximum(1.0, np.abs(log_s))):
            break
    return np.exp(log_s), s0, v


@source(
    "RubanoScudellaro2002",
    where="Eq. (32)-(35) (arXiv:astro-ph/0103335 page 6): a(tau), (1 + z)^3, H and Omega_m of the solution with u_2 = v_2 = 0",
    status="read",
    note="for exponential_fraction = 1, tau^2 = (3/4) s^2; the family with a constant term is derived in the module "
    "docstring",
)
def thawing_e_function(z: ArrayLike, omega_m: float, exponential_fraction: float = 1.0) -> Array:
    """Compute E(z) = H(z) / H0 of the symmetric dark energy with a field that starts at rest.

    Parameters
    ----------
    z : float or ndarray
        Redshift, larger than -1.
    omega_m : float
        Matter density parameter today, between 0 and 1.
    exponential_fraction : float, optional
        f = V_1 / (V_L + V_1) at the initial value of the field: 0 is the cosmological constant, 1 (default) the pure
        exponential of [RubanoScudellaro2002].

    Returns
    -------
    float or ndarray
        E(z), dimensionless.

    References
    ----------
    [RubanoScudellaro2002] Eq. (32)-(35).

    Validity
    --------
    Flat universe with dust and the field; no radiation (at z = 3 radiation is 0.1 % of the matter density). The
    decaying mode of the field is absent.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: the closed form for f = 0 and f = 1; ``integrate_quintessence`` from
    z = 1e4 for f = 0, 0.3, 0.7 and 1.
    """
    _check(omega_m, exponential_fraction)
    s, _, v = _times(z, omega_m, exponential_fraction)
    g, dg = _g(s, exponential_fraction)
    return (np.sqrt(v) * dg / (3.0 * g))[()]


@source(
    "RubanoScudellaro2002",
    where="Eq. (22) (equation of state in the variables u, v) and Eq. (31): w = -(3 + 2 tau^2) / (3 + 4 tau^2) "
    "(arXiv:astro-ph/0103335 pages 5-6)",
    status="read",
    note="Eq. (39) of the source, the logarithmic slope of rho_phi, disagrees with its Eq. (29) and (31): it should read "
    "-6 tau^2 / (3 + 4 tau^2) = -3 (1 + w); and Eq. (48), w as a function of (1 + z)^3, holds as printed only for "
    "tau_0^2 (1 + tau_0^2) = 1. Neither is used",
)
def thawing_eos(z: ArrayLike, omega_m: float, exponential_fraction: float = 1.0) -> Array:
    """Compute the equation of state w(z) of the symmetric dark energy with a field that starts at rest.

    Parameters
    ----------
    z, omega_m, exponential_fraction
        As in ``thawing_e_function``.

    Returns
    -------
    float or ndarray
        w = p / rho of the field, between -1 (early times) and -1/2 (the far future for f = 1).

    References
    ----------
    [RubanoScudellaro2002] Eq. (22), (31).

    Validity
    --------
    As ``thawing_e_function``.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: Eq. (47) of the source for w today, the numbers printed after Eq. (45)
    and (47), and ``integrate_quintessence``.
    """
    _check(omega_m, exponential_fraction)
    f = exponential_fraction
    s, _, _ = _times(z, omega_m, f)
    big_s, ds, big_r, dr = _parts(s, f)
    u = big_s + 4.5 * f * big_r
    kinetic = (4.5 * f * (dr * big_s - big_r * ds) / (u * big_s)) ** 2 / 9.0
    potential = (1.0 - f) + f * big_s / u
    return ((kinetic - potential) / (kinetic + potential))[()]


@source(
    "RubanoScudellaro2002",
    where="Eq. (46) and the text after it (arXiv:astro-ph/0103335 page 8): t_s = 1.14 / H0 and t_0 = 13e9 years for "
    "Omega_m = 0.3, h = 0.7",
    status="read",
)
def thawing_age_gyr(z: ArrayLike, h0: float, omega_m: float, exponential_fraction: float = 1.0) -> Array:
    """Compute the age of the universe at redshift z for the symmetric dark energy.

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    h0 : float
        Hubble constant [km/s/Mpc].
    omega_m, exponential_fraction
        As in ``thawing_e_function``.

    Returns
    -------
    float or ndarray
        Time since a = 0 [Gyr].

    References
    ----------
    [RubanoScudellaro2002] Eq. (46).

    Validity
    --------
    As ``thawing_e_function``; without radiation the age is overestimated by a few million years.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: the number of the source; the integral of dz / [(1 + z) E(z)].
    """
    _check(omega_m, exponential_fraction)
    if not h0 > 0.0:
        raise ValueError("h0 must be positive")
    s, _, v = _times(z, omega_m, exponential_fraction)
    hubble_time_gyr = MEGAPARSEC.value / (h0 * 1e3) / (JULIAN_YEAR_SECONDS.value * 1e9)
    return (s / np.sqrt(v) * hubble_time_gyr)[()]


@source(
    "RubanoScudellaro2002",
    where="Eq. (45): tau_0 as a function of Omega_m0 (arXiv:astro-ph/0103335 page 8)",
    status="read",
    note="the general family: v = 9 G^2 / G'^2 at the time today (module docstring)",
)
def thawing_potential_amplitudes(omega_m: float, exponential_fraction: float = 1.0) -> tuple[float, float]:
    """Compute the potential that gives a = 1 and H = H0 today: (omega_lambda, omega_exponential).

    Parameters
    ----------
    omega_m, exponential_fraction
        As in ``thawing_e_function``.

    Returns
    -------
    tuple of float
        The arguments of ``symmetric_potential`` for a field that starts at phi = 0, in units of the critical density
        today. Their sum exceeds 1 - omega_m because the field has rolled down since.

    References
    ----------
    [RubanoScudellaro2002] Eq. (45).

    Validity
    --------
    As ``thawing_e_function``.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: ``integrate_quintessence`` with this potential arrives at E = 1.
    """
    _check(omega_m, exponential_fraction)
    _, v = _today(omega_m, exponential_fraction)
    return (1.0 - exponential_fraction) * v, exponential_fraction * v


@source(
    "Demianski2004",
    where="Eq. (31): delta ~ t^(2/3) 2F1(1/3, 7/6; 11/6; (3 H0 - 2) / (3 H0 - 4) t^2), and Eq. (34) for the growth rate "
    "(arXiv:astro-ph/0410445 pages 6-7)",
    status="read",
    note="with tau of [RubanoScudellaro2002], tau^2 = (3/4) s^2 of the module docstring, the argument is -tau^2",
)
def symmetric_growth(z: ArrayLike, omega_m: float) -> LinearGrowth:
    """Compute the growth of structure in a universe with the pure symmetric potential, in closed form.

    delta ~ tau^(2/3) F(1/3, 7/6; 11/6; -tau^2) with the hypergeometric function F, and

        f = (1 + tau^2) / (1 + 2 tau^2) [1 - (7/11) tau^2 F(4/3, 13/6; 17/6; -tau^2) / F(1/3, 7/6; 11/6; -tau^2)].

    Parameters
    ----------
    z : float or ndarray
        Redshift, larger than -1.
    omega_m : float
        Matter density parameter today, between 0 and 1.

    Returns
    -------
    LinearGrowth
        D(z) = delta(z) / delta(0), f(z) and the growth since the matter era.

    References
    ----------
    [Demianski2004] Eq. (31), (34).

    Validity
    --------
    ``exponential_fraction`` = 1 and a field that starts at rest; growing mode only, field without clustering, no
    radiation. For other fractions use ``history.linear_growth`` with ``thawing_e_function``.

    Verification
    ------------
    tests/unit/test_noether_dark_energy.py: ``history.linear_growth``; the exponent 0.57 of f = Omega_m(z)^alpha
    today that the source quotes.
    """
    _check(omega_m, 1.0)
    s, s0, _ = _times(z, omega_m, 1.0)
    t2, t2_today = 0.75 * s**2, 0.75 * s0**2

    def mode(x: ArrayLike) -> Array:
        return hyp2f1(1.0 / 3.0, 7.0 / 6.0, 11.0 / 6.0, -np.asarray(x))

    factor = np.cbrt(t2 / t2_today) * mode(t2) / mode(t2_today)
    slope = 1.0 - 7.0 / 11.0 * t2 * hyp2f1(4.0 / 3.0, 13.0 / 6.0, 17.0 / 6.0, -t2) / mode(t2)
    rate = (1.0 + t2) / (1.0 + 2.0 * t2) * slope
    # a^3 = tau^2 (1 + tau^2) / [tau_0^2 (1 + tau_0^2)], so that delta / a tends to [tau_0^2 (1 + tau_0^2)]^(1/3) early
    since = float(mode(t2_today) / np.cbrt(1.0 + t2_today))
    return LinearGrowth(factor[()], rate[()], since)
