"""Power spectra of the temperature and the polarization of the microwave background.

``cmb_spectra`` is the function to start with: parameters in, lensed spectra out, in the units and with the indices that
``kozmos.cosmology.cmb_likelihood`` expects. ``transfer_functions`` does the part that is expensive (some seconds) and
that does not depend on the primordial spectrum; it can be used again for another amplitude or tilt.

The method is the line-of-sight integral: only the first few multipoles of the photons are followed in time, and the
anisotropy seen today is an integral of these sources over the past light cone, weighted with spherical Bessel functions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from kozmos._sources import source
from kozmos.cmb._tools import HUBBLE_100, spherical_bessel_table
from kozmos.cmb.lensing import lens_spectra
from kozmos.cmb.perturbations import ModeFunctions, mode_functions
from kozmos.cmb.universe import Universe
from kozmos.cosmology.nonlinear_power import nonlinear_power
from kozmos.cosmology.power_spectrum import no_wiggle_transfer

Array = NDArray[np.float64]

PIVOT = 0.05  # 1/Mpc
_LATE_K = 0.06  # 1/Mpc: beyond it the sources after recombination average out along the line of sight
_LENS_MULTIPOLES = 4000
_MARGIN = 700  # unlensed multipoles beyond the last lensed one


@source(
    "Planck2020",
    where="section 2.1: a power law with the amplitude A_s at k = 0.05 / Mpc and the index n_s; Table 2 for their values "
    "(arXiv:1807.06209 pages 4, 16)",
    status="read",
)
def primordial_power(
    wavenumber: ArrayLike, ln_amplitude: float = 3.044, tilt: float = 0.9649, pivot: float = PIVOT
) -> Array:
    """Compute the dimensionless power spectrum of the primordial curvature perturbation, A_s (k / k_0)^(n_s - 1).

    Parameters
    ----------
    wavenumber : float or ndarray
        k [1/Mpc].
    ln_amplitude : float
        ln(10^10 A_s).
    tilt : float
        n_s.
    pivot : float
        k_0 [1/Mpc].

    Returns
    -------
    float or ndarray
        P_R(k).

    References
    ----------
    [Planck2020] section 2.1.

    Validity
    --------
    A power law. ``cmb_spectra`` accepts any other function of k in its place.

    Verification
    ------------
    tests/unit/test_cmb_spectra.py: value at the pivot and slope.
    """
    k = np.asarray(wavenumber, dtype=float)
    return (1e-10 * np.exp(ln_amplitude) * (k / pivot) ** (tilt - 1.0))[()]


@dataclass(frozen=True, slots=True)
class TransferFunctions:
    """Response of the anisotropies seen today to a primordial curvature perturbation of 1.

    Attributes
    ----------
    universe : Universe
        The background.
    multipoles : ndarray
        The multipoles that were computed; between them spectra are interpolated.
    wavenumbers, weights : ndarray
        Quadrature in k [1/Mpc].
    temperature, polarization : ndarray (multipoles, wavenumbers)
        Delta_T and Delta_E.
    modes : ModeFunctions
        The perturbations, sampled in time.
    distance : float
        Comoving distance to the surface of last scattering [Mpc].
    """

    universe: Universe
    multipoles: NDArray[np.int64]
    wavenumbers: Array
    weights: Array
    temperature: Array
    polarization: Array
    modes: ModeFunctions
    distance: float


def _gauss_panel(low: float, high: float, number: int) -> tuple[Array, Array]:
    x, w = np.polynomial.legendre.leggauss(number)
    return 0.5 * (high - low) * x + 0.5 * (high + low), 0.5 * (high - low) * w


def _time_grid(universe: Universe, accuracy: float) -> tuple[Array, Array, int, float]:
    """Conformal times and quadrature weights; how many belong to recombination; the peak of the visibility."""
    eta = universe.conformal_time
    early = eta < 1500.0
    peak = float(eta[np.argmax(np.where(early, universe.visibility, 0.0))])
    depth = universe.optical_depth_to
    first = max(float(np.interp(-(depth[-1] + 40.0), -depth, eta)), 0.3 * peak)
    edges = [first, *(peak + (first - peak) * f for f in (0.5, 0.22)), peak]
    edges += [peak + 25.0, peak + 60.0, peak + 120.0, peak + 220.0]
    nodes, weights = [], []
    for low, high, n in zip(edges[:-1], edges[1:], (8, 14, 14, 14, 14, 14, 14), strict=True):
        x, w = _gauss_panel(low, high, int(round(n * accuracy)))
        nodes.append(x)
        weights.append(w)
    x, w = _gauss_panel(np.log(edges[-1]), np.log(1500.0), int(round(30 * accuracy)))
    nodes.append(np.exp(x))
    weights.append(w * np.exp(x))
    recombination = sum(n.size for n in nodes)
    number = 2 * int((universe.age_conformal - 1500.0) / 60.0 * accuracy) + 1
    sudden = universe._sudden
    x = np.union1d(np.linspace(1500.0, universe.age_conformal, number), sudden[sudden > 1500.0])
    w = np.zeros(x.size)
    w[1:] += 0.5 * np.diff(x)
    w[:-1] += 0.5 * np.diff(x)
    return np.concatenate([*nodes, x]), np.concatenate([*weights, w]), recombination, peak


def _wavenumber_grid(universe: Universe, l_max: int, peak: float, accuracy: float) -> Array:
    ratio = 3.0 * universe.omega_b * universe.scale_factor / (4.0 * universe._photons)
    path = np.where(universe.conformal_time < peak, 1.0 / np.sqrt(3.0 * (1.0 + ratio)), 0.0)
    horizon = float(np.trapezoid(path, universe.conformal_time))
    step = 2.0 * np.pi / horizon / 12.5 / accuracy  # a dozen points per acoustic oscillation
    top = (l_max + 1500.0) / (universe.age_conformal - peak) + 0.03
    count = [int(round(n * accuracy)) for n in (12, 48, 10)]
    parts = [np.geomspace(5e-6, 4e-4, count[0]), np.linspace(4e-4, 0.01, count[1]), np.linspace(0.01, 0.02, count[2])]
    parts.append(np.linspace(0.02, top, int((top - 0.02) / step) + 2))
    return np.concatenate([p[:-1] for p in parts[:-1]] + [parts[-1]])


def _multipole_grid(l_max: int) -> NDArray[np.int64]:
    parts = [np.arange(2, 12), np.arange(12, 30, 3), np.arange(30, 100, 10), np.arange(100, 700, 25)]
    grid = np.unique(np.concatenate([*parts, np.arange(700, l_max + 81, 40)]))
    return grid[grid <= l_max + 60].astype(np.int64)


@source(
    "ZaldarriagaSeljak1997",
    where="Eq. (18): Delta_E = sqrt((l+2)!/(l-2)!) times the integral of 3 g Pi / (4 x^2) j_l(x) (arXiv:astro-ph/9609170 page 6)",
    status="read",
    note="Pi of this paper is a quarter of F_2 + G_0 + G_2 of [MaBertschinger1995]",
)
@source(
    "SeljakZaldarriaga1996",
    where="Eq. (11)-(13): the anisotropy as an integral along the line of sight (arXiv:astro-ph/9603033 pages 7, 8)",
    status="read",
    note="derivatives act on the Bessel functions instead of on the sources, which is Eq. (11) before partial integration",
)
def transfer_functions(
    universe: Universe, l_max: int = 2500, accuracy: float = 1.0, *, multipoles: ArrayLike | None = None
) -> TransferFunctions:
    """Compute the transfer functions of temperature and E-mode polarization.

    Parameters
    ----------
    universe : Universe
        The background.
    l_max : int
        Highest multipole.
    accuracy : float
        Factor by which all grids are refined. 1 gives 0.1 % in the spectra, 2 about 0.03 % in three times the time.
    multipoles : ndarray of int, optional
        The multipoles that are computed. The default, 40 apart at small scales, is enough for smooth primordial spectra;
        a spectrum with narrow features needs a finer grid.

    Returns
    -------
    TransferFunctions
        Input for ``cmb_spectra``.

    References
    ----------
    [SeljakZaldarriaga1996] Eq. (11)-(13); [ZaldarriagaSeljak1997] Eq. (18).

    Validity
    --------
    Scalar perturbations in a flat universe. A dark energy or an ionization history with features much narrower than
    1 % in redshift needs a higher accuracy.

    Verification
    ------------
    tests/oracle/test_cmb_oracle.py: unlensed spectra against CAMB to 0.15 % for 30 < l < 2500; convergence with
    ``accuracy`` in tests/unit/test_cmb_spectra.py.
    """
    if not 100 <= l_max <= 6000:
        raise ValueError("l_max must lie between 100 and 6000")
    if not 0.5 <= accuracy <= 5.0:
        raise ValueError("accuracy must lie between 0.5 and 5")
    times, dt, split, peak = _time_grid(universe, accuracy)
    k = _wavenumber_grid(universe, l_max, peak, accuracy)
    extra = int(round(4 * (accuracy - 1.0))) if accuracy > 1.0 else 0
    cut = (16 + extra, 14 + extra, 18 + extra, 14 + extra)
    modes = mode_functions(universe, k, times, multipoles=cut, tolerance=3e-4 / accuracy**2)
    log_eta = np.log(universe.conformal_time)
    visibility = np.interp(np.log(times), log_eta, universe.visibility)[:, None]
    transparent = np.exp(-np.interp(np.log(times), log_eta, universe.optical_depth_to))[:, None]
    still = visibility * (modes.temperature_monopole + modes.psi) + transparent * (modes.phi_rate + modes.psi_rate)
    sources = np.stack([still, visibility * modes.baryon_velocity, visibility * modes.polarization_source])

    # The Bessel functions oscillate with a period of 2 pi / distance in k, the sources much more slowly.
    step = 1.1e-4 / accuracy
    fine = np.concatenate([np.geomspace(k[0], 0.0012, int(200 * accuracy))[:-1], np.arange(0.0012, k[-1], step)])
    dk = np.zeros(fine.size)
    dk[1:] += 0.5 * np.diff(fine)
    dk[:-1] += 0.5 * np.diff(fine)
    s = CubicSpline(k, sources, axis=2)(fine)
    multipoles = _multipole_grid(l_max) if multipoles is None else np.unique(np.asarray(multipoles, dtype=np.int64))
    if multipoles[0] < 2 or multipoles[-1] < l_max or multipoles.size < 4:
        raise ValueError("the multipoles must begin at 2 or later and reach l_max")
    dx = 0.3 / np.sqrt(accuracy)
    j_table, d_table = spherical_bessel_table(
        multipoles, np.arange(0.0, fine[-1] * universe.age_conformal + 3.0 * dx, dx)
    )
    distance = universe.age_conformal - peak
    temperature, polarization = np.zeros((multipoles.size, fine.size)), np.zeros((multipoles.size, fine.size))
    for late in (False, True):
        rows = slice(split, None) if late else slice(0, split)
        columns = slice(0, int(np.searchsorted(fine, _LATE_K * accuracy)) if late else fine.size)
        x = (universe.age_conformal - times[rows, None]) * fine[None, columns]
        cell = (x / dx).astype(np.intp)
        u = x / dx - cell
        u2, u3 = u * u, u * u * u
        value = (2 * u3 - 3 * u2 + 1, (u3 - 2 * u2 + u) * dx, 3 * u2 - 2 * u3, (u3 - u2) * dx)  # cubic Hermite
        slope = ((6 * u2 - 6 * u) / dx, 3 * u2 - 4 * u + 1, 3 * u2 - 2 * u)
        w = dt[rows, None]
        a = w * (s[0][rows, columns] + s[2][rows, columns] / 16.0)
        b, c = w * s[1][rows, columns], w * s[2][rows, columns] * 3.0 / 16.0
        x = np.maximum(x, 1e-6)
        for i, ell in enumerate(multipoles):
            if late and ell > 700:
                break
            low = int(np.searchsorted(fine, max((ell - 4.0 * ell ** (1 / 3) - 8.0) / universe.age_conformal, 0.0)))
            high = min(int(np.searchsorted(fine, (ell + 1500.0 + 0.6 * min(ell, 1500)) / distance)), x.shape[1])
            if high <= low:
                continue
            q = slice(low, high)
            n = cell[:, q]
            j0, j1, d0, d1 = j_table[i].take(n), j_table[i].take(n + 1), d_table[i].take(n), d_table[i].take(n + 1)
            j = value[0][:, q] * j0 + value[1][:, q] * d0 + value[2][:, q] * j1 + value[3][:, q] * d1
            d = slope[0][:, q] * (j0 - j1) + slope[1][:, q] * d0 + slope[2][:, q] * d1
            over = j / x[:, q] ** 2
            second = -2.0 / x[:, q] * d - j + ell * (ell + 1) * over
            temperature[i, q] += np.sum(a[:, q] * j + b[:, q] * d + c[:, q] * second, axis=0)
            norm = np.sqrt((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))
            polarization[i, q] += norm * np.sum(c[:, q] * over, axis=0)
    return TransferFunctions(universe, multipoles, fine, dk, temperature, polarization, modes, distance)


@source(
    "Takahashi2012",
    where="appendix, Eq. (A1)-(A14): the correction for nonlinear structure (arXiv:1208.2701 page 10)",
    status="read",
    note="the potential is raised like the density, by the square root of the ratio of the spectra",
)
@source(
    "ChallinorLewis2005",
    where="Eq. (5): C_l^psi = 16 pi integral dk/k P_R [integral dchi T_Psi j_l(k chi) (chi_* - chi)/(chi_* chi)]^2 "
    "(arXiv:astro-ph/0502425 section II)",
    status="read",
    note="the integral over chi in the approximation of Limber, j_l(k chi) -> delta(chi - (l + 1/2)/k)",
)
def lensing_potential(
    transfer: TransferFunctions,
    power: Callable[[Array], ArrayLike] = primordial_power,
    l_max: int = _LENS_MULTIPOLES,
    *,
    nonlinear: bool = False,
) -> Array:
    """Compute the power spectrum of the lensing potential of the microwave background.

    Parameters
    ----------
    transfer : TransferFunctions
        From ``transfer_functions``.
    power : callable
        P_R(k), the primordial spectrum.
    l_max : int
        Highest multipole.
    nonlinear : bool
        Raise the potential by the square root of the ratio of the nonlinear to the linear spectrum of matter
        (``cosmology.nonlinear_power``). That adds 3 % at l = 300, 7 % at l = 500, 20 % at l = 1000 and 50 % at l = 2000.

    Returns
    -------
    ndarray
        C_l of the potential for l = 0 to l_max (zero for l = 0).

    References
    ----------
    [ChallinorLewis2005] Eq. (4), (5); [Takahashi2012] Eq. (A1)-(A14).

    Validity
    --------
    Linear theory, unless ``nonlinear`` is chosen: above l = 200 the real potential is stronger. By how much is known to
    1 % at l = 700 and 3 % at l = 2000 (two fitting formulas compared). The approximation of Limber is 1 % too low at
    l = 8 and 10 % at l = 2. Wavenumbers beyond those of the transfer functions are extrapolated as
    ln(k) / k^2.

    Verification
    ------------
    tests/oracle/test_cmb_oracle.py: against CAMB without nonlinear corrections, 0.5 % for 20 < l < 3000.
    tests/oracle/test_nonlinear_power_oracle.py: with them, 1 % for 20 < l < 2000.
    """
    if l_max < 20:
        raise ValueError("l_max must be at least 20")
    modes, universe = transfer.modes, transfer.universe
    chi = universe.age_conformal - modes.times
    keep = (chi > 0.0) & (chi < transfer.distance - 60.0)
    k = modes.wavenumbers
    weyl = 0.5 * (modes.phi + modes.psi)[keep]
    chi = chi[keep]
    order = np.argsort(chi)
    chi, weyl = chi[order], weyl[order]
    dchi = np.empty(chi.size)
    dchi[1:-1] = 0.5 * (chi[2:] - chi[:-2])
    dchi[0], dchi[-1] = chi[0] + 0.5 * (chi[1] - chi[0]), 0.5 * (chi[-1] - chi[-2]) + transfer.distance - chi[-1] - 30.0
    grid = np.unique(np.concatenate([np.arange(1, 12), np.round(np.geomspace(12, l_max, 60)).astype(int)]))
    nu = grid + 0.5
    total = np.zeros(grid.size)
    log_k = np.log(k)
    tail = (weyl[:, -1] * k[-1] ** 2 - weyl[:, -6] * k[-6] ** 2) / (log_k[-1] - log_k[-6])
    beyond = np.concatenate([k, np.geomspace(k[-1], 60.0, 60)[1:]])
    raised = None
    if nonlinear:
        contrast = modes.matter[keep][order]
        densities = universe.omega_matter * universe.h**2, universe.omega_b
        shape = beyond**2 * np.asarray(no_wiggle_transfer(beyond, *densities, universe.temperature_k))
        contrast = np.concatenate([contrast, contrast[:, -1:] * shape[k.size :] / shape[k.size - 1]], axis=1)
        spectrum = 2.0 * np.pi**2 / beyond**3 * np.asarray(power(beyond), dtype=float) * contrast**2
        a = np.interp(universe.age_conformal - chi, universe.conformal_time, universe.scale_factor)
        share = universe.omega_matter * universe.h**2 * HUBBLE_100**2 / (a * universe.hubble_conformal(a) ** 2)
        raised = 0.5 * np.log(nonlinear_power(beyond, spectrum, share) / spectrum)
    for i in range(chi.size):
        here = nu / chi[i]
        inside = here <= k[-1]
        t = (weyl[i, -1] * k[-1] ** 2 + tail[i] * np.log(here / k[-1])) / here**2
        if inside.any():
            t[inside] = CubicSpline(log_k, weyl[i])(np.log(here[inside]))
        if raised is not None:
            t *= np.exp(np.interp(np.log(here), np.log(beyond), raised[i]))
        lever = (transfer.distance - chi[i]) / (transfer.distance * chi[i])
        total += dchi[i] * chi[i] * np.asarray(power(here), dtype=float) * (t * lever) ** 2
    total *= 8.0 * np.pi**2 / nu**3
    out = np.zeros(l_max + 1)
    out[1:] = np.exp(CubicSpline(np.log(grid), np.log(total))(np.log(np.arange(1, l_max + 1))))
    return out


@source(
    "MaBertschinger1995",
    where="Eq. (89), (90) and section 7: the spectrum is that of the primordial perturbation times the squared transfer "
    "function (arXiv:astro-ph/9506072 pages 28-30)",
    status="read",
    note="P(k) = 2 pi^2 / k^3 P_R(k) T_m(k)^2 with the dimensionless P_R",
)
def matter_power(
    universe: Universe,
    redshift: float = 0.0,
    ln_amplitude: float = 3.044,
    tilt: float = 0.9649,
    *,
    k_max: float = 5.0,
    tolerance: float = 3e-4,
) -> Callable[[ArrayLike], Array]:
    """Compute the linear power spectrum of the matter, with acoustic oscillations and massive neutrinos.

    The result has the form that ``cosmology.power_spectrum.top_hat_sigma`` and ``cosmology.random_field`` expect.

    Parameters
    ----------
    universe : Universe
        The background.
    redshift : float
        Redshift, below 500.
    ln_amplitude, tilt : float
        ln(10^10 A_s) and n_s at 0.05 / Mpc.
    k_max : float
        Highest wavenumber that is integrated [1/Mpc]; beyond it the spectrum is extrapolated.
    tolerance : float
        See ``mode_functions``.

    Returns
    -------
    callable
        P(k) [Mpc^3] for k [1/Mpc].

    References
    ----------
    [MaBertschinger1995] Eq. (89), (90).

    Validity
    --------
    Linear theory; the real spectrum is higher for k > 0.1 / Mpc today.

    Verification
    ------------
    tests/oracle/test_cmb_oracle.py: against CAMB to 0.2 %, and sigma_8 to 0.1 %.
    """
    if not 0.0 <= redshift <= 500.0:
        raise ValueError("the redshift must lie between 0 and 500")
    if not 0.5 <= k_max <= 50.0:
        raise ValueError("k_max must lie between 0.5 and 50 per megaparsec")
    parts = [np.geomspace(1e-5, 0.008, 26)[:-1], np.arange(0.008, 0.4, 0.0065), np.geomspace(0.4, k_max, 26)]
    k = np.concatenate(parts)
    today = universe.age_conformal if redshift == 0.0 else float(universe.time_at(redshift))
    contrast = mode_functions(universe, k, np.array([today]), multipoles=(18, 14, 24, 24), tolerance=tolerance).matter[
        0
    ]
    reduced = CubicSpline(np.log(k), contrast / k**2)  # constant for long waves
    slope = float(reduced(np.log(k[-1]), 1))

    def spectrum(wavenumber: ArrayLike) -> Array:
        q = np.asarray(wavenumber, dtype=float)
        if np.any(q <= 0.0):
            raise ValueError("wavenumbers must be positive")
        x = np.log(q)
        inside = np.clip(x, np.log(k[0]), np.log(k[-1]))
        end = float(reduced(np.log(k[-1])))
        # beyond k_max: k^2 T falls as ln(k) / k^2, continued with the slope at the end
        g = end + (slope + 2.0 * end) * (x - np.log(k[-1]))
        t = np.where(x > np.log(k[-1]), g * (k[-1] / q) ** 2, reduced(inside))
        return (2.0 * np.pi**2 / q**3 * primordial_power(q, ln_amplitude, tilt) * (t * q**2) ** 2)[()]

    return spectrum


@dataclass(frozen=True, slots=True)
class Spectra:
    """Power spectra of the microwave background, D_l = l (l + 1) C_l / (2 pi) in microkelvin squared.

    All arrays start at l = 0; the first two entries are zero.

    Attributes
    ----------
    tt, te, ee, bb : ndarray
        Temperature, cross spectrum, E modes and (by lensing) B modes.
    lensing : ndarray or None
        [l (l + 1)]^2 C_l / (2 pi) of the lensing potential, dimensionless.
    transfer : TransferFunctions
        To be used again with another primordial spectrum.
    """

    tt: Array
    te: Array
    ee: Array
    bb: Array
    lensing: Array | None
    transfer: TransferFunctions

    @property
    def multipoles(self) -> NDArray[np.int64]:
        """l = 0, 1, 2, ..., the index of the arrays."""
        return np.arange(self.tt.size, dtype=np.int64)


@source(
    "ZaldarriagaSeljak1997",
    where="Eq. (19): C_l = (4 pi)^2 integral k^2 dk P(k) Delta_X(k) Delta_Y(k) (arXiv:astro-ph/9609170 page 6)",
    status="read",
    note="written with the dimensionless spectrum, k^3 P / (2 pi^2)",
)
def cmb_spectra(
    universe: Universe | TransferFunctions,
    ln_amplitude: float = 3.044,
    tilt: float = 0.9649,
    l_max: int = 2500,
    *,
    lensed: bool = True,
    accuracy: float = 1.0,
    power: Callable[[Array], ArrayLike] | None = None,
) -> Spectra:
    """Compute the power spectra of the cosmic microwave background.

    >>> from kozmos.cmb import Universe, cmb_spectra
    >>> planck = cmb_spectra(Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544))
    >>> peak = planck.tt.argmax()  # the first acoustic peak: l = 220, 5700 microkelvin squared

    Parameters
    ----------
    universe : Universe or TransferFunctions
        The background, or the transfer functions of an earlier call (``result.transfer``), which saves most of the time.
    ln_amplitude, tilt : float
        ln(10^10 A_s) and n_s of the primordial spectrum at 0.05 / Mpc.
    l_max : int
        Highest multipole.
    lensed : bool
        Include gravitational lensing. Without it the B modes are zero.
    accuracy : float
        See ``transfer_functions``.
    power : callable or None
        ``power(k)``, any primordial curvature spectrum, instead of the power law.

    Returns
    -------
    Spectra
        D_l in microkelvin squared.

    References
    ----------
    [ZaldarriagaSeljak1997] Eq. (19); [ChallinorLewis2005] for the lensing.

    Validity
    --------
    Flat universe, scalar perturbations, linear theory also for the lensing potential. The accuracy is 0.1 % for
    30 < l < 2500 and 1 % for the largest angles, far below the uncertainty of the one sky that we can see.

    Verification
    ------------
    tests/oracle/test_cmb_oracle.py: against CAMB; the chi-square of the Planck 2018 bandpowers agrees to 1.
    """

    def law(k: Array) -> Array:
        return np.asarray(power(k) if power is not None else primordial_power(k, ln_amplitude, tilt), dtype=float)

    if isinstance(universe, TransferFunctions):
        transfer = universe
        available = int(transfer.multipoles[-1]) - (_MARGIN if lensed else 0)
        if l_max > available:
            raise ValueError(f"these transfer functions reach l = {available} only; compute new ones")
    else:
        transfer = transfer_functions(universe, l_max + (_MARGIN if lensed else 0), accuracy)
    scale = (1e6 * transfer.universe.temperature_k) ** 2
    weight = 4.0 * np.pi * law(transfer.wavenumbers) * transfer.weights / transfer.wavenumbers * scale
    grid = transfer.multipoles
    top = l_max + _MARGIN if lensed else l_max
    ell = np.arange(top + 1)
    factor = ell * (ell + 1.0) / (2.0 * np.pi)

    def spectrum(a: Array, b: Array) -> Array:
        out = np.zeros(ell.size)
        out[2:] = CubicSpline(grid, grid * (grid + 1.0) / (2.0 * np.pi) * ((a * b) @ weight))(ell[2:])
        return out

    tt = spectrum(transfer.temperature, transfer.temperature)
    te = spectrum(transfer.temperature, transfer.polarization)
    ee = spectrum(transfer.polarization, transfer.polarization)
    if not lensed:
        return Spectra(tt, te, ee, np.zeros(ell.size), None, transfer)
    potential = lensing_potential(transfer, law)
    plain = [np.divide(d, factor, out=np.zeros(ell.size), where=ell > 1) for d in (tt, te, ee)]
    tt, te, ee, bb = (c * factor[: l_max + 1] for c in lens_spectra(plain[0], plain[1], plain[2], potential, l_max))
    s = np.arange(potential.size)
    return Spectra(tt, te, ee, bb, (s * (s + 1.0)) ** 2 * potential / (2.0 * np.pi), transfer)
