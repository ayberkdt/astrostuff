"""How the primordial plasma became neutral, and how the first stars ionized it again.

The history of the free electrons decides where the photons of the microwave background scattered last. The equations are
those of the code RECFAST: one ordinary differential equation for the ionized fraction of hydrogen, one for helium and one
for the temperature of the matter. Hydrogen is slow because every direct recombination to the ground state ionizes another
atom; the bottleneck is the two-photon decay of the 2s level and the redshifting of Lyman-alpha photons out of the line.
Helium follows the same pattern, with two shortcuts: the forbidden line of the triplet states and the absorption of
resonance photons by the first neutral hydrogen.

The result is a function of redshift, not a table for one universe, so that a history can be changed: by other values of
the fudge factor, or by replacing the ionized fraction as a whole (``kozmos.cmb.Universe`` takes such a function).

Conventions. x_e is the number of free electrons per hydrogen nucleus (of ions and atoms); it is 1 + 2 f_He at high
redshift, with f_He the number of helium nuclei per hydrogen nucleus. Temperatures in kelvin, coefficients in SI units.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from kozmos._sources import source
from kozmos.core.constants import (
    BOLTZMANN,
    ELECTRON_MASS,
    GRAVITATIONAL_CONSTANT,
    MEGAPARSEC,
    PLANCK,
    SPEED_OF_LIGHT,
    STEFAN_BOLTZMANN,
    THOMSON_CROSS_SECTION,
)

Array = NDArray[np.float64]

HYDROGEN_ATOM_KG = 1.673575e-27
HELIUM_TO_HYDROGEN_MASS = 3.9715

_C, _K, _H, _ME = SPEED_OF_LIGHT.value, BOLTZMANN.value, PLANCK.value, ELECTRON_MASS.value
_CK = _H * _C / _K  # turns a wavenumber [1/m] into a temperature
# Wavenumbers [1/m] of the transitions in RECFAST, from the NIST tables: see [CAMB2026] fortran/recfast.f90, constants.
_H_ION, _H_ALPHA = 1.096787737e7, 8.225916453e6
_HE1_ION, _HE2_ION = 1.98310772e7, 4.389088863e7
_HE_2S, _HE_2P, _HE_2PT, _HE_2ST, _HE_2ST_ION = (
    1.66277434e7,
    1.71134891e7,
    1.690871466e7,
    1.5985597526e7,
    3.8454693845e6,
)
_TWO_PHOTON_H, _TWO_PHOTON_HE = 8.2245809, 51.3  # 1/s
_A_SINGLET, _A_TRIPLET = 1.798287e9, 177.58  # 1/s: 2^1P - 1^1S and 2^3P_1 - 1^1S
_SIGMA_SINGLET, _SIGMA_TRIPLET = 1.436289e-22, 1.484872e-22  # m^2: hydrogen photoionization at these two lines
# Changes that make the equations agree with the multilevel code CosmoRec [CAMB2026]: fudge factor of hydrogen, exponent
# of the continuum opacity, two Gaussians in ln(1 + z) for the Lyman-alpha line, and a rational function for helium.
HYDROGEN_FUDGE = 1.125
_HELIUM_OPACITY = 0.8472367977
_LINE = ((-0.1395272483, 7.2813061282, 0.1638966410), (0.0729891952, 6.7667038679, 0.2785834127))
_FULL, _SMALL = 0.995, 1e-8  # Saha equilibrium of hydrogen above this fraction; helium is neutral below that one


@source(
    "Seager1999",
    where="Eq. (3) and the text after Eq. (5): a = 4.309, b = -0.6166, c = 0.6703, d = 0.5300 (arXiv:astro-ph/9909275 pages 3, 4)",
    status="read",
    note="without the fudge factor F, which ``ionization_history`` takes as an argument",
)
def hydrogen_recombination_coefficient(temperature_k: ArrayLike) -> Array:
    """Compute the case-B recombination coefficient of hydrogen, 1e-19 a t^b / (1 + c t^d) m^3/s with t = T / 10^4 K.

    Parameters
    ----------
    temperature_k : float or ndarray
        Temperature of the electrons [K].

    Returns
    -------
    float or ndarray
        alpha_B [m^3/s].

    References
    ----------
    [Seager1999] Eq. (3).

    Validity
    --------
    A fit to the calculation of Hummer (1994); used between 100 K and 1e4 K.

    Verification
    ------------
    tests/unit/test_cmb_recombination.py: 2.6e-19 m^3/s at 1e4 K, the textbook value.
    """
    t = np.asarray(temperature_k, dtype=float) / 1e4
    return (1e-19 * 4.309 * t**-0.6166 / (1.0 + 0.6703 * t**0.53))[()]


@source(
    "Wong2008",
    where="text after Eq. (5): p = 0.761, q = 10^-16.306, T1 = 10^5.114 K, T2 = 3 K for the triplets (arXiv:0711.1357 page 3)",
    status="read",
)
@source(
    "Seager1999",
    where="Eq. (4) and the text after Eq. (5): p = 0.711, q = 10^-16.744 (arXiv:astro-ph/9909275 pages 3, 4)",
    status="read",
)
def helium_recombination_coefficient(temperature_k: ArrayLike, *, triplet: bool = False) -> Array:
    """Compute the case-B recombination coefficient of singly ionized helium to the singlet or the triplet states.

    alpha = q / [sqrt(T/T2) (1 + sqrt(T/T2))^(1-p) (1 + sqrt(T/T1))^(1+p)] m^3/s.

    Parameters
    ----------
    temperature_k : float or ndarray
        Temperature of the electrons [K].
    triplet : bool
        Recombination to the triplet states instead of the singlet states.

    Returns
    -------
    float or ndarray
        alpha [m^3/s].

    References
    ----------
    [Seager1999] Eq. (4); [Wong2008] page 3.

    Validity
    --------
    Good to 0.1 % between 4000 K and 10000 K.

    Verification
    ------------
    tests/unit/test_cmb_recombination.py: against a direct evaluation; tests/oracle/test_cmb_oracle.py through x_e.
    """
    t = np.asarray(temperature_k, dtype=float)
    q, p = (10**-16.306, 0.761) if triplet else (10**-16.744, 0.711)
    s0, s1 = np.sqrt(t / 3.0), np.sqrt(t / 10**5.114)
    return (q / (s0 * (1.0 + s0) ** (1.0 - p) * (1.0 + s1) ** (1.0 + p)))[()]


@source(
    "Lewis2008",
    where="Eq. (B3) with Delta_y = 1.5 sqrt(1 + z_re) Delta_z and f = 1 + f_He; the second step for helium at z = 3.5 "
    "(arXiv:0804.3865 page 11)",
    status="read",
    note="the width 0.4 of the second step is that of CAMB",
)
def reionization_fraction(z: ArrayLike, redshift: float, helium_per_hydrogen: float, width: float = 0.5) -> Array:
    """Compute the electrons per hydrogen nucleus that the first stars and quasars have set free.

    f/2 {1 + tanh[(y_re - y) / Delta_y]} with y = (1 + z)^(3/2) and f = 1 + f_He, because helium loses its first electron
    together with hydrogen; plus f_He times the same function at z = 3.5 for the second electron.

    Parameters
    ----------
    z : float or ndarray
        Redshift.
    redshift : float
        z_re, where half of the hydrogen is ionized.
    helium_per_hydrogen : float
        f_He, the number of helium nuclei per hydrogen nucleus.
    width : float
        Delta_z of the first step.

    Returns
    -------
    float or ndarray
        Free electrons per hydrogen nucleus, without the few that never recombined.

    References
    ----------
    [Lewis2008] Eq. (B3).

    Validity
    --------
    A shape chosen for convenience. The large-angle spectra depend mainly on the optical depth.

    Verification
    ------------
    tests/unit/test_cmb_recombination.py: 1 + 2 f_He today, (1 + f_He) / 2 at z_re.
    """
    if not redshift > 0.0 or not width > 0.0:
        raise ValueError("the redshift and the width of reionization must be positive")
    y = (1.0 + np.asarray(z, dtype=float)) ** 1.5

    def step(z0: float, dz: float) -> Array:
        return 0.5 * (1.0 + np.tanh(((1.0 + z0) ** 1.5 - y) / (1.5 * np.sqrt(1.0 + z0) * dz)))

    return ((1.0 + helium_per_hydrogen) * step(redshift, width) + helium_per_hydrogen * step(3.5, 0.4))[()]


@dataclass(frozen=True, slots=True)
class IonizationHistory:
    """The free electrons and the temperature of the matter, as functions of redshift.

    Attributes
    ----------
    hydrogen_density : float
        Hydrogen nuclei per cubic metre today.
    helium_per_hydrogen : float
        f_He, helium nuclei per hydrogen nucleus.
    evaluate : callable
        ``evaluate(z) -> (x_e, T_matter)``, before the stars ionize the gas again.
    """

    hydrogen_density: float
    helium_per_hydrogen: float
    evaluate: Callable[[ArrayLike], tuple[Array, Array]]

    def electrons(self, z: ArrayLike) -> Array:
        """Free electrons per hydrogen nucleus."""
        return self.evaluate(z)[0]

    def matter_temperature(self, z: ArrayLike) -> Array:
        """Temperature of the matter [K]."""
        return self.evaluate(z)[1]


def _escape(tau: float) -> float:
    return float(-np.expm1(-tau) / tau) if tau > 1e-6 else 1.0 - 0.5 * tau


def _helium_rate(z: float) -> float:
    # [CAMB2026] recfast.f90: rational function in z - 1968 that corrects the helium rate between z = 1500 and 3000.
    if not 1500.0 < z < 3000.0:
        return 1.0
    u = (z - 1968.1134791219417) / 774.0312440582285
    v = u * u
    return 1.0 + (0.07805480599148856 + 0.899368710079757 * u - 3.063896868095767 * v) / (
        1.0 + 3.752520187028219 * v + 18.126758791787946 * v * v
    )


@source(
    "Wong2008",
    where="Eq. (2), (5), (7)-(11): triplet states and continuum opacity of hydrogen for helium (arXiv:0711.1357 pages 2, 3)",
    status="read",
)
@source(
    "CAMB2026",
    where="file fortran/recfast.f90 at commit 7f73680, header and subroutine ION: atomic constants, the corrections that "
    "reproduce CosmoRec, and the photoionization by the triplet line",
    status="read",
)
@source(
    "Seager1999",
    where="Eq. (1), (2), (5) for x_p, x_HeII and T_M; Eq. (6), (7) for the Saha equilibrium of helium "
    "(arXiv:astro-ph/9909275 pages 3, 4)",
    status="read",
    note="hydrogen follows Saha until 0.5 % of it is neutral, the matter temperature is algebraic above z = 850",
)
def ionization_history(
    omega_b: float,
    hubble: Callable[[float], float],
    helium_fraction: float = 0.2454,
    temperature_k: float = 2.7255,
    *,
    hydrogen_fudge: float = HYDROGEN_FUDGE,
    corrections: bool = True,
    rtol: float = 1e-7,
) -> IonizationHistory:
    """Solve the recombination of helium and hydrogen in an expanding universe.

    Parameters
    ----------
    omega_b : float
        Omega_b h^2, the density of the baryons.
    hubble : callable
        ``hubble(z)``, the expansion rate [1/s].
    helium_fraction : float
        Y_p, the fraction of the mass of the baryons in helium.
    temperature_k : float
        Temperature of the microwave background today [K].
    hydrogen_fudge : float
        F, the factor by which recombination through the excited states of hydrogen is faster than in a three-level atom.
        1.14 is the original value of RECFAST, to be used with ``corrections=False``.
    corrections : bool
        Include the corrections calibrated with multilevel codes.
    rtol : float
        Relative tolerance of the integration.

    Returns
    -------
    IonizationHistory
        x_e(z) and the matter temperature, from z = 0 to any higher redshift. Reionization is not included.

    References
    ----------
    [Seager1999] Eq. (1)-(7); [Wong2008] Eq. (2)-(11); [CAMB2026] fortran/recfast.f90.

    Validity
    --------
    Universes near the measured one: the corrections were calibrated there. Molecules, which matter below z = 300 for
    the chemistry but not for the spectra, are left out.

    Verification
    ------------
    tests/oracle/test_cmb_oracle.py: x_e against CAMB to 3e-5 between z = 100 and 7000. tests/unit/test_cmb_recombination.py:
    Saha limits, the freeze-out, the coupling of the temperatures.
    """
    if not omega_b > 0.0 or not 0.0 < helium_fraction < 1.0 or not temperature_k > 0.0:
        raise ValueError("omega_b and the temperature must be positive and the helium fraction between 0 and 1")
    if not rtol > 0.0:
        raise ValueError("rtol must be positive")
    critical = 3.0 * (1e5 / MEGAPARSEC.value) ** 2 / (8.0 * np.pi * GRAVITATIONAL_CONSTANT.value)
    n_today = (1.0 - helium_fraction) * omega_b * critical / HYDROGEN_ATOM_KG
    f_he = helium_fraction / (HELIUM_TO_HYDROGEN_MASS * (1.0 - helium_fraction))
    t0 = temperature_k
    compton = 8.0 / 3.0 * THOMSON_CROSS_SECTION.value * 4.0 * STEFAN_BOLTZMANN.value / (_C * _ME * _C)
    opacity = _HELIUM_OPACITY if corrections else 0.86

    def phase_space(t: ArrayLike) -> Array:
        return (2.0 * np.pi * _ME * _K * np.asarray(t) / _H**2) ** 1.5

    def saha_hydrogen(z: ArrayLike, x_he: ArrayLike) -> Array:
        t = t0 * (1.0 + np.asarray(z))
        r = phase_space(t) * np.exp(-_CK * _H_ION / t) / (n_today * (t / t0) ** 3)
        b = r + f_he * np.asarray(x_he)
        return 2.0 * r / (b + np.sqrt(b * b + 4.0 * r))

    def saha_helium(z: ArrayLike) -> Array:
        t = t0 * (1.0 + np.asarray(z))
        r = 4.0 * phase_space(t) * np.exp(-_CK * _HE1_ION / t) / (n_today * (t / t0) ** 3)
        return 2.0 * r / (r + 1.0 + np.sqrt((r + 1.0) ** 2 + 4.0 * f_he * r))

    def coupled(z: ArrayLike, x: ArrayLike, rate: ArrayLike) -> Array:
        # T_M / (1 + z) while Compton scattering keeps the matter at the temperature of the radiation
        q = compton * (t0 * (1.0 + np.asarray(z))) ** 4 / np.asarray(rate) * np.asarray(x)
        total = 1.0 + np.asarray(x) + f_he
        return t0 * (1.0 - total / (q + 2.0 * total))

    def helium_rate(z: float, x: float, x_h: float, x_he: float, t: float, h: float) -> float:
        n = n_today * (1.0 + z) ** 3
        n_he, neutral = f_he * n, max(1.0 - x_he, 0.0)
        levels = phase_space(t)
        alpha = helium_recombination_coefficient(t)
        beta = 4.0 * alpha * levels * np.exp(-_CK * (_HE1_ION - _HE_2S) / t)
        boltz = np.exp(min(_CK * (_HE_2P - _HE_2S) / t, 680.0))
        k_he, triplet, factor = 1.0 / (8.0 * np.pi * _HE_2P**3) / h, 0.0, 1.0
        if x_he <= 0.98:
            doppler = _C * np.sqrt(2.0 * _K * t / (HYDROGEN_ATOM_KG * HELIUM_TO_HYDROGEN_MASS)) / _C
            tau = _A_SINGLET / (8.0 * np.pi * _HE_2P**3) * 3.0 * n_he * neutral / h
            escape = _A_SINGLET * _escape(tau)
            if x_h < 0.9999999:
                gamma = 3.0 * _A_SINGLET * f_he * neutral / (np.sqrt(np.pi) * _SIGMA_SINGLET * 8.0 * np.pi)
                gamma /= doppler * _HE_2P * (1.0 - x_h) * _HE_2P**2
                escape += _A_SINGLET / (1.0 + 0.36 * gamma**opacity)
            k_he = 1.0 / (escape * 3.0 * n_he * neutral)
            alpha_t = helium_recombination_coefficient(t, triplet=True)
            beta_t = 4.0 / 3.0 * alpha_t * levels * np.exp(-_CK * _HE_2ST_ION / t)
            tau_t = _A_TRIPLET * n_he * neutral * 3.0 / (8.0 * np.pi * h * _HE_2PT**3)
            rate_t = _A_TRIPLET * _escape(tau_t)
            if x_h <= 0.99999:
                gamma = 3.0 * _A_TRIPLET * f_he * neutral / (np.sqrt(np.pi) * _SIGMA_TRIPLET * 8.0 * np.pi)
                gamma /= doppler * _HE_2PT * (1.0 - x_h) * _HE_2PT**2
                rate_t += _A_TRIPLET / (1.0 + 0.66 * gamma**0.9) / 3.0
            up = 4.0 / 3.0 * alpha_t * levels * np.exp(min(_CK * (_HE_2PT - _HE_2ST - _HE_2ST_ION) / t, 600.0))
            net = x * x_he * n * alpha_t - (1.0 - x_he) * 3.0 * beta_t * np.exp(-_CK * _HE_2ST / t)
            triplet = net * rate_t / (rate_t + up)
            factor = _helium_rate((1.0 + z) * t0 / 2.7255 - 1.0) if corrections else 1.0
        net = x * x_he * n * alpha - beta * np.exp(-_CK * _HE_2S / t) * (1.0 - x_he)
        slow = k_he * n_he * neutral * boltz
        singlet = net * (1.0 + slow * _TWO_PHOTON_HE) / (1.0 + slow * (_TWO_PHOTON_HE + beta))
        return float(factor * (singlet + triplet) / (h * (1.0 + z)))

    def hydrogen_rate(z: float, x: float, x_h: float, t: float, h: float) -> float:
        n, neutral = n_today * (1.0 + z) ** 3, max(1.0 - x_h, 0.0)
        alpha = hydrogen_recombination_coefficient(t)
        beta = alpha * phase_space(t) * np.exp(-_CK * (_H_ION - _H_ALPHA) / t)
        k_h = 1.0 / (8.0 * np.pi * _H_ALPHA**3) / h
        if corrections:
            u = np.log((1.0 + z) * t0 / 2.7255)
            k_h *= 1.0 + sum(a * np.exp(-(((u - z0) / w) ** 2)) for a, z0, w in _LINE)
        slow = k_h * n * neutral
        net = x * x_h * n * alpha - beta * np.exp(-_CK * _H_ALPHA / t) * neutral
        bottleneck = 1.0 + slow * _TWO_PHOTON_H
        return float(net * bottleneck / (h * (1.0 + z) * (bottleneck / hydrogen_fudge + slow * beta)))

    def rates(z: float, y: Array) -> list[float]:
        # y = (x_HeII,) while hydrogen follows Saha, (x_p, x_HeII) while the temperatures are coupled, then (.., T/(1+z))
        x_he = min(max(float(y[0 if len(y) == 1 else 1]), 0.0), 1.0)
        x_h = min(float(saha_hydrogen(z, x_he) if len(y) == 1 else y[0]), 1.0)
        x, h = x_h + f_he * x_he, hubble(z)
        scaled = float(y[2]) if len(y) == 3 else float(coupled(z, x, h))
        t = scaled * (1.0 + z)
        d_he = helium_rate(z, x, x_h, x_he, t, h) if x_he > _SMALL else 0.0
        if len(y) == 1:
            return [d_he]
        d_h = hydrogen_rate(z, x, x_h, t, h)
        if len(y) == 2:
            return [d_h, d_he]
        heating = compton * (t0 * (1.0 + z)) ** 4 * x * (scaled - t0) / (h * (1.0 + x + f_he))
        return [d_h, d_he, (heating + scaled) / (1.0 + z)]

    def hydrogen_leaves_saha(z: float, y: Array) -> float:
        return float(saha_hydrogen(z, y[0])) - _FULL

    hydrogen_leaves_saha.terminal = True  # type: ignore[attr-defined]
    settings = {"method": "LSODA", "rtol": rtol, "atol": 1e-3 * rtol, "dense_output": True}
    grid = np.linspace(3500.0 * 2.7255 / t0, 1500.0 * 2.7255 / t0, 4001)
    first = int(np.argmax(saha_helium(grid) < 0.997))
    z_he, z_cold = float(grid[first]), 850.0 * 2.7255 / t0
    one = solve_ivp(rates, (z_he, z_cold), [saha_helium(z_he)], events=hydrogen_leaves_saha, **settings)
    z_h = float(one.t[-1])
    two = solve_ivp(rates, (z_h, z_cold), [float(saha_hydrogen(z_h, one.y[0, -1])), one.y[0, -1]], **settings)
    end = two.y[:, -1]
    start = [*end, float(coupled(z_cold, end[0] + f_he * end[1], hubble(z_cold)))]
    three = solve_ivp(rates, (z_cold, 0.0), start, **settings)
    if not (one.success and two.success and three.success):
        raise RuntimeError("the integration of the recombination equations failed")

    def evaluate(z: ArrayLike) -> tuple[Array, Array]:
        arr = np.asarray(z, dtype=float)
        flat = np.atleast_1d(arr).ravel()
        if np.any(flat < 0.0):
            raise ValueError("redshifts must not be negative")
        x, t = np.empty(flat.size), t0 * (1.0 + flat)
        cold, high = flat <= z_cold, flat > z_he
        warm, middle = ~cold & (flat <= z_h), (flat > z_h) & ~high
        if cold.any():
            y = three.sol(flat[cold])
            x[cold], t[cold] = y[0] + f_he * y[1], y[2] * (1.0 + flat[cold])
        if warm.any():
            y = two.sol(flat[warm])
            x[warm] = y[0] + f_he * y[1]
        if middle.any():
            y = one.sol(flat[middle])[0]
            x[middle] = saha_hydrogen(flat[middle], y) + f_he * y
        slow = warm | middle
        if slow.any():
            rate = np.array([hubble(float(q)) for q in flat[slow]])
            t[slow] = coupled(flat[slow], x[slow], rate) * (1.0 + flat[slow])
        if high.any():
            q = flat[high]
            r = phase_space(t[high]) * np.exp(-_CK * _HE2_ION / t[high]) / (n_today * (1.0 + q) ** 3)
            b = 1.0 + f_he + r
            x[high] = 1.0 + f_he * (saha_helium(q) + 2.0 * r / (b + np.sqrt(b * b + 4.0 * f_he * r)))
        return x.reshape(arr.shape)[()], t.reshape(arr.shape)[()]

    return IonizationHistory(float(n_today), float(f_he), evaluate)
