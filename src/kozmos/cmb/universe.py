"""The background on which the waves of the primordial plasma travel: expansion, opacity, visibility.

``Universe`` collects the parameters of a flat universe and tabulates everything that does not depend on the wavelength of
a perturbation. Two of its arguments are functions, so that no formula has to be believed:

``dark_energy(z)``
    the density of the dark energy relative to today, any function that is not negative (1 for a cosmological constant).
    With ``scalar_field`` it may matter at any time, also before recombination;
``ionization(z, x_e)``
    a replacement for the ionized fraction of the standard recombination.

Conventions. Comoving lengths and conformal time in megaparsec, with c = 1. Densities are given as omega = Omega h^2.
Neutrinos: three species with given masses, N_eff shared equally among them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

from kozmos._sources import source
from kozmos.cmb._tools import HUBBLE_100
from kozmos.cmb.recombination import (
    HYDROGEN_ATOM_KG,
    HYDROGEN_FUDGE,
    IonizationHistory,
    ionization_history,
    reionization_fraction,
)
from kozmos.cmb.scalar_field import FieldMotion
from kozmos.core.constants import (
    BOLTZMANN,
    ELEMENTARY_CHARGE,
    JULIAN_YEAR_SECONDS,
    MEGAPARSEC,
    SPEED_OF_LIGHT,
    THOMSON_CROSS_SECTION,
)
from kozmos.cosmology.early_universe import CMB_TEMPERATURE, N_EFF, NEUTRINO_MASSES, photon_density_h2

Array = NDArray[np.float64]

_FERMI_INTEGRAL = 7.0 * np.pi**4 / 120.0  # integral of q^3 / (e^q + 1)
_A_START, _POINTS = 1e-10, 8001


@source(
    "MaBertschinger1995",
    where="Eq. (52): the density of massive neutrinos is an integral over q^2 f_0(q) (arXiv:astro-ph/9506072 page 19)",
    status="read",
    note="the Gauss rule for this weight comes from the Stieltjes procedure on a 60-point Laguerre rule",
)
def fermi_dirac_nodes(number: int) -> tuple[Array, Array]:
    """Compute a Gauss quadrature for the weight q^2 / (e^q + 1) on [0, infinity).

    Parameters
    ----------
    number : int
        Number of nodes, 1 to 12.

    Returns
    -------
    nodes, weights : ndarray
        sum_i w_i p(q_i) = integral of p(q) q^2 / (e^q + 1) dq for polynomials p up to degree 2 number - 1.

    References
    ----------
    [MaBertschinger1995] Eq. (52).

    Validity
    --------
    Four nodes give the density and the pressure of a neutrino of any mass to 0.1 %.

    Verification
    ------------
    tests/unit/test_cmb_universe.py: the moments 3 zeta(3) / 2 and 7 pi^4 / 120; the density of ``early_universe``.
    """
    if not 1 <= number <= 12:
        raise ValueError("the number of nodes must be between 1 and 12")
    x, w = np.polynomial.laguerre.laggauss(60)
    w = w * x**2 / (1.0 + np.exp(-x))
    diagonal, squares = np.zeros(number), np.zeros(number)
    before, now, norm = np.zeros_like(x), np.ones_like(x), float(np.sum(w))
    for i in range(number):
        s = float(np.sum(w * now * now))
        diagonal[i] = np.sum(w * x * now * now) / s
        squares[i] = s / norm if i else norm
        before, now = now, (x - diagonal[i]) * now - (squares[i] if i else 0.0) * before
        norm = s
    off = np.sqrt(squares[1:])
    nodes, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1))
    return nodes, squares[0] * vectors[0] ** 2


@dataclass(frozen=True)
class Universe:
    """A flat universe with photons, baryons, cold dark matter, three neutrinos and a dark energy of any history.

    Parameters
    ----------
    h : float
        H0 / (100 km/s/Mpc).
    omega_b, omega_c : float
        Densities of baryons and cold dark matter times h^2.
    optical_depth : float or None
        Thomson optical depth to the electrons that reionization has set free. It fixes the redshift of reionization.
    reionization_redshift : float or None
        Given instead of the optical depth.
    neutrino_masses_ev : tuple of float
        Masses of the three neutrinos [eV]. The massive ones are the expensive part of the perturbations.
    n_eff : float
        Effective number of neutrinos.
    helium_fraction : float
        Primordial mass fraction of helium. 0.2454 is the prediction of nucleosynthesis for omega_b = 0.0224.
    temperature_k : float
        Temperature of the microwave background [K].
    dark_energy : callable or None
        ``dark_energy(z)``, density of the dark energy in units of its density today. None is a cosmological constant.
        It may vanish and may jump; a jump is spread over 0.3 % in the scale factor. ``with_scalar_field`` puts a field
        in a given potential here.
    scalar_field : bool
        How the dark energy is perturbed. False: by the prescription for any history, made for late times. True: as a
        canonical scalar field, which exists for histories with -1 <= w <= 1 and is right at all times.
    ionization : callable or None
        ``ionization(z, x_e)`` returns the ionized fraction to be used where the standard recombination gives x_e.
    hydrogen_fudge : float
        See ``recombination.ionization_history``.

    Attributes
    ----------
    history : IonizationHistory
        The standard recombination in this universe.
    scale_factor, conformal_time, expansion : ndarray
        a, eta [Mpc] and a H [1/Mpc] on a logarithmic grid of the scale factor.
    electrons, opacity, optical_depth_to, visibility : ndarray
        x_e, a n_e sigma_T [1/Mpc], the depth kappa(eta) from today back to eta, and g = a n_e sigma_T e^-kappa.
    baryon_sound_speed_squared : ndarray
        In units of c^2.
    """

    h: float = 0.6736
    omega_b: float = 0.02237
    omega_c: float = 0.1200
    optical_depth: float | None = 0.0544
    reionization_redshift: float | None = None
    neutrino_masses_ev: tuple[float, float, float] = NEUTRINO_MASSES
    n_eff: float = N_EFF
    helium_fraction: float = 0.2454
    temperature_k: float = CMB_TEMPERATURE
    dark_energy: Callable[[Array], ArrayLike] | None = None
    scalar_field: bool = False
    ionization: Callable[[Array, Array], ArrayLike] | None = None
    hydrogen_fudge: float = HYDROGEN_FUDGE

    history: IonizationHistory = field(init=False, repr=False)
    scale_factor: Array = field(init=False, repr=False)
    conformal_time: Array = field(init=False, repr=False)
    expansion: Array = field(init=False, repr=False)
    electrons: Array = field(init=False, repr=False)
    opacity: Array = field(init=False, repr=False)
    optical_depth_to: Array = field(init=False, repr=False)
    visibility: Array = field(init=False, repr=False)
    baryon_sound_speed_squared: Array = field(init=False, repr=False)
    # densities today times h^2: photons, one massless neutrino, all massless particles, dark energy
    _photons: float = field(init=False, repr=False)
    _one_neutrino: float = field(init=False, repr=False)
    _radiation: float = field(init=False, repr=False)
    _dark: float = field(init=False, repr=False)
    # masses of the massive neutrinos over their temperature today, and the quadrature over their momenta
    _masses: tuple[float, ...] = field(init=False, repr=False)
    _nodes: Array = field(init=False, repr=False)
    _weights: Array = field(init=False, repr=False)
    _log_a: Array = field(init=False, repr=False)
    _clock: CubicSpline = field(init=False, repr=False)
    _sudden: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.h, self.omega_b, self.omega_c, self.temperature_k, self.n_eff) <= 0.0:
            raise ValueError("h, omega_b, omega_c, the temperature and n_eff must be positive")
        if len(self.neutrino_masses_ev) != 3 or min(self.neutrino_masses_ev) < 0.0:
            raise ValueError("give three neutrino masses that are not negative")
        if self.optical_depth is not None and self.reionization_redshift is None and not 0.0 < self.optical_depth < 0.5:
            raise ValueError("the optical depth must lie between 0 and 0.5")

        def put(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        photons = float(photon_density_h2(self.temperature_k))
        cooling = (4.0 / 11.0) ** (1.0 / 3.0) * (self.n_eff / 3.0) ** 0.25
        one = photons * 0.875 * cooling**4
        put("_photons", photons)
        put("_one_neutrino", one)
        scale = ELEMENTARY_CHARGE.value / (BOLTZMANN.value * self.temperature_k * cooling)
        put("_masses", tuple(m * scale for m in self.neutrino_masses_ev if m > 0.0))
        nodes, weights = fermi_dirac_nodes(4)
        put("_nodes", nodes)
        put("_weights", weights)
        put("_radiation", photons + one * (3 - len(self._masses)))
        today = sum(one * float(self._neutrino(m, np.array([1.0]))[0][0]) for m in self._masses)
        dark = self.h**2 - self.omega_b - self.omega_c - self._radiation - today
        if not dark > 0.0:
            raise ValueError("the densities leave no room for dark energy in a flat universe")
        put("_dark", dark)

        log_a = np.linspace(np.log(_A_START), 0.0, _POINTS)
        a = np.exp(log_a)
        if self.scalar_field and not isinstance(self.dark_energy, FieldMotion):
            # from point to point, so that a jump between two of them is seen as well
            w = -1.0 - np.diff(np.log(np.maximum(self.dark_energy_density(a), 1e-300))) / np.diff(log_a) / 3.0
            if w.min() < -1.0 - 1e-6 or w.max() > 1.0 + 1e-6:
                raise ValueError("a scalar field needs a dark energy with -1 <= w <= 1 at all times")
        aH = self.hubble_conformal(a)
        put("scale_factor", a)
        put("expansion", aH)
        time = CubicSpline(log_a, 1.0 / aH).antiderivative()(log_a)
        put("conformal_time", time - time[0] + 1.0 / aH[0])
        put("_log_a", log_a)
        put("_sudden", self._sudden_times())

        def rate(z: float) -> float:
            return float(self.hubble_conformal(1.0 / (1.0 + z))) * (1.0 + z) * SPEED_OF_LIGHT.value / MEGAPARSEC.value

        history = ionization_history(
            self.omega_b, rate, self.helium_fraction, self.temperature_k, hydrogen_fudge=self.hydrogen_fudge
        )
        put("history", history)
        f_he = history.helium_per_hydrogen
        z = 1.0 / a - 1.0
        z[-1] = 0.0
        x, t = np.full(a.size, 1.0 + 2.0 * f_he), self.temperature_k / a
        solved = z < 9000.0
        x[solved], t[solved] = history.evaluate(z[solved])
        if self.ionization is not None:
            x = np.asarray(self.ionization(z, x), dtype=float)
            if (
                x.shape != z.shape
                or not np.all(np.isfinite(x))
                or np.any(x < 0.0)
                or np.any(x > 1.0 + 2.0 * f_he + 1e-9)
            ):
                raise ValueError("ionization must return fractions between 0 and 1 + 2 f_He for every redshift")
        thomson = history.hydrogen_density * THOMSON_CROSS_SECTION.value * MEGAPARSEC.value / a**2
        late = z < 60.0
        z_re = self.reionization_redshift
        if z_re is None and self.optical_depth is not None:

            def missing(guess: float) -> float:
                depth = thomson[late] * reionization_fraction(z[late], guess, f_he) / aH[late]
                return float(np.trapezoid(depth, log_a[late])) - float(self.optical_depth or 0.0)

            z_re = brentq(missing, 0.5, 45.0, xtol=1e-5)
        put("reionization_redshift", z_re)
        if z_re is not None:
            freed = reionization_fraction(z[late], z_re, f_he)
            x[late] = freed + x[late] * np.clip(1.0 - freed / (1.0 + f_he), 0.0, 1.0)
            if self.optical_depth is None or self.reionization_redshift is not None:
                put("optical_depth", float(np.trapezoid(thomson[late] * freed / aH[late], log_a[late])))
        put("electrons", x)
        opacity = x * thomson
        put("opacity", opacity)
        put("optical_depth_to", self._depth(opacity))
        put("visibility", opacity * np.exp(-self.optical_depth_to))
        weight = HYDROGEN_ATOM_KG / (1.0 - self.helium_fraction) / (1.0 + f_he + x)
        slope = np.gradient(np.log(t), log_a)
        sound = BOLTZMANN.value * t / (weight * SPEED_OF_LIGHT.value**2) * (1.0 - slope / 3.0)
        put("baryon_sound_speed_squared", sound)
        put("_clock", CubicSpline(np.log(self.conformal_time), log_a))

    def _sudden_times(self) -> Array:
        """Conformal times at which an integration has to stop because the expansion changes its pace quickly there.

        The step of an integration is chosen by its error, and what happens between two stages is not seen. d ln(aH) / d ln a
        may change by 0.05 between two of these times. A universe with a cosmological constant or a smooth dark energy
        has none: only changes count that are faster than one unit in 0.6 of ln a.
        """
        if self.dark_energy is None:
            return np.empty(0)
        change = np.abs(np.diff(np.gradient(np.log(self.expansion), self._log_a)))
        total = np.cumsum(np.where(change > 0.005, change, 0.0))
        places = np.flatnonzero(np.diff(np.floor(20.0 * total), prepend=0.0) > 0.0)
        jumps = places[change[places] > 0.05]
        near = (jumps[:, None] + np.arange(-1, 3)).ravel()  # a cubic spline of the background feels a jump that far
        return self.conformal_time[np.unique(np.clip(np.append(places, near), 0, _POINTS - 1))]

    # densities -------------------------------------------------------------------------------------------------------
    def _neutrino(self, mass: float, a: Array) -> tuple[Array, Array]:
        """Density and pressure of one massive species over the density of a massless one."""
        energy = np.sqrt(self._nodes[:, None] ** 2 + (mass * a) ** 2)
        w, q = self._weights[:, None], self._nodes[:, None]
        return np.sum(w * energy, 0) / _FERMI_INTEGRAL, np.sum(w * q**2 / energy, 0) / _FERMI_INTEGRAL / 3.0

    def dark_energy_density(self, a: ArrayLike) -> Array:
        """Density of the dark energy relative to today, at the scale factor a."""
        arr = np.asarray(a, dtype=float)
        if self.dark_energy is None:
            return np.ones_like(arr)
        x = np.asarray(self.dark_energy(np.maximum(1.0 / arr - 1.0, 0.0)), dtype=float)
        if x.shape != arr.shape or not np.all(np.isfinite(x)) or np.any(x < 0.0):
            raise ValueError("dark_energy must return finite densities that are not negative, one for every redshift")
        return x

    def dark_energy_equation_of_state(self, log_a: Array) -> tuple[Array, Array]:
        """w of the dark energy and its derivative dw / d ln a on an increasing grid of ln a.

        The interpolation has no overshoot, so that w stays between its limits also where a history has corners.
        """
        density = np.log(np.maximum(self.dark_energy_density(np.exp(log_a)), 1e-300))
        w = -1.0 - PchipInterpolator(log_a, density)(log_a, 1) / 3.0
        return w, PchipInterpolator(log_a, w)(log_a, 1)

    def hubble_conformal(self, a: ArrayLike) -> Array:
        """The conformal expansion rate a H [1/Mpc] at the scale factor a."""
        arr = np.atleast_1d(np.asarray(a, dtype=float))
        total = (
            (self.omega_b + self.omega_c) * arr + self._radiation + self._dark * self.dark_energy_density(arr) * arr**4
        )
        for m in self._masses:
            total = total + self._one_neutrino * self._neutrino(m, arr)[0]
        return (HUBBLE_100 * np.sqrt(total) / arr).reshape(np.shape(a))[()]

    def hubble_km_s_mpc(self, z: ArrayLike) -> Array:
        """The expansion rate H(z) [km/s/Mpc]."""
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return self.hubble_conformal(a) / a * SPEED_OF_LIGHT.value / 1e3

    def time_at(self, z: ArrayLike) -> Array:
        """Conformal time [Mpc] at the redshift z."""
        log_a = -np.log1p(np.asarray(z, dtype=float))
        return np.exp(CubicSpline(self._log_a, np.log(self.conformal_time))(log_a))[()]

    def redshift_at(self, conformal_time: ArrayLike) -> Array:
        """Redshift at the conformal time [Mpc]."""
        return np.expm1(-self._clock(np.log(np.asarray(conformal_time, dtype=float))))[()]

    # numbers that summarize recombination ----------------------------------------------------------------------------
    @property
    def age_conformal(self) -> float:
        """Conformal time today [Mpc]: the radius of the observable universe."""
        return float(self.conformal_time[-1])

    def comoving_distance(self, z: ArrayLike) -> Array:
        """Comoving distance [Mpc] to the redshift z."""
        return (self.age_conformal - np.asarray(self.time_at(z)))[()]

    def luminosity_distance(self, z: ArrayLike) -> Array:
        """Luminosity distance [Mpc]: (1 + z) times the comoving distance in a flat universe."""
        return (self.comoving_distance(z) * (1.0 + np.asarray(z, dtype=float)))[()]

    def angular_diameter_distance(self, z: ArrayLike) -> Array:
        """Angular diameter distance [Mpc]: the comoving distance over (1 + z) in a flat universe."""
        return (self.comoving_distance(z) / (1.0 + np.asarray(z, dtype=float)))[()]

    def age_gyr(self, z: ArrayLike = 0.0) -> Array:
        """Age of the universe [10^9 yr] at the redshift z: the integral of a d(eta)."""
        proper = CubicSpline(self._log_a, self.scale_factor / self.expansion).antiderivative()
        first = 0.5 * self.scale_factor[0] / self.expansion[0]  # radiation alone before the first grid point
        length = proper(-np.log1p(np.asarray(z, dtype=float))) - proper(self._log_a[0]) + first
        return (length * MEGAPARSEC.value / SPEED_OF_LIGHT.value / (1e9 * JULIAN_YEAR_SECONDS.value))[()]

    @property
    def omega_neutrino(self) -> float:
        """Density of the massive neutrinos today times h^2."""
        return float(sum(self._one_neutrino * self._neutrino(m, np.array([1.0]))[0][0] for m in self._masses))

    @property
    def omega_matter(self) -> float:
        """Omega_m today: baryons, cold dark matter and massive neutrinos."""
        return (self.omega_b + self.omega_c + self.omega_neutrino) / self.h**2

    def _depth(self, rate: Array) -> Array:
        # integral of rate d(eta) from every grid point to today, summed from today so that nothing cancels
        back = -self._log_a[::-1]
        return CubicSpline(back, (rate / self.expansion)[::-1]).antiderivative()(back)[::-1]

    def _redshift_of_unit_depth(self, rate: Array) -> float:
        depth = self._depth(np.where(self.scale_factor > 1.0 / 61.0, 0.0, rate))  # as if the stars had never shone
        keep = (depth > 1e-3) & (depth < 1e3)
        return float(np.expm1(-np.interp(0.0, np.log(depth[keep][::-1]), self._log_a[keep][::-1])))

    @property
    def decoupling_redshift(self) -> float:
        """z_*, where the optical depth (without reionization) is one."""
        return self._redshift_of_unit_depth(self.opacity)

    @property
    def drag_redshift(self) -> float:
        """z_d, where the optical depth of the baryons to the drag of the photons is one."""
        ratio = 4.0 * self._photons / (3.0 * self.omega_b * self.scale_factor)
        return self._redshift_of_unit_depth(self.opacity * ratio)

    def sound_horizon(self, z: float) -> float:
        """Comoving distance [Mpc] that a sound wave has travelled in the plasma until the redshift z."""
        speed = 1.0 / np.sqrt(3.0 * (1.0 + 3.0 * self.omega_b * self.scale_factor / (4.0 * self._photons)))
        path = CubicSpline(self._log_a, speed / self.expansion).antiderivative()
        start = self.conformal_time[0] / np.sqrt(3.0)
        return float(path(-np.log1p(z)) - path(self._log_a[0]) + start)

    @property
    def acoustic_angle(self) -> float:
        """theta_*, the sound horizon at decoupling over the comoving distance to it [rad]."""
        z = self.decoupling_redshift
        return self.sound_horizon(z) / (self.age_conformal - float(self.time_at(z)))
