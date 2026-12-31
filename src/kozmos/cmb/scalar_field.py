"""A scalar field in a potential of any shape, from the first seconds until today.

A field that starts high on its potential stands still while the universe expands fast, and moves once the expansion has
slowed down. Two cases interest cosmologists. If the field moves today, it is a changing dark energy (quintessence). If it
moved shortly before recombination and then lost its energy, it shortened the sound horizon and left a larger Hubble constant
(early dark energy).

``with_scalar_field(universe, potential, start)`` returns the same universe with such a field. The potential is a Python
function. The field takes part in the expansion and in the perturbations; ``mode_functions`` and everything built on it follow
its own equation of motion, so the field may turn round and oscillate.

Units. The field is measured in reduced Planck masses, M_P = (8 pi G)^(-1/2). Potential and energy are given like all
densities of ``kozmos.cmb`` as Omega h^2, that is in units of 3 M_P^2 (100 km/s/Mpc)^2: a constant potential of 0.31 is the
cosmological constant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from kozmos._sources import source
from kozmos.cmb._tools import HUBBLE_100

if TYPE_CHECKING:
    from kozmos.cmb.universe import Universe

Array = NDArray[np.float64]
Potential = Callable[[NDArray], ArrayLike]

_COMPLEX = 1e-30  # step for the first derivative of a potential [M_P]
_REAL = 1e-3 * 0.25 ** np.arange(8)  # steps for the second one, from which the best is taken [M_P]
_FERMI_INTEGRAL = 7.0 * np.pi**4 / 120.0
_PATIENCE = 60_000  # evaluations of the equation of motion, ten times what an early dark energy takes
_WATCHED_FROM = float(np.log(1e-3))  # ln a from which on a field that swings with little energy is put to rest
_NEGLIGIBLE = 1e-5  # share of its motion in all energy
_TOO_FAST = "the field oscillates too fast to be followed on this grid of times"
_NOTHING_LEFT = "the energy of the field and the constant must stay positive"


@dataclass(frozen=True)
class FieldMotion:
    """The way of a scalar field through its potential. As ``dark_energy`` of a ``Universe`` it returns its density.

    Attributes
    ----------
    log_a : ndarray
        ln of the scale factor.
    value : ndarray
        The field [M_P].
    rate : ndarray
        Its derivative with respect to conformal time [M_P / Mpc].
    energy, kinetic : ndarray
        Density of the field together with the constant, and the part of the motion [Omega h^2].
    force, stiffness : ndarray
        a^2 dV/dphi [M_P / Mpc^2] and a^2 d^2V/dphi^2 [1/Mpc^2].
    expansion : ndarray
        a H [1/Mpc] of the universe for which the motion was computed.
    constant : float
        The cosmological constant that was added to the potential [Omega h^2].
    factor : float
        The number by which the potential was multiplied.
    """

    log_a: Array
    value: Array
    rate: Array
    energy: Array
    kinetic: Array
    force: Array
    stiffness: Array
    expansion: Array
    constant: float
    factor: float
    _curve: CubicSpline = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_curve", CubicSpline(self.log_a, np.log(self.energy / self.energy[-1])))

    def __call__(self, z: ArrayLike) -> Array:
        """Density of the field and the constant at the redshift z, in units of today's."""
        return np.exp(self._curve(-np.log1p(np.asarray(z, dtype=float))))

    @property
    def equation_of_state(self) -> Array:
        """Pressure over density, for the field and the constant together."""
        return 2.0 * self.kinetic / self.energy - 1.0


def _derivatives(potential: Potential, value: Array) -> tuple[Array, Array, Array]:
    """V, V' and V'' of an analytic function: a complex step, and differences of complex steps.

    Nobody says over which distance a potential changes. So the differences are taken over several steps, and everywhere the one
    counts that changes least when the step is made four times shorter.
    """

    def slope(x: Array) -> Array:
        return np.imag(np.asarray(potential(x + 1j * _COMPLEX))) / _COMPLEX

    def bend(step: float) -> Array:
        near = slope(value + step) - slope(value - step)
        far = slope(value + 2.0 * step) - slope(value - 2.0 * step)
        return (8.0 * near - far) / (12.0 * step) * np.ones_like(value)

    height = np.real(np.asarray(potential(value + 0.0j))) * np.ones_like(value)
    found = np.stack([bend(float(step)) for step in _REAL])
    changed = np.abs(np.diff(found, axis=0))
    best = np.argmin(np.where(np.isfinite(changed), changed, np.inf), axis=0)
    return height, slope(value) * np.ones_like(value), np.take_along_axis(found, best[None] + 1, axis=0)[0]


@source(
    "Smith2020",
    where="Eq. (1)-(3), (5) the background, (4) the example (arXiv:1908.06995v1 page 3)",
    status="read",
    note="the constant or the factor that makes the universe flat with the given h is this project's",
)
def with_scalar_field(
    universe: Universe, potential: Potential, start: float, *, fill: Literal["constant", "factor"] = "constant"
) -> Universe:
    """Put a scalar field into a universe.

    Parameters
    ----------
    universe : Universe
        A universe with a cosmological constant. h, the densities and the optical depth are kept.
    potential : callable
        V(phi) as Omega h^2 for phi in reduced Planck masses. An analytic function made of NumPy operations: it is also called
        with complex numbers, which gives the derivatives. ``abs`` and comparisons spoil that and are refused.
    start : float
        Value of the field when it begins, at rest, at the scale factor 1e-10 [M_P].
    fill : {"constant", "factor"}
        How the energy today is made to fit h: with a cosmological constant in addition to the field, or by multiplying the
        potential with a number, for a field that is all of the dark energy. The constant is negative if the field alone has
        more energy today than a flat universe with this h leaves for it.

    Returns
    -------
    Universe
        The same universe; its ``dark_energy`` is a ``FieldMotion``.

    Examples
    --------
    An early dark energy, the potential (1 - cos)^3 of an axion-like field, with up to a tenth of the energy near z = 3700:

    >>> import numpy as np
    >>> from kozmos.cmb import Universe, with_scalar_field
    >>> f = 0.153  # M_P
    >>> hill = lambda phi: 4.56e8 * (1.0 - np.cos(phi / f)) ** 3
    >>> early = with_scalar_field(Universe(h=0.72, omega_b=0.0226, omega_c=0.130), hill, start=2.8 * f)
    >>> share = early.dark_energy.energy / (early.expansion / early.scale_factor / 3.3356e-4) ** 2
    >>> bool(0.09 < share[early.scale_factor < 0.01].max() < 0.11)
    True

    References
    ----------
    [Smith2020] Eq. (1)-(5).

    Raises
    ------
    ValueError
        If the potential is not analytic, if the energy of field and constant does not stay positive, if no factor gives the
        energy of today, or if the field oscillates too fast for the grid of times.

    Validity
    --------
    Flat universe, a canonical field without a coupling to matter, adiabatic perturbations. The field may oscillate up to about
    a hundred times faster than the universe expands. Once it swings around a minimum with less than 1e-5 of all energy, after
    redshift 1000, it is put to rest there; an axion that is the dark matter is beyond the method.

    Verification
    ------------
    tests/unit/test_cmb_scalar_field.py: a flat potential is a cosmological constant, energy conservation, the exponential
    potential against ``kozmos.cosmology.scalar_field``, perturbations against those of a fluid with the same history.
    tests/oracle/test_scalar_field_oracle.py: background and spectra with an oscillating field against CAMB.
    """
    if universe.dark_energy is not None:
        raise ValueError(
            "give a universe with a cosmological constant; its energy today is shared by field and constant"
        )
    if fill not in ("constant", "factor"):
        raise ValueError("fill must be 'constant' or 'factor'")
    first = np.array([float(start)])
    _, slope, _ = _derivatives(potential, first)

    def confirmed(step: float) -> bool:
        """Whether ordinary differences over this step agree with the derivative from complex numbers."""
        values = [np.real(np.asarray(potential(first + s * step + 0.0j))) for s in (-2.0, -1.0, 1.0, 2.0)]
        plain = (8.0 * (values[2] - values[1]) - (values[3] - values[0])) / (12.0 * step)
        size = max(float(np.max(np.abs(values))), 1e-300)
        return bool(np.all(np.abs(plain - slope) <= 1e-6 * np.abs(slope) + 1e-9 * size / step))

    # a potential may change over much less than 1e-4 Planck masses, so a shorter step has a say as well
    if not np.all(np.isfinite(slope)) or not (confirmed(1e-4) or confirmed(1e-6)):
        raise ValueError("the potential must be an analytic function of NumPy operations that accepts complex numbers")

    log_a = universe._log_a
    matter, light, dark = universe.omega_b + universe.omega_c, universe._radiation, universe._dark
    share, q, w = universe._one_neutrino / _FERMI_INTEGRAL, universe._nodes, universe._weights

    def others(n: ArrayLike) -> tuple[Array, Array]:
        """Density of everything else and its derivative with respect to ln a."""
        a = np.exp(np.asarray(n, dtype=float))
        total, change = matter / a**3 + light / a**4, -3.0 * matter / a**3 - 4.0 * light / a**4
        for mass in universe._masses:
            heavy = np.multiply.outer(a, np.full(q.size, mass)) ** 2
            energy = np.sqrt(q * q + heavy)
            total = total + share / a**4 * (energy @ w)
            change = change + share / a**4 * ((heavy / energy - 4.0 * energy) @ w)
        return total, change

    first_stop = int(np.searchsorted(log_a, _WATCHED_FROM))
    stops = [0, *range(first_stop, log_a.size - 1, int(0.4 / (log_a[1] - log_a[0]))), log_a.size - 1]

    def follow(constant: float, factor: float) -> tuple[Array, Array, Array, Array, int]:
        """The field, d phi / d ln a, its energy with the constant, (H / (100 km/s/Mpc))^2, and how long it was followed."""
        count = 0

        def motion(n: float, y: Array) -> list[float]:
            nonlocal count
            count += 1
            if count > _PATIENCE:
                raise ValueError(_TOO_FAST)
            rest, change = others(n)
            phi = np.array([y[0] + 1j * _COMPLEX])
            both = complex(np.asarray(potential(phi)).reshape(-1)[0])
            still, moving = float(rest) + constant + factor * both.real, 1.0 - y[1] ** 2 / 6.0
            if not (still > 0.0 and moving > 0.0):
                raise ValueError(_NOTHING_LEFT)
            squared = still / moving
            friction = 3.0 - 0.5 * y[1] ** 2 + 0.5 * float(change) / squared
            return [y[1], -friction * y[1] - 3.0 * factor * both.imag / _COMPLEX / squared]

        phi, speed, last = np.full(log_a.size, float(start)), np.zeros(log_a.size), log_a.size - 1
        for i, j in zip(stops[:-1], stops[1:], strict=True):
            found = solve_ivp(
                motion, (log_a[i], log_a[j]), [phi[i], speed[i]], method="LSODA", t_eval=log_a[i : j + 1], rtol=1e-9, atol=1e-13
            )  # fmt: skip
            if not found.success or found.y.shape[1] != j + 1 - i or not np.all(np.isfinite(found.y)):
                raise ValueError(f"the motion of the field could not be followed: {found.message}")
            phi[i : j + 1], speed[i : j + 1] = found.y
            turns = int(np.sum(np.diff(np.sign(found.y[1])) != 0.0))
            if i and turns >= 2 and np.max(found.y[1] ** 2) / 6.0 < _NEGLIGIBLE:
                lowest = i + int(np.argmin(np.real(np.asarray(potential(found.y[0] + 0.0j))) * np.ones(j + 1 - i)))
                phi[j:], speed[j:], last = phi[lowest], 0.0, j
                break
        height = factor * np.real(np.asarray(potential(phi + 0.0j))) * np.ones_like(phi)
        squared = (others(log_a)[0] + constant + height) / (1.0 - speed**2 / 6.0)
        energy = squared * speed**2 / 6.0 + height + constant
        if energy.min() <= 0.0:
            raise ValueError(_NOTHING_LEFT)
        return phi, speed, energy, squared, last

    constant, factor = 0.0, 1.0
    if fill == "constant":
        constant = dark
        for _ in range(6):
            phi, speed, energy, squared, last = follow(constant, 1.0)
            missing = dark - float(energy[-1])
            if abs(missing) < 1e-10 * dark:
                break
            constant += missing
    else:

        def excess(ln_factor: float) -> float:
            return float(np.log(follow(0.0, float(np.exp(ln_factor)))[2][-1] / dark))

        low = float(np.log(dark / float(np.real(np.asarray(potential(first + 0.0j))).reshape(-1)[0])))
        high = low + 0.1  # a field that moves has lost energy, so the factor is larger than for one at rest
        while excess(high) < 0.0:
            high += 0.5
            if high > low + 30.0:
                raise ValueError("no factor of this potential gives the energy of today")
        factor = (
            float(np.exp(low)) if abs(excess(low)) < 1e-10 else float(np.exp(brentq(excess, low, high, xtol=1e-12)))
        )
        phi, speed, energy, squared, last = follow(0.0, factor)

    a = np.exp(log_a)
    _, slope, bend = _derivatives(potential, phi)
    slope[last + 1 :], bend[last + 1 :] = 0.0, 0.0
    expansion = HUBBLE_100 * a * np.sqrt(squared)
    unit = 3.0 * HUBBLE_100**2 * a**2 * factor
    grid = float(log_a[1] - log_a[0])
    if np.max(np.sqrt(np.maximum(unit * bend, 0.0)) / expansion) * grid > 0.5:
        raise ValueError(_TOO_FAST)
    motion_of_field = FieldMotion(
        log_a, phi, expansion * speed, energy, squared * speed**2 / 6.0, unit * slope, unit * bend, expansion, constant, factor
    )  # fmt: skip
    return replace(universe, dark_energy=motion_of_field, scalar_field=True, reionization_redshift=None)
