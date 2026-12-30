"""What distances say about dark energy, without a form for its density.

Acoustic oscillations measure D_M / r_d and D_H / r_d, supernovae ratios of D_M, and the microwave background the angle
theta_* = r_s / D_M(z_*) together with the densities of baryons and dark matter. All of them are functions of the numbers
that an ``ExpansionSet`` consists of. ``DistanceFit`` joins the two: the smallest chi-square over *every* history of the
set, with a lower bound that proves it, and the range that a property of the history can take while chi-square stays
below a limit. The class of models is the assumption; within it there is no parametrization, no smoothness and no prior.

For given densities of baryons and matter the problem is convex, up to the slight bend of three functions: D_V, the
logarithm in the magnitudes, and the inverse in theta_*. ``DistanceFit.straightened`` replaces them by their tangents at
a history, which makes chi-square an exact quadratic function; its lower bound is then a proof without exceptions, and
the difference between the two minima measures the bend. The two densities are varied outside.

Two options cut the chain at other places. ``calibrated_supernova_nodes`` keeps the distances in megaparsec that a ladder
of nearby galaxies gives, instead of ratios only. ``EarlyNumbers`` replaces the compressed microwave background and the
standard calculation of the sound horizon by four given numbers, so that any theory of the early universe can be joined
to every late history.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from kozmos._sources import source
from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.distance_likelihood import BaoData, SupernovaData
from kozmos.cosmology.early_universe import (
    NEUTRINO_MASSES,
    decoupling_redshift,
    drag_redshift,
    neutrino_density_h2,
    photon_density_h2,
    sound_horizon_mpc,
)
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.limits.convex_minimum import CertifiedMinimum, EmptyRegionError, Rows, minimize_convex, point_inside
from kozmos.limits.expansion_set import ExpansionSet

Array = NDArray[np.float64]
_MAG = 5.0 / np.log(10.0)


def _reference_expansion(z: Array) -> Array:
    return np.sqrt(0.31 * (1.0 + z) ** 3 + 0.69)


@dataclass(frozen=True)
class SupernovaNodes:
    """A supernova sample reduced to magnitude differences from a reference history at a few redshifts.

    Attributes
    ----------
    redshift : ndarray (K,)
    reference : ndarray (K,)
        Comoving distance of the reference history (flat, matter density 0.31) in units of c / H0; in Mpc if ``absolute``.
    difference_mag : ndarray (K,)
        Best values of the magnitude minus that of the reference [mag], up to a common constant unless ``absolute``.
    precision : ndarray (K, K)
        Inverse covariance of the differences [mag^-2]; zero for a common shift unless ``absolute``.
    chi2_rest : float
        Chi-square that no function of redshift with these nodes can remove.
    count : int
        Number of supernovae.
    absolute : bool
        Whether the luminosity of the supernovae is calibrated, so that the magnitudes give distances in Mpc.
    """

    redshift: Array
    reference: Array
    difference_mag: Array
    precision: Array
    chi2_rest: float
    count: int
    absolute: bool = False

    def with_unknown_luminosity(self) -> SupernovaNodes:
        """The same calibrated supernovae if all known distances may be wrong by one common factor.

        Only ratios of distances are left, as in ``supernova_nodes``. The calibrating supernovae still count, because they
        share errors with the others. A fit with ``self`` and one with the result therefore differ by one measured
        number, the luminosity, and by nothing else.
        """
        if not self.absolute:
            return self
        sums = self.precision.sum(axis=0)
        precision = self.precision - np.outer(sums, sums) / sums.sum()
        return SupernovaNodes(
            self.redshift,
            self.reference / _REFERENCE_MPC,
            self.difference_mag,
            0.5 * (precision + precision.T),
            self.chi2_rest,
            self.count,
        )


def _node_design(z: Array, nodes: int) -> tuple[Array, Array]:
    """Nodes in redshift and the matrix of linear interpolation in ln z from them to the supernovae."""
    if len(z) < 2 * nodes:
        node_z, position = np.unique(z, return_inverse=True)
        design = np.zeros((len(z), node_z.size))
        design[np.arange(len(z)), position] = 1.0
        return node_z, design
    x = np.log(z)
    grid = 0.5 * (np.quantile(x, np.linspace(0.0, 1.0, nodes)) + np.linspace(x.min(), x.max(), nodes))
    grid[0], grid[-1] = x.min(), x.max()
    j = np.clip(np.searchsorted(grid, x) - 1, 0, nodes - 2)
    share = (x - grid[j]) / (grid[j + 1] - grid[j])
    design = np.zeros((len(z), nodes))
    design[np.arange(len(z)), j] = 1.0 - share
    design[np.arange(len(z)), j + 1] = share
    return np.exp(grid), design


@source(
    "DESI2025DR2",
    where="Section IV.C: supernova magnitudes with their full covariance and a free absolute magnitude "
    "(arXiv:2503.14738 page 18)",
    status="read",
    note="the reduction to nodes is linear regression: the difference from a smooth reference is taken as piecewise "
    "linear in ln z",
)
def supernova_nodes(data: SupernovaData, nodes: int = 30) -> SupernovaNodes:
    """Reduce a supernova sample to its magnitudes at a few redshifts, with the full covariance.

    m_i = m_ref(z_i) + sum_k A_ik d_k + constant,  chi2(d) = chi2_rest + (d - d_best)^T P (d - d_best).

    Parameters
    ----------
    data : SupernovaData
    nodes : int
        Number of nodes. A sample with fewer supernovae than twice this number keeps its own redshifts, without loss.

    Returns
    -------
    SupernovaNodes

    References
    ----------
    [DESI2025DR2] Section IV.C.

    Validity
    --------
    Between the nodes the distance may deviate from the reference only smoothly; the project ``cosmic_limits`` compares
    30 nodes with one node for each supernova.

    Verification
    ------------
    tests/unit/test_distance_limits.py: against ``supernova_fit`` for several histories.
    """
    z, whitening = data.z, data.whitening
    node_z, design = _node_design(z, nodes)
    reference = 5.0 * np.log10(
        np.asarray(comoving_distance_hubble_units(z, _reference_expansion)) * (1.0 + data.z_heliocentric)
    )
    shift = whitening.sum(axis=1)
    shift = shift / np.linalg.norm(shift)
    white = whitening @ design
    white = white - np.outer(shift, shift @ white)
    y = whitening @ (data.magnitude - reference)
    y = y - shift * (shift @ y)
    best = np.linalg.lstsq(white, y, rcond=1e-12)[0]
    rest = y - white @ best
    return SupernovaNodes(
        node_z,
        np.asarray(comoving_distance_hubble_units(node_z, _reference_expansion)),
        best,
        white.T @ white,
        float(rest @ rest),
        len(z),
    )


_REFERENCE_MPC = 4000.0  # length that stands for c / H0 in the reference history of calibrated supernovae


@source(
    "Riess2022",
    where="Eq. (3): m_B = mu + M_B for supernovae in galaxies with Cepheids, simultaneously with those in the Hubble flow "
    "and their common covariance (arXiv:2112.04510 page 10)",
    status="read",
    note="here the Hubble flow is not a formula in z but every history at the nodes",
)
def calibrated_supernova_nodes(
    z: ArrayLike,
    magnitude: ArrayLike,
    covariance: ArrayLike,
    known_modulus_mag: ArrayLike,
    *,
    z_heliocentric: ArrayLike | None = None,
    nodes: int = 30,
) -> SupernovaNodes:
    """Reduce supernovae to distances at a few redshifts, calibrated by those whose galaxies have a known distance.

    m_i = mu_i + M in a galaxy with a known distance modulus, m_i = m_ref(z_i) + sum_k A_ik d_k + M elsewhere, with one
    absolute magnitude M that is eliminated.

    Parameters
    ----------
    z : ndarray (N,)
        Redshifts; not used for the calibrators.
    magnitude : ndarray (N,)
        Standardized apparent magnitudes.
    covariance : ndarray (N, N)
        Covariance of the magnitudes; for the calibrators it contains the errors of the known distances too.
    known_modulus_mag : ndarray (N,)
        Distance moduli of the calibrators, nan for all others.
    z_heliocentric : ndarray (N,), optional
        Default ``z``.
    nodes : int
        As in ``supernova_nodes``.

    Returns
    -------
    SupernovaNodes
        With ``absolute`` set. Its method ``with_unknown_luminosity`` gives the same supernovae for a fit without the
        known distances.

    References
    ----------
    [Riess2022] Eq. (3).

    Validity
    --------
    One luminosity for nearby and distant supernovae, and distances that obey the reciprocity relation.

    Verification
    ------------
    tests/unit/test_early_numbers.py: a sample whose luminosity and distances are known; a shift of all known distances
    shifts all magnitudes at the nodes; without the known distances chi-square is the smallest one over all common shifts.
    """
    z, m = np.asarray(z, dtype=float), np.asarray(magnitude, dtype=float)
    mu = np.asarray(known_modulus_mag, dtype=float)
    helio = z if z_heliocentric is None else np.asarray(z_heliocentric, dtype=float)
    near = np.isfinite(mu)
    if not near.any() or near.all():
        raise ValueError("the sample needs supernovae with a known distance and others without")
    node_z, part = _node_design(z[~near], nodes)
    design = np.zeros((z.size, node_z.size + 1))
    design[~near, :-1] = part
    design[:, -1] = 1.0
    reference = np.where(near, mu, 0.0)
    distance = np.asarray(comoving_distance_hubble_units(z[~near], _reference_expansion)) * _REFERENCE_MPC
    reference[~near] = 5.0 * np.log10(distance * (1.0 + helio[~near])) + 25.0
    root = np.linalg.cholesky(np.asarray(covariance, dtype=float))
    white = np.linalg.solve(root, np.column_stack([design, m - reference]))
    best = np.linalg.lstsq(white[:, :-1], white[:, -1], rcond=1e-13)[0]
    rest = white[:, -1] - white[:, :-1] @ best
    normal = white[:, :-1].T @ white[:, :-1]
    # elimination of the absolute magnitude (Schur complement)
    precision = normal[:-1, :-1] - np.outer(normal[:-1, -1], normal[-1, :-1]) / normal[-1, -1]
    return SupernovaNodes(
        node_z,
        np.asarray(comoving_distance_hubble_units(node_z, _reference_expansion)) * _REFERENCE_MPC,
        best[:-1],
        0.5 * (precision + precision.T),
        float(rest @ rest),
        z.size,
        absolute=True,
    )


@dataclass(frozen=True)
class EarlyNumbers:
    """All that the distances of the late universe need to know about the early one.

    Attributes
    ----------
    sound_horizon_mpc : float
        r_d, the comoving distance that sound travelled until the baryons were released.
    omega_bc : float
        Baryons and cold dark matter, Omega h^2.
    distance_mpc : float or None
        Comoving distance to ``redshift``, which the angle of the acoustic peaks fixes; None leaves it free.
    redshift : float
        A redshift after the last scattering of the microwave background and before all other data.
    tolerance : float
        Relative error of the distance (one standard deviation).
    """

    sound_horizon_mpc: float
    omega_bc: float
    distance_mpc: float | None = None
    redshift: float = 1090.0
    tolerance: float = 2e-4


class DistanceData(NamedTuple):
    """The numbers that are compared with a history, without their errors.

    ``bao``: D / r_d; ``supernovae``: magnitude differences at the nodes [mag]; ``cmb``: theta_*, omega_b, omega_bc, or the
    ratio 1 of two distances with ``EarlyNumbers``.
    """

    bao: Array
    supernovae: Array
    cmb: Array


@dataclass(frozen=True)
class HistoryFit:
    """The best history of a class for given data.

    Attributes
    ----------
    chi2 : float
        Chi-square without the part ``chi2_rest`` of the supernovae.
    lower_bound : float
        For the same baryon and matter densities no history of the class is below this value (see ``certify`` for the
        terms that are not exactly convex).
    point : ndarray
        The history as a point of ``region``.
    region : ExpansionSet
    densities : ndarray
        omega_b and omega_bc; empty if the data contain no microwave background.
    standardized : ndarray
        The same, as distances from the mean of the prior in standard deviations.
    sound_horizon_mpc : float
        r_d; nan if it was not used.
    value : float
        Value of the function whose limit was asked for, or nan.
    """

    chi2: float
    lower_bound: float
    point: Array
    region: ExpansionSet
    densities: Array
    standardized: Array
    sound_horizon_mpc: float
    value: float = float("nan")


class _Setting(NamedTuple):
    """Everything that depends on the baryon and matter densities."""

    region: ExpansionSet
    unit: float  # converts densities omega = Omega h^2 to 1 / D^2 with D in units of r_d
    sound_horizon: float
    horizon_ratio: float  # r_s(z_*) / r_d
    angle: float  # expected theta_*, given the two densities
    chi2: float  # of the densities


Quantity = Callable[["_Setting", Array], tuple[float, Array]]
"""A property of a history: ``quantity(setting, point) -> (value, gradient)``."""
RowsOf = Callable[["_Setting"], Rows]
"""Additional linear conditions on the point: ``rows(setting) -> (A, b)`` for A x >= b."""


@lru_cache(maxsize=32)
def _radiation(masses_ev: tuple[float, ...]) -> tuple[Callable[[Array], Array], float]:
    """Photons and neutrinos as a function of redshift, and the matter that the massive neutrinos make up today."""
    grid = np.concatenate([np.linspace(0.0, 4.0, 401), np.expm1(np.linspace(np.log(5.0), np.log(1500.0), 400))[1:]])
    neutrinos = CubicSpline(np.log1p(grid), np.log([float(neutrino_density_h2(z, masses_ev)) for z in grid]))
    photons = float(photon_density_h2())
    massless = sum(m == 0.0 for m in masses_ev) / 3.0 * float(neutrino_density_h2(0.0, (0.0, 0.0, 0.0)))
    matter = float(neutrino_density_h2(0.0, masses_ev)) - massless
    return (lambda z: photons * (1.0 + z) ** 4 + np.exp(neutrinos(np.log1p(z)))), matter


_BARYONS, _MATTER, _ORDER = (0.0190, 0.0260), (0.105, 0.180), 11


@lru_cache(maxsize=32)
def _horizon_table(masses_ev: tuple[float, ...]) -> Array:
    """Chebyshev coefficients of ln r_d, ln r_s(z_*) and ln z_* as functions of omega_b and omega_bc."""
    x = np.cos(np.pi * (np.arange(_ORDER + 1) + 0.5) / (_ORDER + 1))
    grid = np.array([(a, b) for a in x for b in x])
    neutrinos = _radiation(masses_ev)[1]
    table = []
    for a, b in grid:
        omega_b = 0.5 * (sum(_BARYONS) + a * (_BARYONS[1] - _BARYONS[0]))
        omega_bc = 0.5 * (sum(_MATTER) + b * (_MATTER[1] - _MATTER[0]))
        z_drag = float(drag_redshift(omega_b, omega_bc + neutrinos))
        z_star = float(decoupling_redshift(omega_b, omega_bc + neutrinos))
        horizons = [float(sound_horizon_mpc(z, omega_b, omega_bc)) for z in (z_drag, z_star)]
        table.append(np.log([*horizons, z_star]))
    design = np.polynomial.chebyshev.chebvander2d(grid[:, 0], grid[:, 1], [_ORDER, _ORDER])
    return np.linalg.solve(design, np.array(table)).T.reshape(3, _ORDER + 1, _ORDER + 1)


def _horizons(omega_b: float, omega_bc: float, masses_ev: tuple[float, ...]) -> tuple[float, float, float]:
    """r_d [Mpc], r_s(z_*) [Mpc] and z_*."""
    a = (2.0 * omega_b - sum(_BARYONS)) / (_BARYONS[1] - _BARYONS[0])
    b = (2.0 * omega_bc - sum(_MATTER)) / (_MATTER[1] - _MATTER[0])
    if abs(a) > 1.0 or abs(b) > 1.0:
        raise EmptyRegionError("the baryon or matter density left the tabulated range")
    order = np.arange(_ORDER + 1)
    left, right = np.cos(order * np.arccos(a)), np.cos(order * np.arccos(b))
    r_d, r_star, z_star = np.exp((_horizon_table(masses_ev) @ right) @ left)
    return float(r_d), float(r_star), float(z_star)


class DistanceFit:
    """Distances measured by acoustic oscillations, supernovae and the microwave background, and a class of histories.

    Parameters
    ----------
    bao : BaoData, optional
    supernovae : SupernovaNodes, optional
    cmb : (ndarray, ndarray) or None
        Mean and covariance of theta_*, omega_b and omega_bc. With None the sound horizon and the matter density are
        unknown; all distances are then in units of r_d, and ``matter`` is used.
    lowest_w, highest_w : float
        Smallest and largest pressure over density of the dark energy; None for no upper limit.
    matter : float
        Only without ``cmb``: (H0 r_d / c)^2 Omega_m. With 0 the whole content of the universe is treated as one fluid.
    positive : bool
        Whether the density of the dark energy must not be negative.
    mean_w : sequence of (z1, z2, w)
        Additional conditions on the mean equation of state between two redshifts.
    extra_redshift : sequence of float
        Additional nodes, for properties at these redshifts.
    curvature_h2 : float
        Omega_k h^2, positive for an open universe.
    masses_ev : tuple of float
        Rest energies of the three neutrinos [eV].
    averaged : sequence of (i, z1, z2)
        Measurements of D_H / r_d (by their index in ``bao``) that see the mean of 1 / H between two redshifts instead of
        its value at one; relative to a reference history, so that a smooth history gives the same number either way.
    early : EarlyNumbers, optional
        In place of ``cmb``: the sound horizon, the matter and the distance to last scattering as given numbers.
    tangent : (ndarray, ndarray, float), optional
        Hubble distances and comoving distances at the nodes, and the distance to last scattering, of a history at which
        D_V, the magnitudes and theta_* are replaced by their tangents. See ``straightened``.
    """

    def __init__(
        self,
        *,
        bao: BaoData | None = None,
        supernovae: SupernovaNodes | None = None,
        cmb: tuple[ArrayLike, ArrayLike] | None = None,
        lowest_w: float = -1.0,
        highest_w: float | None = 1.0,
        matter: float = 0.0,
        positive: bool = True,
        mean_w: Sequence[tuple[float, float, float]] = (),
        extra_redshift: Sequence[float] = (),
        curvature_h2: float = 0.0,
        masses_ev: tuple[float, ...] = NEUTRINO_MASSES,
        averaged: Sequence[tuple[int, float, float]] = (),
        early: EarlyNumbers | None = None,
        tangent: tuple[Array, Array, float] | None = None,
    ) -> None:
        if bao is None and supernovae is None:
            raise ValueError("give acoustic oscillations, supernovae or both")
        if bao is None and cmb is None and matter != 0.0:
            raise ValueError("a matter density in units of the sound horizon needs acoustic oscillations")
        if early is not None and (cmb is not None or matter != 0.0):
            raise ValueError("early numbers replace the microwave background and the matter density")
        if supernovae is not None and supernovae.absolute and cmb is None and early is None:
            raise ValueError("distances in Mpc need a sound horizon in Mpc: give cmb or early")
        self.options = {
            "bao": bao, "supernovae": supernovae, "cmb": cmb, "lowest_w": lowest_w, "highest_w": highest_w, "matter": matter,
            "positive": positive, "mean_w": tuple(mean_w), "extra_redshift": tuple(extra_redshift),
            "curvature_h2": curvature_h2, "masses_ev": tuple(masses_ev), "averaged": tuple(averaged), "early": early,
            "tangent": tangent,
        }  # fmt: skip
        if curvature_h2 != 0.0 and (averaged or tangent is not None):
            raise ValueError("averaged measurements and tangents are available for a flat universe only")
        self.tangent = tangent
        self.bao, self.supernovae, self.positive = bao, supernovae, positive
        self.lowest_w, self.highest_w = lowest_w, highest_w
        self.matter, self.curvature_h2, self.masses_ev = float(matter), float(curvature_h2), tuple(masses_ev)
        parts = [np.zeros(1), np.asarray(extra_redshift, dtype=float), *(np.array(m[:2]) for m in mean_w)]
        parts += [np.array(m[1:]) for m in averaged]
        if bao is not None:
            parts.append(bao.z)
        if supernovae is not None:
            parts.append(supernovae.redshift)
        self.redshift = np.unique(np.round(np.concatenate(parts), 9))
        self.n = self.redshift.size - 1
        self.mean_w = tuple((self.node(a), self.node(b), float(w)) for a, b, w in mean_w)
        if bao is not None:
            self._bao_at = np.array([self.node(z) for z in bao.z])
            self._bao_precision = np.linalg.inv(bao.covariance)
            kind = np.array(bao.quantity)
            self._by_r = np.where(kind == "DM", 1.0, np.where(kind == "DH", 0.0, 2.0 / 3.0))
            self._by_d = np.where(kind == "DM", 0.0, np.where(kind == "DH", 1.0, 1.0 / 3.0))
            self._volume = np.flatnonzero(kind == "DV")
            at = self._bao_at
            self._spread = np.zeros((self.n + 1, len(bao)))
            self._spread[at, np.arange(len(bao))] = 1.0
            self._means = np.zeros((self.n + 1, len(bao)))
            for k, low, high in averaged:
                if kind[k] != "DH":
                    raise ValueError("only measurements of D_H can be averages over a range of redshift")
                path = np.asarray(comoving_distance_hubble_units(np.array([low, high]), _reference_expansion))
                factor = 1.0 / float(_reference_expansion(bao.z[k])) / float(path[1] - path[0])
                self._means[self.node(high), k], self._means[self.node(low), k] = factor, -factor
            self._averaged = np.array([k for k, _, _ in averaged], dtype=int)
        if supernovae is not None:
            self._sn_at = np.array([self.node(z) for z in supernovae.redshift])
        self.cmb = None
        self.early = early
        self._last = cmb is not None or (early is not None and early.distance_mpc is not None)
        if early is not None:
            if not early.sound_horizon_mpc > 0.0 or not early.omega_bc > 0.0 or not early.tolerance > 0.0:
                raise ValueError("the sound horizon, the matter density and the tolerance must be positive")
            self._angle_variance = early.tolerance**2
        if cmb is not None:
            mean, covariance = np.asarray(cmb[0], dtype=float), np.asarray(cmb[1], dtype=float)
            if mean.shape != (3,) or covariance.shape != (3, 3):
                raise ValueError("the microwave background needs three means and a 3 x 3 covariance")
            self.cmb = (mean, covariance)
            self._lower = np.linalg.cholesky(covariance[1:, 1:])
            self._regression = covariance[0, 1:] @ np.linalg.inv(covariance[1:, 1:])
            self._angle_variance = float(covariance[0, 0] - self._regression @ covariance[1:, 0])
        self.data = DistanceData(
            bao.ratio if bao is not None else np.zeros(0),
            supernovae.difference_mag if supernovae is not None else np.zeros(0),
            self.cmb[0] if self.cmb is not None else np.ones(1) if self._last else np.zeros(0),
        )

    def node(self, z: float) -> int:
        """Index of a redshift among the nodes."""
        i = int(np.argmin(np.abs(self.redshift - z)))
        if abs(self.redshift[i] - z) > 2e-9:
            raise ValueError(f"redshift {z} is not a node; name it in extra_redshift")
        return i

    def changed(self, **options) -> DistanceFit:
        """The same data and class with some options replaced."""
        return DistanceFit(**{**self.options, **options})

    def with_data(self, data: DistanceData) -> DistanceFit:
        """The same errors and class with other measured values."""
        options: dict = {}
        if self.bao is not None:
            options["bao"] = replace(self.bao, ratio=np.asarray(data.bao, dtype=float))
        if self.supernovae is not None:
            options["supernovae"] = replace(self.supernovae, difference_mag=np.asarray(data.supernovae, dtype=float))
        if self.cmb is not None:
            options["cmb"] = (np.asarray(data.cmb, dtype=float), self.cmb[1])
        return self.changed(**options)

    def noise(self, rng: np.random.Generator) -> DistanceData:
        """Draw one set of measurement errors."""
        bao = sn = cmb = np.zeros(0)
        if self.bao is not None:
            bao = np.linalg.cholesky(self.bao.covariance) @ rng.standard_normal(len(self.bao))
        if self.supernovae is not None:
            value, vector = np.linalg.eigh(self.supernovae.precision)
            good = value > 1e-10 * value[-1]
            sn = vector[:, good] @ (value[good] ** -0.5 * rng.standard_normal(int(good.sum())))
        if self.cmb is not None:
            cmb = np.linalg.cholesky(self.cmb[1]) @ rng.standard_normal(3)
        elif self._last:
            cmb = np.zeros(1)  # a given number, not a measurement
        return DistanceData(bao, sn, cmb)

    # ---- histories -------------------------------------------------------------------------------------------------

    def setting(self, standardized: ArrayLike = ()) -> _Setting:
        """The class of histories for given densities of baryons and matter."""
        z = self.redshift
        if self.early is not None:
            return self._given(self.early)
        if self.cmb is None:
            known = None if self.matter == 0.0 else (lambda t: self.matter * (1.0 + t) ** 3)
            region = ExpansionSet(
                z,
                known,
                self.lowest_w,
                self.highest_w,
                positive=self.positive,
                mean_w=self.mean_w,
                longest_hubble_distance=200.0,
            )
            return _Setting(region, 1.0, float("nan"), float("nan"), float("nan"), 0.0)
        y = np.asarray(standardized, dtype=float)
        radiation, _ = _radiation(self.masses_ev)
        omega_b, omega_bc = (float(v) for v in self.cmb[0][1:] + self._lower @ y)
        r_d, r_star, z_star = _horizons(omega_b, omega_bc, self.masses_ev)
        unit = (100.0 * r_d / SPEED_OF_LIGHT_KM_S) ** 2
        curvature = self.curvature_h2

        def known_density(t: Array) -> Array:
            return unit * (omega_bc * (1.0 + t) ** 3 + radiation(t) + curvature * (1.0 + t) ** 2)

        region = ExpansionSet(
            z,
            known_density,
            self.lowest_w,
            self.highest_w,
            last_redshift=z_star,
            positive=self.positive,
            mean_w=self.mean_w,
            longest_hubble_distance=None if self.positive else 200.0,
        )
        angle = float(self.cmb[0][0] + self._regression @ (self._lower @ y))
        return _Setting(region, unit, r_d, r_star / r_d, angle, float(y @ y))

    def _given(self, early: EarlyNumbers) -> _Setting:
        """The class of histories after an early universe that is given by its numbers."""
        radiation, _ = _radiation(self.masses_ev)
        unit = (100.0 * early.sound_horizon_mpc / SPEED_OF_LIGHT_KM_S) ** 2

        def known_density(t: Array) -> Array:
            return unit * (early.omega_bc * (1.0 + t) ** 3 + radiation(t) + self.curvature_h2 * (1.0 + t) ** 2)

        region = ExpansionSet(
            self.redshift,
            known_density,
            self.lowest_w,
            self.highest_w,
            last_redshift=early.redshift if self._last else None,
            positive=self.positive,
            mean_w=self.mean_w,
            longest_hubble_distance=None if self._last and self.positive else 200.0,
        )
        ratio = early.distance_mpc / early.sound_horizon_mpc if early.distance_mpc is not None else float("nan")
        return _Setting(region, unit, early.sound_horizon_mpc, ratio, 1.0, 0.0)

    def point_of(self, setting: _Setting, dark_density: Callable[[Array], Array]) -> Array:
        """The numbers of a history given by the density of its dark energy, X(z) in units of (100 km/s/Mpc)^2."""
        region = setting.region
        z = region.redshift

        def distance(t: Array) -> Array:
            return (np.asarray(region.known_density(t)) + setting.unit * np.asarray(dark_density(t))) ** -0.5

        x, w = np.polynomial.legendre.leggauss(8)
        t = z[:-1, None] + np.diff(z)[:, None] * 0.5 * (x + 1.0)
        segments = np.sum(np.diff(z)[:, None] * 0.5 * w * distance(t), axis=1)
        out = np.concatenate([distance(z), segments])
        if region.last_redshift is not None:
            edges = np.linspace(np.log1p(z[-1]), np.log1p(region.last_redshift), 41)
            s = edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (x + 1.0)
            tail = float(np.sum(np.diff(edges)[:, None] * 0.5 * w * distance(np.expm1(s)) * np.exp(s)))
            out = np.append(out, float(np.sum(segments)) + tail)
        return out

    def _bent(self, distance: Array, curvature: float) -> tuple[Array, Array, Array]:
        """Transverse distance in a curved universe and its derivatives with respect to the comoving distance."""
        if curvature == 0.0:
            return distance, np.ones_like(distance), np.zeros_like(distance)
        q = np.sqrt(abs(curvature))
        if curvature < 0.0:  # closed
            return np.sin(q * distance) / q, np.cos(q * distance), -q * np.sin(q * distance)
        return np.sinh(q * distance) / q, np.cosh(q * distance), q * np.sinh(q * distance)

    def _bao_model(self, d: Array, r: Array, derivatives: bool) -> tuple[Array, Array, Array]:
        """D / r_d of every measurement, and its derivatives with respect to 1 / H and the distances at the nodes."""
        assert self.bao is not None
        at, k = self._bao_at, self._volume
        dm, dh = r[at], d[at]
        out = np.where(self._by_r == 1.0, dm, dh)
        by_r, by_d = np.where(self._by_r == 1.0, 1.0, 0.0), np.where(self._by_d == 1.0, 1.0, 0.0)
        if self.tangent is None:
            out[k] = np.cbrt(self.bao.z[k] * dm[k] ** 2 * dh[k])
            by_r[k], by_d[k] = 2.0 / 3.0 * out[k] / dm[k], out[k] / dh[k] / 3.0
        else:
            dm0, dh0 = self.tangent[1][at[k]], self.tangent[0][at[k]]
            volume = np.cbrt(self.bao.z[k] * dm0**2 * dh0)
            by_r[k], by_d[k] = 2.0 / 3.0 * volume / dm0, volume / dh0 / 3.0
            out[k] = by_r[k] * dm[k] + by_d[k] * dh[k]
        if self._averaged.size:
            out[self._averaged] = (r @ self._means)[self._averaged]
        if not derivatives:
            return out, out, out
        to_r, to_d = self._spread * by_r, self._spread * by_d
        if self._averaged.size:
            to_r[:, self._averaged], to_d[:, self._averaged] = self._means[:, self._averaged], 0.0
        return out, to_d, to_r

    def _magnitudes(self, r: Array, sound_horizon: float = 1.0) -> tuple[Array, Array, Array]:
        """Magnitude differences at the supernova nodes and two derivatives with respect to the distance."""
        assert self.supernovae is not None
        here = r[self._sn_at]
        reference = self.supernovae.reference / (sound_horizon if self.supernovae.absolute else 1.0)
        if self.tangent is None:
            return _MAG * np.log(here / reference), _MAG / here, -_MAG / here**2
        there = self.tangent[1][self._sn_at]
        value = _MAG * (np.log(there / reference) + here / there - 1.0)
        return value, _MAG / there, np.zeros_like(here)

    def _angle(self, ratio: float, far: float) -> tuple[float, float, float]:
        """theta_* = r_s / D_M(z_*) and two derivatives with respect to the distance."""
        if self.tangent is None:
            return ratio / far, -ratio / far**2, 2.0 * ratio / far**3
        there = self.tangent[2]
        return ratio / there * (2.0 - far / there), -ratio / there**2, 0.0

    def straightened(self, best: HistoryFit) -> DistanceFit:
        """The same fit with D_V, the magnitudes and theta_* replaced by their tangents at a history.

        Chi-square is then a quadratic function of the point, and the lower bound of ``best()`` holds without exceptions
        for given densities.
        """
        region = best.region
        far = float(best.point[-1]) if region.last_redshift is not None else float("nan")
        anchor = (region.hubble_distances(best.point), region.comoving_distances(best.point), far)
        return self.changed(tangent=anchor)

    def predicted(self, setting: _Setting, point: Array, standardized: ArrayLike = ()) -> DistanceData:
        """The data that a history would give without errors."""
        region = setting.region
        d = region.hubble_distances(point)
        curvature = self.curvature_h2 * setting.unit
        r, _, _ = self._bent(region.comoving_distances(point), curvature)
        bao = sn = cmb = np.zeros(0)
        if self.bao is not None:
            bao = self._bao_model(d, r, False)[0]
        if self.supernovae is not None:
            sn = self._magnitudes(r, setting.sound_horizon)[0]
        if self.early is not None and self._last:
            last, _, _ = self._bent(np.array([point[-1]]), curvature)
            cmb = np.array([self._angle(setting.horizon_ratio, float(last[0]))[0]])
        if self.cmb is not None:
            densities = self.cmb[0][1:] + self._lower @ np.asarray(standardized, dtype=float)
            last, _, _ = self._bent(np.array([point[-1]]), curvature)
            cmb = np.array([self._angle(setting.horizon_ratio, float(last[0]))[0], *densities])
        return DistanceData(bao, sn, cmb)

    def objective(self, setting: _Setting) -> Callable[[Array, bool], tuple[float, Array, Array]]:
        """Chi-square as a function of the point, for given densities."""
        n, size = self.n, setting.region.size
        curvature = self.curvature_h2 * setting.unit
        triangle = np.zeros((0, 0))

        def evaluate(x: Array, derivatives: bool) -> tuple[float, Array, Array]:
            d = x[: n + 1]
            path = np.concatenate([[0.0], np.cumsum(x[n + 1 : 2 * n + 1])])
            r, r1, r2 = self._bent(path, curvature)
            value = setting.chi2
            gd, gr = np.zeros(n + 1), np.zeros(n + 1)  # derivatives with respect to D_i and the distances r(z_i)
            hdd, hdr, hrr = (np.zeros((n + 1, n + 1)) for _ in range(3)) if derivatives else (triangle,) * 3
            if self.bao is not None:
                predicted, to_d, to_r = self._bao_model(d, r, derivatives)
                rest = predicted - self.data.bao
                pull = self._bao_precision @ rest
                value += float(rest @ pull)
                if derivatives:
                    gr += 2.0 * to_r @ pull
                    gd += 2.0 * to_d @ pull
                    weighted = 2.0 * self._bao_precision @ to_r.T
                    hrr += to_r @ weighted
                    hdr += to_d @ weighted
                    hdd += 2.0 * to_d @ self._bao_precision @ to_d.T
                    for k in self._volume if self.tangent is None else ():
                        i = self._bao_at[k]
                        w = 4.0 / 9.0 * pull[k] * predicted[k]
                        hrr[i, i] -= w / r[i] ** 2
                        hdd[i, i] -= w / d[i] ** 2
                        hdr[i, i] += w / r[i] / d[i]
            if self.supernovae is not None:
                at = self._sn_at
                magnitude, slope, bend = self._magnitudes(r, setting.sound_horizon)
                rest = magnitude - self.data.supernovae
                pull = self.supernovae.precision @ rest
                value += float(rest @ pull)
                if derivatives:
                    gr[at] += 2.0 * pull * slope
                    hrr[np.ix_(at, at)] += 2.0 * slope[:, None] * self.supernovae.precision * slope
                    hrr[at, at] += 2.0 * pull * bend
            last = (0.0, 0.0)
            if self._last:
                far, far1, far2 = (float(v[0]) for v in self._bent(np.array([x[-1]]), curvature))
                angle, by_far, bend = self._angle(setting.horizon_ratio, far)
                off = angle - setting.angle
                value += off * off / self._angle_variance
                first = 2.0 * off * by_far / self._angle_variance
                second = 2.0 * (by_far**2 + off * bend) / self._angle_variance
                last = (first * far1, second * far1**2 + first * far2)
            if not derivatives:
                return value, gd, triangle
            if curvature != 0.0:
                hrr = hrr * r1[:, None] * r1
                hrr[np.arange(n + 1), np.arange(n + 1)] += gr * r2
                hdr = hdr * r1
                gr = gr * r1
            gradient = np.zeros(size)
            gradient[: n + 1] = gd
            gradient[n + 1 : 2 * n + 1] = np.cumsum(gr[:0:-1])[::-1]
            hessian = np.zeros((size, size))
            hessian[: n + 1, : n + 1] = hdd
            tail = np.cumsum(hdr[:, :0:-1], axis=1)[:, ::-1]
            hessian[: n + 1, n + 1 : 2 * n + 1] = tail
            hessian[n + 1 : 2 * n + 1, : n + 1] = tail.T
            block = np.cumsum(hrr[1:, :0:-1], axis=1)[:, ::-1]
            hessian[n + 1 : 2 * n + 1, n + 1 : 2 * n + 1] = np.cumsum(block[::-1], axis=0)[::-1]
            if self._last:
                gradient[-1] += last[0]
                hessian[-1, -1] += last[1]
            return value, gradient, hessian

        return evaluate

    # ---- best histories --------------------------------------------------------------------------------------------

    def _start(self, setting: _Setting, extra: Rows | None) -> Array:
        region = setting.region
        slope = max([-1.0, *(w + 0.02 for _, _, w in self.mean_w)])
        dark = 0.7 / 30.0**2 if self.cmb is None and self.early is None else 0.33 * setting.unit
        start = region.inside(dark, slope)
        if extra is not None and np.min(extra[0] @ start - extra[1]) <= 0.0:
            start = point_inside(region, start, extra)
        return start

    def _derivative(self, y: Array, lagrangian: Callable[[_Setting], float]) -> Array:
        """Derivative of a minimum with respect to the densities: that of the Lagrangian at a fixed point."""
        out = np.empty(2)
        for i in range(2):
            shift = 1e-3 * np.eye(2)[i]
            out[i] = (lagrangian(self.setting(y + shift)) - lagrangian(self.setting(y - shift))) / 2e-3
        return out

    @staticmethod
    def _held(setting: _Setting, x: Array, rows: RowsOf | None) -> Array:
        """All conditions apart from the limit of chi-square."""
        held = setting.region.values(x)
        if held is None:
            raise EmptyRegionError("the derivative with respect to the densities is not defined here")
        if rows is not None:
            matrix, limit = rows(setting)
            held = np.concatenate([held, matrix @ x - limit])
        return held

    def _result(self, y: Array, setting: _Setting, found: CertifiedMinimum, chi2: float, **more: float) -> HistoryFit:
        densities = np.zeros(0) if self.cmb is None else self.cmb[0][1:] + self._lower @ y
        bound = more.get("lower_bound", found.lower_bound)
        value = more.get("value", float("nan"))
        return HistoryFit(chi2, bound, found.point, setting.region, densities, y, setting.sound_horizon, value)

    def best(
        self,
        *,
        rows: RowsOf | None = None,
        start: ArrayLike = (0.3, -0.8),
        gap: float = 1e-6,
        tolerance: float = 1e-3,
    ) -> HistoryFit:
        """The history of the class with the smallest chi-square.

        Parameters
        ----------
        rows : callable, optional
            ``rows(setting) -> (A, b)``, additional linear conditions A x >= b on the point.
        start : (float, float)
            First guess of the standardized densities.
        gap : float
            Accuracy of the minimum for given densities.
        tolerance : float
            Accuracy of the derivative of chi-square with respect to the standardized densities.
        """

        def solve(y: Array, gap: float) -> tuple[CertifiedMinimum, _Setting]:
            setting = self.setting(y)
            extra = rows(setting) if rows is not None else None
            found = minimize_convex(
                self.objective(setting), setting.region, self._start(setting, extra), rows=extra, gap=gap
            )
            return found, setting

        y = np.zeros(0)
        if self.cmb is not None:

            def profile(y: Array) -> tuple[float, Array]:
                try:
                    found, _ = solve(y, gap)

                    def lagrangian(setting: _Setting) -> float:
                        value = self.objective(setting)(found.point, False)[0]
                        return value - float(found.multipliers @ self._held(setting, found.point, rows))

                    return found.value, self._derivative(y, lagrangian)
                except EmptyRegionError:
                    return 1e6 + 1e3 * float(y @ y), 2e3 * y

            y = minimize(
                profile, np.asarray(start, dtype=float), jac=True, method="BFGS", options={"gtol": tolerance}
            ).x
        found, setting = solve(y, min(gap, 1e-7))
        return self._result(y, setting, found, found.value)

    def extreme(
        self,
        quantity: Quantity,
        limit: float,
        direction: int,
        *,
        best: HistoryFit | None = None,
        rows: RowsOf | None = None,
        accuracy: float = 1e-3,
        rounds: int = 12,
    ) -> HistoryFit:
        """The largest (direction +1) or smallest (-1) value of a quantity among all histories with chi2 <= limit.

        For given densities the quantity, linearized, is maximized over the convex set of allowed histories below the
        limit; the linearization is repeated at the point found until the value stays the same, and the densities are
        varied outside. The result is a history, so its value does occur. ``lower_bound`` holds the bound for the
        linearized quantity at the last densities, in the units of the quantity.
        """
        fit = best if best is not None else self.best(rows=rows)
        room = limit - fit.chi2
        if room <= 0.0:
            raise EmptyRegionError("no history of the class reaches the limit of chi-square")
        y, anchor = fit.standardized, fit.point
        previous = quantity(self.setting(y), anchor)[0]
        flat = np.zeros((anchor.size, anchor.size))

        def solve(y: Array, anchor: Array, gap: float) -> tuple[CertifiedMinimum, _Setting]:
            setting = self.setting(y)
            extra = rows(setting) if rows is not None else None
            chi2 = self.objective(setting)
            low = minimize_convex(
                chi2,
                setting.region,
                self._start(setting, extra),
                rows=extra,
                gap=0.02 * room,
                stop=lambda x: chi2(x, False)[0] < limit - 0.4 * room,
            )
            if low.value >= limit:
                raise EmptyRegionError("no history below the limit for these densities")
            value, gradient = quantity(setting, anchor)
            found = minimize_convex(
                lambda x, _: (-direction * (value + float(gradient @ (x - anchor))), -direction * gradient, flat),
                setting.region,
                low.point,
                rows=extra,
                ceiling=(chi2, limit),
                gap=gap,
            )
            return found, setting

        def profile(y: Array, anchor: Array) -> tuple[float, Array]:
            try:
                found, _ = solve(y, anchor, 0.1 * accuracy)
            except EmptyRegionError:
                far = y - fit.standardized
                return 1e3 + 1e2 * float(far @ far), 2e2 * far

            def lagrangian(setting: _Setting) -> float:
                x = found.point
                value, gradient = quantity(setting, anchor)
                left = limit - self.objective(setting)(x, False)[0]
                return (
                    -direction * (value + float(gradient @ (x - anchor)))
                    - float(found.multipliers[:-1] @ self._held(setting, x, rows))
                    - float(found.multipliers[-1]) * left
                )

            return found.value, self._derivative(y, lagrangian)

        for _ in range(rounds):
            if self.cmb is not None:
                options = {"gtol": accuracy, "maxiter": 40}
                y = minimize(profile, y, args=(anchor,), jac=True, method="BFGS", options=options).x
            found, setting = solve(y, anchor, 0.1 * accuracy)
            value = quantity(setting, found.point)[0]
            anchor = found.point
            if abs(value - previous) < accuracy:
                break
            previous = value
        chi2 = self.objective(setting)(found.point, False)[0]
        return self._result(y, setting, found, chi2, value=value, lower_bound=-direction * found.lower_bound)

    # ---- properties of a history -----------------------------------------------------------------------------------

    def mean_w_between(self, z1: float, z2: float) -> Quantity:
        """Mean pressure over density of the dark energy between two nodes, weighted with ln(1 + z)."""
        i, j = self.node(z1), self.node(z2)
        span = 3.0 * np.log((1.0 + self.redshift[j]) / (1.0 + self.redshift[i]))

        def quantity(setting: _Setting, x: Array) -> tuple[float, Array]:
            density = setting.region.dark_density(x)
            gradient = np.zeros(x.size)
            gradient[j] = -2.0 * x[j] ** -3 / density[j] / span
            gradient[i] = 2.0 * x[i] ** -3 / density[i] / span
            return float(np.log(density[j] / density[i]) / span - 1.0), gradient

        return quantity

    def dark_share_at(self, z: float) -> Quantity:
        """Share of the dark energy in the total density at a node."""
        i = self.node(z)

        def quantity(setting: _Setting, x: Array) -> tuple[float, Array]:
            gradient = np.zeros(x.size)
            gradient[i] = -2.0 * setting.region.known[i] * x[i]
            return float(1.0 - setting.region.known[i] * x[i] ** 2), gradient

        return quantity

    def expansion_rate_at(self, z: float) -> Quantity:
        """H(z) at a node [km/s/Mpc]; needs the sound horizon in Mpc, from ``cmb`` or ``early``."""
        i = self.node(z)

        def quantity(setting: _Setting, x: Array) -> tuple[float, Array]:
            rate = SPEED_OF_LIGHT_KM_S / (setting.sound_horizon * x[i])
            gradient = np.zeros(x.size)
            gradient[i] = -rate / x[i]
            return float(rate), gradient

        return quantity

    def speed_ratio_between(self, z1: float, z2: float) -> Quantity:
        """ln of (da/dt at z1) over (da/dt at z2) for two nodes; positive if the expansion was slower at z2."""
        i, j = self.node(z1), self.node(z2)
        shift = float(np.log((1.0 + self.redshift[j]) / (1.0 + self.redshift[i])))

        def quantity(_: _Setting, x: Array) -> tuple[float, Array]:
            gradient = np.zeros(x.size)
            gradient[j], gradient[i] = 1.0 / x[j], -1.0 / x[i]
            return float(np.log(x[j] / x[i]) + shift), gradient

        return quantity
