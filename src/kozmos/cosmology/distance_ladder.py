"""The distance ladder: from geometry over pulsating stars and supernovae to the Hubble constant, solved in one step.

Every rung of the ladder is a linear equation between magnitudes: a Cepheid in a galaxy, a supernova in the same galaxy, a
supernova in the Hubble flow, a galaxy whose distance is known from geometry. The whole ladder is one system y = L q
with a covariance matrix, and its solution is a matrix product, not a chain of steps.

Written in this form one assumption can be replaced at a time. The luminosity of a Cepheid is usually a straight line in the
logarithm of its period; ``hubble_constant_range`` lets it be any decreasing function, or any function at all, and
returns every Hubble constant that the data then allow.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, lsq_linear

from kozmos._sources import source

Array = NDArray[np.float64]

CEPHEIDS, SLOPE, HUBBLE = "Cepheid at 10 days", "slope", "5 log H0"


@dataclass(frozen=True)
class DistanceLadder:
    """A distance ladder as a system of linear equations.

    Attributes
    ----------
    data : ndarray (N,)
        Magnitudes, or differences of magnitudes, that were measured; y in the source.
    design : ndarray (N, P)
        L: what each measurement is in terms of the parameters. For a Cepheid the column ``slope`` holds log10(P / 10 d).
    covariance : ndarray (N, N)
        C, the covariance of the measurements [mag^2].
    parameters : tuple of str
        Names of the P parameters. "Cepheid at 10 days", "slope" and "5 log H0" are needed by the functions here.
    removed_slope : float
        Slope of the period-luminosity relation that was subtracted from the data beforehand [mag per dex].
    """

    data: Array
    design: Array
    covariance: Array
    parameters: tuple[str, ...]
    removed_slope: float = 0.0

    def column(self, name: str) -> int:
        """Index of a parameter."""
        if name not in self.parameters:
            raise ValueError(f"unknown parameter {name!r}")
        return self.parameters.index(name)

    def measured_directly(self, name: str) -> Array:
        """Rows that measure this parameter alone: distances from geometry, parallaxes, other external values."""
        used = self.design != 0.0
        return np.flatnonzero(used[:, self.column(name)] & (used.sum(axis=1) == 1))

    def without(self, names: Sequence[str]) -> DistanceLadder:
        """The ladder without the direct measurements of these parameters, which then follow from the rest."""
        drop = np.concatenate([self.measured_directly(name) for name in names]) if names else np.zeros(0, dtype=int)
        keep = np.setdiff1d(np.arange(self.data.size), drop)
        return DistanceLadder(
            self.data[keep], self.design[keep], self.covariance[np.ix_(keep, keep)], self.parameters, self.removed_slope
        )


@dataclass(frozen=True)
class LadderFit:
    """The solution of a ladder.

    Attributes
    ----------
    parameters : tuple of str
    values : ndarray (P,)
    covariance : ndarray (P, P)
    chi2 : float
    degrees_of_freedom : int
    hubble_constant, hubble_error : float
        [km/s/Mpc]
    """

    parameters: tuple[str, ...]
    values: Array
    covariance: Array
    chi2: float
    degrees_of_freedom: int
    hubble_constant: float
    hubble_error: float

    def value(self, name: str) -> tuple[float, float]:
        """Value and standard error of a parameter."""
        i = self.parameters.index(name)
        return float(self.values[i]), float(self.covariance[i, i]) ** 0.5


class HubbleRange(NamedTuple):
    """Every Hubble constant within a given distance of the best chi-square [km/s/Mpc], and the best relation.

    ``luminosity`` is the absolute magnitude of a Cepheid with solar abundances at the periods 10^``log_period`` days.
    """

    lowest: float
    best: float
    highest: float
    chi2: float
    log_period: Array
    luminosity: Array


def _whitened(ladder: DistanceLadder, design: Array, data: Array) -> Array:
    root = np.linalg.cholesky(ladder.covariance)
    return solve_triangular(root, np.column_stack([design, data]), lower=True)


@source(
    "Riess2022",
    where="Eq. (1)-(6): y = L q, chi2 = (y - L q)^T C^-1 (y - L q), q = (L^T C^-1 L)^-1 L^T C^-1 y "
    "(arXiv:2112.04510 pages 9 to 12)",
    status="read",
)
def solve_ladder(ladder: DistanceLadder, without: Sequence[str] = ()) -> LadderFit:
    """Solve the distance ladder by generalized least squares.

    Parameters
    ----------
    ladder : DistanceLadder
    without : sequence of str
        Parameters whose direct measurements are left out, for example the distances to anchors. The stars in these
        galaxies stay, and the distance follows from the rest of the ladder.

    Returns
    -------
    LadderFit

    References
    ----------
    [Riess2022] Eq. (1)-(6).

    Validity
    --------
    Gaussian errors in magnitudes. A parameter that no measurement determines raises an error.

    Verification
    ------------
    tests/unit/test_distance_ladder.py: a ladder with known distances; with the network, 73.04 +- 1.01 km/s/Mpc and the
    distance of each anchor from the other two, as in Fig. 19 of the source.
    """
    part = ladder.without(without)
    used = np.flatnonzero(np.any(part.design != 0.0, axis=0))
    white = _whitened(part, part.design[:, used], part.data)
    a, b = white[:, :-1], white[:, -1]
    size = np.linalg.norm(a, axis=0)
    _, s, vt = np.linalg.svd(a / size, full_matrices=False)
    if s[-1] < 1e-9 * s[0]:
        raise ValueError("the measurements do not determine all parameters")
    inverse = vt.T / s
    cov = (inverse @ inverse.T) / np.outer(size, size)
    q = cov @ (a.T @ b)
    rest = b - a @ q
    values, covariance = np.full(len(part.parameters), np.nan), np.full((len(part.parameters),) * 2, np.nan)
    values[used] = q
    covariance[np.ix_(used, used)] = cov
    i = part.column(HUBBLE)
    h0 = 10.0 ** (values[i] / 5.0)
    return LadderFit(
        part.parameters,
        values,
        covariance,
        float(rest @ rest),
        int(b.size - used.size),
        float(h0),
        float(h0 * np.log(10.0) / 5.0 * covariance[i, i] ** 0.5),
    )


@source(
    "Riess2022",
    where="Eq. (1): m = mu + M + b (log P - 1) + Z [O/H] and Eq. (6) (arXiv:2112.04510 pages 9, 12)",
    status="read",
    note="here the straight line in log P is replaced by a function with free values at the nodes, and chi-square is "
    "minimized under the condition that it decreases",
)
def hubble_constant_range(
    ladder: DistanceLadder,
    increase: float = 1.0,
    relation: Literal["straight", "decreasing", "any"] = "decreasing",
    nodes: int = 25,
    without: Sequence[str] = (),
) -> HubbleRange:
    """Find every Hubble constant that the ladder allows when the period-luminosity relation has no formula.

    Parameters
    ----------
    ladder : DistanceLadder
    increase : float
        How far chi-square may rise above its smallest value: 1 for one standard deviation, 25 for five.
    relation : str
        "straight": the usual straight line in log P. "decreasing": stars with a longer period are not fainter.
        "any": no condition.
    nodes : int
        Number of values of log P at which the relation is free; it is linear between them.
    without : sequence of str
        As in ``solve_ladder``.

    Returns
    -------
    HubbleRange

    References
    ----------
    [Riess2022] Eq. (1), (6).

    Validity
    --------
    One relation for all galaxies. The errors, which contain the scatter around the straight line, stay the same.

    Verification
    ------------
    tests/unit/test_distance_ladder.py: the straight line gives the result of ``solve_ladder``; a wider class gives a
    wider range; a bent relation that biases the straight line is found.
    """
    part = ladder.without(without)
    i_m, i_s, i_h = (part.column(name) for name in (CEPHEIDS, SLOPE, HUBBLE))
    others = [i for i in np.flatnonzero(np.any(part.design != 0.0, axis=0)) if i not in (i_m, i_s, i_h)]
    data, keep = part.data, np.ones(part.data.size, dtype=bool)
    star = part.design[:, i_m] != 0.0
    x = part.design[:, i_s]
    if relation == "straight":
        stars, lower = part.design[:, [i_m, i_s]], np.full(2, -np.inf)
        grid = np.array([x[star].min(), x[star].max()])
    elif relation in ("decreasing", "any"):
        if nodes < 3:
            raise ValueError("the relation needs at least three nodes")
        keep = star | (x == 0.0)  # a direct measurement of the slope has no meaning without a straight line
        data = data + np.where(star, part.removed_slope * x, 0.0)
        grid = np.linspace(x[star].min(), x[star].max(), nodes)
        grid[np.argmin(np.abs(grid))] = 0.0  # the parallaxes refer to a period of 10 days
        # value at the first node, then the steps downwards
        share = np.clip((x[:, None] - grid[:-1]) / np.diff(grid), 0.0, 1.0)
        stars = np.column_stack([part.design[:, i_m], -part.design[:, i_m, None] * share])
        lower = np.concatenate([[-np.inf], np.full(nodes - 1, 0.0 if relation == "decreasing" else -np.inf)])
    else:
        raise ValueError("relation must be 'straight', 'decreasing' or 'any'")
    design = np.column_stack([part.design[:, others], stars, part.design[:, i_h]])
    system = DistanceLadder(data[keep], design[keep], part.covariance[np.ix_(keep, keep)], part.parameters)
    white = _whitened(system, system.design, system.data)
    triangle = np.linalg.qr(white, mode="r")
    size = np.linalg.norm(triangle[:, :-1], axis=0)
    a, b = triangle[:, :-1] / size, triangle[:, -1]
    bounds = (np.concatenate([np.full(len(others), -np.inf), lower]), np.inf)

    def chi2_of(five_log: float) -> float:
        found = lsq_linear(a[:, :-1], b - a[:, -1] * size[-1] * five_log, bounds, method="bvls", max_iter=1000)
        return 2.0 * float(found.cost)

    whole = lsq_linear(a, b, (np.append(bounds[0], -np.inf), np.inf), method="bvls", max_iter=1000)
    best, smallest = float(whole.x[-1] / size[-1]), 2.0 * float(whole.cost)
    ends = []
    for direction in (-1.0, 1.0):
        far = 0.02
        while chi2_of(best + direction * far) < smallest + increase:
            far *= 2.0
            if far > 50.0:
                raise ValueError("the measurements do not limit the Hubble constant")
        ends.append(
            brentq(lambda v: chi2_of(v) - smallest - increase, *sorted((best, best + direction * far)), xtol=1e-9)
        )
    first, *rest = (whole.x / size)[len(others) : -1]
    if relation == "straight":
        magnitude = first + (rest[0] + part.removed_slope) * grid
    else:
        magnitude = first - np.concatenate([[0.0], np.cumsum(rest)])
    low, middle, high = (float(10.0 ** (v / 5.0)) for v in (ends[0], best, ends[1]))
    return HubbleRange(low, middle, high, smallest, grid + 1.0, magnitude)
