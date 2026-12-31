"""All expansion histories of a flat universe whose dark energy has an equation of state between two limits.

Let D(z) = 1 / H(z) be the Hubble distance (c = 1), k(z) the part of H^2 that known components contribute and
X(z) = D(z)^-2 - k(z) that of the dark energy. A dark energy that is conserved by itself has
d ln X / d ln(1 + z) = 3 (1 + w), so that w stays between w_low and w_high exactly when, for any z1 < z2,

    R_low X(z1) <= X(z2) <= R_high X(z1),        R = ((1 + z2) / (1 + z1))^(3 (1 + w)).                       (1)

For w_low = -1 the left half is the null energy condition ([Lewis2025]); -1 <= w <= 1 are the histories of all canonical
scalar fields with a potential that is not negative, and of their limits. Written for what distances measure, (1) is

    [R_high D1^-2 - (R_high k1 - k2)]^(-1/2) <= D2 <= [R_low D1^-2 + (k2 - R_low k1)]^(-1/2).                 (2)

Three facts make this set of histories tractable. Their proofs are in ``papers/cosmic_limits``.

* It is convex if, and in general only if, the equations of state of all known components lie between w_low and w_high:
  the right side of (2) is then a concave function of D1 and the left side a convex one. The average of two allowed
  functions D(z) is allowed, although the density depends on D in a nonlinear way. The same holds for D and the scales
  k_j^(-1/2) together if the amounts k_j of the known components are not known.
* Finitely many data see only finitely many numbers: the Hubble distance D_i at every node z_i and the comoving distance
  I_i from one node to the next. The values that occur are exactly those with (2) for neighbours and with I_i between
  the integrals of two extreme histories, one that keeps w_low as long as it can and then follows w_high, and one that
  does the opposite. Nothing is lost by the reduction, however the history varies between the nodes.
* Every allowed set of numbers belongs to a history that follows w_low except for one ramp with w_high between two nodes,
  and one after the last node if the distance to a last redshift beyond them is given (``ramp_history``).

Without an upper limit the ramps are steps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from kozmos._sources import source

Array = NDArray[np.float64]
Density = Callable[[Array], Array]

_X, _W = np.polynomial.legendre.leggauss(8)
_X, _W = 0.5 * (_X + 1.0), 0.5 * _W
_TO_POWERS = np.linalg.inv(np.vander(2.0 * _X - 1.0, increasing=True))  # values at the abscissae -> coefficients
_BESIDE_A_NODE = 1e-12  # distance of a step from the nodes, in ln(1 + z)


@source(
    "Lewis2025",
    where="Section II, Eq. (1)-(3): the null energy condition says that the density of a conserved dark energy does not "
    "decrease with redshift (arXiv:2412.13894 page 3)",
    status="read",
    note="generalized from w >= -1 to two limits of w, and written for the Hubble distance",
)
@source(
    "Sahni2008",
    where="Eq. (2.5)-(2.8): Om(z) = (H^2 / H0^2 - 1) / ((1 + z)^3 - 1) equals the matter density for a cosmological "
    "constant and exceeds it in quintessence (arXiv:0807.3548 page 3)",
    status="read",
    note="the largest value for w = -1 is this statement for two redshifts and any history",
)
def later_hubble_distances(
    hubble_distance: ArrayLike,
    redshift: tuple[float, float],
    known_density: tuple[float, float],
    lowest_w: float = -1.0,
    highest_w: float | None = 1.0,
) -> tuple[Array, Array]:
    """Bound the Hubble distance at a redshift by the one at a smaller redshift, for a dark energy with limits on w.

    D2 = (R / D1^2 + k2 - R k1)^(-1/2),  R = ((1 + z2) / (1 + z1))^(3 (1 + w)),  w = highest_w and lowest_w.

    Parameters
    ----------
    hubble_distance : float or ndarray
        1 / H at the smaller redshift, in any unit.
    redshift : (float, float)
        z1 < z2.
    known_density : (float, float)
        Contribution of matter, radiation and neutrinos to H^2 at z1 and z2, in units of 1 / hubble_distance^2.
    lowest_w, highest_w : float
        Limits of pressure over density of the dark energy; None for no upper limit.

    Returns
    -------
    (ndarray, ndarray)
        Smallest and largest 1 / H at z2; the smallest is 0 without an upper limit.

    Raises
    ------
    ValueError
        If the redshifts are not in rising order.

    References
    ----------
    [Lewis2025] Section II.
    [Sahni2008] Eq. (2.5)-(2.8).

    Validity
    --------
    Flat universe, general relativity, dark energy with a positive density that exchanges no energy with the other
    components.

    Verification
    ------------
    tests/unit/test_expansion_set.py: histories with a constant equation of state on both sides of the limits.
    """
    z1, z2 = redshift
    if not z2 > z1 > -1.0:
        raise ValueError("the redshifts must be in rising order")
    d1 = np.asarray(hubble_distance, dtype=float)

    def at(w: float) -> Array:
        ratio = ((1.0 + z2) / (1.0 + z1)) ** (3.0 * (1.0 + w))
        return ((ratio / d1**2 + known_density[1] - ratio * known_density[0]) ** -0.5)[()]

    return (at(highest_w) if highest_w is not None else np.zeros_like(d1)[()]), at(lowest_w)


class _Integral(NamedTuple):
    """An extreme comoving distance between neighbouring nodes with derivatives with respect to D_i and D_(i+1)."""

    value: Array
    by_left: Array
    by_right: Array
    left_left: Array
    left_right: Array
    right_right: Array


@dataclass(frozen=True)
class _Terms:
    """Values and derivatives of the conditions of an ``ExpansionSet`` at one point (see ``ConvexRegion``).

    Order: D_(i+1) below its largest value, I_i below, I_i above, D_0 below its limit, [the two limits of the last
    distance], [mean equations of state], [D_(i+1) above its smallest value].
    """

    values: Array
    n: int
    size: int
    largest: tuple[Array, Array]  # first and second derivative of the largest D_(i+1) with respect to D_i
    long: _Integral
    short: _Integral
    smallest: tuple[Array, Array] | None
    end: tuple[tuple[float, float], tuple[float, float]] | None  # longest and shortest way to the last redshift
    mean: tuple[Array, Array, NDArray[np.int64]]  # slope, second derivative, nodes

    def _split(self, w: Array) -> tuple[Array, Array, Array, float, Array, Array, Array]:
        n = self.n
        at = 3 * n + 1
        last = w[at : at + 2] if self.end is not None else np.zeros(2)
        at += 2 if self.end is not None else 0
        count = len(self.mean[2])
        return w[:n], w[n : 2 * n], w[2 * n : 3 * n], float(w[3 * n]), last, w[at : at + count], w[at + count :]

    def pull(self, weights: Array) -> Array:
        n = self.n
        a, b, c, first, last, means, low = self._split(weights)
        out = np.zeros(self.size)
        out[:n] += a * self.largest[0] + b * self.long.by_left - c * self.short.by_left
        out[1 : n + 1] += b * self.long.by_right - c * self.short.by_right - a
        out[n + 1 : 2 * n + 1] += c - b
        out[0] -= first
        if self.smallest is not None:
            out[:n] -= low * self.smallest[0]
            out[1 : n + 1] += low
        if self.end is not None:
            out[n + 1 : 2 * n + 1] += last[0] - last[1]
            out[-1] += last[1] - last[0]
            out[n] += last[0] * self.end[0][0] - last[1] * self.end[1][0]
        for w, slope, (i, j) in zip(means, self.mean[0], self.mean[2], strict=True):
            out[i] += w * slope
            out[j] -= w
        return out

    def push(self, step: Array) -> Array:
        n = self.n
        left, right, s = step[:n], step[1 : n + 1], step[n + 1 : 2 * n + 1]
        parts = [
            left * self.largest[0] - right,
            left * self.long.by_left + right * self.long.by_right - s,
            s - left * self.short.by_left - right * self.short.by_right,
            np.array([-step[0]]),
        ]
        if self.end is not None:
            total = float(np.sum(s))
            parts.append(
                np.array([total + self.end[0][0] * step[n] - step[-1], step[-1] - total - self.end[1][0] * step[n]])
            )
        if len(self.mean[2]):
            i, j = self.mean[2].T
            parts.append(self.mean[0] * step[i] - step[j])
        if self.smallest is not None:
            parts.append(right - left * self.smallest[0])
        return np.concatenate(parts)

    def square(self, weights: Array) -> Array:
        n = self.n
        a, b, c, first, last, means, low = self._split(weights)
        out = np.zeros((self.size, self.size))
        i = np.arange(n)
        s = n + 1 + i
        f, g, h = self.largest[0], self.long, self.short
        out[i, i] += a * f**2 + b * g.by_left**2 + c * h.by_left**2
        out[i + 1, i + 1] += a + b * g.by_right**2 + c * h.by_right**2
        cross = b * g.by_left * g.by_right + c * h.by_left * h.by_right - a * f
        if self.smallest is not None:
            out[i, i] += low * self.smallest[0] ** 2
            out[i + 1, i + 1] += low
            cross = cross - low * self.smallest[0]
        out[i, i + 1] += cross
        out[i + 1, i] += cross
        out[s, s] += b + c
        near, far = b * g.by_left + c * h.by_left, b * g.by_right + c * h.by_right
        out[i, s] -= near
        out[s, i] -= near
        out[i + 1, s] -= far
        out[s, i + 1] -= far
        out[0, 0] += first
        if self.end is not None:
            block = slice(n + 1, 2 * n + 1)
            for w, e in zip(last, (self.end[0][0], self.end[1][0]), strict=True):
                out[block, block] += w
                out[-1, -1] += w
                out[block, -1] -= w
                out[-1, block] -= w
                out[n, n] += w * e * e
                out[block, n] += w * e
                out[n, block] += w * e
                out[-1, n] -= w * e
                out[n, -1] -= w * e
        for w, slope, (p, q) in zip(means, self.mean[0], self.mean[2], strict=True):
            out[p, p] += w * slope * slope
            out[q, q] += w
            out[p, q] -= w * slope
            out[q, p] -= w * slope
        return out

    def curvature(self, weights: Array) -> Array:
        n = self.n
        a, b, c, _, last, means, low = self._split(weights)
        diagonal = np.zeros(self.size)
        g, h = self.long, self.short
        diagonal[:n] += a * self.largest[1] + b * g.left_left - c * h.left_left
        diagonal[1 : n + 1] += b * g.right_right - c * h.right_right
        if self.smallest is not None:
            diagonal[:n] -= low * self.smallest[1]
        if self.end is not None:
            diagonal[n] += last[0] * self.end[0][1] - last[1] * self.end[1][1]
        for w, bent, (i, _) in zip(means, self.mean[1], self.mean[2], strict=True):
            diagonal[i] += w * bent
        out = np.diag(diagonal)
        i = np.arange(n)
        cross = b * g.left_right - c * h.left_right
        out[i, i + 1] += cross
        out[i + 1, i] += cross
        return out


class ExpansionSet:
    """The distances of every flat universe whose dark energy has w between two limits, at the redshifts of the data.

    A point of the set is the vector (D_0, ..., D_n, I_1, ..., I_n) or, with ``last_redshift``, one more number: the
    comoving distance to that redshift. The set satisfies the protocol ``ConvexRegion``.

    Parameters
    ----------
    redshift : ndarray
        Nodes, starting with 0: every redshift at which data see the expansion rate or a distance.
    known_density : callable
        ``k(z)``, contribution of the known components to H^2, in units of 1 / D^2; None if there are none.
    lowest_w : float
        Smallest pressure over density of the dark energy.
    highest_w : float, optional
        Largest pressure over density; None for no limit.
    last_redshift : float, optional
        Redshift of one more distance, far beyond the nodes (last scattering).
    positive : bool
        Whether the density of the dark energy must not be negative. An upper limit on w needs a positive density.
    longest_hubble_distance : float, optional
        Upper limit on 1 / H today, needed if the known components do not give one (none present, or ``positive`` false).
    mean_w : sequence of (i, j, w)
        Additional conditions: the mean equation of state between the nodes i < j, weighted with ln(1 + z), is not
        smaller than w.

    Attributes
    ----------
    known : ndarray
        k at the nodes.
    reach : ndarray
        Largest value of every coordinate in the set.
    """

    def __init__(
        self,
        redshift: ArrayLike,
        known_density: Density | None = None,
        lowest_w: float = -1.0,
        highest_w: float | None = None,
        *,
        last_redshift: float | None = None,
        positive: bool = True,
        longest_hubble_distance: float | None = None,
        mean_w: Sequence[tuple[int, int, float]] = (),
    ) -> None:
        z = np.asarray(redshift, dtype=float)
        if z.ndim != 1 or z.size < 2 or z[0] != 0.0 or not np.all(np.diff(z) > 0.0):
            raise ValueError("the nodes must start at 0 and rise")
        if last_redshift is not None and last_redshift <= z[-1]:
            raise ValueError("the last redshift must lie beyond the nodes")
        if highest_w is not None and (not highest_w > lowest_w or not positive):
            raise ValueError("an upper limit on w must exceed the lower one and needs a positive density")
        self.known_density: Density = known_density if known_density is not None else np.zeros_like
        self.redshift, self.last_redshift = z, last_redshift
        self.lowest_w, self.highest_w = float(lowest_w), None if highest_w is None else float(highest_w)
        self.n = n = z.size - 1
        self.low = 3.0 * (1.0 + self.lowest_w)
        self.high = np.inf if self.highest_w is None else 3.0 * (1.0 + self.highest_w)
        self.known = known = np.asarray(self.known_density(z), dtype=float)

        natural = known[0] ** -0.5 if known[0] > 0.0 and positive else np.inf
        limits = [d for d in (natural, longest_hubble_distance) if d is not None and np.isfinite(d)]
        if not limits:
            raise ValueError("without known components, or with negative densities, give longest_hubble_distance")
        self._largest = float(min(limits))

        self._log = logs = np.log1p(z)
        self._width = np.diff(z)
        between = z[:-1, None] + self._width[:, None] * _X
        self._between_known = np.asarray(self.known_density(between), dtype=float)
        self._between_log = np.log1p(between)
        self._weight = self._width[:, None] * _W
        self._r = np.exp(self.low * np.diff(logs))
        self._d = known[1:] - self._r * known[:-1]
        tolerance = 1e-12 * max(float(known.max()), 1e-300)
        inner = self._between_known - np.exp(self.low * (self._between_log - logs[:-1, None])) * known[:-1, None]
        outer = np.exp(self.low * (self._between_log - logs[1:, None])) * known[1:, None] - self._between_known
        if min(self._d.min(), inner.min(), outer.min()) < -tolerance:
            raise ValueError("the known components must have w >= lowest_w, otherwise the set is not convex")
        if self.highest_w is not None:
            # between two nodes k(z) is replaced by the polynomial through its values at the abscissae
            self._powers = self._between_known @ _TO_POWERS.T
            self._rh = np.exp(self.high * np.diff(logs))
            self._e = self._rh * known[:-1] - known[1:]
            if self._e.min() < -tolerance:
                raise ValueError("the known components must have w <= highest_w, otherwise the set is not convex")
        else:  # the extreme histories do not depend on the switch, so their integrals have fixed abscissae
            self._long_ratio = np.exp(self.low * (self._between_log - logs[:-1, None]))
            self._long_rest = inner
            self._short_ratio = np.exp(self.low * (self._between_log - logs[1:, None]))
            self._short_rest = -outer
        if last_redshift is not None:
            edges = np.linspace(logs[-1], np.log1p(last_redshift), 41)
            y = (edges[:-1, None] + np.diff(edges)[:, None] * _X).ravel()
            self._end_weight = (np.diff(edges)[:, None] * _W).ravel() * np.exp(y)
            k_beyond = np.asarray(self.known_density(np.expm1(y)), dtype=float)
            self._end = []
            for exponent in (self.low, self.high):
                if np.isfinite(exponent):
                    ratio = np.exp(exponent * (y - logs[-1]))
                    self._end.append((ratio, k_beyond - ratio * known[-1]))
        self.mean_w = tuple((int(i), int(j), float(w)) for i, j, w in mean_w)
        self._means = []
        for i, j, w in self.mean_w:
            if not 0 <= i < j <= n:
                raise ValueError("a mean equation of state needs two nodes i < j")
            ratio = float(np.exp(3.0 * (1.0 + w) * (logs[j] - logs[i])))
            rest = float(known[j] - ratio * known[i])
            if rest < 0.0:
                raise ValueError(
                    "a mean equation of state above that of the known components is not a convex condition"
                )
            self._means.append((i, j, ratio, rest))
        self.size = 2 * n + 1 + (last_redshift is not None)
        self.reach = self._largest_values()

    def _largest_values(self) -> Array:
        """The history without dark energy, or with as little as the limit today allows, is the longest everywhere."""
        density = self._largest**-2 - self.known[0]
        d = (self.known + density * np.exp(self.low * self._log)) ** -0.5
        s = np.sum(
            self._weight * (self._between_known + density * np.exp(self.low * self._between_log)) ** -0.5, axis=1
        )
        parts = [d, s]
        if self.last_redshift is not None:
            parts.append(np.array([float(np.sum(s)) + self._beyond(float(d[-1]), 0)[0]]))
        return np.concatenate(parts)

    def _beyond(self, last: float, side: int) -> tuple[float, float, float]:
        """Longest (0) or shortest (1) comoving distance beyond the nodes and two derivatives with respect to D_n."""
        if side >= len(self._end):
            return 0.0, 0.0, 0.0
        ratio, rest = self._end[side]
        q = ratio * last**-2 + rest
        return (
            float(np.sum(self._end_weight * q**-0.5)),
            float(np.sum(self._end_weight * ratio * q**-1.5)) * last**-3,
            -3.0 * float(np.sum(self._end_weight * ratio * rest * q**-2.5)) * last**-4,
        )

    def _known_between(self, share: Array) -> Array:
        """k(z) at the given shares of the way from each node to the next (one row for every interval)."""
        u = 2.0 * share - 1.0
        out = np.broadcast_to(self._powers[:, -1:], u.shape)
        for k in range(self._powers.shape[1] - 2, -1, -1):
            out = out * u + self._powers[:, k : k + 1]
        return out

    @staticmethod
    def _branch(d: Array, ratio: Array, rest: Array) -> tuple[Array, Array, Array]:
        """(ratio / D^2 + rest)^(-1/2) with its first two derivatives with respect to D (one row for every D)."""
        d = d[:, None]
        q = ratio * d**-2 + rest
        return q**-0.5, ratio * d**-3 * q**-1.5, -3.0 * ratio * rest * d**-4 * q**-2.5

    def _integrals(self, d: Array, derivatives: bool) -> tuple[_Integral, _Integral]:
        """Longest and shortest comoving distance between neighbouring nodes for given Hubble distances."""
        zero = np.zeros(self.n)
        if self.highest_w is None:
            out = []
            for side, ratio, rest in (
                (d[:-1], self._long_ratio, self._long_rest),
                (d[1:], self._short_ratio, self._short_rest),
            ):
                value, first, second = (np.sum(self._weight * v, axis=1) for v in self._branch(side, ratio, rest))
                out.append((value, first, second))
            (a, b, c), (e, f, g) = out
            return _Integral(a, b, zero, c, zero, zero), _Integral(e, zero, f, zero, zero, g)

        x = d**-2 - self.known
        left, right = self._log[:-1], self._log[1:]
        rise = np.log(x[1:] / x[:-1])
        ends = (d[:-1], self.known[:-1, None], left[:, None]), (d[1:], self.known[1:, None], right[:, None])
        results = []
        for before, after in ((self.low, self.high), (self.high, self.low)):  # the longest and the shortest way
            # the exponent changes from ``before`` to ``after`` where the two branches meet
            switch = np.clip((before * left - after * right + rise) / (before - after), left, right)
            share = ((np.expm1(switch) - self.redshift[:-1]) / self._width)[:, None]
            value, first, second, slope = zero, [], [], []
            for (node, known, anchor), exponent, start, length in (
                (ends[0], before, 0.0, share),
                (ends[1], after, share, 1.0 - share),
            ):
                at = start + length * _X
                z = self.redshift[:-1, None] + self._width[:, None] * at
                ratio = np.exp(exponent * (np.log1p(z) - anchor)) if exponent else np.ones_like(z)
                branch = self._branch(node, ratio, self._known_between(at) - ratio * known)
                weight = self._width[:, None] * length * _W
                value = value + np.sum(weight * branch[0], axis=1)
                if derivatives:
                    first.append(np.sum(weight * branch[1], axis=1))
                    second.append(np.sum(weight * branch[2], axis=1))
                    ratio = np.exp(exponent * (switch[:, None] - anchor))
                    slope.append(self._branch(node, ratio, self._known_between(share) - ratio * known)[1][:, 0])
            if not derivatives:
                results.append(_Integral(value, zero, zero, zero, zero, zero))
                continue
            # the switch moves with the two densities; only the second derivatives notice
            stretch = np.exp(switch) / (before - after)
            move_left = stretch * 2.0 * d[:-1] ** -3 / x[:-1]
            move_right = -stretch * 2.0 * d[1:] ** -3 / x[1:]
            results.append(
                _Integral(
                    value,
                    first[0],
                    first[1],
                    second[0] + slope[0] * move_left,
                    slope[0] * move_right,
                    second[1] - slope[1] * move_right,
                )
            )
        return results[0], results[1]

    def _halves(self, x: Array) -> tuple[Array, Array]:
        return x[: self.n + 1], x[self.n + 1 : 2 * self.n + 1]

    def _evaluate(self, x: Array, derivatives: bool) -> tuple[Array, tuple[_Integral, _Integral]] | None:
        d, s = self._halves(x)
        if np.any(d <= 0.0):
            return None
        square = d**-2
        if self.highest_w is not None and np.any(square <= self.known):
            return None
        with np.errstate(invalid="ignore"):
            long, short = self._integrals(d, derivatives)
        if not np.all(np.isfinite(short.value)):
            return None
        parts = [
            (self._r * square[:-1] + self._d) ** -0.5 - d[1:],
            long.value - s,
            s - short.value,
            np.array([self._largest - d[0]]),
        ]
        if self.last_redshift is not None:
            rest, last = x[-1] - float(np.sum(s)), float(d[-1])
            parts.append(np.array([self._beyond(last, 0)[0] - rest, rest - self._beyond(last, 1)[0]]))
        if self._means:
            parts.append(np.array([(r * d[i] ** -2 + e) ** -0.5 - d[j] for i, j, r, e in self._means]))
        if self.highest_w is not None:
            parts.append(d[1:] - (self._rh * square[:-1] - self._e) ** -0.5)
        return np.concatenate(parts), (long, short)

    def values(self, x: Array) -> Array | None:
        """Values of the concave functions that must not be negative; None where they are not defined."""
        found = self._evaluate(x, False)
        return None if found is None else found[0]

    def conditions(self, x: Array) -> _Terms:
        """Values and derivatives of the same functions."""
        found = self._evaluate(x, True)
        if found is None:
            raise ValueError("the point is outside the range in which the conditions are defined")
        values, (long, short) = found
        d, _ = self._halves(x)
        a = d[:-1]
        q = self._r * a**-2 + self._d
        largest = self._r * a**-3 * q**-1.5, -3.0 * self._r * self._d * a**-4 * q**-2.5
        smallest = None
        if self.highest_w is not None:
            q = self._rh * a**-2 - self._e
            smallest = self._rh * a**-3 * q**-1.5, 3.0 * self._rh * self._e * a**-4 * q**-2.5
        end = None
        if self.last_redshift is not None:
            end = self._beyond(float(d[-1]), 0)[1:], self._beyond(float(d[-1]), 1)[1:]
        nodes = np.array([(i, j) for i, j, _, _ in self._means], dtype=np.int64).reshape(-1, 2)
        r, e = (np.array([m[k] for m in self._means]) for k in (2, 3))
        di = d[nodes[:, 0]]
        q = r * di**-2 + e
        mean = r * di**-3 * q**-1.5, -3.0 * r * e * di**-4 * q**-2.5, nodes
        return _Terms(values, self.n, self.size, largest, long, short, smallest, end, mean)

    def inside(self, dark_density: float, w: float | None = None) -> Array:
        """A point strictly inside: a dark energy with this density today and a constant equation of state.

        The equation of state is ``w`` if it is allowed, otherwise the nearest value a little inside the limits.
        """
        top = 1.0 if self.highest_w is None else self.highest_w
        margin = 0.05 * min(1.0, top - self.lowest_w) if top > self.lowest_w else 0.05
        w = float(np.clip(-1.0 if w is None else w, self.lowest_w + margin, max(top - margin, self.lowest_w + margin)))
        d = np.minimum((self.known + dark_density * np.exp(3.0 * (1.0 + w) * self._log)) ** -0.5, 0.999 * self._largest)
        long, short = self._integrals(d, False)
        s = 0.5 * (long.value + short.value)
        x = np.concatenate([d, s])
        if self.last_redshift is not None:
            far, near = self._beyond(float(d[-1]), 0)[0], self._beyond(float(d[-1]), 1)[0]
            x = np.append(x, float(np.sum(s)) + 0.999 * far + 0.001 * near)
        return x

    def hubble_distances(self, x: Array) -> Array:
        """D = 1 / H at the nodes."""
        return self._halves(x)[0]

    def comoving_distances(self, x: Array) -> Array:
        """Comoving distance to every node, starting with 0."""
        return np.concatenate([[0.0], np.cumsum(self._halves(x)[1])])

    def dark_density(self, x: Array) -> Array:
        """Density of the dark energy at the nodes, X = 1 / D^2 - k."""
        return self._halves(x)[0] ** -2 - self.known


@dataclass(frozen=True)
class RampHistory:
    """An explicit expansion history: the density of the dark energy as a chain of power laws of 1 + z.

    Attributes
    ----------
    redshift : ndarray (m,)
        Corners of the chain, in rising order; two equal ones stand for a step. At a step the density is the one behind it.
    density : ndarray (m,)
        X at the corners.
    exponent : float
        d ln X / d ln(1 + z) beyond the last corner.
    known_density : callable
    """

    redshift: Array
    density: Array
    exponent: float
    known_density: Density

    def dark_density(self, z: ArrayLike) -> Array:
        """X(z)."""
        z_arr = np.asarray(z, dtype=float)
        x, corner, height = np.log1p(z_arr), np.log1p(self.redshift), np.log(self.density)
        k = np.clip(np.searchsorted(self.redshift, z_arr, side="right") - 1, 0, corner.size - 1)
        width = np.append(np.diff(corner), 1.0)
        slope = np.append(np.diff(height), self.exponent) / np.where(width > 0.0, width, 1.0)
        return np.exp(height[k] + slope[k] * (x - corner[k]))

    def equation_of_state(self, z: ArrayLike) -> Array:
        """w(z) between the corners; +inf on a step."""
        z_arr = np.asarray(z, dtype=float)
        corner, height = np.log1p(self.redshift), np.log(self.density)
        k = np.clip(np.searchsorted(self.redshift, z_arr, side="right") - 1, 0, corner.size - 1)
        width = np.append(np.diff(corner), 1.0)
        rise = np.append(np.diff(height), self.exponent)
        slope = np.divide(rise, width, out=np.where(rise > 0.0, np.inf, 0.0), where=width > 0.0)
        return slope[k] / 3.0 - 1.0

    def hubble_distance(self, z: ArrayLike) -> Array:
        """1 / H(z)."""
        z_arr = np.asarray(z, dtype=float)
        return (np.asarray(self.known_density(z_arr)) + self.dark_density(z_arr)) ** -0.5

    def comoving_distance(self, z: ArrayLike) -> Array:
        """Integral of 1 / H from 0 to z, by Gauss-Legendre quadrature between the corners."""
        flat = np.atleast_1d(np.asarray(z, dtype=float))
        top = float(flat.max(initial=0.0))
        corners = np.unique(np.concatenate([[0.0], self.redshift[self.redshift < top], flat]))
        pieces = [np.linspace(a, b, 2 + int(8 * (b - a))) for a, b in zip(corners[:-1], corners[1:], strict=True)]
        total = np.zeros(corners.size)
        for i, piece in enumerate(pieces):
            t = piece[:-1, None] + np.diff(piece)[:, None] * _X
            total[i + 1] = total[i] + float(np.sum(np.diff(piece)[:, None] * _W * self.hubble_distance(t)))
        return total[np.searchsorted(corners, flat)].reshape(np.shape(z))[()]


@source(
    "Lewis2025",
    where="Section II: a dark energy that obeys the null energy condition has a density that does not decrease with "
    "redshift (arXiv:2412.13894 page 3)",
    status="read",
    note="that one ramp between two nodes suffices is a derivation of this project: the distance between the nodes falls "
    "continuously as the ramp moves towards the lower node",
)
def ramp_history(expansion_set: ExpansionSet, x: ArrayLike) -> RampHistory:
    """Construct an explicit history that has the distances of a given point of the set.

    X(z) ~ (1 + z)^(3 (1 + w_low)) except for one ramp X(z) ~ (1 + z)^(3 (1 + w_high)) between any two nodes. If the
    distance to a last redshift belongs to the point, one more ramp begins at the last node and ends where that distance
    is right. Without an upper limit on w a ramp is a step. It keeps a distance of 1e-12 in ln(1 + z) from the nodes, so
    that the density at a node is that of the point, whichever way the redshift of the node is rounded.

    Parameters
    ----------
    expansion_set : ExpansionSet
    x : ndarray
        A point of the set.

    Returns
    -------
    RampHistory

    Raises
    ------
    ValueError
        If the point is outside the set, or the density of the dark energy is not positive.

    References
    ----------
    [Lewis2025] Section II.

    Validity
    --------
    The corners are idealized; smooth histories come arbitrarily close.

    Verification
    ------------
    tests/unit/test_expansion_set.py: the distances of the history, also the one to the last redshift, are those of the
    point, and w stays between the limits.
    """
    point = np.asarray(x, dtype=float)
    d, segment = expansion_set._halves(point)
    density = expansion_set.dark_density(point)
    if d.min() <= 0.0 or density.min() <= 0.0:
        raise ValueError("the dark energy of the point does not have a positive density")
    logs, low, high = np.log1p(expansion_set.redshift), expansion_set.low, expansion_set.high
    rise = np.diff(np.log(density)) - low * np.diff(logs)  # what the ramp has to add
    width = np.maximum(rise, 0.0) / (high - low) if np.isfinite(high) else np.zeros(expansion_set.n)
    if rise.min() < -1e-7 or np.any(width > np.diff(logs) * (1.0 + 1e-6)):
        raise ValueError("the point is not in the set")
    corner, height = [logs[0]], [float(np.log(density[0]))]
    beside = 0.0 if np.isfinite(high) else _BESIDE_A_NODE

    for i in range(expansion_set.n):
        a, b = float(logs[i]), float(logs[i + 1])
        nearest = min(beside, 0.25 * (b - a))  # of the ramp to the lower node
        room = max(b - a - width[i], 0.0) - nearest

        def chain(start: float, i: int = i, a: float = a, b: float = b) -> tuple[list[float], list[float]]:
            first = float(np.log(density[i])) + low * (start - a)
            end = min(start + width[i], b)
            return [a, start, end, b], [
                float(np.log(density[i])), first, float(np.log(density[i + 1])) - low * (b - end),
                float(np.log(density[i + 1])),
            ]  # fmt: skip

        def excess(shift: float, i: int = i, a: float = a) -> float:
            total = 0.0
            points, levels = chain(a + shift, i)
            for p, q, u, v in zip(points[:-1], points[1:], levels[:-1], levels[1:], strict=True):
                if q > p:
                    t0, t1 = np.expm1(p), np.expm1(q)
                    t = t0 + (t1 - t0) * _X
                    dark = np.exp(u + (v - u) * (np.log1p(t) - p) / (q - p))
                    total += (t1 - t0) * float(np.sum(_W * (np.asarray(expansion_set.known_density(t)) + dark) ** -0.5))
            return total - segment[i]

        if excess(nearest) >= 0.0:
            shift = nearest
        elif excess(room) <= 0.0:
            shift = room
        else:
            shift = float(brentq(excess, nearest, room, xtol=1e-14))
        points, levels = chain(a + shift, i)
        corner += points[1:]
        height += levels[1:]
    if expansion_set.last_redshift is not None:
        far = float(point[-1] - np.sum(segment))
        turn, level = _ramp_beyond(expansion_set, corner[-1], height[-1], far)
        if beside and level > height[-1]:
            corner += [turn + beside, turn + beside]
            height += [height[-1] + low * beside, level + low * beside]
        elif turn > corner[-1]:
            corner.append(turn)
            height.append(level)
    return RampHistory(np.expm1(np.array(corner)), np.exp(np.array(height)), low, expansion_set.known_density)


def _ramp_beyond(expansion_set: ExpansionSet, begin: float, height: float, far: float) -> tuple[float, float]:
    """End of a ramp at the last node, ln(1 + z) and ln X, for a comoving distance from there to the last redshift."""
    assert expansion_set.last_redshift is not None
    low, high, end = expansion_set.low, expansion_set.high, float(np.log1p(expansion_set.last_redshift))

    def distance(turn: float, level: float) -> float:
        total = 0.0
        for p, q, start, exponent in ((begin, turn, height, high), (turn, end, level - low * (turn - begin), low)):
            if q > p:
                edges = np.linspace(p, q, 41)
                y = (edges[:-1, None] + np.diff(edges)[:, None] * _X).ravel()
                weight = (np.diff(edges)[:, None] * _W).ravel() * np.exp(y)
                dark = np.exp(start + exponent * (y - begin))
                total += float(np.sum(weight * (np.asarray(expansion_set.known_density(np.expm1(y))) + dark) ** -0.5))
        return total

    longest = distance(begin, height)
    if far > longest * (1.0 + 1e-7):
        raise ValueError("the point is not in the set")
    if far > longest * (1.0 - 1e-10):
        return begin, height
    if np.isfinite(high):
        if far < distance(end, height + high * (end - begin)) * (1.0 - 1e-7):
            raise ValueError("the point is not in the set")

        def excess(turn: float) -> float:
            return distance(turn, height + high * (turn - begin)) - far

        turn = float(brentq(excess, begin, end, xtol=1e-14)) if excess(end) < 0.0 else end
        return turn, height + high * (turn - begin)
    if far <= 0.0:
        raise ValueError("the point is not in the set")
    step = 1.0
    while distance(begin, height + step) > far:
        step *= 2.0
    return begin, height + float(brentq(lambda s: distance(begin, height + s) - far, 0.0, step, xtol=1e-14))
