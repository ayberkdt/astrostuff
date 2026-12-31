"""Topological degree of planar vector fields: winding numbers, indices of zeros, and a completeness check.

A continuous field v(x, y) that does not vanish on a closed curve turns by a whole number of full turns when the
curve is run through once in the positive sense: the winding number w. It does not change under any deformation of
the field or of the curve that lets no zero cross the curve, and it equals the sum of the indices of the zeros
inside: +1 for a node, a focus, a centre, a maximum or a minimum, -1 for a saddle. Fixed points of a dynamical
system, critical points of a potential and light rings of a spacetime are zeros of such fields, so the winding
number of the boundary says what the indices of all of them must add up to. ``find_zeros`` uses this: it reports
the zeros it found together with the total that the boundary demands. A difference proves that a zero is missing;
agreement leaves open only a missing group whose indices add up to zero.

Sources: Cunha and Herdeiro [CunhaHerdeiro2020] (arXiv:2003.06445), Eq. (3) and the text after it, for the winding
number and the sum rule; Cunha, Berti and Herdeiro [CunhaBertiHerdeiro2017] (arXiv:1708.04211), Eq. (9), for the
index as the sign of the Jacobian determinant (the Brouwer degree). Both use it for light rings; nothing in the
two statements depends on that. The subdivision of the curve and the certificate are derivations of this project.

Numerical method. The curve is a closed polygon. Every edge is divided until the turn of the field between
neighbouring points is small, and the turns (principal values of the angle, from cross and dot products) are
added. Without further knowledge of the field this is sampling: a feature narrower than the spacing of the points
can be missed. With a Lipschitz constant K of the field on the curve, |v(p) - v(q)| <= K |p - q|, it is a proof:
if K |p - q| < |v(p)|, then v on the whole segment from p to q stays within a distance |v(p)| of v(p), hence in
the open half plane around v(p); it does not vanish there and turns by less than a quarter of a full turn, so the
principal value is the true turn. The segments are divided until this holds for each of them, and the result is
marked ``certified``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core._differentiation import Method, jacobian

Array = NDArray[np.float64]
PlanarField = Callable[[Array], ArrayLike]

_MAX_TURN = 0.25 * np.pi  # largest turn between neighbouring points that is accepted without a certificate
_MAX_DEPTH = 40  # halvings of a segment before the field is taken to vanish on the contour
_DEGENERATE = 1e-7  # |det J| below this fraction of |row 1| |row 2| does not decide the index


class ContourError(ValueError):
    """The field vanishes on the contour, or its turn along the contour cannot be resolved."""


@dataclass(frozen=True, slots=True)
class Winding:
    """Winding number of a field along a closed polygon, with what it rests on.

    Attributes
    ----------
    number : int
        Full turns of the field, positive in the positive (anticlockwise) sense.
    certified : bool
        True if a Lipschitz constant was given and every segment satisfied the condition of the module docstring.
    largest_turn_rad : float
        Largest turn between two neighbouring points [rad].
    smallest_norm : float
        Smallest |v| met on the contour divided by the largest one: a small value means a zero close to it.
    evaluations : int
        Number of evaluations of the field.
    """

    number: int
    certified: bool
    largest_turn_rad: float
    smallest_norm: float
    evaluations: int


@dataclass(frozen=True, slots=True)
class ZeroCensus:
    """Zeros of a field in a rectangle and the total that the boundary demands.

    Attributes
    ----------
    zeros : ndarray, shape (k, 2)
        The zeros found, ordered by x and then y.
    indices : tuple of int
        Their indices.
    boundary : Winding
        Winding number of the boundary of the rectangle.
    balanced : bool
        ``sum(indices) == boundary.number``. False proves that a zero is missing.
    """

    zeros: Array
    indices: tuple[int, ...]
    boundary: Winding
    balanced: bool


def _evaluate(field: PlanarField, point: Array) -> Array:
    value = np.asarray(field(point), dtype=float)
    if value.shape != (2,):
        raise ValueError(f"the field must return two components, got shape {value.shape}")
    return value


def _turn(a: Array, b: Array) -> float:
    """Principal value of the angle from a to b."""
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def _polygon(contour: ArrayLike) -> Array:
    points = np.asarray(contour, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("the contour must be an array of shape (n, 2)")
    if points.shape[0] > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if points.shape[0] < 3 or not np.all(np.isfinite(points)):
        raise ValueError("the contour needs at least three finite vertices")
    return points


def _circle(center: Array, radius: float, vertices: int = 24) -> Array:
    phase = 2.0 * np.pi * np.arange(vertices) / vertices
    return center + radius * np.stack([np.cos(phase), np.sin(phase)], axis=1)


@source(
    "CunhaHerdeiro2020",
    where="Eq. (3) and the paragraphs after it: the closed-loop integral of dOmega equals 2 pi w; deforming the curve "
    "without crossing a zero does not change w; the total w is the sum of the charges inside",
    status="read",
    note="the adaptive subdivision and the Lipschitz certificate are derivation in this project (module docstring)",
)
def winding_number(
    field: PlanarField,
    contour: ArrayLike,
    *,
    samples_per_edge: int = 16,
    lipschitz: float | None = None,
) -> Winding:
    """Count the full turns of a planar field along a closed polygon: w = (1 / 2 pi) (closed integral of d Omega).

    Omega is the direction of the field, v = |v| (cos Omega, sin Omega).

    Parameters
    ----------
    field : callable
        ``field(x) -> (v_1, v_2)`` for a point ``x`` of shape (2,).
    contour : array_like, shape (n, 2)
        Vertices of a closed polygon in the order of travel; the last vertex is joined to the first. Anticlockwise
        order is the positive sense. The polygon may have any shape that does not touch a zero.
    samples_per_edge : int, optional
        Segments into which every edge is divided before the adaptive division begins.
    lipschitz : float, optional
        A constant K with |field(p) - field(q)| <= K |p - q| for all points of the contour. With it the result is
        a proof up to the rounding of the field values, and ``certified`` is True. K is taken on trust.

    Returns
    -------
    Winding
        The number and the evidence for it.

    Raises
    ------
    ContourError
        If the field vanishes on the contour or keeps turning on segments that were halved forty times.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (3).

    Validity
    --------
    The field must be continuous and non-zero on the contour. Without ``lipschitz`` a feature narrower than an
    edge divided by twice ``samples_per_edge`` can be missed.

    Verification
    ------------
    tests/unit/test_degree.py: z^n and its conjugate, roots of random polynomials inside a random polygon (argument
    principle), invariance under deformation of the contour, the certificate against a field with a hidden turn.
    """
    vertices = _polygon(contour)
    if samples_per_edge < 1:
        raise ValueError("samples_per_edge must be at least 1")
    if lipschitz is not None and not (np.isfinite(lipschitz) and lipschitz > 0.0):
        raise ValueError("lipschitz must be a positive number")
    fractions = np.arange(samples_per_edge) / samples_per_edge
    edges = np.roll(vertices, -1, axis=0) - vertices
    points = (vertices[:, None, :] + fractions[None, :, None] * edges[:, None, :]).reshape(-1, 2)
    values = [_evaluate(field, p) for p in points]
    count = len(values)
    norms = [float(np.hypot(*v)) for v in values]
    total, largest_turn = 0.0, 0.0
    smallest, largest = min(norms), max(norms)

    def refuse(point: Array, reason: str) -> ContourError:
        return ContourError(f"{reason} near ({point[0]:.6g}, {point[1]:.6g}): move the contour away from the zero")

    for i in range(len(points)):
        j = (i + 1) % len(points)
        stack = [(points[i], values[i], points[j], values[j], 0)]
        while stack:
            p, vp, q, vq, depth = stack.pop()
            np_, nq = float(np.hypot(*vp)), float(np.hypot(*vq))
            if not (np.isfinite(np_) and np.isfinite(nq)) or np_ == 0.0 or nq == 0.0:
                raise refuse(p if not np_ > 0.0 else q, "the field vanishes or is not finite")
            middle = 0.5 * (p + q)
            vm = _evaluate(field, middle)
            count += 1
            nm = float(np.hypot(*vm))
            if not np.isfinite(nm) or nm == 0.0:
                raise refuse(middle, "the field vanishes or is not finite")
            smallest, largest = min(smallest, nm), max(largest, nm)
            first, second = _turn(vp, vm), _turn(vm, vq)
            if lipschitz is None:
                accepted = max(abs(first), abs(second)) <= _MAX_TURN and abs(first + second - _turn(vp, vq)) < 1e-9
            else:
                reach = lipschitz * 0.5 * float(np.hypot(*(q - p)))
                accepted = reach < max(np_, nm) and reach < max(nm, nq)
            if accepted:
                total += first + second
                largest_turn = max(largest_turn, abs(first), abs(second))
                continue
            if depth >= _MAX_DEPTH:
                raise refuse(middle, "the turn of the field is not resolved")
            stack.append((middle, vm, q, vq, depth + 1))
            stack.append((p, vp, middle, vm, depth + 1))
    turns = total / (2.0 * np.pi)
    number = round(turns)
    if abs(turns - number) > 1e-6:
        raise ContourError(f"the field does not return to itself along the contour ({turns:.6f} turns)")
    return Winding(number, lipschitz is not None, largest_turn, smallest / largest, count)


@source(
    "CunhaBertiHerdeiro2017",
    where="text before Eq. (9) and Eq. (9): deg(f) = sum over the zeros of sign(J_n), J_n = det(df/dx) at the zero",
    status="read",
    note="the source applies it to the gradient field of a potential; the statement is for any smooth map",
)
def jacobian_index(field: PlanarField, zero: ArrayLike, method: Method = "complex") -> int:
    """Compute the index of a non-degenerate zero as the sign of the Jacobian determinant: w = sign det(dv/dx).

    Parameters
    ----------
    field : callable
        ``field(x) -> (v_1, v_2)``; complex safe for ``method="complex"``.
    zero : array_like, shape (2,)
        The zero. The function does not check that the field vanishes there.
    method : {"complex", "finite"}, optional
        Differentiation method of ``kozmos.core._differentiation``.

    Returns
    -------
    int
        +1 (node, focus, centre, extremum) or -1 (saddle).

    Raises
    ------
    ValueError
        If the determinant is below 1e-7 of the product of the lengths of its rows: the zero is degenerate and
        its index is not given by the linear part. Use ``zero_index``.

    References
    ----------
    [CunhaBertiHerdeiro2017] Eq. (9).

    Validity
    --------
    Non-degenerate zeros of a differentiable field.

    Verification
    ------------
    tests/unit/test_degree.py: against the winding number for random linear fields; a degenerate zero is refused.
    """
    point = np.asarray(zero, dtype=float)
    if point.shape != (2,):
        raise ValueError("zero must have shape (2,)")
    j = jacobian(field, point, method)
    if j.shape != (2, 2):
        raise ValueError("the field must return two components")
    determinant = float(j[0, 0] * j[1, 1] - j[0, 1] * j[1, 0])
    scale = float(np.hypot(*j[0]) * np.hypot(*j[1]))
    if not abs(determinant) > _DEGENERATE * scale:
        raise ValueError("the zero is degenerate (vanishing Jacobian determinant): use zero_index")
    return 1 if determinant > 0.0 else -1


@source(
    "CunhaHerdeiro2020",
    where="text after Eq. (3): when the curve encloses a single zero, the integer w is its topological charge",
    status="read",
)
def zero_index(field: PlanarField, zero: ArrayLike, radius: float, *, lipschitz: float | None = None) -> int:
    """Compute the index of an isolated zero as the winding number of a small circle around it.

    Works for degenerate zeros too (a dipole has the index 2, a monkey saddle -2).

    Parameters
    ----------
    field : callable
        ``field(x) -> (v_1, v_2)``.
    zero : array_like, shape (2,)
        The zero.
    radius : float
        Radius of the circle, in the unit of the coordinates. No other zero may lie inside.
    lipschitz : float, optional
        As in ``winding_number``.

    Returns
    -------
    int
        The index.

    Raises
    ------
    ContourError
        If the circle of half the radius gives another number: there is another zero between the two circles.

    References
    ----------
    [CunhaHerdeiro2020] Eq. (3).

    Validity
    --------
    As ``winding_number``. The comparison with the smaller circle detects one further zero, not a pair whose
    indices cancel.

    Verification
    ------------
    tests/unit/test_degree.py: z^n, conjugate z^n, the dipole; two zeros inside the circle are refused.
    """
    center = np.asarray(zero, dtype=float)
    if center.shape != (2,):
        raise ValueError("zero must have shape (2,)")
    if not radius > 0.0:
        raise ValueError("radius must be positive")
    outer, inner = (
        winding_number(field, _circle(center, r), samples_per_edge=2, lipschitz=lipschitz).number
        for r in (radius, 0.5 * radius)
    )
    if outer != inner:
        raise ContourError(f"the index changes from {inner} to {outer} between radius/2 and radius: another zero")
    return outer


def _newton(field: PlanarField, start: Array, size: Array, method: Method) -> Array | None:
    """Damped Newton iteration from ``start``; None if it does not settle. ``size`` scales the coordinates."""
    x = start.copy()
    try:
        value = _evaluate(field, x)
        norm = float(np.hypot(*value))
        for _ in range(60):
            if norm == 0.0:
                return x
            j = jacobian(field, x, method, check=False)
            step = np.linalg.solve(j, -value)
            if not np.all(np.isfinite(step)):
                return None
            factor = min(1.0, 0.5 / max(float(np.max(np.abs(step) / size)), 1e-300))
            for _ in range(30):
                trial = x + factor * step
                trial_value = _evaluate(field, trial)
                trial_norm = float(np.hypot(*trial_value))
                if np.isfinite(trial_norm) and trial_norm < norm:
                    break
                factor *= 0.5
            else:
                break
            moved = float(np.max(np.abs(trial - x) / size))
            x, value, norm = trial, trial_value, trial_norm
            if moved < 1e-13:
                break
        # settled: the last full Newton step is at the rounding level of the coordinates
        step = np.linalg.solve(jacobian(field, x, method, check=False), -_evaluate(field, x))
        return x if float(np.max(np.abs(step) / size)) < 1e-8 else None
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None


@source(
    "CunhaHerdeiro2020",
    where="text after Eq. (3): for any curve C the total w is the sum of the individual charges within C",
    status="read",
    note="the search (sign changes on a grid, damped Newton) and the use of the sum rule as a test of completeness are "
    "this project's",
)
def find_zeros(
    field: PlanarField,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    cells: int = 16,
    refinements: int = 3,
    method: Method = "complex",
    lipschitz: float | None = None,
) -> ZeroCensus:
    """Find the zeros of a planar field in a rectangle and compare their indices with the winding of the boundary.

    Parameters
    ----------
    field : callable
        ``field(x) -> (v_1, v_2)``; complex safe for ``method="complex"``.
    x_range, y_range : tuple of float
        The rectangle. The field must not vanish on its boundary.
    cells : int, optional
        Cells per side of the first grid.
    refinements : int, optional
        How often the number of cells is doubled while the census is not balanced.
    method : {"complex", "finite"}, optional
        Differentiation method for Newton's iteration and the indices.
    lipschitz : float, optional
        As in ``winding_number``, for the boundary.

    Returns
    -------
    ZeroCensus
        The zeros, their indices, the winding of the boundary and whether they agree.

    Raises
    ------
    ContourError
        If the field vanishes on the boundary of the rectangle.

    References
    ----------
    [CunhaHerdeiro2020] text after Eq. (3).

    Validity
    --------
    ``balanced = False`` proves that a zero is missing (or that a degenerate one was given a wrong index).
    ``balanced = True`` proves nothing about groups of zeros whose indices add up to zero, such as a node and a
    saddle that have just separated: increase ``cells`` to look for them.

    Verification
    ------------
    tests/unit/test_degree.py: the example of [CunhaBertiHerdeiro2017] Fig. 1 (no critical point for a = -2, a
    maximum and a saddle for a = 1), roots of random polynomials; tests/unit/test_scalar_field_topology.py: the
    fixed points of the exponential quintessence potential.
    """
    (x0, x1), (y0, y1) = (tuple(map(float, x_range)), tuple(map(float, y_range)))
    if not (x1 > x0 and y1 > y0):
        raise ValueError("the ranges must be increasing")
    size = np.array([x1 - x0, y1 - y0])
    boundary = winding_number(field, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], samples_per_edge=32, lipschitz=lipschitz)
    zeros: list[Array] = []

    def add(start: Array) -> None:
        zero = _newton(field, start, size, method)
        if zero is None or not (x0 < zero[0] < x1 and y0 < zero[1] < y1):
            return
        if all(float(np.max(np.abs(zero - other) / size)) > 1e-7 for other in zeros):
            zeros.append(zero)

    def around(i: int) -> int:
        """The index from a circle that stays away from the other zeros and from the boundary."""
        zero = zeros[i]
        others = [float(np.hypot(*(zero - o))) for k, o in enumerate(zeros) if k != i]
        walls = [zero[0] - x0, x1 - zero[0], zero[1] - y0, y1 - zero[1]]
        return zero_index(field, zero, 0.25 * min([*others, *walls]))

    def indices() -> tuple[int, ...]:
        found = []
        for i, zero in enumerate(zeros):
            try:
                found.append(jacobian_index(field, zero, method))
            except ValueError:
                found.append(around(i))
        if sum(found) != boundary.number:  # a zero of higher order that was met a little beside itself looks simple
            with contextlib.suppress(ContourError):  # one that is still missing may disturb the circles
                found = [around(i) for i in range(len(zeros))]
        return tuple(found)

    for level in range(refinements + 1):
        n = cells * 2**level
        xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
        grid = np.array([[_evaluate(field, np.array([x, y])) for y in ys] for x in xs])
        corners = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]])
        changes = np.all((np.min(corners, axis=0) <= 0.0) & (np.max(corners, axis=0) >= 0.0), axis=-1)
        norms = np.hypot(grid[..., 0], grid[..., 1])
        padded = np.pad(norms, 1, constant_values=np.inf)
        neighbours = np.min(
            [padded[1 + i : n + 2 + i, 1 + j : n + 2 + j] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)],
            axis=0,
        )
        for i, j in np.argwhere(changes):
            add(np.array([0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])]))
        for i, j in np.argwhere(norms <= neighbours):  # local minima of |v|: zeros where no component changes sign
            add(np.array([xs[i], ys[j]]))
        zeros.sort(key=lambda z: (z[0], z[1]))
        charge = indices()
        if sum(charge) == boundary.number:
            break
    return ZeroCensus(np.array(zeros).reshape(-1, 2), charge, boundary, sum(charge) == boundary.number)
