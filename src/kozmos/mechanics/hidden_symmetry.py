"""Integrals of motion of a mechanical system, found by turning its trajectories into geodesics.

``symmetry.generalized_symmetries`` looks for conserved quantities inside a family of polynomials in the coordinates. Here
nothing has to be assumed about the coordinates: the question is how many quantities polynomial in the momenta a system
H = T + V conserves, whatever functions of the position their coefficients are.

Eisenhart's lift answers it ([Cariglia2014] section IV.B). One coordinate y is added with the metric

    ds^2 = g_ij dq^i dq^j + dy^2 / (2 V),        H = (1/2) g^{ij} p_i p_j + V p_y^2.

p_y is conserved, and for p_y = 1 the geodesics of this metric are the trajectories of the system. A polynomial integral
of degree d, K = sum_i K_(i) with K_(i) of degree i, becomes the homogeneous sum_i K_(i) p_y^{d-i}, that is a Killing tensor
of valence d, and every Killing tensor that does not depend on y comes from an integral. ``kozmos.relativity.killing``
counts and constructs these. A vector potential A_i is included by writing dy + A_i dq^i instead of dy.

A constant added to V changes neither the motion nor the integrals; it is chosen so that V does not vanish near the point.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.taylor import taylor_coefficients
from kozmos.relativity.killing import KillingSearch, killing_tensors

Array = NDArray[np.float64]
Potential = Callable[[NDArray], ArrayLike]


@dataclass(frozen=True, slots=True)
class PolynomialIntegrals:
    """Integrals of motion that are polynomials of degree at most ``degree`` in the momenta.

    Attributes
    ----------
    degree : int
        Highest degree in the momenta.
    dimension : int
        Number of linearly independent integrals; the constant 1 is one of them.
    reducible : int
        How many of these are known beforehand: the constant, the momenta of ignorable coordinates, the energy, and what
        follows from integrals of lower degree by products and sums. The integrals are ordered: numbers 0 to ``reducible`` - 1
        span these, the remaining ones are new.
    search : KillingSearch
        The search in the lifted space, with the accuracy of the count.
    """

    degree: int
    dimension: int
    reducible: int
    search: KillingSearch

    @property
    def irreducible(self) -> int:
        """Integrals of this degree that are not known beforehand."""
        return self.dimension - self.reducible

    def value(self, index: int, q: ArrayLike, p: ArrayLike) -> float:
        """Value of integral number ``index`` for the momenta p at a position q near the point of the search."""
        return self.search.conserved(index, np.append(np.asarray(q, dtype=float), 0.0), np.append(p, 1.0))


@source(
    "Cariglia2014",
    where="Section IV.B, Eq. (177): the metric with one more coordinate; Eq. (145), (147) for the momenta p_i - A_i "
    "(arXiv:1411.1262 pages 25 and 22)",
    status="read",
    note="the source gives this lift without a vector potential; dy + A_i dq^i in place of dy is this project's",
)
def lifted_metric(
    potential: Potential,
    *,
    kinetic_metric: Callable[[NDArray], ArrayLike] | None = None,
    vector_potential: Callable[[NDArray], ArrayLike] | None = None,
    offset: float = 0.0,
) -> Callable[[NDArray], NDArray]:
    """Return the metric whose geodesics are the trajectories of H = g^{ij} (p_i - A_i) (p_j - A_j) / 2 + V.

    ds^2 = g_ij dq^i dq^j + (dy + A_i dq^i)^2 / (2 (V + offset))

    Parameters
    ----------
    potential : callable
        ``potential(q)`` with q of shape (n,): potential energy per unit mass.
    kinetic_metric : callable, optional
        ``kinetic_metric(q)``, the matrix g_ij of the kinetic energy g_ij dq^i/dt dq^j/dt / 2; default the unit matrix.
    vector_potential : callable, optional
        ``vector_potential(q)``, the components A_i (charge over mass included); default none.
    offset : float, optional
        Constant added to the potential.

    Returns
    -------
    callable
        ``metric(x)`` for x = (q, y) of shape (n + 1,). It does not depend on y.

    References
    ----------
    [Cariglia2014] Eq. (177), (145).

    Validity
    --------
    Where potential + offset does not vanish. The metric is positive definite where it is positive.

    Verification
    ------------
    tests/unit/test_hidden_symmetry.py: the Hamiltonian of the geodesics with p_y = 1 is the one given.
    """

    def metric(x: NDArray) -> NDArray:
        q = x[:-1]
        n = len(q)
        kinetic = np.eye(n) if kinetic_metric is None else np.asarray(kinetic_metric(q))
        u = 0.5 / (potential(q) + offset)
        a = np.zeros(n) if vector_potential is None else np.asarray(vector_potential(q))
        out = np.zeros((n + 1, n + 1), dtype=np.result_type(x, kinetic, a, float))
        for i in range(n):
            for j in range(n):
                out[i, j] = kinetic[i, j] + a[i] * a[j] * u
            out[i, n] = out[n, i] = a[i] * u
        out[n, n] = u
        return out

    return metric


def _offset(potential: Potential, q0: Array, kinetic: Array) -> float:
    """Constant that makes V + offset as large as its changes over the length on which V changes."""
    values, vectors = np.linalg.eigh(kinetic)
    frame = vectors / np.sqrt(np.abs(values))
    exponents, c = taylor_coefficients(lambda y: potential(q0 + frame @ y), np.zeros(q0.size), 5)
    degree = exponents.sum(axis=1)
    size = np.array([np.linalg.norm(c[..., degree == m]) for m in range(6)])
    present = [m for m in range(1, 6) if size[m] > 1e-12 * max(float(size[1:].max()), 1e-300)]
    if not present:
        return 1.0 - float(size[0])
    first = present[0]
    length = min(((size[first] / size[m]) ** (1.0 / (m - first)) for m in present[1:]), default=1.0)
    return float(size[first] * length**first - np.real(potential(q0)))


@source(
    "Cariglia2014",
    where="Section IV.B, Eq. (180)-(185): a polynomial integral of degree p and a Killing tensor of rank p are the same thing "
    "(arXiv:1411.1262 pages 25-26)",
    status="read",
)
def polynomial_integrals(
    potential: Potential,
    q0: ArrayLike,
    degree: int = 2,
    *,
    kinetic_metric: Callable[[NDArray], ArrayLike] | None = None,
    vector_potential: Callable[[NDArray], ArrayLike] | None = None,
    ignorable: tuple[int, ...] = (),
    max_order: int = 20,
    extra: int = 0,
) -> PolynomialIntegrals:
    """Count and construct the integrals of motion of H = T + V that are polynomials in the momenta.

    Parameters
    ----------
    potential : callable
        ``potential(q)`` with q of shape (n,): potential energy per unit mass, written with operations that
        ``kozmos.core.taylor`` supports.
    q0 : array_like, shape (n,)
        Position around which everything is expanded. Avoid symmetric places.
    degree : int, optional
        Highest degree in the momenta, default 2.
    kinetic_metric : callable, optional
        Matrix g_ij(q) of the kinetic energy, for curvilinear coordinates; default the unit matrix.
    vector_potential : callable, optional
        Components A_i(q), for a magnetic field or a rotating frame; default none.
    ignorable : tuple of int, optional
        Coordinates on which nothing depends (checked) and on which the integrals shall not depend either.
    max_order, extra : int, optional
        As in ``killing.killing_tensors``.

    Returns
    -------
    PolynomialIntegrals

    Raises
    ------
    kozmos.relativity.killing.KillingResolutionError
        If the rounding errors do not allow a decision.

    References
    ----------
    [Cariglia2014] Eq. (177)-(185).

    Validity
    --------
    Integrals that do not depend on time explicitly. The count is that of ``killing.killing_tensors``: an upper bound, exact
    at almost every point. That there is none up to some degree is a result of numerical linear algebra with a known margin,
    not a proof (``mechanics.integrability`` has one), and says nothing about higher degrees or integrals that are not
    polynomials.

    Verification
    ------------
    tests/unit/test_hidden_symmetry.py: the Runge-Lenz vector, the Toda chain, all seven integrable Henon-Heiles systems of
    [Conte2005], two fixed centres, a charged particle in a trap with integrals of degree two and four
    ([Cariglia2014] Eq. (100)-(104)).
    """
    q0 = np.asarray(q0, dtype=float)
    if q0.ndim != 1:
        raise ValueError("the position must be an array of shape (n,)")
    if degree < 1:
        raise ValueError("the degree must be at least 1")
    n = q0.size
    kinetic = np.eye(n) if kinetic_metric is None else np.asarray(kinetic_metric(q0), dtype=float)
    metric = lifted_metric(
        potential,
        kinetic_metric=kinetic_metric,
        vector_potential=vector_potential,
        offset=_offset(potential, q0, kinetic),
    )
    cyclic = (n, *(c % n for c in ignorable))
    search = killing_tensors(metric, np.append(q0, 0.0), degree, ignorable=cyclic, max_order=max_order, extra=extra)
    return PolynomialIntegrals(degree, search.dimension, search.reducible, search)
