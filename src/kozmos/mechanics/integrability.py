"""Is there a further integral of motion? A proof for polynomials in the momenta, up to a degree that can be chosen.

A mechanical system with n degrees of freedom is integrable if it has n independent conserved quantities in involution; its
orbits are then regular. Without them orbits can be chaotic. To show that an integral exists one writes it down. To show that
none exists is harder, and a computer that finds nothing in floating point has not shown it.

For integrals that are polynomials in the momenta the question can be settled degree by degree. The trajectories of

    H = g^{ij}(q) p_i p_j / 2 + V(q)

are geodesics of a space with one more dimension (the lift of Eisenhart, ``hidden_symmetry.lifted_metric``), and an integral of
degree d is a Killing tensor of valence d of that space. ``kozmos.relativity.killing_exact`` bounds their number by exact
arithmetic. If the bound equals the number of polynomials in H and the momenta of the cyclic coordinates, there is no other
integral of degree up to d: neither one that is known to somebody nor one that nobody has found.

The statement covers functions that are polynomials in p with any smooth coefficients in q, defined in any open set, for the
given values of the parameters and, if V depends analytically on a parameter, for all but isolated values. It does not cover
integrals that are not polynomials in p, such as formal series or the approximate third integral of most galactic orbits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.finite_field import FIELD_PRIMES, IrrationalValueError, ModularSeries, modular_variables, residue
from kozmos.mechanics.hidden_symmetry import Potential, lifted_metric
from kozmos.relativity.killing_exact import KillingBound, killing_tensor_bound


@dataclass(frozen=True)
class IntegralBound:
    """Upper bound for the number of integrals of motion that are polynomials in the momenta.

    Attributes
    ----------
    degree : int
        Highest degree in the momenta.
    bound : int
        No more than this many linearly independent integrals of degree up to ``degree`` exist (constants included).
    known : int
        Number of independent polynomials in H and the cyclic momenta of degree up to ``degree``.
    search : KillingBound
        The computation in the lifted space.
    """

    degree: int
    bound: int
    known: int
    search: KillingBound

    @property
    def undecided(self) -> int:
        """How many further integrals are not excluded."""
        return self.bound - self.known

    @property
    def excluded(self) -> bool:
        """True if it is proved that no further polynomial integral of this degree or a lower one exists."""
        return self.bound == self.known


@source(
    "Cariglia2014",
    where="Section IV.B, Eq. (177), (180)-(185): integrals of degree d are Killing tensors of rank d of the lifted metric "
    "(arXiv:1411.1262 pages 25-26)",
    status="read",
)
@source(
    "KruglikovMatveev2012",
    where="Section 2: an upper bound from the prolongation at one point (arXiv:1111.4690 pages 2-6)",
    status="read",
)
def polynomial_integral_bound(
    potential: Potential,
    q0: Sequence[Any],
    degree: int = 2,
    *,
    kinetic_metric: Callable[[NDArray], ArrayLike] | None = None,
    vector_potential: Callable[[NDArray], ArrayLike] | None = None,
    ignorable: tuple[int, ...] = (),
    max_order: int | None = None,
) -> IntegralBound:
    """Bound the number of integrals of motion that are polynomials in the momenta, without rounding.

    I = sum_{k <= d} I^{i...j}(q) p_i ... p_j,  {I, H} = 0,  H = g^{ij} (p_i - A_i) (p_j - A_j) / 2 + V

    Parameters
    ----------
    potential : callable
        ``potential(q)`` with q of shape (n,), written with numpy operations; parameters are integers, short binary
        fractions or ``kozmos.core.finite_field.ExactNumber``.
    q0 : sequence of int, Fraction or RationalAngle, length n
        Point at which the potential is analytic, not on an axis or plane of symmetry. If the square roots in the
        potential are rational there, no branch has to be chosen.
    degree : int, optional
        Highest degree in the momenta, default 2.
    kinetic_metric, vector_potential : callable, optional
        As in ``hidden_symmetry.lifted_metric``.
    ignorable : tuple of int, optional
        Cyclic coordinates; the integrals counted commute with their momenta.
    max_order : int, optional
        As in ``killing_exact.killing_tensor_bound``.

    Returns
    -------
    IntegralBound
        ``excluded`` is True if it is proved that there are only the polynomials in H and the cyclic momenta.

    Raises
    ------
    IrrationalValueError
        If a square root at the point exists modulo none of the primes; choose another point.

    References
    ----------
    [Cariglia2014] section IV.B; [KruglikovMatveev2012] section 2.

    Validity
    --------
    As ``killing_exact.killing_tensor_bound``. A constant added to the potential changes nothing, so that logarithms are
    allowed.

    Verification
    ------------
    tests/unit/test_integrability.py: of the potentials of Henon-Heiles type exactly the seven integrable ones of
    [Conte2005] are left; the isotropic oscillator and the Kepler problem; agreement with ``polynomial_integrals``.
    """
    n = len(list(q0))
    cyclic = tuple(c % n for c in ignorable)
    problem: Exception | None = None
    for prime in FIELD_PRIMES:
        try:
            value = potential(modular_variables(q0, 0, prime))
            start = int(value.coefficients[0]) if isinstance(value, ModularSeries) else residue(value, prime)
            offset = 1 if (start + 1) % prime else 2  # the lifted metric is singular where V + offset vanishes
            metric = lifted_metric(
                potential, kinetic_metric=kinetic_metric, vector_potential=vector_potential, offset=offset
            )
            search = killing_tensor_bound(
                metric, [*q0, 0], degree, ignorable=(*cyclic, n), max_order=max_order, prime=prime
            )
            return IntegralBound(degree, search.bound, search.known, search)
        except IrrationalValueError as error:
            problem = error
    assert problem is not None
    raise problem


@source(
    "Markakis2014",
    where="Sections 2.1-2.5: invariants polynomial in the momenta that commute with L_z (arXiv:1202.5228 pages 3-5)",
    status="read",
    note="the source solves the equations by hand for degrees 2 and 4; here any degree, as a bound in exact arithmetic",
)
def axisymmetric_integral_bound(
    potential: Callable[[Any, Any], Any], radius: Any, height: Any, degree: int = 2, *, max_order: int | None = None
) -> IntegralBound:
    """Bound the number of polynomial integrals of motion in an axisymmetric potential Phi(R, z), without rounding.

    H = (p_R^2 + p_z^2 + L_z^2 / R^2) / 2 + Phi(R, z);  known: the polynomials in H and L_z

    Parameters
    ----------
    potential : callable
        ``potential(radius, height)``, as in ``axisymmetric.axisymmetric_integrals``.
    radius, height : int or Fraction
        Point around which the potential is expanded, neither on the axis nor in the plane of symmetry.
    degree : int, optional
        Highest degree in the momenta, default 2.
    max_order : int, optional
        As in ``polynomial_integral_bound``.

    Returns
    -------
    IntegralBound
        ``excluded`` is True if it is proved that there is no third integral of this form.

    References
    ----------
    [Markakis2014] sections 2 and 3.

    Validity
    --------
    As ``polynomial_integral_bound``. Degrees of 10 and more take seconds to minutes.

    Verification
    ------------
    tests/unit/test_integrability.py: the separable potentials keep a third integral of degree 2 and the others none, as
    ``axisymmetric_integrals`` finds in floating point.
    """

    def kinetic(q: NDArray) -> NDArray:
        out = np.zeros((3, 3), dtype=object)
        out[0, 0] = out[1, 1] = 1
        out[2, 2] = q[0] ** 2
        return out

    return polynomial_integral_bound(
        lambda q: potential(q[0], q[1]),
        [radius, height, 0],
        degree,
        kinetic_metric=kinetic,
        ignorable=(2,),
        max_order=max_order,
    )
