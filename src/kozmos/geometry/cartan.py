"""Curvature from a moving frame, and the topological numbers that it integrates to.

A metric can be written as the square of n 1-forms, ds^2 = eta_ab e^a e^b. Cartan's equations

    d e^a + w^a_b ^ e^b = 0,   w_ab = - w_ba         (connection)
    R^a_b = d w^a_b + w^a_c ^ w^c_b                  (curvature)

give the same curvature as the Christoffel symbols, by another way, which makes them a check of
``kozmos.relativity.curvature``. Their second use is topology. Certain polynomials in the curvature 2-forms are closed, and their
integrals over a closed space do not depend on its shape:

- the Euler form integrates to the Euler number chi, the alternating sum of the Betti numbers: 2 for a sphere, 0 for a
  torus. For a surface this is the theorem of Gauss and Bonnet, chi = (1 / 2 pi) int K dA;
- the first Pontryagin form integrates to three times the signature of a space of four dimensions.

In Euclidean quantum gravity these numbers tell the sectors of black holes apart: chi = 2 for a black hole with a temperature
([GibbonsKallosh1995]). They are related to the index of vector fields (``kozmos.topology.degree``) and to the Chern
numbers of ``kozmos.topology.berry``, which are integrals of the curvature of other bundles.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.core.taylor import _algebra, taylor_variables
from kozmos.geometry.forms import DifferentialForm, _indices, _jet_of, _series_inverse, _sign, _slope_table

Array = NDArray[np.float64]
Coframe = Callable[[NDArray], ArrayLike]


class _Cartan:
    """Taylor coefficients of the connection and the curvature; the last evaluation is kept."""

    def __init__(self, coframe: Coframe, dimension: int, signs: Sequence[float] | None) -> None:
        self.coframe, self.n = coframe, dimension
        self.eta = np.ones(dimension) if signs is None else np.asarray(signs, dtype=float)
        if self.eta.shape != (dimension,) or np.any(np.abs(self.eta) != 1.0):
            raise ValueError("signs must contain one entry 1 or -1 for every dimension")
        self._last: dict[str, tuple] = {}

    def _kept(self, name: str, point: Array, order: int, make: Callable[[], NDArray]) -> NDArray:
        key = (point.tobytes(), order)
        if self._last.get(name, (None,))[0] != key:
            self._last[name] = (key, make())
        return self._last[name][1]

    def _einsum(self, order: int, rule: str, a: NDArray, b: NDArray) -> NDArray:
        """Contraction of two arrays of Taylor polynomials; the last axis holds the coefficients."""
        algebra = _algebra(self.n, order)
        left, right = rule.split("->")[0].split(",")
        out = rule.split("->")[1]
        product = np.einsum(f"{left}z,{right}z->{out}z", a[..., algebra.left], b[..., algebra.right])
        return np.add.reduceat(product, algebra.first, axis=-1)

    def connection(self, point: Array, order: int) -> NDArray:
        """w^a_{b m}, shape (n, n, n, N)."""

        def make() -> NDArray:
            n = self.n
            e = _jet_of(self.coframe, taylor_variables(point, order + 1), (n, n))
            places, factors = _slope_table(n, order)
            slope = np.stack([e[:, :, places[i]] * factors[i] for i in range(n)], axis=1)  # (a, m, k): d_m e^a_k
            e = e[..., : len(_algebra(n, order).exponents)]
            inverse = _series_inverse(n, order, e)  # (m, a)
            twist = slope - slope.transpose(0, 2, 1, 3)
            c = self._einsum(order, "amk,mb->abk", twist, inverse)
            c = self._einsum(order, "abk,kc->abc", c, inverse) * self.eta[:, None, None, None]
            # w_abc = (c_abc + c_bca - c_cab) / 2 from d e^a = (1/2) c^a_bc e^b ^ e^c
            w = 0.5 * (c + c.transpose(2, 0, 1, 3) - c.transpose(1, 2, 0, 3))
            return self._einsum(order, "abc,cm->abm", w, e) * self.eta[:, None, None, None]

        return self._kept("connection", point, order, make)

    def curvature(self, point: Array, order: int) -> NDArray:
        """R^a_{b m k}, shape (n, n, n, n, N)."""

        def make() -> NDArray:
            n = self.n
            w = self.connection(point, order + 1)
            places, factors = _slope_table(n, order)
            slope = np.stack([w[:, :, :, places[i]] * factors[i] for i in range(n)], axis=2)  # d_m w^a_bk
            w = w[..., : len(_algebra(n, order).exponents)]
            square = self._einsum(order, "acm,cbk->abmk", w, w)
            half = slope + square
            return half - half.transpose(0, 1, 3, 2, 4)

        return self._kept("curvature", point, order, make)

    def form(self, degree: int, pick: Callable[[Array, int], NDArray]) -> DifferentialForm:
        """Form whose tensor of Taylor coefficients (n, ..., n, N) is given."""
        rows = np.array(_indices(self.n, degree), dtype=np.int64).reshape(-1, degree)
        return DifferentialForm._made(self.n, degree, lambda x, m: pick(x, m)[tuple(rows.T)])


@source(
    "GibbonsKallosh1995",
    where="Eq. (8) and the spin connection 1-form (arXiv:hep-th/9407118 page 8)",
    status="read",
    note="w follows from d e^a + w^a_b ^ e^b = 0 without torsion and w_ab = -w_ba",
)
def connection_forms(
    coframe: Coframe, dimension: int, signs: Sequence[float] | None = None
) -> list[list[DifferentialForm]]:
    """Return the connection 1-forms of a frame.

    d e^a + w^a_b ^ e^b = 0,   eta_ac w^c_b + eta_bc w^c_a = 0

    Parameters
    ----------
    coframe : callable
        ``coframe(x)`` returns the matrix e^a_m of the n 1-forms e^a (rows a), so that g_mn = eta_ab e^a_m e^b_n.
    dimension : int
        n.
    signs : sequence of 1 or -1, optional
        Diagonal of eta, default all +1.

    Returns
    -------
    list of lists of DifferentialForm
        ``w[a][b]`` is w^a_b.

    References
    ----------
    [GibbonsKallosh1995] Eq. (8).

    Validity
    --------
    Where the matrix of the frame is regular.

    Verification
    ------------
    tests/unit/test_cartan.py: both equations above, for frames in two, three and four dimensions.
    """
    cartan = _Cartan(coframe, dimension, signs)

    def entry(a: int, b: int) -> DifferentialForm:
        return cartan.form(1, lambda x, m: cartan.connection(x, m)[a, b])

    return [[entry(a, b) for b in range(dimension)] for a in range(dimension)]


@source("GibbonsKallosh1995", where="Eq. (8) (arXiv:hep-th/9407118 page 8)", status="read")
def curvature_forms(
    coframe: Coframe, dimension: int, signs: Sequence[float] | None = None
) -> list[list[DifferentialForm]]:
    """Return the curvature 2-forms of a frame.

    R^a_b = d w^a_b + w^a_c ^ w^c_b = (1/2) R^a_{b m k} dx^m ^ dx^k

    Parameters
    ----------
    coframe, dimension, signs
        As in ``connection_forms``.

    Returns
    -------
    list of lists of DifferentialForm
        ``r[a][b]`` is R^a_b.

    References
    ----------
    [GibbonsKallosh1995] Eq. (8).

    Validity
    --------
    As ``connection_forms``.

    Verification
    ------------
    tests/unit/test_cartan.py: equal to ``kozmos.relativity.riemann_tensor`` for a rotating black hole; Bianchi's identities.
    """
    cartan = _Cartan(coframe, dimension, signs)

    def entry(a: int, b: int) -> DifferentialForm:
        return cartan.form(2, lambda x, m: cartan.curvature(x, m)[a, b])

    return [[entry(a, b) for b in range(dimension)] for a in range(dimension)]


@source(
    "GibbonsKallosh1995",
    where="Eq. (7) for four dimensions (arXiv:hep-th/9407118 page 8)",
    status="read",
    note="the factor 1 / ((4 pi)^m m!) for n = 2 m gives Gauss-Bonnet for m = 1 and Eq. (7) for m = 2",
)
def euler_form(coframe: Coframe, dimension: int) -> DifferentialForm:
    """Return the form whose integral over a closed space is its Euler number.

    E = eps_{a_1 .. a_2m} R^{a_1 a_2} ^ ... ^ R^{a_{2m-1} a_2m} / ((4 pi)^m m!),   n = 2 m

    Parameters
    ----------
    coframe : callable
        As in ``connection_forms``, for a positive definite metric.
    dimension : int
        n, even.

    Returns
    -------
    DifferentialForm
        Degree n. n = 2: K dA / (2 pi); n = 4: eps_abcd R^ab ^ R^cd / (32 pi^2). Integrate it in the orientation in which
        e^1 ^ ... ^ e^n is positive; the other one changes the sign.

    References
    ----------
    [GibbonsKallosh1995] Eq. (7).

    Validity
    --------
    A closed space, or an open one whose curvature falls off fast enough, such as the black hole of the source. A boundary
    adds a term that is not included.

    Verification
    ------------
    tests/unit/test_cartan.py: 2 for spheres of two and four dimensions, 0 for a torus, 3 for the complex projective plane, 2
    for the horizon of a rotating black hole, 2 for the Euclidean black holes of the source.
    """
    if dimension % 2 or dimension < 2:
        raise ValueError("the Euler form exists in even dimensions only")
    cartan = _Cartan(coframe, dimension, None)
    n, m = dimension, dimension // 2
    factor = 1.0 / ((4.0 * math.pi) ** m * math.factorial(m))
    frames = [(a, _sign(a)) for a in itertools.permutations(range(n)) if all(a[2 * i] < a[2 * i + 1] for i in range(m))]
    places = [(a, _sign(a)) for a in itertools.permutations(range(n)) if all(a[2 * i] < a[2 * i + 1] for i in range(m))]

    def jet(x: Array, order: int) -> NDArray:
        r = cartan.curvature(x, order)
        algebra = _algebra(n, order)
        total = np.zeros(r.shape[-1], dtype=r.dtype)
        for a, sign_a in frames:
            for i, sign_i in places:
                term = r[a[0], a[1], i[0], i[1]]
                for k in range(1, m):
                    term = algebra.multiply(term, r[a[2 * k], a[2 * k + 1], i[2 * k], i[2 * k + 1]])
                total = total + sign_a * sign_i * term
        return (factor * 2.0**m * total)[None, :]

    return DifferentialForm._made(n, n, jet)


@source(
    "GibbonsKallosh1995",
    where="Eq. (8) for the curvature; the invariant tr R ^ R beside Eq. (7) (arXiv:hep-th/9407118 page 8)",
    status="read",
    note="normalized so that the integral over a closed space of four dimensions is three times its signature; checked with the complex "
    "projective plane, whose signature is 1",
)
def pontryagin_form(coframe: Coframe) -> DifferentialForm:
    """Return the first Pontryagin form of a space of four dimensions.

    p_1 = - tr(R ^ R) / (8 pi^2) = - R^a_b ^ R^b_a / (8 pi^2)

    Parameters
    ----------
    coframe : callable
        As in ``connection_forms``, for a positive definite metric in four dimensions.

    Returns
    -------
    DifferentialForm
        Degree 4. Its integral over a closed oriented space is 3 tau, with the signature tau (the numbers of self-dual less
        anti-self-dual harmonic 2-forms).

    References
    ----------
    [GibbonsKallosh1995] section 2.

    Validity
    --------
    As ``euler_form``. The sign changes with the orientation of the coordinates.

    Verification
    ------------
    tests/unit/test_cartan.py: 3 for the complex projective plane, 0 for spheres and for static black holes.
    """
    cartan = _Cartan(coframe, 4, None)
    pairs = [(a, _sign(a)) for a in itertools.permutations(range(4)) if a[0] < a[1] and a[2] < a[3]]

    def jet(x: Array, order: int) -> NDArray:
        r = cartan.curvature(x, order)
        algebra = _algebra(4, order)
        total = np.zeros(r.shape[-1], dtype=r.dtype)
        for a, b in itertools.product(range(4), repeat=2):
            for i, sign in pairs:
                total = total + sign * algebra.multiply(r[a, b, i[0], i[1]], r[b, a, i[2], i[3]])
        return (-total / (8.0 * math.pi**2))[None, :]

    return DifferentialForm._made(4, 4, jet)
