"""Oscillations of a star: pressure modes, gravity modes, and the one mode between them that topology demands.

Small adiabatic motions of a star that is not rotating are waves of two kinds, sound and buoyancy. [Leclerc2022] write the
equations (with the gravity of the undisturbed star, the approximation of Cowling) in variables scaled such that the
operator is Hermitian. For an angular degree l three functions of the radius remain besides the speed of sound c:

    L = c sqrt(l (l + 1)) / r                                    (Lamb frequency)
    N^2 = g (d ln P / dr / gamma - d ln rho / dr)                (buoyancy frequency)
    S = c / (2 g) (N^2 - g^2 / c^2) - c' / 2 + c / r             (acoustic-buoyant frequency)

Locally the squares of the frequencies are the eigenvalues of a matrix of size two (``stellar_wave_matrix``): a band of gravity
modes below N and a band of pressure modes above. They touch only where L = N, S = 0 and the radial wavenumber vanishes, and
that point has the topological charge 1. S is positive at the centre, because of c / r, and negative at the surface, where c
goes to zero. So it changes sign in every star, and one mode has to go from the lower band to the upper one while l grows: the
topological mode. In [Leclerc2022] it is the mode without radial nodes, of the family that is called f in asteroseismology.

``radial_operator`` keeps the structure of the problem on a mesh: the frequencies are the singular values of a real matrix, so
that they are real for every star that is stable against convection, and their number does not change with l.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kozmos._sources import source
from kozmos.stars.structure import _solve, lane_emden_central_to_mean_density

Array = NDArray[np.float64]


@source(
    "Leclerc2022",
    where="Eq. (3), (A4) (arXiv:2210.02783 pages 2, 7)",
    status="read",
)
def acoustic_buoyant_frequency(
    c: ArrayLike, c_slope: ArrayLike, g: ArrayLike, n_squared: ArrayLike, radius: ArrayLike
) -> Array:
    """Compute the frequency at which sound and buoyancy exchange momentum.

    S = c / (2 g) (N^2 - g^2 / c^2) - (1 / 2) dc/dr + c / r

    Parameters
    ----------
    c : float or ndarray
        Speed of sound.
    c_slope : float or ndarray
        Its derivative dc/dr.
    g : float or ndarray
        Gravity, positive inwards.
    n_squared : float or ndarray
        Square of the buoyancy frequency, N^2.
    radius : float or ndarray
        Distance from the centre.

    Returns
    -------
    float or ndarray
        S, in the units of g / c.

    References
    ----------
    [Leclerc2022] Eq. (3).

    Validity
    --------
    Spherical star at rest. In a layered atmosphere without curvature the last term is absent.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: closed form for polytropes; an isothermal atmosphere, where S^2 + N^2 is the square of the
    acoustic cutoff frequency.
    """
    c, c_slope, g, n_squared, radius = (np.asarray(v, dtype=float) for v in (c, c_slope, g, n_squared, radius))
    if not (np.all(c > 0.0) and np.all(g > 0.0) and np.all(radius > 0.0)):
        raise ValueError("the speed of sound, the gravity and the radius must be positive")
    return (c / (2.0 * g) * (n_squared - g**2 / c**2) - 0.5 * c_slope + c / radius)[()]


@source(
    "Leclerc2022",
    where="Eq. (12), (C26) (arXiv:2210.02783 pages 3, 9)",
    status="read",
    note="there the symbol of d/dr is -i k; here it is i k, which changes the sign of k",
)
def stellar_wave_matrix(k: float, lamb: float, s: float, n: float = 1.0, c: float = 1.0) -> NDArray:
    """Return the matrix whose eigenvalues are the squares of the local frequencies of a star.

    M = [[N^2, -N S + i N c k], [-N S - i N c k, L^2 + S^2 + c^2 k^2]]

    Parameters
    ----------
    k : float
        Radial wavenumber.
    lamb : float
        Lamb frequency L.
    s : float
        Acoustic-buoyant frequency S.
    n : float, optional
        Buoyancy frequency N, default 1.
    c : float, optional
        Speed of sound, default 1.

    Returns
    -------
    ndarray, shape (2, 2)
        Hermitian; the lower eigenvalue belongs to gravity modes, the upper one to pressure modes.

    References
    ----------
    [Leclerc2022] Eq. (12).

    Validity
    --------
    Waves short compared with the changes of the star; the topology of the bands holds without this restriction.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: the bands touch at k = S = 0, L = N, with the charges of appendix D of the source.
    """
    zero = 0.0 * (k + lamb + s)
    coupling = -n * s + 1j * n * c * k
    return np.array([[n**2 + zero, coupling], [-n * s - 1j * n * c * k, lamb**2 + s**2 + c**2 * k**2]])


@dataclass(frozen=True)
class WaveProfile:
    """The functions of the radius that determine the oscillations, on the two interlaced meshes of ``radial_operator``.

    Attributes
    ----------
    radius_centres, radius_faces : ndarray, shape (M,) and (M + 1,)
        Radii of the cells and of their boundaries, the latter from the centre to the surface.
    stretch_centres, stretch_faces : ndarray
        sqrt(c / (dr/dx)) for the uniform coordinate x in [0, 1] of the mesh.
    c_centres : ndarray, shape (M,)
        Speed of sound.
    n_faces, s_faces : ndarray, shape (M - 1,)
        Buoyancy frequency N and acoustic-buoyant frequency S at the inner boundaries.
    unit : float
        sqrt(G M / R^3) in the units of the frequencies.
    """

    radius_centres: Array
    radius_faces: Array
    stretch_centres: Array
    stretch_faces: Array
    c_centres: Array
    n_faces: Array
    s_faces: Array
    unit: float


@source(
    "Leclerc2022",
    where="appendix B, Eq. (B5)-(B10) (arXiv:2210.02783 pages 7, 8)",
    status="read",
    note="the printed (B9), (B10) do not follow from the printed (3): alpha(n) must be (n + 7/2) / 10, not (n + 7/3) / 10, and N^2 = (2/5) (n + 1) "
    "(n - 3/2) f'^2 / f, not 2/3 (...). Computed here from (3), for any gamma",
)
def polytropic_wave_profile(n: float, gamma: float = 5.0 / 3.0, *, points: int = 400) -> WaveProfile:
    """Compute the wave profile of a polytropic star, P = K rho^(1 + 1/n).

    c^2 = gamma f,  g = -(n + 1) f',  N^2 = (n + 1) (n - (n + 1) / gamma) f'^2 / f

    with the Lane-Emden function f(x), lengths in units of a = r / x, speeds in units of sqrt(P_c / rho_c).

    Parameters
    ----------
    n : float
        Polytropic index, n >= 1 / (gamma - 1), so that the star does not convect (``ValueError``), and below 5.
    gamma : float, optional
        Adiabatic exponent, default 5/3.
    points : int, optional
        Number of cells, default 400. They are narrower near the surface.

    Returns
    -------
    WaveProfile

    References
    ----------
    [Leclerc2022] appendix B.

    Validity
    --------
    A sphere of ideal gas with one constant n; for n = 1 / (gamma - 1) there is no buoyancy and N = 0.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: S against its closed form; frequencies against an integration of the ordinary differential
    equations for the displacement and the pressure.
    """
    if gamma <= 1.0 or n * (gamma - 1.0) < 1.0 - 1e-12:
        raise ValueError("the star is unstable against convection: n must be at least 1 / (gamma - 1)")
    if points < 8:
        raise ValueError("at least 8 points are needed")
    solution, surface, _ = _solve(float(n))
    x = np.arange(points + 1) / points
    middle = 0.5 * (x[1:] + x[:-1])

    def star(coordinate: Array) -> tuple[Array, ...]:
        r = surface * np.sin(0.5 * np.pi * coordinate)
        slope = surface * 0.5 * np.pi * np.cos(0.5 * np.pi * coordinate)
        f, df = solution(r)
        f = np.maximum(f, 0.0)
        c = np.sqrt(gamma * f)
        return r, slope, f, df, c

    r, slope, f, df, c = star(middle)
    rf, slope_f, ff, dff, cf = star(x[1:-1])
    gravity = -(n + 1.0) * dff
    n_squared = np.maximum((n + 1.0) * (n - (n + 1.0) / gamma), 0.0) * dff**2 / ff
    s = acoustic_buoyant_frequency(cf, 0.5 * gamma * dff / cf, gravity, n_squared, rf)
    mean = lane_emden_central_to_mean_density(n)
    return WaveProfile(
        radius_centres=r,
        radius_faces=surface * np.sin(0.5 * np.pi * x),
        stretch_centres=np.sqrt(c / slope),
        stretch_faces=np.sqrt(cf / slope_f),
        c_centres=c,
        n_faces=np.sqrt(n_squared),
        s_faces=s,
        unit=float(np.sqrt((n + 1.0) / (3.0 * mean))),
    )


@source(
    "Leclerc2022",
    where="Eq. (1), (A2) after separation of the angles, (4)-(7) (arXiv:2210.02783 pages 2, 7)",
    status="read",
)
def radial_operator(profile: WaveProfile, degree: float) -> Array:
    """Return the matrix B whose singular values are the frequencies of a star for one angular degree.

    d/dt (u, w) = B (Theta, p),  d/dt (Theta, p) = -B^T (u, w),  B = [[0, L], [-N, S - D]],  D = c d/dr + c' / 2

    Parameters
    ----------
    profile : WaveProfile
        For example from ``polytropic_wave_profile``.
    degree : float
        Angular degree l >= 0; values that are not integers make the branches visible.

    Returns
    -------
    ndarray, shape (2 M - 1, 2 M - 1)
        Rows: horizontal velocity u in the cells, radial velocity w at the inner boundaries. Columns: buoyancy variable Theta at
        the inner boundaries, pressure p in the cells.

    References
    ----------
    [Leclerc2022] Eq. (1)-(7).

    Validity
    --------
    Cowling's approximation. The variables contain the square root of the density, so that they vanish at the surface of a
    star whose density goes to zero there.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: the exactly solvable model of section 4 of the source.
    """
    if degree < 0.0:
        raise ValueError("the degree must not be negative")
    m = len(profile.c_centres)
    j = np.arange(m - 1)
    out = np.zeros((2 * m - 1, 2 * m - 1))
    lamb = profile.c_centres * np.sqrt(degree * (degree + 1.0)) / profile.radius_centres
    out[np.arange(m), m - 1 + np.arange(m)] = lamb
    out[m + j, j] = -profile.n_faces
    derivative = profile.stretch_faces * m
    out[m + j, m - 1 + j] = 0.5 * profile.s_faces + derivative * profile.stretch_centres[:-1]
    out[m + j, m + j] = 0.5 * profile.s_faces - derivative * profile.stretch_centres[1:]
    return out


@source(
    "Leclerc2022",
    where="section 3 and figure 3: spectrum against the angular degree (arXiv:2210.02783 pages 3, 4)",
    status="read",
)
def oscillation_frequencies(profile: WaveProfile, degree: float) -> Array:
    """Compute the frequencies of all modes of a star with one angular degree.

    omega = singular values of B(l)

    Parameters
    ----------
    profile : WaveProfile
    degree : float
        Angular degree l >= 0.

    Returns
    -------
    ndarray, shape (2 M - 1,)
        Ascending, in units of sqrt(G M / R^3). The lowest and the highest third belong to gravity and pressure modes that the
        mesh does not resolve.

    References
    ----------
    [Leclerc2022] section 3; the method, a singular value problem on interlaced meshes, is specific to this library.

    Validity
    --------
    Cowling's approximation: good to a few per cent for modes of low degree with few nodes, better for the others.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: against an integration of the differential equations, and second-order convergence; one
    mode crosses the gap for every polytropic index.
    """
    values = np.linalg.svd(radial_operator(profile, degree), compute_uv=False)
    return values[::-1] / profile.unit


@source(
    "Leclerc2022",
    where="Eq. (12) and figure 1: the two bands of the local dispersion relation (arXiv:2210.02783 page 3)",
    status="read",
    note="det M = N^2 L^2 does not depend on k and the trace grows with k^2, so that both edges are at k = 0",
)
def wave_band_edges(profile: WaveProfile, degree: float) -> tuple[float, float]:
    """Compute the edges of the gap between gravity and pressure modes.

    top = max_r lambda_-(r),  bottom = min_r lambda_+(r),  lambda_+- = [T +- sqrt(T^2 - 4 N^2 L^2)] / 2,  T = N^2 + L^2 + S^2

    Parameters
    ----------
    profile : WaveProfile
    degree : float
        Angular degree l > 0.

    Returns
    -------
    top, bottom : float
        Frequencies in units of sqrt(G M / R^3): the highest one that a gravity mode can have somewhere in the star, and the
        lowest one of a pressure mode, if waves were local. They meet at the degree for which L = N where S = 0.

    References
    ----------
    [Leclerc2022] Eq. (12), figure 1.

    Validity
    --------
    Local dispersion relation. A mode may lie between the edges: the topological mode does.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: the edges meet only at the crossing point; for n = 3 exactly one mode changes
    the side when l grows.
    """
    if degree <= 0.0:
        raise ValueError("the degree must be positive")
    r = profile.radius_faces[1:-1]
    c = np.interp(r, profile.radius_centres, profile.c_centres)
    lamb2 = degree * (degree + 1.0) * (c / r) ** 2
    n2 = profile.n_faces**2
    half = 0.5 * (n2 + lamb2 + profile.s_faces**2)
    upper = half + np.sqrt(np.maximum(half**2 - n2 * lamb2, 0.0))
    lower = n2 * lamb2 / upper
    return float(np.sqrt(lower.max()) / profile.unit), float(np.sqrt(upper.min()) / profile.unit)


@dataclass(frozen=True)
class TopologicalMode:
    """The mode of a star that belongs to the gravity modes at small and to the pressure modes at large angular degree.

    Attributes
    ----------
    flow : int
        Net number of modes that change from the lower to the upper band when l grows.
    radius : float
        Place where S changes its sign, in units of the radius of the star.
    degree : float
        l at which the bands touch there, L = N.
    width : float
        Trapping length sqrt(c / |dS/dr|) at that place, in units of the radius of the star.
    """

    flow: int
    radius: float
    degree: float
    width: float


@source(
    "Leclerc2022",
    where="sections 3 and 4, Eq. (25), appendix D: Chern numbers +-1 and one mode through the gap (arXiv:2210.02783 pages 3, 5, 10)",
    status="read",
    note="the count uses the level half-way between the band edges on a logarithmic scale at two degrees",
)
def topological_mode(profile: WaveProfile, degrees: tuple[float, float] = (0.01, 40.0)) -> TopologicalMode:
    """Count the modes that go from the gravity to the pressure band, and locate where topology places them.

    flow = n_below(l_1) - n_below(l_2),  S(r_0) = 0,  L(r_0) = N(r_0),  width = sqrt(c / |dS/dr|)

    Parameters
    ----------
    profile : WaveProfile
        S must change its sign once.
    degrees : tuple of float, optional
        Angular degrees below and above the one at which the bands touch, default (0.01, 40).

    Returns
    -------
    TopologicalMode

    References
    ----------
    [Leclerc2022] sections 3 and 4.

    Validity
    --------
    The mesh must resolve the modes near the gap at the larger degree. ``ValueError`` if the degree at which the bands touch
    is not between the two given ones, or if the bands overlap at one of them, as in stars with a dense core (polytropes with
    n above 3.5), where gravity and pressure modes mix.

    Verification
    ------------
    tests/unit/test_stellar_waves.py: flow 1 for polytropes with n = 1.6 to 3.5, in agreement with the charges of
    ``stellar_wave_matrix``.
    """
    r, s = profile.radius_faces[1:-1], profile.s_faces
    change = np.flatnonzero(np.sign(s[1:]) != np.sign(s[:-1]))
    if change.size != 1:
        raise ValueError(f"S changes its sign {change.size} times; one change is expected")
    i = int(change[0])
    slope = (s[i + 1] - s[i]) / (r[i + 1] - r[i])
    place = float(r[i] - s[i] / slope)
    c = float(np.interp(place, profile.radius_centres, profile.c_centres))
    n = float(np.interp(place, r, profile.n_faces))
    touching = 0.5 * (np.sqrt(1.0 + 4.0 * (n * place / c) ** 2) - 1.0)
    touching = float(touching)
    if not degrees[0] < touching < degrees[1]:
        raise ValueError(f"the bands touch at l = {touching:.3g}, outside the two degrees")
    counts = []
    for degree in degrees:
        top, bottom = wave_band_edges(profile, degree)
        if top >= bottom:
            raise ValueError(
                f"the bands overlap at l = {degree:g}: gravity and pressure modes mix and cannot be counted"
            )
        counts.append(int(np.sum(oscillation_frequencies(profile, degree) < np.sqrt(top * bottom))))
    surface = profile.radius_faces[-1]
    width = float(np.sqrt(c / abs(slope)) / surface)
    return TopologicalMode(counts[0] - counts[1], float(place / surface), touching, width)
