"""kozmos.waves.stellar against the ordinary differential equations of stellar oscillations and an exactly solvable model."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from kozmos.stars import lane_emden_central_to_mean_density
from kozmos.stars.structure import _solve
from kozmos.topology import monopole_charges
from kozmos.waves import (
    WaveProfile,
    acoustic_buoyant_frequency,
    oscillation_frequencies,
    polytropic_wave_profile,
    radial_operator,
    stellar_wave_matrix,
    topological_mode,
    wave_band_edges,
)

GAMMA = 5.0 / 3.0


def _mismatch(n, degree):
    """Wronskian at half the radius of the solutions that are regular at the centre and at the surface.

    d xi/dr = -(2/r + P'/(gamma P)) xi + (L^2 / omega^2 - 1) q / c^2,  dq/dr = (omega^2 - N^2) xi + (P'/(gamma P) - rho'/rho) q
    for the displacement xi and q = p'/rho.
    """
    solution, surface, _ = _solve(float(n))
    unit2 = (n + 1.0) / (3.0 * lane_emden_central_to_mean_density(n))

    def right(r, y, omega2):
        f, df = solution(r)
        ratio, c2 = df / f, GAMMA * f
        n2 = (n + 1.0) * (n - (n + 1.0) / GAMMA) * df * ratio
        xi, q = y
        dlnp = (n + 1.0) * ratio
        lamb2 = degree * (degree + 1.0) * c2 / r**2
        return [
            -(2.0 / r + dlnp / GAMMA) * xi + (lamb2 / omega2 - 1.0) * q / c2,
            (omega2 - n2) * xi + (dlnp / GAMMA - n * ratio) * q,
        ]

    def value(square):
        omega2 = square * unit2
        inner, outer = 1e-3 * surface, surface * (1.0 - 1e-7)
        options = {"args": (omega2,), "rtol": 1e-9, "atol": 1e-13, "method": "DOP853"}
        start = [degree * inner ** (degree - 1) / omega2, inner**degree]
        a = solve_ivp(right, (inner, 0.5 * surface), start, **options).y[:, -1]
        gravity = -(n + 1.0) * solution(outer)[1]
        b = solve_ivp(right, (outer, 0.5 * surface), [1.0, gravity], **options).y[:, -1]
        return (a[0] * b[1] - a[1] * b[0]) / np.hypot(*a) / np.hypot(*b)

    return value


@pytest.mark.parametrize(("n", "degree"), [(3, 2), (3, 1), (2, 3)])
def test_frequencies_against_the_differential_equations(n, degree):
    meshes = [oscillation_frequencies(polytropic_wave_profile(n, points=m), degree) ** 2 for m in (200, 400)]
    mismatch = _mismatch(n, degree)
    chosen = [i for i in range(len(meshes[1])) if 2.5 < meshes[1][i] < 45.0]
    assert len(chosen) >= 3
    shift = len(meshes[1]) // 2 - len(meshes[0]) // 2
    for i in chosen:
        coarse, fine = meshes[0][i - shift], meshes[1][i]
        exact = brentq(mismatch, fine * (1.0 - 3e-3), fine * (1.0 + 3e-3), xtol=1e-9)
        assert fine == pytest.approx(exact, rel=4e-4)
        assert (4.0 * fine - coarse) / 3.0 == pytest.approx(
            exact, rel=1e-5
        )  # the error falls with the square of the mesh


def test_the_exactly_solvable_model():
    """[Leclerc2022] section 4: N, c, L constant, S = -alpha (r - r_0).

    (L^2 - omega^2) (N^2 - omega^2) = 2 j alpha c omega^2, and omega = L for j = 0, Eq. (23). The printed Eq. (22) has 2 j + 1;
    with Eq. (18) and (23) it must be 2 j.
    """
    alpha, c, buoyancy, m, width = 0.8, 1.3, 1.0, 400, 14.0
    x = np.arange(m + 1) / m
    faces, centres = width * (x[1:-1] - 0.5), width * (0.5 * (x[1:] + x[:-1]) - 0.5)
    profile = WaveProfile(
        radius_centres=np.ones(m),
        radius_faces=np.linspace(0.0, 1.0, m + 1),
        stretch_centres=np.full(m, np.sqrt(c / width)),
        stretch_faces=np.full(m - 1, np.sqrt(c / width)),
        c_centres=np.full(m, c),
        n_faces=np.full(m - 1, buoyancy),
        s_faces=-alpha * faces,
        unit=1.0,
    )
    assert centres.size == m
    for degree in (0.2, 1.0, 3.0):
        lamb = c * math.sqrt(degree * (degree + 1.0))
        values = oscillation_frequencies(profile, degree)
        assert np.min(np.abs(values - lamb)) < 1e-9
        for j in (1, 2, 5):
            b = lamb**2 + buoyancy**2 + 2.0 * j * alpha * c
            root = math.sqrt(b**2 - 4.0 * (lamb * buoyancy) ** 2)
            for square in (0.5 * (b - root), 0.5 * (b + root)):
                assert np.min(np.abs(values - math.sqrt(square))) < 1e-3 * math.sqrt(square)


def test_acoustic_buoyant_frequency_of_polytropes():
    """[Leclerc2022] (B9), (B10) with the numbers that follow from (3): 7/2 where 7/3 is printed, 2/5 where 2/3 is printed."""
    for n in (1.6, 2.0, 3.0, 4.0):
        profile = polytropic_wave_profile(n, points=50)
        r = profile.radius_faces[1:-1]
        f, df = _solve(n)[0](r)
        s = np.sqrt(GAMMA * f) * (1.0 / r + (n + 3.5) / 10.0 * df / f)
        assert np.allclose(profile.s_faces, s, rtol=1e-10, atol=1e-10)
        assert np.allclose(profile.n_faces**2, 0.4 * (n + 1.0) * (n - 1.5) * df**2 / f, rtol=1e-10)
        assert not np.allclose(profile.s_faces, np.sqrt(GAMMA * f) * (1.0 / r + (n + 7 / 3) / 10.0 * df / f), rtol=1e-2)


def test_isothermal_atmosphere():
    """S^2 + N^2 = (gamma g / 2 c)^2, the square of the acoustic cutoff c / 2 H."""
    c, g = 0.3, 2.7
    n2 = (GAMMA - 1.0) * g**2 / c**2
    s = acoustic_buoyant_frequency(c, 0.0, g, n2, np.inf)
    assert s**2 + n2 == pytest.approx((GAMMA * g / (2.0 * c)) ** 2)


def test_the_bands_touch_at_one_point_with_charge_one():
    """[Leclerc2022] appendix D: C^g = +1, C^p = -1 for the order (k, L, S), the opposite sign convention of the curvature and
    the opposite sign of k."""
    matrix = stellar_wave_matrix(0.0, 1.0, 0.0)
    assert np.allclose(matrix, np.eye(2))
    k, lamb, s, n, c = 0.4, 1.3, -0.6, 0.9, 1.1
    values = np.linalg.eigvalsh(stellar_wave_matrix(k, lamb, s, n, c))
    assert values.prod() == pytest.approx((n * lamb) ** 2)
    assert values.sum() == pytest.approx(n**2 + lamb**2 + s**2 + (c * k) ** 2)
    charges = monopole_charges(lambda p: stellar_wave_matrix(p[0], p[1], p[2]), [0.0, 1.0, 0.0], 0.5)
    assert charges.values == (1, -1)
    elsewhere = monopole_charges(lambda p: stellar_wave_matrix(p[0], p[1], p[2]), [0.0, 2.0, 1.0], 0.5)
    assert elsewhere.values == (0, 0)


@pytest.mark.parametrize("n", [1.6, 2.0, 2.5, 3.0, 3.5])
def test_one_mode_crosses_the_gap_in_every_polytrope(n):
    """[Leclerc2022] figure 3, third column (n = 3)."""
    found = topological_mode(polytropic_wave_profile(n, points=300))
    assert found.flow == 1
    assert 0.35 < found.radius < 0.65
    # S goes from positive to negative values outwards; the order (l, r, k) then gives the upper band this charge
    charges = monopole_charges(lambda p: stellar_wave_matrix(p[2], p[0], -p[1]), [1.0, 0.0, 0.0], 0.5)
    assert charges.values[1] == found.flow


def test_the_edges_of_the_gap_meet_where_the_mode_crosses():
    profile = polytropic_wave_profile(2.0, points=400)
    found = topological_mode(profile)
    top, bottom = wave_band_edges(profile, found.degree)
    assert top == pytest.approx(bottom, rel=5e-3)
    for degree in (0.1, 5.0):
        top, bottom = wave_band_edges(profile, degree)
        assert top < 0.75 * bottom
    # follow the mode: the lowest one above the gap at l = 20 is below it at l = 0.1
    order = {}
    for degree in (0.1, 20.0):
        top, bottom = wave_band_edges(profile, degree)
        order[degree] = int(np.searchsorted(oscillation_frequencies(profile, degree), np.sqrt(top * bottom)))
    assert order[0.1] - order[20.0] == 1


def test_stars_whose_bands_overlap_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        topological_mode(polytropic_wave_profile(4.5, points=100))
    with pytest.raises(ValueError, match="outside"):
        topological_mode(polytropic_wave_profile(3.0, points=100), (2.0, 10.0))


def test_structure_of_the_operator():
    profile = polytropic_wave_profile(3.0, points=60)
    b = radial_operator(profile, 0.0)
    assert b.shape == (119, 119)
    assert np.sum(np.linalg.svd(b, compute_uv=False) < 1e-10) == 60  # l = 0: no force on horizontal motions
    neutral = oscillation_frequencies(polytropic_wave_profile(1.5, points=60), 2.0)
    assert np.sum(neutral < 1e-6) == 59  # without buoyancy there are no gravity modes
    with pytest.raises(ValueError, match="convection"):
        polytropic_wave_profile(1.2)
    with pytest.raises(ValueError):
        polytropic_wave_profile(3.0, points=4)
    with pytest.raises(ValueError):
        radial_operator(profile, -1.0)
    with pytest.raises(ValueError):
        wave_band_edges(profile, 0.0)
