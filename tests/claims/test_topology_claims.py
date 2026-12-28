"""Evidence for the claims about topological numbers and waves (``claims/``)."""

from functools import partial

import numpy as np
import pytest
from ykn_case import observe_scenario

from kozmos.geometry import euler_form, integrate_form
from kozmos.topology import (
    betti_numbers,
    chern_numbers,
    gaussian_critical_points,
    monopole_charges,
    persistence_diagram,
)
from kozmos.waves import (
    oscillation_frequencies,
    polytropic_wave_profile,
    shallow_water_matrix,
    topological_mode,
    waves_at_frequency,
)

PI = np.pi


def _hofstadter(k, p, q):
    h = np.diag(-2.0 * np.cos(k[1] - 2.0 * PI * p * np.arange(1, q + 1) / q)).astype(complex)
    for j in range(q - 1):
        h[j, j + 1] = h[j + 1, j] = -1.0
    h[0, q - 1] += -np.exp(-1j * q * k[0])
    h[q - 1, 0] += -np.exp(1j * q * k[0])
    return h


@pytest.mark.ykn_claim("topology.berry.chern_numbers#hofstadter")
@pytest.mark.parametrize("flux", ["1/3", "2/3", "1/5", "2/5", "1/7", "3/7", "4/9"])
def test_hofstadter_bands(flux):
    observe_scenario(flux=flux)
    p, q = map(int, flux.split("/"))
    found = chern_numbers(partial(_hofstadter, p=p, q=q), (2 * PI / q, 2 * PI), shape=(6, 6 * q))
    solution = [next(k for k in range(-(q // 2), q // 2 + 1) if (p * k - j) % q == 0) for j in range(1, q)]
    assert np.cumsum(found.values).tolist() == [*solution, 0]


@pytest.mark.ykn_claim("topology.berry.monopole_charges#shallow_water")
@pytest.mark.parametrize("wave_speed", [0.5, 1, 3])
def test_waves_in_shallow_water(wave_speed):
    observe_scenario(wave_speed=wave_speed)

    def family(p):  # (k, m, f) for waves exp(i (omega t - k x - m y)), the convention of the source
        return np.conj(shallow_water_matrix(p[0], p[2], p[1], float(wave_speed)))

    assert monopole_charges(family, [0.0, 0.0, 0.0], 1.0).values == (-2, 0, 2)


PROFILES = {
    "linear": lambda y: y,
    "tanh": lambda y: np.tanh(3.0 * y),
    "step": np.sign,
    "wavy": lambda y: np.tanh(y) * (1.0 + 0.6 * np.cos(5.0 * y) * np.exp(-(y**2) / 4.0)),
}


@pytest.mark.ykn_claim("waves.shallow_water.waves_at_frequency#equator")
@pytest.mark.parametrize("profile", list(PROFILES))
def test_waves_along_the_equator(profile):
    observe_scenario(profile=profile)
    assert waves_at_frequency(0.7, PROFILES[profile], 10.0).equatorial_flow == 2


@pytest.mark.ykn_claim("waves.stellar.topological_mode#polytropes")
@pytest.mark.parametrize("n", [1.6, 2, 2.5, 3, 3.5])
def test_one_mode_crosses_the_gap(n):
    observe_scenario(n=n)
    assert topological_mode(polytropic_wave_profile(float(n), points=300)).flow == 1


@pytest.mark.ykn_claim("waves.stellar.oscillation_frequencies#f_mode")
@pytest.mark.parametrize(("mode", "square"), [("g_1", 5.32584), ("f", 9.48366), ("p_1", 17.37293)])
def test_frequencies_of_a_polytrope(mode, square):
    """Expected: Runge-Kutta integration of the equations for the displacement and the pressure from both ends."""
    observe_scenario(mode=mode)
    values = oscillation_frequencies(polytropic_wave_profile(3.0, points=600), 2.0) ** 2
    assert np.min(np.abs(values / square - 1.0)) < 4e-4


def _sphere_2(x):
    return [[1.0, 0.0], [0.0, np.sin(x[0])]]


def _torus(x):
    return [[0.3, 0.0], [0.0, 1.0 + 0.3 * np.cos(x[0])]]


def _sphere_4(x):
    s0, s1, s2, zero = np.sin(x[0]), np.sin(x[1]), np.sin(x[2]), 0.0 * x[0]
    return [
        [1.0 + zero, zero, zero, zero],
        [zero, s0, zero, zero],
        [zero, zero, s0 * s1, zero],
        [zero] * 3 + [s0 * s1 * s2],
    ]


def _projective_plane(x):
    r, theta, psi = x[0], x[1], x[3]
    zero, w = 0.0 * r, 1.0 + r**2
    side = 0.5 * r / np.sqrt(w)
    return [
        [1.0 / w, zero, zero, zero],
        [zero, -side * np.sin(psi), side * np.cos(psi) * np.sin(theta), zero],
        [zero, side * np.cos(psi), side * np.sin(psi) * np.sin(theta), zero],
        [zero, zero, 0.5 * r / w * np.cos(theta), 0.5 * r / w],
    ]


def _black_hole(x):
    f, zero = np.sqrt(1.0 - 2.0 / x[1]), 0.0 * x[1]
    return [
        [f, zero, zero, zero],
        [zero, 1.0 / f, zero, zero],
        [zero, zero, x[1], zero],
        [zero] * 3 + [x[1] * np.sin(x[2])],
    ]


SPACES = {
    "sphere_2": (_sphere_2, 2, lambda u: u, [(0, PI), (0, 2 * PI)], (1,), 2),
    "torus": (_torus, 2, lambda u: u, [(0, 2 * PI), (0, 2 * PI)], (1,), 0),
    "sphere_4": (_sphere_4, 4, lambda u: u, [(0, PI), (0, PI), (0, PI), (0, 2 * PI)], (3,), 2),
    "projective_plane": (
        _projective_plane,
        4,
        lambda u: [u[0] / (1.0 - u[0]), u[1], u[3], u[2]],
        [(0, 1), (0, PI), (0, 4 * PI), (0, 2 * PI)],
        (2, 3),
        3,
    ),
    "black_hole": (
        _black_hole,
        4,
        lambda u: [u[0], 2.0 / u[1], u[2], u[3]],
        [(0, 8 * PI), (1, 0), (0, PI), (0, 2 * PI)],
        (0, 3),
        2,
    ),
}


@pytest.mark.ykn_claim("geometry.cartan.euler_form#closed_spaces")
@pytest.mark.parametrize("space", list(SPACES))
def test_euler_numbers(space):
    observe_scenario(space=space)
    frame, n, chart, limits, constant, expected = SPACES[space]
    found = integrate_form(euler_form(frame, n), chart, limits, constant=constant, nodes=4, rtol=1e-6, atol=1e-7)
    assert found.value == pytest.approx(expected, abs=1e-6)


def _grid(n=24):
    return np.stack(np.meshgrid(*[np.arange(n) - n / 2 + 0.5] * 3, indexing="ij"))


@pytest.mark.ykn_claim("topology.cubical.betti_numbers#solids")
@pytest.mark.parametrize(
    ("solid", "expected"), [("ball", (1, 0, 0)), ("ring", (1, 1, 0)), ("shell", (1, 0, 1)), ("torus_box", (1, 3, 3))]
)
def test_betti_numbers(solid, expected):
    observe_scenario(solid=solid)
    x, y, z = _grid()
    r = np.sqrt(x**2 + y**2 + z**2)
    sets = {
        "ball": r < 8,
        "ring": (np.sqrt(x**2 + y**2) - 7) ** 2 + z**2 < 9,
        "shell": (r > 5) & (r < 9),
        "torus_box": np.ones((24, 24, 24), dtype=bool),
    }
    found = betti_numbers(sets[solid], periodic=solid == "torus_box")
    assert tuple(int(b) for b in found)[:3] == expected


@pytest.mark.ykn_claim("topology.persistence.persistence_diagram#solids")
@pytest.mark.parametrize(("solid", "dimension"), [("ball", 0), ("ring", 1), ("shell", 2)])
def test_life_of_a_feature(solid, dimension):
    observe_scenario(solid=solid)
    x, y, z = _grid()
    r = np.sqrt(x**2 + y**2 + z**2)
    body = {"ball": r < 8, "ring": (np.sqrt(x**2 + y**2) - 7) ** 2 + z**2 < 9, "shell": (r > 5) & (r < 9)}[solid]
    found = persistence_diagram(np.where(body, 3.0, 1.0))
    expected = [[3.0, -np.inf]] if dimension == 0 else [[3.0, 1.0]]  # the ball grows into the whole box
    assert found.of_dimension(dimension).tolist() == expected
    assert len(found) == (1 if dimension == 0 else 2)


@pytest.mark.ykn_claim("topology.persistence.persistence_diagram#double_winding")
def test_a_tube_that_winds_twice():
    observe_scenario(level=0.5)
    path = [(x, 2, 2) for x in range(7)] + [(6, 3, 2), (6, 4, 2), (7, 4, 2)] + [(x, 4, 2) for x in range(5)]
    path += [(4, 4, 3), (4, 4, 4), (4, 4, 5), (5, 4, 5), (6, 4, 5), (6, 3, 5), (6, 2, 5), (7, 2, 5)]
    path += [(0, 2, 5), (0, 2, 4), (0, 2, 3)]
    outside = np.ones((8, 8, 8))
    outside[tuple(np.array(path).T)] = 0.0
    assert persistence_diagram(outside, periodic=True).betti_numbers([0.5]).tolist() == [[1, 4, 3, 0]]


@pytest.mark.ykn_claim("topology.persistence.gaussian_critical_points#random_matrices")
@pytest.mark.parametrize("dimension", [2, 3])
def test_critical_points_from_random_matrices(dimension):
    """Kac and Rice: the mean of abs(det H) over Gaussian Hessians with their covariance for an isotropic field."""
    observe_scenario(dimension=dimension)
    rng, n, d = np.random.default_rng(11), 400_000, dimension
    unit = 1.0 / (d * (d + 2))
    h = np.zeros((n, d, d))
    common = np.sqrt(unit) * rng.normal(size=n)
    for i in range(d):
        h[:, i, i] = common + np.sqrt(2.0 * unit) * rng.normal(size=n)
        for j in range(i):
            h[:, i, j] = h[:, j, i] = np.sqrt(unit) * rng.normal(size=n)
    values = np.linalg.eigvalsh(h)
    weight = np.abs(np.prod(values, axis=1)) * (d / (2.0 * PI)) ** (0.5 * d)
    rising = np.sum(values > 0, axis=1)
    found = [np.mean(weight * (rising == k)) for k in range(d + 1)]
    assert found == pytest.approx(gaussian_critical_points(1.0, d), rel=0.02)
