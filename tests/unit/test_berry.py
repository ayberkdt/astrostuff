"""kozmos.topology.berry against spins in a field, Hofstadter's bands and the index theorem."""

from functools import partial

import numpy as np
import pytest

from kozmos.topology import (
    BandTouchingError,
    berry_curvature,
    berry_phase,
    chern_numbers,
    lattice_field_strength,
    monopole_charges,
    quantum_geometric_tensor,
    spectral_flow,
)

SX, SY, SZ = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])


def _spin(p, s=0.5):
    """p . S for spin s, times two."""
    m = np.arange(s, -s - 1, -1)
    raising = np.diag(np.sqrt(s * (s + 1) - m[1:] * (m[1:] + 1)), 1)
    return p[0] * (raising + raising.T) + p[1] * (raising - raising.T) / 1j + 2 * p[2] * np.diag(m)


def _hofstadter(k, p, q):
    """[Fukui2005] page 3, t = 1: H_{j j} = -2 cos(k_y - 2 pi p j / q), hopping 1, H_{1 q} = -exp(-i q k_x)."""
    h = np.diag(-2.0 * np.cos(k[1] - 2.0 * np.pi * p * np.arange(1, q + 1) / q)).astype(complex)
    for j in range(q - 1):
        h[j, j + 1] = h[j + 1, j] = -1.0
    h[0, q - 1] += -np.exp(-1j * q * k[0])
    h[q - 1, 0] += -np.exp(1j * q * k[0])
    return h


def _two_bands(k, mass):
    return np.sin(k[0]) * SX + np.sin(k[1]) * SY + (mass + np.cos(k[0]) + np.cos(k[1])) * SZ


def test_curvature_and_metric_of_a_spin():
    """The states of a spin 1/2 form a sphere of radius 1/2: metric (dn)^2 / 4, curvature -+ n / (2 p^2)."""
    p = np.array([0.3, -0.8, 1.1])
    size = np.linalg.norm(p)
    q = quantum_geometric_tensor(_spin, p)
    metric = (np.eye(3) - np.outer(p, p) / size**2) / (4.0 * size**2)
    assert np.allclose(q.real, metric[None], atol=1e-14)
    f = berry_curvature(_spin, p)
    dual = np.stack([f[:, 1, 2], f[:, 2, 0], f[:, 0, 1]], axis=1)
    assert np.allclose(dual, np.array([[-1.0], [1.0]]) * p / (2.0 * size**3), atol=1e-14)
    assert np.allclose(f, -f.transpose(0, 2, 1))
    # overlap of neighbouring states, [Cheng2010] Eq. (7), (8) for |<u|u'>|^2
    step = 1e-3 * np.array([1.0, 2.0, -0.5])
    u, v = np.linalg.eigh(_spin(p - step / 2))[1][:, 0], np.linalg.eigh(_spin(p + step / 2))[1][:, 0]
    assert 1.0 - abs(np.vdot(u, v)) ** 2 == pytest.approx(step @ metric @ step, rel=1e-5)


def test_curvatures_add_up_to_zero_and_touching_bands_are_refused():
    rng = np.random.default_rng(1)
    parts = [m + m.conj().T for m in rng.normal(size=(4, 4, 4)) + 1j * rng.normal(size=(4, 4, 4))]
    f = berry_curvature(lambda p: parts[0] + p[0] * parts[1] + p[1] * parts[2] + p[0] * p[1] * parts[3], [0.2, 0.4])
    assert np.max(np.abs(f.sum(axis=0))) < 1e-12 * np.max(np.abs(f))
    with pytest.raises(BandTouchingError):
        berry_curvature(_spin, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Hermitian"):
        berry_curvature(lambda p: np.array([[0.0, p[0]], [0.0, 1.0]]), [1.0])


def test_berry_phase_is_half_the_solid_angle():
    rng = np.random.default_rng(2)
    for theta in (0.3, 1.0, 2.0):
        phi = np.arange(400) * 2.0 * np.pi / 400
        fields = np.stack(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.full(400, np.cos(theta))], axis=1
        )
        states = np.stack([np.linalg.eigh(_spin(p))[1][:, 0] for p in fields])
        expected = -np.pi * (1.0 - np.cos(theta))  # flux of -n / (2 p^2) through the cap
        difference = berry_phase(states) - expected
        assert abs(difference - 2.0 * np.pi * round(difference / (2.0 * np.pi))) < 2e-4
        turned = states * np.exp(2j * np.pi * rng.random(400))[:, None]
        assert berry_phase(turned) == pytest.approx(berry_phase(states), abs=1e-10)
    with pytest.raises(ValueError, match="three states"):
        berry_phase(np.eye(2))
    with pytest.raises(ValueError, match="orthogonal"):
        berry_phase(np.eye(3))


def test_small_loop_carries_the_flux_of_the_curvature():
    p, h = np.array([0.7, 0.4, -0.5]), 1e-3
    corners = [p + h * np.array(c) for c in ((-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0))]
    states = [np.linalg.eigh(_spin(c, 1.0))[1] for c in corners]
    f = berry_curvature(partial(_spin, s=1.0), p)
    for n in (0, 2):
        assert berry_phase(np.stack([s[:, n] for s in states])) == pytest.approx(f[n, 0, 1] * h**2, rel=1e-5)


def test_the_lattice_sum_is_an_integer_even_for_random_states():
    rng = np.random.default_rng(3)
    states = rng.normal(size=(5, 7, 4)) + 1j * rng.normal(size=(5, 7, 4))
    states /= np.linalg.norm(states, axis=-1, keepdims=True)
    total = lattice_field_strength(states).sum() / (2.0 * np.pi)
    assert total == pytest.approx(round(total), abs=1e-12)
    with pytest.raises(ValueError, match="shape"):
        lattice_field_strength(np.ones((3, 3)))


def test_the_example_of_fukui_hatsugai_and_suzuki():
    """Page 3: the middle band for flux 1/3 has -2 already on a mesh of 3 x 9 points."""
    k = np.stack(np.meshgrid(np.arange(3) * 2 * np.pi / 9, np.arange(9) * 2 * np.pi / 9, indexing="ij"), axis=-1)
    states = np.linalg.eigh(np.stack([[_hofstadter(x, 1, 3) for x in row] for row in k]))[1]
    flux = lattice_field_strength(states[..., 1])
    assert flux.sum() / (2.0 * np.pi) == pytest.approx(-2.0, abs=1e-12)
    assert np.max(np.abs(flux)) < np.pi


@pytest.mark.parametrize(("p", "q"), [(1, 3), (2, 3), (1, 5), (2, 5), (3, 5), (1, 7), (2, 7), (3, 7), (4, 9)])
def test_hofstadter_bands_obey_the_diophantine_equation(p, q):
    """[OsadchyAvron2001] Eq. (14): p k = j (mod q), |k| < q / 2 for the Hall conductance k below gap j."""
    found = chern_numbers(partial(_hofstadter, p=p, q=q), (2 * np.pi / q, 2 * np.pi), shape=(6, 6 * q))
    below = np.cumsum(found.values)
    expected = [next(k for k in range(-(q // 2), q // 2 + 1) if (p * k - j) % q == 0) for j in range(1, q)]
    assert below[:-1].tolist() == expected
    assert below[-1] == 0
    assert found.largest_flux < 0.5 * np.pi


def test_bands_that_touch_can_be_treated_as_a_group():
    """For flux 1/4 the two central bands touch, and only their sum is defined."""
    family = partial(_hofstadter, p=1, q=4)
    found = chern_numbers(family, (0.5 * np.pi, 2 * np.pi), groups=[(0,), (1, 2), (3,)], shape=(6, 24))
    assert found.values == (1, -2, 1)
    with pytest.raises(BandTouchingError, match="group"):
        chern_numbers(family, (0.5 * np.pi, 2 * np.pi), shape=(24, 96))
    with pytest.raises(ValueError, match="neighbouring bands"):
        chern_numbers(family, (0.5 * np.pi, 2 * np.pi), groups=[(0, 2)])


def test_two_band_model_changes_where_the_gap_closes():
    """The gap closes for mass -2, 0, 2; C is the integral of the curvature."""
    values = {mass: chern_numbers(partial(_two_bands, mass=mass)).values for mass in (-2.5, -1.0, 0.7, 1.9, 2.4)}
    assert values[-2.5] == values[2.4] == (0, 0)
    assert values[-1.0] == tuple(-v for v in values[0.7])
    assert values[0.7] == values[1.9]
    assert abs(values[0.7][0]) == 1
    k = 2.0 * np.pi * (np.arange(40) + 0.5) / 40
    integral = sum(berry_curvature(partial(_two_bands, mass=0.7), [a, b])[0, 0, 1] for a in k for b in k)
    assert integral * (2.0 * np.pi / 40) ** 2 / (2.0 * np.pi) == pytest.approx(values[0.7][0], abs=1e-6)
    with pytest.raises(ValueError, match="repeat"):
        chern_numbers(partial(_two_bands, mass=1.0), (3.0, 2.0 * np.pi))


@pytest.mark.parametrize("s", [0.5, 1.0, 1.5, 2.5])
def test_the_charges_of_a_spin_are_twice_its_projection(s):
    found = monopole_charges(partial(_spin, s=s), [0.0, 0.0, 0.0], (1.0, 0.7, 1.4))
    assert found.values == tuple(int(round(2 * m)) for m in np.arange(-s, s + 1))
    outside = monopole_charges(partial(_spin, s=s), [3.0, 0.0, 0.0], 1.0)
    assert set(outside.values) == {0}
    with pytest.raises(ValueError, match="radii"):
        monopole_charges(_spin, [0.0, 0.0, 0.0], -1.0)


def test_the_index_theorem_for_its_normal_form():
    """[Faure2023] section 3: H = [[-mu, x + i xi], [x - i xi, mu]]; omega_0 = mu, omega_n = +- sqrt(2 n + mu^2)."""

    def symbol(p):
        mu, x, xi = p
        return np.array([[-mu, x + 1j * xi], [x - 1j * xi, mu]])

    size = 60
    lower = np.diag(np.sqrt(np.arange(1, size)), 1)  # a phi_n = sqrt(n) phi_{n-1}, x + i xi = sqrt(2) a

    def spectrum(mu):
        block = np.sqrt(2.0) * lower[:-1]  # drops the state that the truncation would leave without a partner
        return np.linalg.eigvalsh(np.block([[-mu * np.eye(size - 1), block], [block.T, mu * np.eye(size)]]))

    for mu in (-1.3, 0.4):
        values = spectrum(mu)
        expected = np.sqrt(2.0 * np.arange(1, 6) + mu**2)
        assert np.allclose(values[size : size + 5] if mu < 0 else values[size : size + 5], expected, atol=1e-10)
        assert np.min(np.abs(values - mu)) < 1e-12
    flow = spectral_flow(spectrum, -3.0, 3.0)
    assert flow == 1
    # the bands above the gap carry this charge for the order (mu, x, xi) and the sign convention of this module
    assert monopole_charges(symbol, [0.0, 0.0, 0.0], 1.0).values == (-flow, flow)
    assert spectral_flow(spectrum, -3.0, 3.0, level=lambda mu: 0.2 * mu) == 1
    assert spectral_flow(spectrum, 3.0, -3.0) == -1
    with pytest.raises(ValueError, match="level"):
        spectral_flow(spectrum, -3.0, 3.0, level=3.0)
    with pytest.raises(ValueError, match="number of eigenvalues"):
        spectral_flow(lambda x: np.ones(3 if x > 0 else 2), -1.0, 1.0)
