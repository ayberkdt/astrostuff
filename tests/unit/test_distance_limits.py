"""Best histories and limits for synthetic distances: independent searches, exact cases, consistency of the options."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import least_squares

from kozmos.cosmology.distance_likelihood import BaoData, supernova_data, supernova_fit
from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.limits import DistanceFit, EmptyRegionError, ramp_history, supernova_nodes

Z = np.array([0.3, 0.5, 0.7, 0.9, 1.3, 1.5, 2.3])
CMB = (np.array([0.01041, 0.02223, 0.14143]), CMB_PRIOR_COVARIANCE)


def _bao(error=0.01):
    """Two correlated distances at each redshift (one average at the first), with round numbers for the errors."""
    quantity, z = ["DV"], [Z[0]]
    for a in Z[1:]:
        quantity += ["DM", "DH"]
        z += [a, a]
    size = np.array(
        [7.9, *np.ravel([[13.6, 21.9], [17.4, 19.5], [21.6, 17.6], [27.6, 14.2], [30.5, 12.8], [39.0, 8.6]])]
    )
    sigma = size * np.array([error] + [error, 1.7 * error] * 6)
    correlation = np.eye(13)
    for i in range(1, 13, 2):
        correlation[i, i + 1] = correlation[i + 1, i] = -0.45
    return BaoData(np.array(z), tuple(quantity), size, correlation * sigma * sigma[:, None])


def _sample(n=300, seed=0):
    rng = np.random.default_rng(seed)
    z = np.sort(np.exp(rng.uniform(np.log(0.02), np.log(1.2), n)))
    systematic = 0.03 * np.outer(np.log(z / 0.2), np.log(z / 0.2)) * 0.03
    return supernova_data(
        z, 40.0 + 5 * np.log10(z) + rng.normal(0, 0.15, n), covariance=np.eye(n) * 0.15**2 + systematic
    )


SAMPLE = supernova_nodes(_sample(), 14)


def _fit(**options):
    return DistanceFit(**{"bao": _bao(), "supernovae": SAMPLE, "cmb": CMB, **options})


def _dark(h, w0, wa, setting):
    today = h * h - float(setting.region.known[0]) / setting.unit
    return lambda z: today * (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))


def _with_truth(fit, h=0.67, w0=-1.0, wa=0.0, y=(0.0, 0.0), noise=None):
    setting = fit.setting(y)
    point = fit.point_of(setting, _dark(h, w0, wa, setting))
    data = fit.predicted(setting, point, y)
    if noise is not None:
        data = type(data)(*(a + b for a, b in zip(data, fit.noise(noise), strict=True)))
    return fit.with_data(data), setting, point


def test_supernova_nodes_keep_the_information():
    data = _sample()
    nodes = supernova_nodes(data, 40)
    assert nodes.count == 300 and nodes.redshift.size == 40
    histories = [(0.3, -1.0), (0.25, -0.8), (0.4, -1.2)]
    exact, reduced = [], []
    for omega, w in histories:

        def e(z, omega=omega, w=w):
            return np.sqrt(omega * (1.0 + z) ** 3 + (1.0 - omega) * (1.0 + z) ** (3.0 * (1.0 + w)))

        exact.append(supernova_fit(data, e).chi2)
        distance = np.asarray(comoving_distance_hubble_units(nodes.redshift, e))
        rest = 5.0 * np.log10(distance / nodes.reference) - nodes.difference_mag
        reduced.append(rest @ nodes.precision @ rest + nodes.chi2_rest)
    assert np.allclose(exact, reduced, atol=0.05)
    # a small sample keeps its own redshifts, and nothing is lost
    small = supernova_nodes(_sample(20), 30)
    assert small.redshift.size == 20 and small.chi2_rest == pytest.approx(0.0, abs=1e-9)


def test_a_cosmological_constant_is_recovered():
    fit, setting, point = _with_truth(_fit())
    best = fit.best()
    assert best.chi2 == pytest.approx(0.0, abs=1e-5) and best.lower_bound <= best.chi2 + 1e-12
    assert np.allclose(best.standardized, 0.0, atol=0.02)
    assert setting.region.values(point).min() > -1e-9  # the cosmological constant lies on the border of the set
    assert best.sound_horizon_mpc == pytest.approx(147.1, abs=0.5)


def _piecewise(fit, levels, y):
    """Point of a history with a density that is constant in small steps; an independent way to compute distances."""
    setting = fit.setting(y)
    edges = np.append(np.linspace(0.0, 2.3, len(levels)), np.inf)

    def density(z):
        return levels[np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(levels) - 1)]

    region = setting.region
    fine = np.unique(np.concatenate([region.redshift, edges[:-1]]))
    x, w = np.polynomial.legendre.leggauss(4)
    t = fine[:-1, None] + np.diff(fine)[:, None] * 0.5 * (x + 1.0)
    d = (region.known_density(t) + setting.unit * density(t)) ** -0.5
    path = np.concatenate([[0.0], np.cumsum(np.sum(np.diff(fine)[:, None] * 0.5 * w * d, axis=1))])
    at = path[np.searchsorted(fine, region.redshift)]
    nodes = (region.known + setting.unit * density(region.redshift)) ** -0.5
    s = np.linspace(np.log1p(2.3), np.log1p(region.last_redshift), 81)
    u = s[:-1, None] + np.diff(s)[:, None] * 0.5 * (x + 1.0)
    far = (region.known_density(np.expm1(u)) + setting.unit * levels[-1]) ** -0.5 * np.exp(u)
    return setting, np.concatenate([nodes, np.diff(at), [at[-1] + np.sum(np.diff(s)[:, None] * 0.5 * w * far)]])


@pytest.mark.parametrize("seed", [1, 2])
def test_against_a_search_over_staircases(seed):
    """scipy minimizes over 60 non-negative steps of the density; the convex program must be a little better."""
    fit, _, _ = _with_truth(_fit(highest_w=None), w0=-0.8, wa=-0.8, noise=np.random.default_rng(seed))
    best = fit.best()
    roots = [np.linalg.inv(np.linalg.cholesky(fit.bao.covariance))]
    value, vector = np.linalg.eigh(fit.supernovae.precision)
    roots.append((vector * np.sqrt(np.clip(value, 0.0, None))).T)
    roots.append(np.linalg.inv(np.linalg.cholesky(CMB[1])))

    def residual(p):
        y, levels = p[:2], np.cumsum(np.abs(p[2:]))
        setting, point = _piecewise(fit, levels, y)
        return np.concatenate(
            [r @ (a - b) for r, a, b in zip(roots, fit.predicted(setting, point, y), fit.data, strict=True)]
        )

    start = np.concatenate([[0.0, 0.0, 0.29], np.full(59, 2e-4)])
    other = least_squares(residual, start, bounds=([-8, -8] + [0.0] * 60, np.inf), xtol=1e-10, ftol=1e-10, max_nfev=300)
    assert best.lower_bound <= 2.0 * other.cost + 1e-6
    assert 2.0 * other.cost - best.chi2 < 0.6  # the steps of the search sit on a grid, those of the best history do not


def test_the_proof_holds_for_the_straightened_problem():
    fit, _, _ = _with_truth(_fit(), w0=-0.7, wa=-1.0, noise=np.random.default_rng(3))
    best = fit.best()
    straight = fit.straightened(best)
    again = straight.best(start=best.standardized)
    assert again.chi2 == pytest.approx(best.chi2, abs=2e-3)
    assert again.chi2 - again.lower_bound < 1e-6
    x = again.point
    _, _, hessian = straight.objective(straight.setting(again.standardized))(x, True)
    assert np.linalg.eigvalsh(hessian * x * x[:, None]).min() > -1e-9  # an exact quadratic function that opens upwards


def test_wider_classes_fit_better():
    fit, _, _ = _with_truth(_fit(), w0=-0.7, wa=-1.0, noise=np.random.default_rng(4))
    chi2 = [
        fit.changed(lowest_w=a, highest_w=b).best().chi2
        for a, b in ((-1, 1), (-1, None), (-1.2, 1), (-1.2, None), (-2, None))
    ]
    assert chi2[0] >= chi2[1] - 1e-6 and chi2[0] >= chi2[2] >= chi2[3] - 1e-6 >= chi2[4] - 2e-6


def test_the_best_history_exists():
    fit, _, _ = _with_truth(_fit(), w0=-0.7, wa=-0.6, noise=np.random.default_rng(5))
    best = fit.best()
    history = ramp_history(best.region, best.point)
    d, r = history.hubble_distance(best.region.redshift), history.comoving_distance(best.region.redshift)
    assert np.allclose(d, best.region.hubble_distances(best.point), rtol=1e-10)
    assert np.allclose(r, best.region.comoving_distances(best.point), atol=1e-9)
    w = history.equation_of_state(np.linspace(0.0, 2.29, 3000))
    assert w.min() > -1.0 - 1e-6 and w.max() < 1.0 + 1e-6


def test_limits_of_a_property():
    fit, setting, point = _with_truth(_fit(lowest_w=-2.0), w0=-0.9, wa=-0.3)
    best = fit.best()
    quantity = fit.mean_w_between(0.5, 0.9)
    truth = quantity(setting, point)[0]
    ranges = []
    for room in (0.3, 1.0, 4.0):
        low, high = (fit.extreme(quantity, best.chi2 + room, s, best=best) for s in (-1, 1))
        assert low.chi2 <= best.chi2 + room * (1 + 1e-6) and high.chi2 <= best.chi2 + room * (1 + 1e-6)
        assert low.value < truth < high.value
        ranges.append(high.value - low.value)
    assert ranges[0] < ranges[1] < ranges[2]
    # the same limit from the other side: the best history with a mean w above the value found has just that chi-square
    # (the quantity is not linear, so the condition is a convex set of its own)
    high = fit.extreme(quantity, best.chi2 + 1.0, 1, best=best)
    held = fit.changed(mean_w=[(0.5, 0.9, high.value)]).best()
    assert held.chi2 == pytest.approx(best.chi2 + 1.0, abs=0.02)
    with pytest.raises(EmptyRegionError):
        fit.extreme(quantity, best.chi2 - 0.1, 1, best=best)


def test_properties_of_a_known_history():
    fit = _fit(extra_redshift=(0.1,), lowest_w=-2.0)
    setting = fit.setting((0.0, 0.0))
    h, w = 0.68, -0.85
    x = fit.point_of(setting, _dark(h, w, 0.0, setting))
    assert fit.mean_w_between(0.1, 1.3)(setting, x)[0] == pytest.approx(w, rel=1e-10)
    assert fit.expansion_rate_at(0.0)(setting, x)[0] == pytest.approx(100.0 * h, rel=1e-10)
    dark = float(_dark(h, w, 0.0, setting)(0.5))
    total = float(setting.region.known[fit.node(0.5)]) / setting.unit + dark
    assert fit.dark_share_at(0.5)(setting, x)[0] == pytest.approx(dark / total, rel=1e-10)
    speeds = [100.0 * h / 1.0, fit.expansion_rate_at(0.7)(setting, x)[0] / 1.7]
    assert fit.speed_ratio_between(0.0, 0.7)(setting, x)[0] == pytest.approx(np.log(speeds[0] / speeds[1]), rel=1e-9)
    for quantity in (
        fit.mean_w_between(0.1, 1.3),
        fit.expansion_rate_at(0.3),
        fit.dark_share_at(0.5),
        fit.speed_ratio_between(0.1, 0.9),
    ):
        value, gradient = quantity(setting, x)
        step = 1e-6 * x * np.random.default_rng(0).normal(size=x.size)
        assert quantity(setting, x + step)[0] - quantity(setting, x - step)[0] == pytest.approx(
            2.0 * gradient @ step, rel=1e-6, abs=0.0
        )


def test_without_the_microwave_background():
    """Distances alone cannot tell dark energy from matter: a smaller matter density is always at least as good."""
    whole, _, _ = _with_truth(_fit(), w0=-0.75, wa=-0.9, noise=np.random.default_rng(6))
    fit = whole.changed(cmb=None, highest_w=None)
    amounts = [0.0, 1e-6, 1e-4, 2e-4, 3.4e-4, 4.5e-4]  # (H0 r_d / c)^2 Omega_m; 3.4e-4 for the truth
    chi2 = [fit.changed(matter=m).best().chi2 for m in amounts]
    assert np.all(np.diff(chi2) >= -1e-5) and chi2[-1] > chi2[0] + 1.0
    assert chi2[1] == pytest.approx(chi2[0], abs=0.05)


def test_averages_over_a_bin():
    bins = [(2, 0.4, 0.6), (4, 0.6, 0.8), (6, 0.8, 1.1)]
    plain, _, point = _with_truth(_fit())
    fit = plain.changed(averaged=bins)
    setting = fit.setting((0.0, 0.0))
    x = fit.point_of(setting, _dark(0.67, -1.0, 0.0, setting))
    averaged = fit.predicted(setting, x, (0.0, 0.0)).bao
    assert np.allclose(averaged, plain.data.bao, rtol=2e-4)  # a smooth history: the same numbers
    assert not np.allclose(averaged[2], plain.data.bao[2], rtol=1e-9)
    with pytest.raises(ValueError, match="D_H"):
        _fit(averaged=[(1, 0.4, 0.6)])
    with pytest.raises(ValueError, match="flat"):
        _fit(averaged=bins, curvature_h2=1e-3)


@pytest.mark.parametrize(
    "options", [{}, {"curvature_h2": 2e-3}, {"curvature_h2": -2e-3}, {"averaged": [(2, 0.4, 0.6)]}]
)
def test_derivatives_of_chi_square(options):
    fit = _fit(**options)
    setting = fit.setting((0.4, -0.7))
    f, x = fit.objective(setting), setting.region.inside(0.33 * setting.unit)
    value, gradient, hessian = f(x, True)
    assert value == f(x, False)[0]
    step = 1e-5 * x * np.random.default_rng(1).normal(size=x.size)
    assert f(x + step, False)[0] - f(x - step, False)[0] == pytest.approx(2.0 * gradient @ step, rel=1e-6)
    change = f(x + step, True)[1] - f(x - step, True)[1]
    assert np.allclose(change, 2.0 * hessian @ step, atol=1e-6 * np.abs(change).max())


def test_noise_has_the_right_covariance():
    fit = _fit()
    rng = np.random.default_rng(2)
    draws = [fit.noise(rng) for _ in range(4000)]
    bao = np.cov(np.array([d.bao for d in draws]).T)
    assert np.allclose(np.sqrt(np.diag(bao) / np.diag(fit.bao.covariance)), 1.0, atol=0.05)
    sn = np.array([d.supernovae for d in draws])
    chi2 = np.einsum("ij,jk,ik->i", sn, fit.supernovae.precision, sn)
    assert chi2.mean() == pytest.approx(13.0, abs=0.35)  # 14 nodes, one constant is free
    assert np.allclose(
        np.cov(np.array([d.cmb for d in draws]).T),
        CMB[1],
        atol=0.08 * np.sqrt(np.outer(np.diag(CMB[1]), np.diag(CMB[1]))),
    )


def test_input_is_checked():
    with pytest.raises(ValueError, match="acoustic oscillations, supernovae"):
        DistanceFit(cmb=CMB)
    with pytest.raises(ValueError, match="sound horizon"):
        DistanceFit(supernovae=SAMPLE, matter=1e-4)
    with pytest.raises(ValueError, match="three means"):
        _fit(cmb=(np.zeros(2), np.eye(2)))
    with pytest.raises(ValueError, match="not a node"):
        _fit().mean_w_between(0.123, 0.5)
    with pytest.raises(EmptyRegionError, match="tabulated"):
        _fit().setting((40.0, 0.0))
