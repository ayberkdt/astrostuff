"""Distances in megaparsec from calibrated supernovae, and an early universe that is given by its numbers."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.distance_likelihood import BaoData, supernova_data
from kozmos.cosmology.early_universe import CMB_PRIOR_COVARIANCE
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.limits import DistanceFit, EarlyNumbers, calibrated_supernova_nodes, supernova_nodes

CMB = (np.array([0.01041, 0.02223, 0.14143]), CMB_PRIOR_COVARIANCE)
H0 = 70.0


def _distance_mpc(z):
    return np.asarray(comoving_distance_hubble_units(z, lambda t: np.sqrt(0.3 * (1 + t) ** 3 + 0.7))) * 299792.458 / H0


def _ladder(rng=None, near=40, far=400, error=0.12):
    g = np.random.default_rng(5)
    mu = np.concatenate([g.uniform(29.0, 33.0, near), np.full(far, np.nan)])
    z = np.concatenate([np.full(near, 0.005), np.exp(g.uniform(np.log(0.02), np.log(1.5), far))])
    m = np.where(np.isfinite(mu), mu, 5.0 * np.log10(_distance_mpc(z) * (1.0 + z)) + 25.0) - 19.25
    covariance = np.eye(z.size) * error**2 + 4e-4
    if rng is not None:
        m = m + np.linalg.cholesky(covariance) @ rng.standard_normal(z.size)
    return z, m, covariance, mu


def _bao():
    z = np.array([0.5, 0.5, 0.9, 0.9, 1.4, 1.4, 2.3, 2.3])
    quantity = ("DM", "DH") * 4
    value = (
        np.where(np.arange(8) % 2 == 0, _distance_mpc(z), 299792.458 / H0 / np.sqrt(0.3 * (1 + z) ** 3 + 0.7)) / 145.0
    )
    return BaoData(z, quantity, value, np.diag((0.01 * value) ** 2))


def test_calibrated_nodes_give_distances():
    nodes = calibrated_supernova_nodes(*_ladder(), nodes=20)
    truth = 5.0 * np.log10(_distance_mpc(nodes.redshift) / nodes.reference)
    assert nodes.absolute
    assert nodes.difference_mag == pytest.approx(truth, abs=2e-3)  # linear interpolation between the nodes
    assert nodes.chi2_rest < 1e-2
    # the mean of the calibrators limits a common shift: 0.12 / sqrt(40), to be added to the error of the others
    one = np.ones(nodes.redshift.size)
    assert (one @ nodes.precision @ one) ** -0.5 == pytest.approx(0.12 * np.sqrt(1 / 40 + 1 / 400), rel=1e-6)


def test_a_shift_of_the_ladder_shifts_all_distances():
    z, m, covariance, mu = _ladder(np.random.default_rng(1))
    first = calibrated_supernova_nodes(z, m, covariance, mu, nodes=12)
    second = calibrated_supernova_nodes(z, m, covariance, mu + 0.1, nodes=12)
    assert second.difference_mag - first.difference_mag == pytest.approx(0.1, abs=1e-9)
    assert second.precision == pytest.approx(first.precision, rel=1e-9)
    # without the calibrators only the shape remains, the same as from the reduction without a ladder
    far = ~np.isfinite(mu)
    plain = supernova_nodes(supernova_data(z[far], m[far], covariance=covariance[np.ix_(far, far)]), 12)
    shape = first.difference_mag - np.mean(first.difference_mag)
    assert shape == pytest.approx(plain.difference_mag - np.mean(plain.difference_mag), abs=5e-3)
    for wrong in (np.full(z.size, np.nan), np.full(z.size, 30.0)):
        with pytest.raises(ValueError, match="known distance"):
            calibrated_supernova_nodes(z, m, covariance, wrong)


def test_unknown_luminosity_removes_one_number_and_nothing_else():
    rng = np.random.default_rng(2)
    z, m, covariance, mu = _ladder()
    # errors that the calibrators share with some of the others
    shared = rng.normal(size=(z.size, 3)) * 0.05
    nodes = calibrated_supernova_nodes(z, m, covariance + shared @ shared.T, mu, nodes=12)
    free = nodes.with_unknown_luminosity()
    assert not free.absolute
    assert free.count == nodes.count
    assert free.with_unknown_luminosity() is free
    one = np.ones(12)
    for _ in range(5):
        d = 0.03 * rng.standard_normal(12)
        r = d - free.difference_mag
        best = r - one * (one @ nodes.precision @ r) / (one @ nodes.precision @ one)
        assert r @ free.precision @ r == pytest.approx(best @ nodes.precision @ best, rel=1e-6)
        assert (r + 0.3) @ free.precision @ (r + 0.3) == pytest.approx(r @ free.precision @ r, rel=1e-6)
    assert free.reference * 4000.0 == pytest.approx(nodes.reference)


def test_early_numbers_agree_with_the_microwave_background():
    # the same class after the same early universe, given once by the prior and once by its numbers
    usual = DistanceFit(bao=_bao(), supernovae=supernova_nodes(_plain()), cmb=CMB)
    y = (0.3, -0.4)
    s = usual.setting(y)
    spread = usual._angle_variance**0.5 / s.angle
    early = EarlyNumbers(
        s.sound_horizon,
        float((CMB[0][1:] + usual._lower @ np.array(y))[1]),
        s.horizon_ratio * s.sound_horizon / s.angle,
        s.region.last_redshift,
        spread,
    )
    given = usual.changed(cmb=None, early=early)
    t = given.setting()
    x = usual._start(s, None)
    a, b = usual.objective(s)(x, True), given.objective(t)(x, True)
    assert b[0] == pytest.approx(a[0] - s.chi2, rel=1e-6)
    assert b[1] == pytest.approx(a[1], rel=1e-6, abs=1e-6 * np.abs(a[1]).max())
    best = given.best()
    assert best.sound_horizon_mpc == s.sound_horizon
    assert best.densities.size == 0
    assert best.chi2 - best.lower_bound < 1e-3


def _plain():
    z, m, covariance, mu = _ladder(np.random.default_rng(2))
    far = ~np.isfinite(mu)
    return supernova_data(z[far], m[far], covariance=covariance[np.ix_(far, far)])


def test_hubble_constant_without_the_microwave_background():
    # calibrated supernovae and acoustic oscillations: every history with -1 <= w <= 1 after r_d = 145 Mpc
    from kozmos.cosmology.early_universe import neutrino_density_h2, photon_density_h2

    light = photon_density_h2() + neutrino_density_h2(0.0)
    fit = DistanceFit(
        bao=_bao(),
        supernovae=calibrated_supernova_nodes(*_ladder(), nodes=20),
        early=EarlyNumbers(145.0, 0.3 * 0.49 - light),
    )
    best = fit.best()
    assert best.chi2 < 0.2  # the truth is in the class up to the light that it has in addition
    rate = fit.expansion_rate_at(0.0)
    low, high = (fit.extreme(rate, best.chi2 + 1.0, d, best=best, accuracy=0.01).value for d in (-1, 1))
    assert low < H0 < high
    assert 0.5 < high - low < 6.0
    # a sound horizon that is 5 % too large contradicts the calibrated distances
    wrong = fit.changed(early=EarlyNumbers(152.0, 0.3 * 0.49 - light)).best()
    assert wrong.lower_bound > best.chi2 + 5.0


@pytest.mark.parametrize("distance", [None, 13900.0])
@pytest.mark.parametrize("curvature", [0.0, 0.002])
def test_derivatives(distance, curvature):
    fit = DistanceFit(
        bao=_bao(),
        supernovae=calibrated_supernova_nodes(*_ladder(), nodes=10),
        early=EarlyNumbers(145.0, 0.14, distance),
        curvature_h2=curvature,
    )
    setting = fit.setting()
    chi2, x = fit.objective(setting), fit._start(setting, None)
    _, gradient, hessian = chi2(x, True)
    rng = np.random.default_rng(3)
    for _ in range(3):
        step = 1e-5 * x * rng.standard_normal(x.size)
        up, down = chi2(x + step, True), chi2(x - step, True)
        assert (up[0] - down[0]) / 2.0 == pytest.approx(gradient @ step, rel=1e-5)
        assert (up[1] - down[1]) / 2.0 @ step == pytest.approx(step @ hessian @ step, rel=1e-4)


def test_data_of_a_history_and_their_noise():
    fit = DistanceFit(
        bao=_bao(),
        supernovae=calibrated_supernova_nodes(*_ladder(), nodes=10),
        early=EarlyNumbers(145.0, 0.14, 13900.0),
    )
    setting = fit.setting()
    x = fit._start(setting, None)
    exact = fit.with_data(fit.predicted(setting, x))
    chi2 = exact.objective(setting)(x, False)[0]
    assert chi2 == pytest.approx(((x[-1] * 145.0 / 13900.0) ** -1 - 1.0) ** 2 / 4e-8, rel=1e-9)
    assert fit.noise(np.random.default_rng(0)).cmb == pytest.approx([0.0])


def test_input_is_checked():
    nodes = calibrated_supernova_nodes(*_ladder(), nodes=10)
    with pytest.raises(ValueError, match="sound horizon in Mpc"):
        DistanceFit(bao=_bao(), supernovae=nodes)
    with pytest.raises(ValueError, match="replace"):
        DistanceFit(bao=_bao(), cmb=CMB, early=EarlyNumbers(145.0, 0.14))
    with pytest.raises(ValueError, match="positive"):
        DistanceFit(bao=_bao(), early=EarlyNumbers(-1.0, 0.14))
