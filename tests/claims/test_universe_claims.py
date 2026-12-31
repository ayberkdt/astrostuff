"""Evidence for the claims about the microwave background, inverse problems, the distance ladder and star formation."""

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
from ykn_case import observe_scenario

from kozmos.cmb import Universe, cmb_spectra
from kozmos.cosmology.distance_ladder import (
    CEPHEIDS,
    HUBBLE,
    SLOPE,
    DistanceLadder,
    hubble_constant_range,
    solve_ladder,
)
from kozmos.cosmology.history import comoving_distance_hubble_units
from kozmos.galaxies.abundance import halo_bias, halo_multiplicity_function
from kozmos.inversion import confidence_limit, linear_data, strict_range
from kozmos.limits import calibrated_supernova_nodes
from kozmos.nucleosynthesis import light_elements
from kozmos.star_formation import core_collapse_efficiency, madau_dickinson_rate, stellar_mass_density

# [Planck2020] Table 2: omega_b, omega_c, H0, tau; then z_*, r_*, 100 theta_*, z_drag, r_drag with their errors
PLANCK = {
    "TT": ((0.02212, 0.1206, 66.88, 0.0522), (1090.30, 144.46, 1.04097, 1059.39, 147.21), (0.41, 0.48, 4.6e-4, 0.46, 0.48)),
    "TE": ((0.02249, 0.1177, 68.44, 0.0496), (1089.57, 144.95, 1.04156, 1060.03, 147.59), (0.42, 0.48, 4.9e-4, 0.54, 0.49)),
    "TTTEEE": ((0.02236, 0.1202, 67.27, 0.0544), (1089.95, 144.39, 1.04109, 1059.93, 147.05), (0.27, 0.30, 3.0e-4, 0.30, 0.30)),
    "lensing": ((0.02237, 0.1200, 67.36, 0.0544), (1089.92, 144.43, 1.04110, 1059.94, 147.09), (0.25, 0.26, 3.1e-4, 0.30, 0.26)),
    "BAO": ((0.02242, 0.11933, 67.66, 0.0561), (1089.80, 144.57, 1.04119, 1060.01, 147.21), (0.21, 0.22, 2.9e-4, 0.29, 0.23)),
}  # fmt: skip


@pytest.mark.ykn_claim("cmb.recombination.ionization_history#planck")
@pytest.mark.parametrize("data", list(PLANCK))
def test_derived_numbers_of_planck(data):
    observe_scenario(data=data)
    (omega_b, omega_c, h0, tau), published, error = PLANCK[data]
    u = Universe(h=h0 / 100.0, omega_b=omega_b, omega_c=omega_c, optical_depth=tau)
    last, drag = u.decoupling_redshift, u.drag_redshift
    found = (last, u.sound_horizon(last), 100.0 * u.acoustic_angle, drag, u.sound_horizon(drag))
    # the printed parameters are rounded: 5e-5 in omega_c moves the angle by 0.2 of its error
    assert np.all(np.abs(np.subtract(found, published)) < 0.4 * np.array(error))


# [PlanckLegacy2020] Table 5: multipole, height and its error. In TT the extrema beyond the fifth are measured after a
# damping tail has been removed, and those of TE with parabolas, which cut the deepest trough by 4.7 per cent.
EXTREMA = {
    "TT": [(220.6, 5733, 39), (416.3, 1713, 20), (538.1, 2586, 23), (675.5, 1799, 14), (809.8, 2518, 17)],
    "EE": [
        (145.0, 1.11, 0.04), (195.0, 0.79, 0.08), (398.3, 21.45, 0.31), (522.0, 7.18, 0.29), (690.4, 38.1, 0.6),
        (831.8, 12.6, 0.4), (993.1, 42.6, 0.8), (1158.8, 12.0, 1.1), (1296.4, 31.5, 1.3),
    ],
}  # fmt: skip


@pytest.fixture(scope="module")
def spectra():
    return cmb_spectra(Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544), l_max=1500)


@pytest.mark.ykn_claim("cmb.spectra.cmb_spectra#extrema")
@pytest.mark.parametrize("spectrum", ["TT", "EE"])
def test_measured_peaks_and_troughs(spectrum, spectra):
    observe_scenario(spectrum=spectrum)
    d = {"TT": spectra.tt, "EE": spectra.ee}[spectrum]
    turns = 100 + np.flatnonzero((d[100:1499] - d[99:1498]) * (d[101:1500] - d[100:1499]) < 0.0)
    for multipole, height, error in EXTREMA[spectrum]:
        here = turns[np.argmin(np.abs(turns - multipole))]
        assert abs(here - multipole) < 6.5
        assert abs(d[here] - height) < 1.5 * error


@pytest.mark.ykn_claim("inversion.strict_limits.confidence_limit#coverage")
@pytest.mark.parametrize("side", ["upper", "lower"])
@pytest.mark.parametrize("shape", ["positive", "decreasing"])
def test_coverage_for_the_least_favourable_function(side, shape):
    observe_scenario(side=side, shape=shape)
    t = np.linspace(0.05, 3.0, 60)
    width = np.full(60, t[1] - t[0])
    kernel = np.exp(-np.outer(np.array([0.3, 0.8, 1.5, 2.5, 4.0, 7.0]), t)) * width
    sigma, expected = np.full(6, 0.01), np.exp(-t)
    weight = np.where(t < 1.0, width, 0.0)
    rng = np.random.default_rng(8)
    plan = confidence_limit(linear_data(t, kernel, kernel @ expected, sigma), weight, expected, 0.95, side, shape)
    worst = plan.extreme
    truth, inside = float(weight @ worst), 0
    noise = rng.standard_normal((20000, 6)) * sigma
    limits = (kernel @ worst + noise) @ plan.coefficients
    shift = 1.6448536269514722 * np.linalg.norm(sigma * plan.coefficients)
    inside = np.mean(limits + shift >= truth) if side == "upper" else np.mean(limits - shift <= truth)
    assert inside == pytest.approx(0.95, abs=0.006)


@pytest.mark.ykn_claim("inversion.strict_limits.strict_range#attained")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_function_does_better(seed):
    observe_scenario(seed=seed)
    rng = np.random.default_rng(seed)
    t, n = np.linspace(0.0, 1.0, 12), 5
    kernel = np.abs(rng.normal(1.0, 0.6, (n, 12)))
    truth = rng.uniform(0.2, 2.0, 12)
    data = linear_data(t, kernel, kernel @ truth + rng.normal(0.0, 0.3, n), np.full(n, 0.3))
    weight = rng.uniform(0.0, 1.0, 12)
    low, high = strict_range(data, weight, 9.0)
    for limit, sign in ((low, 1.0), (high, -1.0)):
        assert data.chi_square(limit.extreme) <= 9.0 * (1.0 + 1e-6) and np.all(limit.extreme >= 0.0)
        assert weight @ limit.extreme == pytest.approx(limit.value, rel=1e-6)
        found = minimize(  # an independent search over all positive functions
            lambda f, s=sign: s * float(weight @ f), truth, jac=lambda f, s=sign: s * weight, method="trust-constr",
            constraints=[LinearConstraint(np.eye(12), 0.0, np.inf), NonlinearConstraint(data.chi_square, 0.0, 9.0)],
            options={"maxiter": 600, "gtol": 1e-7, "xtol": 1e-9},
        )  # fmt: skip
        assert sign * (weight @ found.x) >= sign * limit.value - 1e-4 * abs(limit.value)
        assert weight @ found.x == pytest.approx(limit.value, rel=2e-2)


def _ladder(rng, bend):
    """Five galaxies with Cepheids and supernovae, one anchor, 60 supernovae in the Hubble flow; H0 = 70."""
    g = np.random.default_rng(21)
    names = (*(f"host {i}" for i in range(5)), "anchor", CEPHEIDS, SLOPE, "supernova", HUBBLE)
    rows, y, sigma = [], [], []

    def add(value, error, entries):
        row = np.zeros(len(names))
        for i, factor in entries.items():
            row[i] = factor
        rows.append(row)
        y.append(value)
        sigma.append(error)

    def magnitude(x):
        return -5.9 - 3.3 * x - bend * max(x - 0.4, 0.0)

    for i in range(5):
        mu = 30.0 + 0.4 * i
        for x in g.uniform(0.1 * i, 1.1, 50):
            add(mu + magnitude(x), 0.2, {i: 1.0, 6: 1.0, 7: x})
        add(mu - 19.25, 0.1, {i: 1.0, 8: 1.0})
    for x in g.uniform(-0.3, 1.1, 250):
        add(magnitude(x), 0.2, {5: 1.0, 6: 1.0, 7: x})
    add(0.0, 0.03, {5: 1.0})
    for _ in range(60):
        add(-19.25 - 5.0 * np.log10(70.0), 0.13, {8: 1.0, 9: -1.0})
    data = np.array(y) + (0.0 if rng is None else rng.standard_normal(len(y)) * np.array(sigma))
    return DistanceLadder(data, np.array(rows), np.diag(np.array(sigma) ** 2), names)


@pytest.mark.ykn_claim("cosmology.distance_ladder.solve_ladder#coverage")
@pytest.mark.parametrize("anchor", ["measured"])
def test_errors_of_the_ladder(anchor):
    observe_scenario(anchor=anchor)
    rng = np.random.default_rng(1)
    pulls = []
    for _ in range(400):
        fit = solve_ladder(_ladder(rng, 0.0))
        pulls.append((np.log(fit.hubble_constant / 70.0)) / (fit.hubble_error / fit.hubble_constant))
    assert abs(np.mean(pulls)) < 0.15
    assert np.std(pulls) == pytest.approx(1.0, abs=0.1)


@pytest.mark.ykn_claim("cosmology.distance_ladder.hubble_constant_range#bent")
@pytest.mark.parametrize("bend", [0.5, 1.0])
def test_a_bend_does_not_bias_the_free_relation(bend):
    observe_scenario(bend=bend)
    ladder = _ladder(None, bend)
    bias = solve_ladder(ladder).hubble_constant - 70.0
    free = hubble_constant_range(ladder, relation="decreasing", nodes=28).best - 70.0
    assert abs(free) < 0.1 * abs(bias)
    assert abs(bias) > 0.5


@pytest.mark.ykn_claim("limits.distance_limits.calibrated_supernova_nodes#distances")
@pytest.mark.parametrize("h0", [60.0, 80.0])
def test_calibrated_distances(h0):
    observe_scenario(h0=h0)
    g = np.random.default_rng(3)
    z = np.concatenate([np.full(30, 0.005), np.exp(g.uniform(np.log(0.02), np.log(1.4), 400))])
    known = np.concatenate([g.uniform(29.0, 33.0, 30), np.full(400, np.nan)])

    def distance(t):
        return (
            np.asarray(comoving_distance_hubble_units(t, lambda s: np.sqrt(0.28 * (1 + s) ** 3 + 0.72)))
            * 299792.458
            / h0
        )

    m = np.where(np.isfinite(known), known, 5.0 * np.log10(distance(z) * (1.0 + z)) + 25.0) - 19.3
    nodes = calibrated_supernova_nodes(z, m, 0.01 * np.eye(430), known, nodes=25)
    found = nodes.reference * 10.0 ** (nodes.difference_mag / 5.0)
    assert found == pytest.approx(distance(nodes.redshift), rel=1e-3)


@pytest.mark.ykn_claim("star_formation.cosmic_history.stellar_mass_density#review")
@pytest.mark.parametrize(
    "epoch", ["half_before_1.3", "quarter_before_the_peak", "quarter_after_0.7", "percent_before_6"]
)
def test_when_the_stars_formed(epoch):
    observe_scenario(epoch=epoch)

    def hubble(z):
        return 70.0 * np.sqrt(0.3 * (1.0 + np.asarray(z)) ** 3 + 0.7)

    def share(z):
        return float(stellar_mass_density(z, madau_dickinson_rate, hubble) / stellar_mass_density(0.0, madau_dickinson_rate, hubble))  # fmt: skip

    if epoch == "half_before_1.3":
        assert share(1.3) == pytest.approx(0.50, abs=0.03)
    elif epoch == "quarter_before_the_peak":
        assert share(1.9) == pytest.approx(0.25, abs=0.03)
    elif epoch == "quarter_after_0.7":
        assert 1.0 - share(0.7) == pytest.approx(0.25, abs=0.03)
    else:
        assert share(6.0) < 0.013


@pytest.mark.ykn_claim("star_formation.cosmic_history.core_collapse_efficiency#salpeter")
@pytest.mark.parametrize("highest", [40, 50])
def test_supernovae_per_solar_mass(highest):
    observe_scenario(highest=highest)
    published = {40: 0.0068, 50: 0.0070}[highest]
    assert core_collapse_efficiency(8.0, float(highest)) == pytest.approx(published, abs=6e-5)


@pytest.mark.ykn_claim("galaxies.abundance.halo_bias#all_matter")
@pytest.mark.parametrize("kind", ["sheth_tormen", "press_schechter"])
def test_all_haloes_together_are_the_matter(kind):
    observe_scenario(kind=kind)
    x = np.linspace(-60.0, 4.0, 400001)  # ln(1 / sigma)
    share = halo_multiplicity_function(np.exp(-x), kind)
    assert np.trapezoid(share, x) == pytest.approx(1.0, abs=3e-5)
    assert np.trapezoid(share * halo_bias(np.exp(-x), kind), x) == pytest.approx(1.0, abs=3e-5)


# [Pitrou2021] table 2 at omega_b = 0.02242 and 879.4 s; [Pitrou2018] table VI, first coefficients
PUBLISHED = {
    "helium-4": (0.24721, 1e-3),
    "deuterium": (2.439e-5, 1e-3),
    "helium-3": (1.039e-5, 1e-3),
    "lithium-7": (5.464e-10, 0.02),
}
COEFFICIENTS = {
    "baryons": (0.039039, -1.64550, -0.56699, 2.07605),
    "neutrinos": (0.163552, 0.40901, 0.13587, -0.27675),
    "lifetime": (0.731614, 0.42220, 0.14052, 0.43829),
}


@pytest.mark.ykn_claim("nucleosynthesis.light_elements.light_elements#abundances")
@pytest.mark.parametrize("element", list(PUBLISHED))
def test_published_abundances(element):
    observe_scenario(element=element)
    made = light_elements(0.02242, lifetime_s=879.4)
    found = dict(zip(PUBLISHED, (made.helium_fraction, made.deuterium, made.helium3, made.lithium7), strict=True))
    value, tolerance = PUBLISHED[element]
    assert found[element] == pytest.approx(value, rel=tolerance)


@pytest.mark.ykn_claim("nucleosynthesis.light_elements.light_elements#sensitivities")
@pytest.mark.parametrize("parameter", list(COEFFICIENTS))
def test_published_sensitivities(parameter):
    observe_scenario(parameter=parameter)

    def logs(factor):
        made = light_elements(
            0.02225 * (factor if parameter == "baryons" else 1.0),
            n_eff=3.044 + (3.0 * (factor - 1.0) if parameter == "neutrinos" else 0.0),
            lifetime_s=879.5 * (factor if parameter == "lifetime" else 1.0),
        )
        return np.log([made.helium_fraction, made.deuterium, made.helium3, made.lithium7])

    slope = (logs(1.02) - logs(0.98)) / 0.04
    assert slope == pytest.approx(COEFFICIENTS[parameter], abs=0.013)
