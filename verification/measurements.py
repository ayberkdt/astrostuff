"""Do the predictions of the library agree with what was measured?

Three tables, because "agreement with data" can mean three things:

1. Predictions. A quantity is computed from other measured quantities and compared with a measurement that did not enter.
   Both errors count: that of the measurement and those of the inputs, which are carried through the calculation.
2. Whole data sets, for the universe that Planck measured from the microwave background: nothing is adjusted but what the data
   themselves leave open (a sound horizon, a luminosity). The table gives chi-square and its probability.
3. Published analyses repeated with the same data. This says nothing about nature; it says that reading, errors and fitting
   are those of the authors.

Rows that disagree stay in the tables. Whether a disagreement is a fault of the library, of a measurement or of the theory is
not decided by the number; the note says what is known.

    python verification/measurements.py      # two minutes; needs the data that the projects download into data/raw

Every measured number was read in the source that is named, on 30 and 31 December 2026, as a page image or a printed table.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SUN = 1.98841e30  # kg
MAS = math.pi / 180.0 / 3600.0 / 1000.0
YEAR = 365.25 * 86400.0
SAMPLES = {  # name of the sample in the library: its title and source
    "pantheon_plus": ("Pantheon+", "[Brout2022]"),
    "union3": ("Union3", "[Rubin2023]"),
    "union3_1": ("Union3.1", "[Hoyt2026]"),
    "des_y5": ("DES, five years", "[DES2024SN5YR]"),
    "des_dovekie": ("DES, Dovekie calibration", "[Popovic2025]"),
}
HIGHEST = 3000  # center of the last bandpower of the microwave background that is used
REACH = 3300  # highest multipole in the window of that bandpower; beyond it small structures matter for the lensing

# [Planck2020] table 2, column TT,TE,EE+lowE+lensing
PLANCK = {
    "omega_b": (0.02237, 0.00015),
    "omega_c": (0.1200, 0.0012),
    "h": (0.6736, 0.0054),
    "omega_m": (0.3153, 0.0073),
    "sigma8": (0.8111, 0.0060),
    "ln_as": (3.044, 0.014),
    "tilt": (0.9649, 0.0042),
    "tau": (0.0544, 0.0073),
    "omega_m h^3": (0.09633, 0.00030),
}


@dataclass(frozen=True)
class Prediction:
    """A measured number and how the library arrives at it without it.

    ``inputs`` are the measured quantities that enter, with their errors, or with a pair (upwards, downwards) if these differ.
    """

    subject: str
    name: str
    unit: str
    measured: float
    error: float | tuple[float, float]
    source: str
    predict: Callable[..., float]
    inputs: dict[str, tuple] = field(default_factory=dict)
    inputs_from: str = ""
    note: str = ""


def _both(error) -> tuple[float, float]:
    return error if isinstance(error, tuple) else (error, error)


def compare(row: Prediction) -> dict:
    """Prediction with its error, and the distance to the measurement in units of both errors together."""
    centre = {name: value[0] for name, value in row.inputs.items()}
    predicted = float(row.predict(**centre))
    up = down = 0.0
    for name, (value, error) in row.inputs.items():
        plus, minus = _both(error)
        for moved in (row.predict(**{**centre, name: value + plus}), row.predict(**{**centre, name: value - minus})):
            change = float(moved) - predicted
            if change > 0.0:
                up = math.hypot(up, change)
            else:
                down = math.hypot(down, change)
    # the side of each error that faces the other number counts
    difference = predicted - row.measured
    of_measurement = _both(row.error)[0 if difference > 0.0 else 1]
    of_prediction = down if difference > 0.0 else up
    return {
        "subject": row.subject,
        "name": row.name,
        "unit": row.unit,
        "measured": row.measured,
        "error": list(_both(row.error)),
        "source": row.source,
        "predicted": predicted,
        "error of the prediction": [up, down],
        "inputs from": row.inputs_from,
        "deviations": difference / math.hypot(of_measurement, of_prediction),
        "error that counts": math.hypot(of_measurement, of_prediction),
        "note": row.note,
    }


# ---- gravity --------------------------------------------------------------------------------------------------------------


def mercury() -> float:
    from kozmos.core.constants import ASTRONOMICAL_UNIT, GM_SUN, GRAVITATIONAL_CONSTANT
    from kozmos.relativity import perihelion_advance_rate_rad_s

    rate = perihelion_advance_rate_rad_s(
        GM_SUN.value / GRAVITATIONAL_CONSTANT.value, 0.38709927 * ASTRONOMICAL_UNIT.value, 0.20563593
    )
    return float(rate) * 100.0 * YEAR / (1000.0 * MAS)


def gravity_probe_b(semi_major_axis_km: float) -> float:
    from kozmos.core.constants import GM_EARTH, GRAVITATIONAL_CONSTANT
    from kozmos.relativity import geodetic_precession_circular_rad_s

    mass = GM_EARTH.value / GRAVITATIONAL_CONSTANT.value
    return -float(geodetic_precession_circular_rad_s(mass, semi_major_axis_km * 1e3)) * YEAR / MAS


def orbital_decay(period_s: float, scale: float) -> Callable[..., float]:
    """Change of the orbital period, from the change of the frequency of the waves, which is twice that of the orbit."""

    def predict(first: float, second: float) -> float:
        from kozmos.black_holes import chirp_mass_kg, gw_frequency_derivative_hz_s

        frequency = 2.0 / period_s
        rate = float(gw_frequency_derivative_hz_s(chirp_mass_kg(first * SUN, second * SUN), frequency))
        return -period_s * rate / frequency / scale

    return predict


def star_s2(mass: float, distance_pc: float, axis_mas: float, eccentricity: float) -> float:
    from kozmos.core.constants import PARSEC
    from kozmos.relativity import perihelion_advance_per_orbit_rad

    axis = axis_mas * MAS * distance_pc * PARSEC.value
    return float(perihelion_advance_per_orbit_rad(mass * 1e6 * SUN, axis, eccentricity)) / (60000.0 * MAS)


def ring(mass: float, distance_mpc: float) -> float:
    from kozmos.black_holes import shadow_angular_diameter_uas
    from kozmos.core.constants import PARSEC

    return float(shadow_angular_diameter_uas(mass * SUN, distance_mpc * 1e6 * PARSEC.value))


GRAVITY = [
    Prediction(
        "gravity",
        "Mercury: advance of the perihelion beyond the pull of the planets",
        "arcsec per century",
        42.98 * (1.0 + (2 * 2.1e-5 + 4.1e-5) / 3.0),
        0.005,
        "[Will2014] section 4.2, Eq. (65) with the measured beta and gamma; the error is the rounding of 42.98",
        mercury,
        inputs_from="orbit from the elements of the JPL",
    ),
    Prediction(
        "gravity",
        "Gravity Probe B: drift of a gyroscope in orbit around the Earth",
        "mas/yr",
        -6601.8,
        18.3,
        "[Everitt2011] abstract",
        gravity_probe_b,
        {"semi_major_axis_km": (7027.4, 0.05)},
        "orbit from [NASA2005GPB] page 6",
        "The formula is that of a circular orbit around a sphere.",
    ),
    Prediction(
        "gravity",
        "Pulsar J1738+0333 and a white dwarf: change of the orbital period",
        "1e-15",
        -25.9,
        3.2,
        "[Freire2012] table 1",
        orbital_decay(0.3547907398724 * 86400.0, 1e-15),
        {"first": (1.46, (0.06, 0.05)), "second": (0.181, (0.008, 0.007))},
        "masses from the spectrum of the white dwarf and the ratio of the velocities, same table",
    ),
    Prediction(
        "gravity",
        "Pulsar J0348+0432 and a white dwarf: change of the orbital period",
        "1e-12",
        -0.273,
        0.045,
        "[Antoniadis2013] table 1",
        orbital_decay(0.102424062722 * 86400.0, 1e-12),
        {"first": (2.01, 0.04), "second": (0.172, 0.003)},
        "masses from the spectrum of the white dwarf and the ratio of the velocities, same table",
    ),
    Prediction(
        "gravity",
        "Two white dwarfs, J0651+2844: change of the orbital period",
        "1e-12",
        -9.8,
        2.8,
        "[Hermes2012] abstract",
        orbital_decay(765.206543, 1e-12),
        {"first": (0.26, 0.04), "second": (0.50, 0.04)},
        "masses from spectra and eclipses, same source",
        "The formula leaves tides out.",
    ),
    Prediction(
        "gravity",
        "Star S2 around the black hole of the Milky Way: advance per orbit",
        "arcmin",
        1.10 * 12.0,
        0.19 * 12.0,
        "[GRAVITY2020] abstract and table E.1: 1.10 +- 0.19 of the relativistic term, which is about 12 arcmin",
        star_s2,
        {
            "mass": (4.261, 0.012),
            "distance_pc": (8246.7, 9.3),
            "axis_mas": (125.058, 0.041),
            "eccentricity": (0.884649, 6.6e-5),
        },
        "orbit from the same table",
        "The source measures the ratio to the theory, so only the size of the term is tested.",
    ),
    Prediction(
        "gravity",
        "Ring around the black hole of the Milky Way: diameter",
        "microarcsec",
        51.8,
        2.3,
        "[EHT2022] abstract",
        lambda mass, distance_mpc: ring(mass * 1e6, distance_mpc),
        {"mass": (4.30, 0.012), "distance_mpc": (8.28e-3, 0.01e-3)},
        "mass and distance from the orbits of stars, [GRAVITY2022]",
        "The library gives the shadow; the bright ring may lie some percent outside of it.",
    ),
    Prediction(
        "gravity",
        "Ring in the galaxy M87: diameter",
        "microarcsec",
        42.0,
        3.0,
        "[EHT2019] table 1",
        lambda mass, distance_mpc: ring(mass * 1e9, distance_mpc),
        {"mass": (6.2, (1.1, 0.6)), "distance_mpc": (16.8, 0.8)},
        "mass from the motion of stars, same table",
        "With the mass from the motion of gas in the same table, 3.5e9 suns, the ring would measure 21 microarcsec.",
    ),
]

# ---- the universe -----------------------------------------------------------------------------------------------------------


def age(h: float, k: float) -> float:
    """Age for the measured h and Omega_m h^3, the combination that Planck knows ten times better than each of the two."""
    from kozmos.cosmology import Cosmology, age_gyr

    omega_m = k / h**3
    return float(age_gyr(0.0, Cosmology(h0=100.0 * h, omega_m=omega_m, omega_lambda=1.0 - omega_m)))


def light(which: str) -> Callable[..., float]:
    def predict(omega_b: float, lifetime_s: float, rates: float = 0.0) -> float:
        from kozmos.nucleosynthesis import light_elements

        found = light_elements(omega_b, lifetime_s=lifetime_s)
        return {
            "helium": found.helium_fraction,
            "deuterium": 1e5 * found.deuterium * (1.0 + rates),
            "lithium": 1e10 * found.lithium7,
        }[which]

    return predict


def supernovae_of_heavy_stars() -> float:
    from kozmos.star_formation import core_collapse_efficiency, madau_dickinson_rate

    return float(1e5 * madau_dickinson_rate(0.028) * core_collapse_efficiency())


def milky_way_stars(halo: float, scatter: float) -> float:
    from kozmos.galaxies import stellar_mass_of_halo

    return float(stellar_mass_of_halo(halo * 1e12)) * 10.0**scatter / 1e10


def milky_way_speed(radius_kpc: float) -> float:
    from kozmos.galaxies import milky_way_potential_km2_s2

    step = 1e-3 * radius_kpc
    above, below = (float(milky_way_potential_km2_s2(radius_kpc + s, 0.0)) for s in (step, -step))
    return math.sqrt(radius_kpc * (above - below) / (2.0 * step))


BARYONS = {"omega_b": PLANCK["omega_b"], "lifetime_s": (878.4, 0.5)}
UNIVERSE = [
    Prediction(
        "universe",
        "Age of the universe, from the oldest star clusters",
        "Gyr",
        13.5,
        (math.hypot(0.16, 0.23), math.hypot(0.14, 0.23)),
        "[Valcin2021] abstract",
        age,
        {"h": PLANCK["h"], "k": PLANCK["omega_m h^3"]},
        "[Planck2020] table 2",
    ),
    Prediction(
        "universe",
        "Helium made in the first minutes, from the gas of small galaxies",
        "mass fraction",
        0.2449,
        0.0040,
        "[Fields2020] Eq. (4)",
        light("helium"),
        BARYONS,
        "baryons of [Planck2020], lifetime of the neutron",
    ),
    Prediction(
        "universe",
        "Deuterium made in the first minutes, from clouds in front of quasars",
        "1e-5 of hydrogen",
        2.527,
        0.030,
        "[Cooke2018] abstract",
        light("deuterium"),
        {**BARYONS, "rates": (0.0, 0.015)},
        "baryons of [Planck2020], lifetime of the neutron, errors of the nuclear rates from [Pitrou2021]",
    ),
    Prediction(
        "universe",
        "Lithium made in the first minutes, from old stars",
        "1e-10 of hydrogen",
        1.6,
        0.3,
        "[Fields2020] Eq. (6)",
        light("lithium"),
        BARYONS,
        "baryons of [Planck2020], lifetime of the neutron",
        "The lithium problem, known for decades; it is open whether the stars have burnt a part of it.",
    ),
    Prediction(
        "universe",
        "Hubble constant, from Cepheids and supernovae",
        "km/s/Mpc",
        73.04,
        1.01,
        "[Riess2022] page 36",
        lambda h: 100.0 * h,
        {"h": PLANCK["h"]},
        "[Planck2020] table 2, for a cosmological constant",
        "The subject of projects/hubble_constant.",
    ),
    Prediction(
        "stars",
        "Supernovae of heavy stars in the universe today",
        "1e-5 per Mpc^3 and year",
        9.10,
        (1.56, 1.27),
        "[Frohmaier2021] abstract",
        supernovae_of_heavy_stars,
        {},
        "star formation from ultraviolet and infrared light, stars of 8 to 40 suns, [MadauDickinson2014]",
        "The source of the star formation gives no error of its fit.",
    ),
    Prediction(
        "stars",
        "Mass of all stars of the Milky Way",
        "1e10 suns",
        5.43,
        0.57,
        "[McMillan2017] abstract",
        milky_way_stars,
        {"halo": (1.30, 0.30), "scatter": (0.0, 0.15)},
        "mass of the halo from the same source, scatter of the relation from [Moster2013]",
    ),
    Prediction(
        "stars",
        "Milky Way: speed of a circular orbit at the Sun",
        "km/s",
        229.0,
        0.035 * 229.0,
        "[Eilers2019] abstract, systematic error of 2 to 5 %",
        milky_way_speed,
        {"radius_kpc": (8.122, 0.031)},
        "none; the constants of the model are those of [Helmi2004]",
        "A model made for orbits between 10 and 60 kpc.",
    ),
]

# ---- whole data sets ----------------------------------------------------------------------------------------------------------


def data_sets() -> list[dict]:
    """Chi-square of whole data sets in the universe of Planck."""
    from kozmos.archives.distance_data import SUPERNOVA_SAMPLES, load_desi_bao, load_supernovae
    from kozmos.archives.ground_cmb import load_act_dr6, load_act_dr6_lensing, load_spt3g_d1
    from kozmos.archives.growth_data import load_sdss_growth
    from kozmos.archives.planck_lite import load_planck_lite
    from kozmos.cmb import (
        Universe,
        cmb_spectra,
        lens_spectra,
        lensing_potential,
        primordial_power,
        transfer_functions,
    )
    from kozmos.cosmology.cmb_likelihood import bandpower_residuals, lensing_residuals, windowed_residuals
    from kozmos.cosmology.distance_likelihood import bao_fit, supernova_fit
    from kozmos.cosmology.growth_likelihood import growth_residuals
    from kozmos.cosmology.history import linear_growth

    names = ("h", "omega_b", "omega_c", "tau", "ln_as", "tilt")
    h, omega_b, omega_c, tau, ln_as, tilt = (PLANCK[name][0] for name in names)
    u = Universe(h=h, omega_b=omega_b, omega_c=omega_c, optical_depth=tau)
    omega_m = PLANCK["omega_m"][0]
    expansion = lambda z, om=omega_m: np.sqrt(om * (1.0 + np.asarray(z)) ** 3 + 1.0 - om)  # noqa: E731
    out = []

    def add(name: str, source: str, value: float, numbers: int, free: int, note: str = "") -> None:
        dof = numbers - free
        out.append(
            {
                "name": name,
                "source": source,
                "chi2": float(value),
                "numbers": numbers,
                "free": free,
                "probability": float(chi2.sf(value, dof)),
                "note": note,
            }
        )

    bao = load_desi_bao(RAW / "distance_data")
    fit = bao_fit(bao, expansion)
    add(
        "Acoustic oscillations in the distribution of galaxies, DESI DR2",
        "[DESI2025DR2]",
        fit.chi2,
        len(bao),
        1,
        "the length of the sound horizon is left free",
    )
    scale = 299792.458 / (100.0 * h * u.sound_horizon(u.drag_redshift))
    add(
        "The same with the sound horizon of this universe",
        "[DESI2025DR2]",
        fit.chi2 + ((scale - fit.amplitude) / fit.amplitude_sigma) ** 2,
        len(bao),
        0,
        "the errors of the universe of Planck are not counted; with them the source finds 2.3 standard deviations",
    )
    assert set(SAMPLES) == set(SUPERNOVA_SAMPLES)
    for sample, (title, source) in SAMPLES.items():
        data = load_supernovae(sample, RAW / "distance_data")
        add(
            f"Brightness of supernovae, {title}",
            source,
            supernova_fit(data, expansion).chi2,
            len(data),
            1,
            "the luminosity is left free",
        )
    growth = load_sdss_growth(RAW / "distance_data")
    model = linear_growth(growth.z, expansion, omega_m)
    residuals = growth_residuals(growth, PLANCK["sigma8"][0] * model.rate * model.factor)
    add("Speed at which structure grows, SDSS", "[Alam2021]", float(residuals @ residuals), len(growth), 0)

    transfer = transfer_functions(u, REACH + 500)
    potential = lensing_potential(transfer, lambda k: primordial_power(k, ln_as, tilt), nonlinear=True)
    residuals = lensing_residuals(load_act_dr6_lensing(RAW / "act_dr6_lensing"), potential)
    add(
        "Matter seen by its gravity in front of the microwave background, ACT",
        "[Qu2024]",
        float(residuals @ residuals),
        10,
        0,
    )

    bare = cmb_spectra(transfer, ln_as, tilt, REACH + 500, lensed=False)
    ell = np.arange(REACH + 501.0)
    factor = np.maximum(ell * (ell + 1.0), 1.0) / (2.0 * np.pi)
    lensed = lens_spectra(bare.tt / factor, bare.te / factor, bare.ee / factor, potential, REACH)
    tt, te, ee = (c * factor[: REACH + 1] for c in lensed[:3])
    limits = dict.fromkeys(("TT", "TE", "EE"), (0.0, float(HIGHEST)))
    planck = load_planck_lite(RAW / "planck_lite", low_multipoles=False)
    act, spt = load_act_dr6(RAW / "act_dr6").select(**limits), load_spt3g_d1(RAW / "spt3g_d1").select(**limits)
    for name, source, data, start in (
        ("Microwave background, Planck", "[PrinceDunkley2019]", planck, [1.0]),
        ("Microwave background, ACT", "[Louis2025]", act, [1.0, 1.0]),
        ("Microwave background, SPT-3G", "[Camphuis2025]", spt, [1.0, 1.0]),
    ):
        residual = bandpower_residuals if len(start) == 1 else windowed_residuals
        fit = least_squares(lambda x, data=data, residual=residual: residual(data, tt, te, ee, *x), start, x_scale=1e-3)
        add(name, source, 2.0 * fit.cost, fit.fun.size, len(start), "the calibration of the maps is left free")
    return out


# ---- published analyses, repeated -----------------------------------------------------------------------------------------------


def _interval(chi_square: Callable[[float], float], low: float, high: float) -> tuple[float, float]:
    """Best value and half the width of the interval in which chi-square rises by at most one."""
    best = minimize_scalar(chi_square, bounds=(low, high), method="bounded", options={"xatol": 1e-7})
    edges = [
        brentq(lambda x: chi_square(x) - best.fun - 1.0, a, b, xtol=1e-7) for a, b in ((low, best.x), (best.x, high))
    ]
    return float(best.x), 0.5 * (edges[1] - edges[0])


def repeated() -> list[dict]:
    """Numbers from published papers, computed again from the published data."""
    from kozmos.archives.distance_data import load_desi_bao, load_supernovae
    from kozmos.archives.sh0es import load_sh0es_ladder
    from kozmos.cosmology.distance_ladder import solve_ladder
    from kozmos.cosmology.distance_likelihood import acoustic_scale_h_mpc, bao_fit, supernova_fit

    expansion = lambda om: lambda z: np.sqrt(om * (1.0 + np.asarray(z)) ** 3 + 1.0 - om)  # noqa: E731
    out = []

    def add(name: str, source: str, printed: tuple[float, float], found: tuple[float, float]) -> None:
        out.append({"name": name, "source": source, "printed": list(printed), "found": list(found)})

    ladder = solve_ladder(load_sh0es_ladder(RAW / "sh0es"))
    add(
        "Hubble constant from the distance ladder [km/s/Mpc]",
        "[Riess2022] page 36",
        (73.04, 1.01),
        (ladder.hubble_constant, ladder.hubble_error),
    )
    bao = load_desi_bao(RAW / "distance_data")
    matter = _interval(lambda om: bao_fit(bao, expansion(om)).chi2, 0.2, 0.45)
    add("Matter density from acoustic oscillations", "[DESI2025DR2] Eq. (17)", (0.2975, 0.0086), matter)
    scale = float(acoustic_scale_h_mpc(bao_fit(bao, expansion(matter[0])).amplitude))
    add("Sound horizon times h [Mpc], same fit", "[DESI2025DR2] Eq. (17)", (101.54, 0.73), (scale, float("nan")))
    for sample, source, printed in (
        ("pantheon_plus", "[Brout2022] abstract", (0.334, 0.018)),
        ("des_dovekie", "[Popovic2025] abstract", (0.330, 0.015)),
    ):
        data = load_supernovae(sample, RAW / "distance_data")
        found = _interval(lambda om, data=data: supernova_fit(data, expansion(om)).chi2, 0.15, 0.6)
        add(f"Matter density from supernovae, {SAMPLES[sample][0]}", source, printed, found)
    return out


# ---- report -------------------------------------------------------------------------------------------------------------------


def main() -> None:
    rows = [compare(row) for row in GRAVITY + UNIVERSE]
    print("1. Predictions")
    for r in rows:
        up, down = r["error of the prediction"]
        print(
            f"  {r['deviations']:+6.2f} sigma  {r['name']}\n"
            f"                measured {r['measured']:.5g} +{r['error'][0]:.2g} -{r['error'][1]:.2g}, predicted {r['predicted']:.5g}"
            f" +{up:.2g} -{down:.2g} {r['unit']}"
        )
    sets = data_sets()
    print("2. Whole data sets in the universe of Planck")
    for s in sets:
        print(
            f"  chi-square {s['chi2']:8.1f} for {s['numbers'] - s['free']:5d}, probability {s['probability']:.3f}  {s['name']}"
        )
    again = repeated()
    print("3. Published analyses, repeated")
    for a in again:
        print(
            f"  {a['printed'][0]:.5g} +- {a['printed'][1]:.2g} printed, {a['found'][0]:.5g} +- {a['found'][1]:.2g} found  {a['name']}"
        )
    agree = [r for r in rows if abs(r["deviations"]) < 2.0]
    square = sum(r["deviations"] ** 2 for r in agree)
    print(
        f"{len(agree)} of {len(rows)} predictions within two errors; their squares sum to {square:.1f}, so the errors are not too"
    )
    print(
        f"small (probability {chi2.sf(square, len(agree)):.2f}). Beyond: {[r['name'] for r in rows if r not in agree]}"
    )
    result = {"predictions": rows, "data sets": sets, "repeated": again, "two errors": float(2.0 * norm.sf(2.0))}
    (ROOT / "verification" / "results").mkdir(exist_ok=True)
    path = ROOT / "verification" / "results" / "measurements.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
