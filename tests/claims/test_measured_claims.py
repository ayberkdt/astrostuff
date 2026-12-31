"""Evidence for the claims that compare a prediction with a measurement (``claims/``).

The measured numbers and the masses, periods and orbits behind the predictions are from the publications named in the claims;
``verification/measurements.py`` has the complete table with all errors.
"""

import numpy as np
import pytest
from ykn_case import observe_scenario

from kozmos.black_holes import chirp_mass_kg, gw_frequency_derivative_hz_s
from kozmos.core.constants import GM_EARTH, GRAVITATIONAL_CONSTANT
from kozmos.nucleosynthesis import light_elements
from kozmos.relativity import geodetic_precession_circular_rad_s

SUN, YEAR, MAS = 1.98841e30, 365.25 * 86400.0, np.pi / 180.0 / 3.6e6
DAY = 86400.0


@pytest.mark.ykn_claim("relativity.weak_field.geodetic_precession_circular_rad_s#gravity_probe_b")
@pytest.mark.parametrize("experiment", ["gravity_probe_b"])
def test_drift_of_the_gyroscopes(experiment):
    """[Everitt2011] abstract; the semi-major axis of 7027.4 km is from [NASA2005GPB] page 6."""
    observe_scenario(experiment=experiment)
    rate = float(geodetic_precession_circular_rad_s(GM_EARTH.value / GRAVITATIONAL_CONSTANT.value, 7027.4e3))
    assert rate * YEAR / MAS == pytest.approx(6601.8, abs=18.3)


@pytest.mark.ykn_claim("black_holes.basics.gw_frequency_derivative_hz_s#binaries")
@pytest.mark.parametrize(
    ("system", "masses", "errors", "period", "measured", "error"),
    [
        ("J1738+0333", (1.46, 0.181), (0.06, 0.008), 0.3547907398724 * DAY, -25.9e-15, 3.2e-15),
        ("J0348+0432", (2.01, 0.172), (0.04, 0.003), 0.102424062722 * DAY, -0.273e-12, 0.045e-12),
        ("J0651+2844", (0.26, 0.50), (0.04, 0.04), 765.206543, -9.8e-12, 2.8e-12),
    ],
)
def test_double_stars_that_radiate(system, masses, errors, period, measured, error):
    """The waves have twice the frequency of the orbit; the masses are from the spectra of the white dwarfs."""
    observe_scenario(system=system)

    def fall(first, second):
        frequency = 2.0 / period
        return (
            -period
            * float(gw_frequency_derivative_hz_s(chirp_mass_kg(first * SUN, second * SUN), frequency))
            / frequency
        )

    predicted = fall(*masses)
    from_masses = [
        fall(masses[0] + errors[0], masses[1]) - predicted,
        fall(masses[0], masses[1] + errors[1]) - predicted,
    ]
    assert abs(predicted - measured) < np.hypot(error, np.hypot(*from_masses))


@pytest.mark.ykn_claim("nucleosynthesis.light_elements.light_elements#observed")
@pytest.mark.parametrize("element", ["helium-4", "deuterium", "lithium-7"])
def test_light_elements_in_the_sky(element):
    """[Fields2020] Eq. (4) and (6), [Cooke2018] abstract; 1.5 per cent for the nuclear rates of deuterium [Pitrou2021]."""
    observe_scenario(element=element)
    found = light_elements(0.02237)
    if element == "helium-4":
        assert found.helium_fraction == pytest.approx(0.2449, abs=2.0 * 0.0040)
    elif element == "deuterium":
        assert found.deuterium == pytest.approx(2.527e-5, abs=2.0 * np.hypot(0.030e-5, 0.015 * found.deuterium))
    else:
        assert found.lithium7 > 1.6e-10 + 5.0 * 0.3e-10
