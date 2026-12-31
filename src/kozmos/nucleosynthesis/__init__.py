"""The first minutes: how the light elements formed.

>>> from kozmos.nucleosynthesis import light_elements
>>> made = light_elements(0.02237)  # density of the baryons times h^2; half a second
>>> made.helium_fraction, made.deuterium
(0.2471, 2.448e-05)

From the weak reactions that set the number of neutrons to the network of nuclear reactions, with the measured reaction
rates. The number of neutrinos, the lifetime of the neutron, each rate and the expansion of the universe itself can be
changed.
"""

from kozmos.nucleosynthesis.light_elements import NUCLEI, REACTIONS, LightElements, light_elements
from kozmos.nucleosynthesis.plasma import neutrino_temperature_ratio, pair_plasma
from kozmos.nucleosynthesis.weak_rates import NEUTRON_LIFETIME_S, neutron_proton_rates

__all__ = [
    "LightElements",
    "NEUTRON_LIFETIME_S",
    "NUCLEI",
    "REACTIONS",
    "light_elements",
    "neutrino_temperature_ratio",
    "neutron_proton_rates",
    "pair_plasma",
]
