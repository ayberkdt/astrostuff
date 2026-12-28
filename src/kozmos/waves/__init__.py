"""Waves in rotating and stratified fluids: equatorial waves of planets and oscillations of stars, with their topology."""

from kozmos.waves import shallow_water, stellar
from kozmos.waves.shallow_water import (
    TrappedWaves,
    ZonalWaves,
    equatorial_wave_frequencies,
    shallow_water_matrix,
    waves_at_frequency,
    zonal_waves,
)
from kozmos.waves.stellar import (
    TopologicalMode,
    WaveProfile,
    acoustic_buoyant_frequency,
    oscillation_frequencies,
    polytropic_wave_profile,
    radial_operator,
    stellar_wave_matrix,
    topological_mode,
    wave_band_edges,
)

__all__ = [
    "acoustic_buoyant_frequency",
    "equatorial_wave_frequencies",
    "oscillation_frequencies",
    "polytropic_wave_profile",
    "radial_operator",
    "shallow_water",
    "shallow_water_matrix",
    "stellar",
    "stellar_wave_matrix",
    "topological_mode",
    "TopologicalMode",
    "TrappedWaves",
    "wave_band_edges",
    "WaveProfile",
    "waves_at_frequency",
    "zonal_waves",
    "ZonalWaves",
]
