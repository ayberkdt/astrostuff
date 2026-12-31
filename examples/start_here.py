"""Six questions about the universe, each answered in a few lines. Runs in about a minute with NumPy and SciPy alone.

    python examples/start_here.py             # needs no data
    python examples/start_here.py --ladder    # also downloads the distance ladder of the SH0ES team (49 MB)

Every function names the publication and the equation it follows: ``help(function)``.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from kozmos.cmb import Universe, cmb_spectra, matter_power
from kozmos.galaxies import halo_mass_function, stellar_mass_of_halo
from kozmos.inversion import linear_data, strict_range
from kozmos.nucleosynthesis import light_elements
from kozmos.star_formation import (
    core_collapse_efficiency,
    ionized_volume_fraction,
    madau_dickinson_rate,
    stellar_mass_density,
    supernova_neutrino_background,
)


def the_first_minutes() -> None:
    """One number, the density of the atoms, decides what the first nuclei were."""
    made = light_elements(0.02237)
    print(f"  {100 * made.helium_fraction:.1f} per cent of the matter became helium; {1e6 * made.deuterium:.1f} deuterium nuclei are left "
          "for a million of hydrogen")  # fmt: skip
    dense, thin = light_elements(0.03), light_elements(0.015)
    print(
        f"  with twice the density there would be {thin.deuterium / dense.deuterium:.1f} times less: old gas clouds weigh the universe"
    )


def the_microwave_background() -> Universe:
    """Six numbers go in, the pattern of the oldest light comes out."""
    universe = Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544)
    sky = cmb_spectra(universe, ln_amplitude=3.044, tilt=0.9649)
    print(f"  first acoustic peak at l = {sky.tt.argmax()}, {sky.tt.max():.0f} microkelvin squared")
    print(f"  the light was released at z = {universe.decoupling_redshift:.1f}; sound had travelled "
          f"{universe.sound_horizon(universe.drag_redshift):.1f} Mpc")  # fmt: skip
    # any dark energy: a function that returns the density over that of today
    other = Universe(
        h=0.6736, omega_b=0.02237, omega_c=0.1200, optical_depth=0.0544, dark_energy=lambda z: (1.0 + z) ** 0.3
    )
    print(
        f"  with w = -0.9 the peaks move by {100.0 * (other.acoustic_angle / universe.acoustic_angle - 1.0):+.2f} per cent"
    )
    return universe


def dark_matter_haloes(universe: Universe) -> None:
    """How many haloes like that of the Milky Way are there, and how many clusters of galaxies?"""
    power, density = matter_power(universe), universe.omega_matter * universe.h**2
    mass = np.geomspace(1e14, 1e16, 200)
    clusters = np.trapezoid(halo_mass_function(mass, power, density), np.log(mass))
    galaxies = halo_mass_function(1.3e12, power, density)
    print(f"  {galaxies * 1e6:.0f} haloes of 1.3e12 solar masses (per e-fold of mass) and {clusters * 1e6:.0f} clusters above 1e14 "
          "in a cube of 100 Mpc")  # fmt: skip
    print(f"  a halo of 1.3e12 solar masses holds {stellar_mass_of_halo(1.3e12):.1e} solar masses of stars")


def stars(universe: Universe) -> None:
    """When did the stars form, and what did they leave behind?"""
    hubble = universe.hubble_km_s_mpc
    past = stellar_mass_density(np.array([0.0, 1.0, 2.0]), madau_dickinson_rate, hubble)
    print(
        f"  {100 * past[1] / past[0]:.0f} per cent of all stars are older than z = 1, {100 * past[2] / past[0]:.0f} per cent older than z = 2"
    )
    q = ionized_volume_fraction(np.linspace(12.0, 5.0, 701), madau_dickinson_rate, hubble)
    print(
        f"  their light had ionized the gas between the galaxies by z = {np.linspace(12.0, 5.0, 701)[np.argmax(q >= 0.999)]:.1f}"
    )
    k = core_collapse_efficiency()
    energy = np.linspace(17.3, 80.0, 600)
    flux = supernova_neutrino_background(energy, lambda z: k * np.asarray(madau_dickinson_rate(z)), hubble, 5.0)
    print(f"  {np.trapezoid(flux, energy):.2f} neutrinos of old supernovae above 17.3 MeV cross each cm^2 per second")


def an_inverse_problem() -> None:
    """Four blurred measurements of an unknown positive function: how large can its integral be?"""
    t = np.linspace(0.0, 10.0, 200)
    centres = np.array([1.0, 3.5, 6.0, 8.5])

    def blur(x):
        return np.exp(-0.5 * ((x - centres[:, None]) / 1.5) ** 2)

    width = np.gradient(t)
    truth = np.exp(-t / 3.0)
    exact = linear_data(t, blur, np.zeros(4), np.full(4, 0.05))
    values = exact.kernel @ truth + 0.05 * np.random.default_rng(7).standard_normal(4)
    data = linear_data(t, blur, values, np.full(4, 0.05))
    for shape in ("positive", "decreasing"):
        low, high = strict_range(data, width, chi2_limit=9.49, shape=shape)  # 95 per cent for four numbers
        print(
            f"  every {shape} function that fits has an integral between {low.value:.2f} and {high.value:.2f} (truth {width @ truth:.2f})"
        )


def the_hubble_constant() -> None:
    """The distance ladder as one system of equations, with and without a formula for the Cepheids."""
    from pathlib import Path

    from kozmos.archives.sh0es import load_sh0es_ladder
    from kozmos.cosmology.distance_ladder import hubble_constant_range, solve_ladder

    ladder = load_sh0es_ladder(Path(__file__).resolve().parents[1] / "data" / "raw" / "sh0es")
    fit, free = solve_ladder(ladder), hubble_constant_range(ladder)
    print(f"  H0 = {fit.hubble_constant:.2f} +- {fit.hubble_error:.2f} km/s/Mpc from {ladder.data.size} equations")
    print(f"  between {free.lowest:.1f} and {free.highest:.1f} if the Cepheids may follow any decreasing relation")


def main() -> None:
    begin = time.time()
    print("What did the first minutes leave behind?")
    the_first_minutes()
    print("What does the microwave background look like?")
    universe = the_microwave_background()
    print("How much structure has grown from it?")
    dark_matter_haloes(universe)
    print("When did the stars form?")
    stars(universe)
    print("What can be known from a few blurred numbers?")
    an_inverse_problem()
    if "--ladder" in sys.argv[1:]:
        print("How fast does the universe expand?")
        the_hubble_constant()
    print(f"{time.time() - begin:.0f} seconds")


if __name__ == "__main__":
    main()
