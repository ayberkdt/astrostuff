"""What a scalar field before recombination does to the Hubble constant, in ten seconds and without data.

The microwave background does not measure the Hubble constant. It measures an angle: the sound horizon over the
distance to last scattering. A field that holds a tenth of the energy for a while, when the universe is about 45 000
years old, makes it expand faster; the sound waves then get less far, and the same angle belongs to a shorter distance
and a larger Hubble constant. This is the "early dark energy" with which the two values of the Hubble constant might
be reconciled. Whether it can is the subject of ``projects/hubble_constant``.

    python examples/early_dark_energy.py

The potential is a plain function: change ``potential`` and see what your field does.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import brentq

from kozmos.cmb import Universe, with_scalar_field

SCALE = 0.153  # f of the potential [reduced Planck masses]
START = 2.8 * SCALE  # where the field stands at the beginning, high on its potential


def potential(phi):
    """(1 - cos(phi / f))^3 as density Omega h^2; with this height it moves at redshift 3700."""
    return 4.56e8 * (1.0 - np.cos(phi / SCALE)) ** 3


def main() -> None:
    begin = time.time()
    standard = Universe(h=0.6736, omega_b=0.02237, omega_c=0.1200)
    angle = standard.acoustic_angle

    def with_field(h: float) -> Universe:
        # the field weakens the pull of the matter on the sound waves, which more dark matter has to make up for
        return with_scalar_field(Universe(h=h, omega_b=0.0226, omega_c=0.1300), potential, START)

    h = brentq(lambda h: with_field(h).acoustic_angle - angle, 0.60, 0.85, xtol=1e-4)
    changed = with_field(h)
    field, a = changed.dark_energy, changed.scale_factor
    share = (field.energy - field.constant) / (changed.expansion / a / standard.expansion[-1] * standard.h) ** 2
    peak = int(np.argmax(share))
    turns = int(np.sum(np.diff(np.sign(field.rate[(a > 1e-5) & (a < 1e-3)])) != 0))
    print(f"the field holds up to {100 * share[peak]:.1f} % of all energy, at redshift {1 / a[peak] - 1:.0f},")
    print(f"and swings back {'once' if turns == 1 else f'{turns} times'} before redshift 1000\n")
    print(f"{'':34s}{'standard':>10s}{'with field':>12s}")
    rows = (
        ("angle of the sound horizon [deg]", [np.degrees(u.acoustic_angle) for u in (standard, changed)], ".5f"),
        ("sound horizon [Mpc]", [u.sound_horizon(u.drag_redshift) for u in (standard, changed)], ".1f"),
        ("Hubble constant [km/s/Mpc]", [100.0 * u.h for u in (standard, changed)], ".1f"),
        ("age [billion years]", [u.age_gyr() for u in (standard, changed)], ".2f"),
    )
    for name, (one, two), style in rows:
        print(f"{name:34s}{one:>10{style}}{two:>12{style}}")
    print("\nThe distance ladder of Cepheids and supernovae says 73.0 +- 1.0.", f"({time.time() - begin:.0f} seconds)")


if __name__ == "__main__":
    main()
