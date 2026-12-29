"""How strongly a late history bends the light of the microwave background.

A class of histories does not say how structure grows, so the strength of the lensing is a free number in most fits of
this project. But a dark energy that is smooth and obeys general relativity slows the growth in a known way: the more of it
there is at redshifts from 1 to 10, the weaker the lenses. This module gives the strength for any history, as a factor on the
power spectrum of the lensing potential of a universe with a cosmological constant that has the same early universe and
the same distance to last scattering. ``joint.py`` can then demand that the history bends the light as much as the
spectra need.

The approximations: matter grows without pressure ([Demianski2004] Eq. (28)), the potential is that of Limber
([ChallinorLewis2005] Eq. (4)), and the factor is an average over the multipoles of the lenses that smooth the peaks.

    python lensing.py            # compares it with the full equations of kozmos.cmb for stored fits; 2 minutes
"""

from __future__ import annotations

import numpy as np

from kozmos.core.constants import SPEED_OF_LIGHT_KM_S
from kozmos.cosmology.power_spectrum import no_wiggle_transfer

LAST = 1090.0
STEP = 0.01  # of the integration in ln(1 + z)
MULTIPOLES = np.array([30.0, 60.0, 100.0, 160.0, 250.0, 400.0, 700.0])
WEIGHTS = np.array([0.10, 0.19, 0.22, 0.20, 0.15, 0.09, 0.05])
GRID = np.linspace(0.0, np.log1p(LAST), 2 * int(np.ceil(np.log1p(LAST) / STEP)) + 1)  # ln(1 + z), half steps


def strength(nodes: np.ndarray, ln_dark: np.ndarray, known: np.ndarray, matter: float, baryons: float) -> np.ndarray:
    """ln of the lensing power of several histories, up to a constant that depends on the early universe only.

    ``nodes``: ln(1 + z) of the redshifts where ln X is given (rows of ``ln_dark``, X in units of (100 km/s/Mpc)^2); ln X is
    linear between them and constant beyond. ``known``: all other densities on the grid of this module, same units.
    """
    y = GRID
    rows = np.atleast_2d(ln_dark)
    dark = np.exp(np.stack([np.interp(y, nodes, row) for row in rows]))
    rate = np.sqrt(known + dark)  # H / (100 km/s/Mpc)
    slowness = np.exp(y) / rate
    # comoving distance at the full steps, by Simpson's rule
    full = np.arange(0, y.size, 2)
    pieces = (slowness[:, :-2:2] + 4.0 * slowness[:, 1:-1:2] + slowness[:, 2::2]) * (y[2] - y[0]) / 6.0
    distance = np.concatenate([np.zeros((rows.shape[0], 1)), np.cumsum(pieces, axis=1)], axis=1)
    distance *= SPEED_OF_LIGHT_KM_S / 100.0
    # growth from last scattering until today: d delta / dN = P / (a^2 E), dP / dN = 1.5 matter delta / (a E)
    a = np.exp(-y)
    first, second = 1.0 / (a * a * rate), 1.5 * matter / (a * rate)
    ratio = matter * (1.0 + LAST) ** 3 / (known[-1] - matter * (1.0 + LAST) ** 3)  # matter over radiation there
    delta = np.ones(rows.shape[0])
    momentum = 1.5 * ratio / (1.0 + 1.5 * ratio) / first[:, -1]
    out = np.empty((rows.shape[0], full.size))
    out[:, -1] = delta
    h = y[2] - y[0]
    for i in range(full.size - 1, 0, -1):
        j = full[i]
        k1, l1 = first[:, j] * momentum, second[:, j] * delta
        k2, l2 = first[:, j - 1] * (momentum + 0.5 * h * l1), second[:, j - 1] * (delta + 0.5 * h * k1)
        k3, l3 = first[:, j - 1] * (momentum + 0.5 * h * l2), second[:, j - 1] * (delta + 0.5 * h * k2)
        k4, l4 = first[:, j - 2] * (momentum + h * l3), second[:, j - 2] * (delta + h * k3)
        delta = delta + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        momentum = momentum + h * (l1 + 2.0 * l2 + 2.0 * l3 + l4) / 6.0
        out[:, i - 1] = delta
    weyl = out * np.exp(y[full])  # delta / a: the potential on small scales
    chi, last = distance[:, 1:-1], distance[:, -1:]
    lever = (last - chi) / (last * chi)
    dchi = SPEED_OF_LIGHT_KM_S / 100.0 * slowness[:, full[1:-1]] * h
    total = 0.0
    for multipole, weight in zip(MULTIPOLES, WEIGHTS / WEIGHTS.sum(), strict=True):
        k = (multipole + 0.5) / chi
        transfer = no_wiggle_transfer(k, matter, baryons)
        power = np.sum(dchi * chi * k**-0.035 * (transfer * weyl[:, 1:-1] * lever) ** 2, axis=1)
        total = total + weight * np.log(power)
    return total


def main() -> None:
    from common import read
    from early import EarlyUniverse, universe
    from joint import EARLY
    from late import LateUniverse
    from whole import whole

    from kozmos.cmb import lensing_potential, transfer_functions

    record, places = read("joint"), MULTIPOLES.astype(int)
    for name, fit in record.items():
        if not name.startswith("any ionization") or "ACT" in name or "every" not in name:
            continue
        x = np.array(list(fit["parameters"].values()))
        late = LateUniverse(fit["late"], fit["ladder"], own_lensing=EARLY[fit["early"]].own_lensing)
        q = np.array([fit["ln distance"], fit["parameters"]["omega_bc"], fit["sound horizon"], 1.0])
        real, plain = whole(fit), universe(EarlyUniverse(ionization=True), x)
        z = np.expm1(GRID)
        known = late.known(q)
        dark = (np.asarray(real.hubble_km_s_mpc(z)) / 100.0) ** 2 - known
        both = np.log(np.stack([np.full(z.size, plain.h**2 - known[0]), np.maximum(dark, 1e-300)]))
        quick = strength(GRID, both, known, q[1], late.baryons)
        full = [lensing_potential(transfer_functions(u, 1500, 0.5))[places] for u in (plain, real)]
        mean = float(np.sum(WEIGHTS / WEIGHTS.sum() * np.log(full[1] / full[0])))
        print(f"{name:62s} quick {np.exp(quick[1] - quick[0]):.4f}, full {np.exp(mean):.4f}", flush=True)


if __name__ == "__main__":
    main()
