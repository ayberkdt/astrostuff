"""Linear perturbations of photons, neutrinos, baryons, dark matter and dark energy.

The equations are those of Ma and Bertschinger in the synchronous gauge: a hierarchy of multipoles for the photons, their
polarization and the neutrinos, fluids for the matter, and two of Einstein's equations for the metric. Early on the
photons scatter thousands of times while a wave moves by one wavelength, and the equations are stiff. The usual cure is
the tight-coupling approximation, an expansion in the mean free path that has to be switched off at the right moment.
Here it is not needed. In suitable variables scattering is diagonal:

* the common velocity of photons and baryons, which scattering does not change, and their slip, which decays at the rate
  kappa' (1 + R) with R = 4 rho_gamma / 3 rho_b;
* Pi = F_2 + G_0 + G_2, which decays at 0.3 kappa', and F_2 - G_2 and G_0 - 5 F_2, which decay at kappa'.

The diagonal part is integrated implicitly, at the cost of a division, and everything else explicitly, by the
implicit-explicit Runge-Kutta pair ARK4(3)6L[2]SA. The step is then set by the oscillation of the wave and not by the mean
free path. This also makes the solver indifferent to the shape of the ionization history.

Dark energy that is not a cosmological constant is perturbed too. The parametrized post-Friedmann prescription is used,
which exists for any history of its density, also where w crosses -1. It is made for late times. A dark energy that
matters early and has -1 <= w <= 1 can be perturbed as a canonical scalar field instead, a fluid whose sound travels at
the speed of light. All wavenumbers are integrated together as arrays.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from kozmos._sources import source
from kozmos.cmb._tools import HUBBLE_100
from kozmos.cmb.scalar_field import FieldMotion
from kozmos.cmb.universe import Universe

Array = NDArray[np.float64]

# [SUNDIALS2026] ARK4(3)6L[2]SA of [KennedyCarpenter2003]: stages, explicit and implicit matrices, weights, error weights.
_C = np.array([0.0, 1 / 2, 83 / 250, 31 / 50, 17 / 20, 1.0])
_AE = np.zeros((6, 6))
_AE[1, :1] = 1 / 2
_AE[2, :2] = 13861 / 62500, 6889 / 62500
_AE[3, :3] = -116923316275 / 2393684061468, -2731218467317 / 15368042101831, 9408046702089 / 11113171139209
_AE[4, :4] = (
    -451086348788 / 2902428689909,
    -2682348792572 / 7519795681897,
    12662868775082 / 11960479115383,
    3355817975965 / 11060851509271,
)
_AE[5, :5] = (
    647845179188 / 3216320057751,
    73281519250 / 8382639484533,
    552539513391 / 3454668386233,
    3354512671639 / 8306763924573,
    4040 / 17871,
)
_AI = np.zeros((6, 6))
_AI[1, :2] = 1 / 4, 1 / 4
_AI[2, :3] = 8611 / 62500, -1743 / 31250, 1 / 4
_AI[3, :4] = 5012029 / 34652500, -654441 / 2922500, 174375 / 388108, 1 / 4
_AI[4, :5] = 15267082809 / 155376265600, -71443401 / 120774400, 730878875 / 902184768, 2285395 / 8070912, 1 / 4
_AI[5] = 82889 / 524892, 0.0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4
_B = _AI[5]
_ERROR = _B - np.array(
    [4586570599 / 29645900160, 0.0, 178811875 / 945068544, 814220225 / 1159782912, -3700637 / 11593932, 61727 / 225920]
)
_PPF_SCALE = 0.4  # c_Gamma of [Fang2008] Eq. (16) for a sound speed of 1
_FROZEN = 1e-4  # 1 + w below which a scalar field counts as a cosmological constant

_BLOCKS = (0.0, 0.0045, 0.012, 0.03, 0.08, 0.17, 0.5, 1.3, np.inf)  # wavenumbers [1/Mpc] that are integrated together


@dataclass(frozen=True, slots=True)
class ModeFunctions:
    """Perturbations at given conformal times and wavenumbers, for a primordial curvature perturbation of 1.

    Every array has the shape (number of times, number of wavenumbers). "Newtonian" means the conformal Newtonian gauge.

    Attributes
    ----------
    times, wavenumbers : ndarray
        Conformal times [Mpc] and wavenumbers [1/Mpc].
    temperature_monopole : ndarray
        delta_gamma / 4, Newtonian.
    baryon_velocity : ndarray
        theta_b / k, Newtonian.
    polarization_source : ndarray
        Pi = F_2 + G_0 + G_2.
    phi, psi : ndarray
        The Newtonian potentials.
    phi_rate, psi_rate : ndarray
        Their derivatives with respect to conformal time.
    matter : ndarray
        Density contrast of all matter (baryons, cold dark matter, massive neutrinos) in the synchronous gauge.
    """

    times: Array
    wavenumbers: Array
    temperature_monopole: Array
    baryon_velocity: Array
    polarization_source: Array
    phi: Array
    psi: Array
    phi_rate: Array
    psi_rate: Array
    matter: Array


def _coupling(k: Array, low: int, high: int) -> tuple[Array, Array]:
    m = np.arange(low, high)[:, None]
    return k * m / (2 * m + 1), k * (m + 1) / (2 * m + 1)


class _Block:
    """The equations for a few wavenumbers."""

    def __init__(self, universe: Universe, k: Array, cut: tuple[int, int, int, int], tolerance: float) -> None:
        self.k, self.k2, self.tolerance = k, k * k, tolerance
        self.photons, self.polarization, self.neutrinos, self.massive = cut
        u = universe
        self.u, self.today = u, float(u.conformal_time[-1])
        self.species, self.momenta = len(u._masses), u._nodes.size
        # rows: 0 eta, 1 cold dark matter, 2 baryons, 3 common velocity, 4 slip, 5 dark energy | F_0, F_3.. | Pi, A, B |
        # G_1, G_3.. | N_0.. | massive neutrinos. A scalar field has its momentum in row 7, before F_3; if its potential is
        # known, rows 5 and 7 hold the change of the field and its rate.
        self.scalar = u.scalar_field and u.dark_energy is not None
        self.rolling = self.scalar and isinstance(u.dark_energy, FieldMotion)
        self.f = 8 if self.scalar else 7
        self.p = self.f + self.photons - 2
        self.g = self.p + 3
        self.n = self.g + self.polarization - 1
        self.m = self.n + self.neutrinos + 1
        self.rows = self.m + self.species * (self.massive + 1) * self.momenta
        damping = np.zeros((self.rows, 1))
        damping[self.f : self.p] = damping[self.p + 1 : self.n] = 1.0
        damping[self.p] = 0.3
        self.damping = damping
        self.cf = _coupling(k, 3, self.photons)
        self.cg = _coupling(k, 3, self.polarization)
        self.cn = _coupling(k, 3, self.neutrinos)
        m = np.arange(3, self.massive)[:, None, None]
        self.cm = (m / (2 * m + 1), (m + 1) / (2 * m + 1))
        q = u._nodes
        self.slope = (-q / (1.0 + np.exp(-q)))[:, None]  # d ln f_0 / d ln q
        self.dynamic = u.dark_energy is not None and not self.scalar
        self.table = _background_table(u)
        clear = u.opacity * u.conformal_time < 0.05
        after = u.conformal_time > u.conformal_time[np.argmax(np.where(u.conformal_time < 1500.0, u.visibility, 0.0))]
        self.transparent = float(np.clip(u.conformal_time[np.argmax(clear & after)], 300.0, 700.0))

    # ---- pieces of the equations ----
    def background(self, eta: float) -> Array:
        return self.table(np.log(eta))

    def neutrino_sums(self, psi: Array, a: float) -> tuple[Array, Array, Array, list[Array]]:
        """4 pi G a^2 times density, momentum and shear of the massive neutrinos; and q / epsilon times k."""
        density = momentum = shear = np.zeros(self.k.size)
        speeds = []
        q, w = self.u._nodes, self.u._weights
        factor = 1.5 * HUBBLE_100**2 * self.u._one_neutrino / (7.0 * np.pi**4 / 120.0) / a**2
        for mass, y in zip(self.u._masses, psi, strict=True):
            energy = np.sqrt(q * q + (a * mass) ** 2)
            density = density + factor * ((w * energy) @ y[0])
            momentum = momentum + factor * self.k * ((w * q) @ y[1])
            shear = shear + factor * 2.0 / 3.0 * ((w * q * q / energy) @ y[2])
            speeds.append((q / energy)[:, None] * self.k)
        return density, momentum, shear, speeds

    def neutrino_rates(self, psi: Array, speeds: list[Array], dh: Array, de: Array, eta: float, out: Array) -> None:
        n = self.massive
        for y, v, d in zip(psi, speeds, out, strict=True):
            d[0] = -v * y[1] + dh / 6.0 * self.slope
            d[1] = v / 3.0 * (y[0] - 2.0 * y[2])
            d[2] = v / 5.0 * (2.0 * y[1] - 3.0 * y[3]) - (dh / 15.0 + 0.4 * de) * self.slope
            d[3:n] = v * (self.cm[0] * y[2 : n - 1] - self.cm[1] * y[4 : n + 1])
            d[n] = v * y[n - 1] - (n + 1) / eta * y[n]

    def dark_energy(self, y: Array, t: Array, density: Array, momentum: Array) -> tuple[Array, Array, Array]:
        """Density and momentum of the dark energy (times 4 pi G a^2) and the explicit part of the rate of Gamma."""
        rate, inertia, inertia_dark = t[1], t[9], t[10]
        gamma, k2 = y[5], self.k2
        alpha = (y[0] - gamma + (density + 3.0 * rate * momentum / k2) / k2) / rate
        velocity = momentum / inertia + k2 * alpha
        s = inertia_dark * velocity / (rate * k2)
        c = (_PPF_SCALE * self.k / rate) ** 2
        explicit = rate * s / (1.0 + c)
        slope = explicit / rate - (1.0 + c) * gamma
        q = -k2 * rate * (s - slope - gamma) / (1.0 + 3.0 * inertia / k2) + inertia_dark * momentum / inertia
        return -k2 * gamma - 3.0 * rate * q / k2, q, explicit

    def rates(self, t: Array, streaming: bool) -> Array | None:
        """The diagonal of the implicit part."""
        relax = t[1] * (1.0 + (_PPF_SCALE * self.k / t[1]) ** 2) if self.dynamic else None
        if streaming:
            if relax is None:
                return None
            out = np.zeros((6 + self.rows - self.m, self.k.size))
            out[5] = relax
            return out
        out = self.damping * t[2]
        out[4] = t[2] * (1.0 + 4.0 * t[6] / (3.0 * t[4]))
        if relax is not None:
            out = np.repeat(out, self.k.size, axis=1)
            out[5] = relax
        return out

    def observables(self, y0: Array, t: Array, dh: Array, de: Array, shear: Array) -> tuple[Array, ...]:
        rate = t[1]
        alpha = (dh + 6.0 * de) / (2.0 * self.k2)
        phi = y0 - rate * alpha
        psi = phi - 3.0 * shear / self.k2
        return alpha, phi, psi, de - t[8] * alpha - rate * (psi - rate * alpha)

    def matter_contrast(self, y: Array, psi: Array, t: Array) -> Array:
        a = t[0]
        total, weight = t[4] * y[2] + t[5] * y[1], t[4] + t[5]
        if self.species:
            q, w = self.u._nodes, self.u._weights
            factor = 1.5 * HUBBLE_100**2 * self.u._one_neutrino / (7.0 * np.pi**4 / 120.0) / a**2
            for mass, z in zip(self.u._masses, psi, strict=True):
                energy = np.sqrt(q * q + (a * mass) ** 2)
                total = total + factor * ((w * energy) @ z[0])
                weight = weight + factor * float(w @ energy)
        return total / weight

    # ---- all multipoles ----
    def hierarchy(self, eta: float, y: Array, t: Array, observe: bool = False) -> Array | tuple[Array, ...]:
        k, k2 = self.k, self.k2
        a, rate, _, sound, gb, gc, gg, gn = t[:8]
        ratio = 4.0 * gg / (3.0 * gb)
        f0, f, g1, g, n = y[6], y[self.f : self.p], y[self.g], y[self.g + 1 : self.n], y[self.n : self.m]
        big, first, second = y[self.p], y[self.p + 1], y[self.p + 2]
        f2 = (big + first - second) / 7.0
        g2, g0 = f2 - first, second + 5.0 * f2
        psi = y[self.m :].reshape(self.species, self.massive + 1, self.momenta, k.size)
        baryon = y[3] - ratio / (1.0 + ratio) * y[4]
        photon = y[3] + y[4] / (1.0 + ratio)
        density, momentum, shear, speeds = self.neutrino_sums(psi, a)
        density = density + gb * y[2] + gc * y[1] + gg * f0 + gn * n[0]
        momentum = momentum + k * (gb * (1.0 + ratio) * y[3] + gn * n[1])
        drive = None
        if self.dynamic:
            extra, flow, drive = self.dark_energy(y, t, density, momentum)
            density, momentum = density + extra, momentum + flow
        elif self.rolling:
            density, momentum = density + 0.5 * (t[12] * y[7] + t[13] * y[5]), momentum + 0.5 * k2 * t[12] * y[5]
        elif self.scalar:
            density, momentum = density + t[11] * y[5], momentum + t[11] * k * y[7]
        dh, de = 2.0 * (k2 * y[0] + density) / rate, momentum / k2
        if observe:
            shear = shear + 2.0 / 3.0 * (gn * n[2] + gg * f2)
            alpha, phi, newton, dphi = self.observables(y[0], t, dh, de, shear)
            contrast = self.matter_contrast(y, psi, t)
            return f0 / 4.0 - rate * alpha, baryon + k * alpha, big, phi, newton, dphi, 3.0 * shear / k2, contrast
        out = np.empty_like(y)
        pressure, buoyancy = f0 / 4.0 - f2 / 2.0, sound * y[2]
        out[0], out[1], out[2] = de, -0.5 * dh, -k * baryon - 0.5 * dh
        out[3] = (-rate * y[3] + k * (buoyancy + ratio * pressure)) / (1.0 + ratio)
        out[4] = k * (pressure - buoyancy) + rate * baryon
        out[5] = 0.0 if drive is None else drive
        if self.rolling:
            out[5], out[7] = y[7], -2.0 * rate * y[7] - (k2 + t[14]) * y[5] - 0.5 * t[12] * dh  # [Smith2020] Eq. (9)
        elif self.scalar:
            # [Hu1998] Eq. (4), (5), (8) for c_eff = 1 and no viscosity; y[7] is (1 + w) times the velocity
            w, moving, turning = t[12], t[13], t[14]
            stiff = 3.0 * rate * (1.0 - w)
            out[5] = -k * y[7] - 0.5 * moving * dh - stiff * y[5] - 3.0 * rate / k * (stiff + turning) * y[7]
            out[7] = (2.0 * rate + turning) * y[7] + k * y[5]
        out[6] = -4.0 / 3.0 * k * photon - 2.0 / 3.0 * dh
        metric = 4.0 / 15.0 * (dh + 6.0 * de)
        for block, y_block, (c1, c2), top, below in (
            (out[self.f : self.p], f, self.cf, self.photons, f2),
            (out[self.g + 1 : self.n], g, self.cg, self.polarization, g2),
        ):
            block[0] = c1[0] * below - c2[0] * y_block[1]
            block[1:-1] = c1[1:] * y_block[:-2] - c2[1:] * y_block[2:]
            block[-1] = k * y_block[-2] - (top + 1) / eta * y_block[-1]
        d_f2 = 8.0 / 15.0 * k * photon + metric - 0.6 * k * f[0]
        d_g0, d_g2 = -k * g1, 0.2 * k * (2.0 * g1 - 3.0 * g[0])
        out[self.p], out[self.p + 1], out[self.p + 2] = d_f2 + d_g0 + d_g2, d_f2 - d_g2, d_g0 - 5.0 * d_f2
        out[self.g] = k / 3.0 * (g0 - 2.0 * g2)
        free = out[self.n : self.m]
        free[0], free[1] = -k * n[1] - 2.0 / 3.0 * dh, k / 3.0 * (n[0] - 2.0 * n[2])
        free[2] = 0.2 * k * (2.0 * n[1] - 3.0 * n[3]) + metric
        free[3:-1] = self.cn[0] * n[2:-2] - self.cn[1] * n[4:]
        free[-1] = k * n[-2] - (self.neutrinos + 1) / eta * n[-1]
        self.neutrino_rates(psi, speeds, dh, de, eta, out[self.m :].reshape(psi.shape))
        return out

    # ---- photons and massless neutrinos far inside the horizon, long after recombination ----
    def streaming(self, eta: float, y: Array, t: Array, observe: bool = False) -> Array | tuple[Array, ...]:
        k, k2 = self.k, self.k2
        a, rate, opacity, sound, gb, gc, gg, gn = t[:8]
        psi = y[6:].reshape(self.species, self.massive + 1, self.momenta, k.size)
        density, momentum, shear, speeds = self.neutrino_sums(psi, a)
        density, momentum = density + gb * y[2] + gc * y[1], momentum + k * gb * y[3]
        light = gg + gn
        drive = None
        if self.dynamic:
            extra, flow, drive = self.dark_energy(y, t, density, momentum)
            density, momentum = density + extra, momentum + flow
        dh = 2.0 * (k2 * y[0] * (1.0 - 4.0 * light / k2) + density) / rate / (1.0 - 8.0 * light / k2)
        # light, and a scalar field as well, stays behind when matter falls: theta = -h' / 2 in this gauge
        behind = 2.0 / 3.0 * light + (0.5 * (t[11] if self.rolling else t[11] * t[13]) if self.scalar else 0.0)
        de = (momentum - behind * dh) / k2
        if observe:
            alpha, phi, newton, dphi = self.observables(y[0], t, dh, de, shear)
            monopole = (rate * dh - k2 * y[0]) / k2 - rate * alpha
            contrast = self.matter_contrast(y, psi, t)
            return monopole, y[3] + k * alpha, 0.0 * k, phi, newton, dphi, 3.0 * shear / k2, contrast
        out = np.empty_like(y)
        out[0], out[1], out[2] = de, -0.5 * dh, -k * y[3] - 0.5 * dh
        out[3] = -rate * y[3] + sound * k * y[2] + 4.0 * gg / (3.0 * gb) * opacity * (-0.5 * dh / k - y[3])
        out[4] = 0.0
        out[5] = 0.0 if drive is None else drive
        self.neutrino_rates(psi, speeds, dh, de, eta, out[6:].reshape(psi.shape))
        return out

    def start(self, eta: float) -> Array:
        """Growing adiabatic mode outside the horizon, [MaBertschinger1995] Eq. (96), (97) with C = 1/2."""
        k, u = self.k, self.u
        x = k * eta
        total = 3 * u._one_neutrino
        share = total / (total + u._photons)
        y = np.zeros((self.rows, k.size))
        photons, velocity = -(x**2) / 3.0, -(x**3) / 36.0
        flow = velocity * (23.0 + 4.0 * share) / (15.0 + 4.0 * share)
        shear = 2.0 * x**2 / (3.0 * (15.0 + 4.0 * share))
        y[0] = 1.0 - x**2 * (5.0 + 4.0 * share) / (12.0 * (15.0 + 4.0 * share))
        y[1] = y[2] = 0.75 * photons
        y[3], y[6] = velocity, photons
        y[self.n], y[self.n + 1], y[self.n + 2] = photons, 4.0 / 3.0 * flow, 2.0 * shear
        psi = y[self.m :].reshape(self.species, self.massive + 1, self.momenta, k.size)
        for z in psi:
            z[0], z[1], z[2] = -photons / 4.0 * self.slope, -flow / 3.0 * self.slope, -shear / 2.0 * self.slope
        return y

    def advance(
        self, f: Callable[..., Array], streaming: bool, start: float, stops: Array, y: Array, step: float
    ) -> tuple[list[Array], float]:
        """Integrate from ``start`` through all ``stops``; return the states there and the last step."""
        states: list[Array] = []
        eta, here = start, self.background(start)
        for stop in stops:
            while eta < stop * (1.0 - 1e-13):
                left = stop - eta
                last = step >= left * (1.0 - 1e-12)
                h = left if last else min(step, 0.5 * left)
                explicit: list[Array] = []
                implicit: list[Array] = []
                for i in range(6):
                    t = here if i == 0 else self.background(eta + _C[i] * h)
                    diagonal = self.rates(t, streaming)
                    z = y
                    if i:
                        z = y.copy()
                        for j in range(i):
                            if _AE[i, j]:
                                z += h * _AE[i, j] * explicit[j]
                            if diagonal is not None and _AI[i, j]:
                                z += h * _AI[i, j] * implicit[j]
                        if diagonal is not None:
                            z /= 1.0 + 0.25 * h * diagonal
                    explicit.append(f(eta + _C[i] * h, z, t))
                    if diagonal is not None:
                        implicit.append(-diagonal * z)
                slopes = [e + i for e, i in zip(explicit, implicit, strict=True)] if implicit else explicit
                new = y + h * sum(_B[i] * slopes[i] for i in (0, 2, 3, 4, 5))
                error = h * sum(_ERROR[i] * slopes[i] for i in (0, 2, 3, 4, 5))
                size = float(np.max(np.abs(error) / (np.maximum(np.abs(y), np.abs(new)) + 0.3))) / self.tolerance
                if not np.isfinite(size):
                    raise RuntimeError("the perturbations grew without bound; check the background functions")
                if size <= 1.0:
                    eta, y, here = (float(stop) if last else eta + h), new, t
                    grown = h * min(2.5, 0.9 * max(size, 1e-6) ** -0.25)
                    step = max(step, grown) if last else grown
                else:
                    step = h * max(0.2, 0.9 * size**-0.3)
            states.append(y)
        return states, step

    def solve(self, wanted: Array) -> list[tuple[Array, ...]]:
        """The perturbations at the wanted times. The integration also stops wherever the dark energy changes suddenly."""
        start = min(0.02 / float(self.k[-1]), 0.3)
        sudden = self.u._sudden
        times = np.union1d(wanted, sudden[(sudden > max(start, 1.0)) & (sudden < wanted[-1])])
        # short waves neither see the decay of the potentials after recombination nor scatter again
        switch = max(120.0 / float(self.k[0]), 700.0 if self.k[0] < _BLOCKS[5] else self.transparent)
        early = times[times <= switch]
        y = self.start(start)
        states, step = self.advance(self.hierarchy, False, start, early, y, 0.1 * start)  # type: ignore[arg-type]
        out = [self.hierarchy(float(s), z, self.background(float(s)), True) for s, z in zip(early, states, strict=True)]
        late = times[times > switch]
        if late.size:
            y = states[-1] if states else y
            (y,), step = self.advance(
                self.hierarchy, False, float(early[-1]) if early.size else start, np.array([switch]), y, step
            )  # type: ignore[arg-type]
            t = self.background(switch)
            ratio = 4.0 * t[6] / (3.0 * t[4])
            # inside the horizon a scalar field is as smooth as light
            dark = 0.0 * y[5:6] if self.scalar else y[5:6]
            z = np.concatenate([y[:3], [y[3] - ratio / (1.0 + ratio) * y[4]], 0.0 * y[4:5], dark, y[self.m :]])
            states, step = self.advance(self.streaming, True, switch, late, z, step)  # type: ignore[arg-type]
            out += [
                self.streaming(float(s), q, self.background(float(s)), True) for s, q in zip(late, states, strict=True)
            ]
        kept = np.isin(times, wanted)
        return [row for row, keep in zip(out, kept, strict=True) if keep]  # type: ignore[misc]


def _background_table(u: Universe) -> CubicSpline:
    """Everything the equations need, as functions of ln eta: a, aH, kappa', c_s^2, 4 pi G a^2 rho_i, (aH)', inertias.

    For a scalar field also 4 pi G a^2 rho, w, 1 + w and the rate of ln(1 + w); if its potential is known, 4 pi G a^2 (rho + p),
    the rate of the field, and a^2 times the first and the second derivative of the potential.
    """
    motion = u.dark_energy if u.scalar_field and isinstance(u.dark_energy, FieldMotion) else None
    if motion is not None and np.max(np.abs(motion.expansion / u.expansion - 1.0)) > 1e-6:
        raise ValueError("the motion of the scalar field was computed for another universe; use with_scalar_field")
    a, g = u.scale_factor, 1.5 * HUBBLE_100**2
    baryons, cold = g * u.omega_b / a, g * u.omega_c / a
    photons, neutrinos = g * u._photons / a**2, g * (u._radiation - u._photons) / a**2
    dark = u.dark_energy_density(a)
    # d X / d ln a of the density X itself, not X times the slope of ln X: X may vanish, and may appear suddenly
    if motion is not None:
        change = -6.0 * motion.kinetic / motion.energy * dark
    else:
        change = np.gradient(dark, u._log_a, edge_order=2) if u.dark_energy is not None else 0.0 * a
    pull = u.omega_b / a + u.omega_c / a + 2.0 * u._radiation / a**2 - u._dark * a**2 * (2.0 * dark + change)
    inertia = baryons + cold + 4.0 / 3.0 * (photons + neutrinos)
    for m in u._masses:
        rho, p = u._neutrino(m, a)
        pull = pull + u._one_neutrino * (rho + 3.0 * p) / a**2
        inertia = inertia + g * u._one_neutrino * (rho + p) / a**2
    inertia_dark = -g * u._dark * a**2 * change / 3.0
    columns = (
        a,
        u.expansion,
        u.opacity,
        u.baryon_sound_speed_squared,
        baryons,
        cold,
        photons,
        neutrinos,
        -0.5 * HUBBLE_100**2 * pull,
        inertia,
        inertia_dark,
    )
    if motion is not None:
        columns += (inertia_dark, motion.rate, motion.force, motion.stiffness)
    elif u.scalar_field and u.dark_energy is not None:
        w, turning = u.dark_energy_equation_of_state(u._log_a)
        moving = np.maximum(1.0 + w, 0.0)
        columns += (g * u._dark * dark * a**2, w, moving, u.expansion * turning / np.maximum(moving, _FROZEN))
    return CubicSpline(np.log(u.conformal_time), np.array(columns).T)


@source(
    "Hu1998",
    where="Eq. (4), (5), (8)-(10): a fluid with a sound speed of 1 in its rest frame (arXiv:astro-ph/9801234 page 3)",
    status="read",
    note="for a dark energy with scalar_field=True",
)
@source(
    "Smith2020",
    where="Eq. (9): the change of a field in a known potential, in the synchronous gauge (arXiv:1908.06995v1 page 4)",
    status="read",
    note="its energy is the linear change of Eq. (2), its momentum that of the stress tensor, k^2 phi' delta phi / a^2",
)
@source(
    "Blas2011",
    where="Eq. (4.2)-(4.4): photons and massless neutrinos far inside the horizon follow the metric (arXiv:1104.2933 page 22)",
    status="read",
)
@source(
    "Fang2008",
    where="Eq. (8)-(10), (14)-(16) with f_zeta = 0 and c_Gamma = 0.4 (arXiv:0808.3125 pages 3, 4)",
    status="read",
    note="written in the synchronous gauge; the same expressions as PPFStressEnergy in [CAMB2026] fortran/DarkEnergyPPF.f90",
)
@source(
    "SUNDIALS2026",
    where="files src/arkode/arkode_butcher_erk.def and arkode_butcher_dirk.def, tables ARKODE_ARK436L2SA, commit 312fc0f",
    status="read",
    note="the pair ARK4(3)6L[2]SA of Kennedy and Carpenter (2003); the variables that make scattering diagonal are this project's",
)
@source(
    "MaBertschinger1995",
    where="Eq. (18), (21a), (21b), (23d), (27) metric; (49), (51) massless and (55), (56), (58) massive neutrinos; (63), (65) "
    "photons; (66) baryons; (96), (97) initial conditions (arXiv:astro-ph/9506072 pages 9-30)",
    status="read",
)
def mode_functions(
    universe: Universe,
    wavenumbers: ArrayLike,
    times: ArrayLike,
    *,
    multipoles: tuple[int, int, int, int] = (16, 14, 18, 14),
    tolerance: float = 3e-4,
) -> ModeFunctions:
    """Integrate the perturbations from the radiation era to the given conformal times.

    Parameters
    ----------
    universe : Universe
        The background.
    wavenumbers : ndarray
        k [1/Mpc], increasing.
    times : ndarray
        Conformal times [Mpc] at which the perturbations are wanted, increasing, after 1 Mpc.
    multipoles : tuple of int
        Highest multipole kept for the photons, their polarization, the massless and the massive neutrinos.
    tolerance : float
        Error allowed in one step relative to 0.3 plus the size of a perturbation.

    Returns
    -------
    ModeFunctions
        Perturbations for a curvature perturbation of 1 outside the horizon.

    References
    ----------
    [MaBertschinger1995] Eq. (21), (49)-(66), (96); [SUNDIALS2026]; [Fang2008] Eq. (8)-(16); [Blas2011] Eq. (4.2)-(4.4);
    [Hu1998] Eq. (4), (5), (8)-(10); [Smith2020] Eq. (9).

    Validity
    --------
    Flat universe, adiabatic scalar perturbations, linear theory. Radiation is replaced by its streaming solution once
    k eta > 120 and eta > 700 Mpc (for k > 0.17 / Mpc: once the universe is transparent). A scalar field is taken as smooth
    from then on. If it had a tenth of the energy at recombination, the spectra are good to 0.3 % above multipole 30 and to
    3 % below. A field that stands still, w = -1, must not start with a corner in w: that takes an infinite force, and the
    equations for the density and the velocity are singular there. A limit such as w > -0.98 avoids it, and a field in a given
    potential (``with_scalar_field``) has its own equation, which may stop and turn.

    Verification
    ------------
    tests/unit/test_cmb_perturbations.py: the potential outside the horizon falls by 9/10 when matter takes over, the two
    unused Einstein equations hold, convergence with the tolerance. tests/oracle/test_cmb_oracle.py: spectra against CAMB.
    tests/oracle/test_scalar_field_oracle.py: the same with a scalar field that has 8 or 10 % of the energy at z = 3500.
    """
    k, eta = np.asarray(wavenumbers, dtype=float), np.asarray(times, dtype=float)
    if k.ndim != 1 or eta.ndim != 1 or k.size == 0 or eta.size == 0:
        raise ValueError("wavenumbers and times must be one-dimensional and not empty")
    if not np.all(k > 0.0) or not np.all(np.diff(k) > 0.0) or not np.all(np.diff(eta) > 0.0):
        raise ValueError("wavenumbers must be positive, and wavenumbers and times increasing")
    if eta[0] < 1.0 or eta[-1] > universe.age_conformal * (1.0 + 1e-12):
        raise ValueError("times must lie between 1 Mpc and today")
    if min(multipoles) < 5:
        raise ValueError("keep at least 5 multipoles of every kind")
    if not tolerance > 0.0:
        raise ValueError("the tolerance must be positive")
    parts = []
    for low, high in zip(_BLOCKS[:-1], _BLOCKS[1:], strict=True):
        block = k[(k >= low) & (k < high)]
        if block.size:
            solved = _Block(universe, block, multipoles, tolerance).solve(eta)
            parts.append([np.array([row[i] for row in solved]) for i in range(8)])
    joined = [np.concatenate([p[i] for p in parts], axis=1) for i in range(8)]
    monopole, velocity, polarization, phi, psi, dphi, shear, matter = joined
    d_shear = CubicSpline(eta, shear, axis=0)(eta, 1) if eta.size > 3 else np.full_like(shear, np.nan)
    return ModeFunctions(eta, k, monopole, velocity, polarization, phi, psi, dphi, dphi - d_shear, matter)
