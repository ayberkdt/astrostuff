"""Which sound horizon the late universe needs, measured without the microwave background.

Acoustic oscillations give distances in units of the sound horizon r_d, supernovae calibrated by Cepheids give distances in
megaparsec. Together they measure r_d for every expansion history of a class; nothing about the early universe enters
apart from the amount of matter, which is free between 0.09 and 0.20.

    python horizon.py
"""

from __future__ import annotations

import numpy as np
from common import acoustic_oscillations, supernovae, write
from late import LATE, _root
from scipy.optimize import brentq, least_squares, minimize_scalar

from kozmos.limits import DistanceFit, EarlyNumbers

MATTER = (0.09, 0.20)
PLANCK = (147.09, 0.26)  # r_d of LCDM with standard recombination, [Planck2020] Table 2


class Profile:
    """Smallest chi-square of the late data as a function of r_d."""

    def __init__(self, name: str) -> None:
        self.name, self.options = name, LATE[name]
        self.fit = DistanceFit(
            bao=acoustic_oscillations(),
            supernovae=supernovae(True),
            early=EarlyNumbers(147.0, 0.14),
            **(self.options or {}),
        )
        self.roots = [_root(np.linalg.inv(self.fit.bao.covariance)), _root(self.fit.supernovae.precision)]
        self.matter, self.guess, self.hubble = 0.14, [0.14, 0.72, -0.9, -0.3], float("nan")
        self.known: dict[float, float] = {}

    def __call__(self, horizon: float) -> float:
        if horizon not in self.known:
            self.known[horizon] = self._model(horizon) if self.options is None else self._class(horizon)
        return self.known[horizon]

    def _class(self, horizon: float) -> float:
        def at(matter: float) -> float:
            fit = self.fit.changed(early=EarlyNumbers(horizon, float(matter)))
            best = fit.best(gap=1e-5)
            self.hubble = fit.expansion_rate_at(0.0)(fit.setting(), best.point)[0]
            return best.chi2

        found = minimize_scalar(at, bounds=MATTER, method="bounded", options={"xatol": 5e-4})
        self.matter = float(found.x)
        return min(float(found.fun), at(MATTER[0]), at(MATTER[1]))

    def _model(self, horizon: float) -> float:
        free = 2 if self.name == "LCDM" else 4

        def residuals(p) -> np.ndarray:
            matter, h, w0, wa = [*p, -1.0, 0.0][:4]
            fit = self.fit.changed(early=EarlyNumbers(horizon, float(matter)))
            setting = fit.setting()
            today = h * h - float(setting.region.known[0]) / setting.unit

            def dark(z):
                return today * (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z / (1.0 + z))

            expected = fit.predicted(setting, fit.point_of(setting, dark))
            data = fit.data
            return np.concatenate(
                [self.roots[0] @ (expected.bao - data.bao), self.roots[1] @ (expected.supernovae - data.supernovae)]
            )

        low, high = [MATTER[0], 0.5, -3.0, -6.0][:free], [MATTER[1], 1.0, 1.0, 3.0][:free]
        found = least_squares(residuals, self.guess[:free], bounds=(low, high), x_scale=[0.01, 0.02, 0.1, 0.5][:free])
        self.guess[:free] = found.x
        self.matter, self.hubble = float(found.x[0]), 100.0 * float(found.x[1])
        return 2.0 * float(found.cost)

    def limits(self, rise: float, best: float, smallest: float) -> list[float]:
        out = []
        for direction in (-1.0, 1.0):
            far = 1.5
            while self(best + direction * far) < smallest + rise:
                far *= 1.7
            ends = sorted((best, best + direction * far))
            out.append(float(brentq(lambda r: self(r) - smallest - rise, *ends, xtol=0.02)))
        return out


def main() -> None:
    out = {"Planck in LCDM": PLANCK, "late universe": {}}
    for name in LATE:
        profile = Profile(name)
        found = minimize_scalar(profile, bounds=(125.0, 155.0), method="bounded", options={"xatol": 0.05})
        best, smallest = float(found.x), float(found.fun)
        profile.known.pop(best, None)
        smallest = profile(best)
        matter, hubble = profile.matter, profile.hubble
        one, two = profile.limits(1.0, best, smallest), profile.limits(4.0, best, smallest)
        standard = min(profile(r) + ((r - PLANCK[0]) / PLANCK[1]) ** 2 for r in np.linspace(145.0, 147.2, 23))
        out["late universe"][name] = {
            "r_d [Mpc]": best, "chi2 + 1": one, "chi2 + 4": two, "chi2": smallest, "matter": matter, "H0": hubble,
            "rise of chi-square with the horizon of Planck": standard - smallest,
            "profile": sorted(profile.known.items()),
        }  # fmt: skip
        print(f"{name:18s} r_d = {best:.1f} [{one[0]:.1f}, {one[1]:.1f}], [{two[0]:.1f}, {two[1]:.1f}], chi2 {smallest:.2f}, "
              f"H0 {hubble:.1f}, matter {matter:.3f}, with the horizon of Planck +{standard - smallest:.1f}", flush=True)  # fmt: skip
    write("horizon", out)


if __name__ == "__main__":
    main()
