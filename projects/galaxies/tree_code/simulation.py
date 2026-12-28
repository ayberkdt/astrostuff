"""A second N-body code, to tell the errors of the first one from physics.

``kozmos.cosmology.particle_mesh`` computes gravity on a mesh and is too weak inside two cells. This program adds the missing
short-range part with a tree (``gravity.c``), so that the force is that of the particles down to the softening length. It
needs a C compiler with OpenMP (``cc``, or the one named by the environment variable CC), which is called when the program is
used for the first time. It is a tool for checks and not part of the library.

Units as in the library: lengths in the unit of the box, momenta a^2 dx/dt in units of H0.

    python projects/galaxies/tree_code/simulation.py        a check of the forces, half a minute
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import scipy.fft
from numpy.typing import NDArray
from scipy.special import erf

SOURCE = Path(__file__).resolve().parent / "gravity.c"
Array = NDArray[np.float64]
Single = NDArray[np.float32]


def _library() -> ctypes.CDLL:
    """Compile gravity.c into a temporary folder, once per process, and declare its functions."""
    if not hasattr(_library, "kept"):
        folder = tempfile.mkdtemp(prefix="kozmos_tree_code_")
        file = Path(folder) / "gravity.so"
        flags = ["-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC"]
        subprocess.run([os.environ.get("CC", "cc"), *flags, "-o", str(file), str(SOURCE), "-lm"], check=True)
        lib = ctypes.CDLL(str(file))
        floats, keys, numbers = (
            np.ctypeslib.ndpointer(t, flags="C") for t in (np.float32, np.uint64, np.int32)
        )  # fmt: skip
        long, integer, real = ctypes.c_long, ctypes.c_int, ctypes.c_double
        lib.morton_order.argtypes = [floats, long, real, keys, numbers]
        lib.deposit.argtypes = [floats, long, integer, integer, real, floats]
        lib.gather.argtypes = [floats, long, integer, integer, real, floats, floats]
        lib.friends.argtypes = [floats, long, real, real, numbers]
        lib.tree_forces.argtypes = [floats, keys, long, real, real, real, real, real, floats, floats]
        lib.tree_forces.restype = long
        _library.kept = lib
    return _library.kept


def _slow_force(r: Array, scale: float) -> Array:
    """Force of a Gaussian cloud of the width sqrt(2) ``scale`` divided by the distance; 1 / r^3 far away."""
    u = np.maximum(r / (2.0 * scale), 1e-12)
    series = (1.0 - 0.6 * u**2 + 3.0 / 14.0 * u**4) / (6.0 * np.sqrt(np.pi) * scale**3)
    closed = (erf(u) - 2.0 * u / np.sqrt(np.pi) * np.exp(-(u**2))) / (2.0 * scale * u) ** 3
    return np.where(u < 0.03, series, closed)


class Gravity:
    """Accelerations dp/dt a / H0 = -g sum (x_i - x_j) / (|x_i - x_j|^2 + s^2)^(3/2) in a periodic box, minus the mean density.

    ``strength`` is g = 3 Omega_m box^3 / (8 pi N). Forces are split at 1.25 cells of the mesh; a node of the tree acts as one
    mass if it is smaller than ``opening`` times its distance.
    """

    def __init__(self, n: int, box: float, mesh: int, softening: float, strength: float, opening: float = 0.5) -> None:
        self.n, self.box, self.mesh = n, box, mesh
        self.softening, self.strength, self.opening = softening, strength, opening
        cell = box / mesh
        self.scale, self.cut = 1.25 * cell, 4.5 * 1.25 * cell
        w = 0.5 * (1.0 - np.cos(np.pi * (np.arange(200) + 0.5) / 200))  # (r / cut)^2
        fit = np.polynomial.polynomial.polyfit(w, _slow_force(np.sqrt(w) * self.cut, self.scale), 9)
        self.slow = fit.astype(np.float32)
        self.pairs = 0
        self._filters = []
        for frequencies in (scipy.fft.fftfreq(mesh, cell), scipy.fft.rfftfreq(mesh, cell)):
            k = (2.0 * np.pi * frequencies).astype(np.float32)
            window = np.sinc(k * cell / (2.0 * np.pi)) ** 4  # cloud in cell, on the way to the mesh and back
            self._filters.append((k, (np.exp(-(k**2) * self.scale**2) / window).astype(np.float32)))

    def order(self, x: Single) -> tuple[NDArray[np.uint64], NDArray[np.int32]]:
        """Keys along the space-filling curve, in ascending order, and the particles in this order."""
        key, order = np.empty(self.n, dtype=np.uint64), np.empty(self.n, dtype=np.int32)
        _library().morton_order(x, self.n, self.box, key, order)
        return key, order

    def __call__(self, x: Single, key: NDArray[np.uint64]) -> Single:
        """Accelerations of particles that are sorted along the curve."""
        m, lib = self.mesh, _library()
        density = np.empty((m, m, m), dtype=np.float32)
        lib.deposit(x, self.n, m, m, self.box, density)
        modes = scipy.fft.rfftn(density, workers=-1, overwrite_x=True)
        del density
        (k, along), (kz, last) = self._filters
        factor = np.float32(-4.0 * np.pi * self.strength / (self.box / m) ** 3)
        plane = k[:, None] ** 2 + k[None, :] ** 2
        for a in range(m):
            k2 = plane[a][:, None] + kz[None, :] ** 2
            if a == 0:
                k2[0, 0] = 1.0
            modes[a] *= factor * along[a] * along[:, None] * last[None, :] / k2
        modes[0, 0, 0] = 0.0
        potential = scipy.fft.irfftn(modes, s=(m, m, m), workers=-1, overwrite_x=True)
        del modes
        out = np.zeros((3, self.n), dtype=np.float32)
        lib.gather(x, self.n, m, m, self.box, np.ascontiguousarray(potential, dtype=np.float32), out)
        del potential
        self.pairs = lib.tree_forces(
            x, key, self.n, self.box, self.cut, self.softening, self.strength, self.opening, self.slow, out
        )
        return out


def _wrapped(x: Array, box: float) -> Single:
    """Positions in single precision, in [0, box) after rounding too."""
    y = x.astype(np.float32)
    y[(y >= box) | (y < 0.0)] = 0.0
    return np.ascontiguousarray(y)


def evolve(
    positions: Array,
    momenta: Array,
    a: float,
    outputs: Sequence[float],
    e_function: Callable[[float], float],
    omega_m: float,
    box: float,
    softening: float,
    *,
    mesh: int,
    relative_step: float = 0.04,
    largest_step: float = 0.004,
    report: Callable[[str], None] | None = None,
) -> list[tuple[float, Single, Single]]:
    """Move particles from the scale factor a to each of ``outputs`` (kick, drift, kick); returns (a, positions, momenta)."""
    n = positions.shape[1]
    gravity = Gravity(n, box, mesh, softening, 3.0 * omega_m * box**3 / (8.0 * np.pi * n))
    node, weight = np.polynomial.legendre.leggauss(8)

    def integral(start: float, end: float, power: int) -> float:
        """Integral of da / (a^power E(a)): 2 for a kick, 3 for a drift."""
        q = 0.5 * (end - start) * node + 0.5 * (end + start)
        return 0.5 * (end - start) * float(np.sum(weight / (q**power * e_function(1.0 / q - 1.0))))

    x, p, who = np.mod(positions, box), np.array(momenta, dtype=float), np.arange(n, dtype=np.int32)

    def sort():
        nonlocal x, p, who
        key, order = gravity.order(_wrapped(x, box))
        x, p, who = x[:, order], p[:, order], who[order]
        return gravity(_wrapped(x, box), key)

    acceleration = sort()
    states, steps = [], 0
    for end in outputs:
        while a < end * (1.0 - 1e-9):
            b = min(end, a + min(relative_step * a, largest_step))
            middle = 0.5 * (a + b)
            p += integral(a, middle, 2) * acceleration
            x += integral(a, b, 3) * p
            np.mod(x, box, out=x)
            acceleration = sort()
            p += integral(middle, b, 2) * acceleration
            a, steps = b, steps + 1
            if report and steps % 50 == 0:
                report(f"a = {a:.3f}, {steps} steps, {gravity.pairs / n:.0f} pairs per particle")
        back = np.argsort(who)
        states.append((a, _wrapped(x, box)[:, back], p[:, back].astype(np.float32)))
    return states


def friends_of_friends(positions: Single, box: float, link: float) -> NDArray[np.int32]:
    """Label of the group of every particle: the smallest index in the group."""
    label = np.empty(positions.shape[1], dtype=np.int32)
    x = np.ascontiguousarray(positions, dtype=np.float32)
    _library().friends(x, x.shape[1], box, link, label)
    return label


def check_forces() -> dict[str, float]:
    """Compare with the force between two particles, and with a direct sum over all images for a clustered distribution."""
    rng = np.random.default_rng(1)
    box, softening = 10.0, 0.02
    out = {}
    for distance in (0.05, 0.3, 1.0):
        errors = []
        for _ in range(40):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            start = rng.uniform(0.0, box, 3)
            x = _wrapped(np.mod(np.stack([start, start + distance * direction], axis=1), box), box)
            gravity = Gravity(2, box, 64, softening, 1.0)
            key, order = gravity.order(x)
            pull = np.empty_like(x)
            pull[:, order] = gravity(np.ascontiguousarray(x[:, order]), key)
            exact = distance / (distance**2 + softening**2) ** 1.5 * direction
            errors.append(np.linalg.norm(pull[:, 0] - exact) / np.linalg.norm(exact))
        out[f"two particles at a distance of {distance} (box 10)"] = float(np.sqrt(np.mean(np.square(errors))))
    # direct sum with Ewald's method for 400 particles in clumps
    n = 400
    x = np.concatenate([rng.uniform(0, box, (3, 8))[:, rng.integers(0, 8, n // 2)] + rng.normal(0, 0.3, (3, n // 2)),
                        rng.uniform(0, box, (3, n - n // 2))], axis=1)  # fmt: skip
    x = _wrapped(np.mod(x, box), box)
    d = x[:, :, None].astype(float) - x[:, None, :]
    direct = np.zeros((3, n))
    alpha = 2.0 / box
    images = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")).reshape(3, -1)
    for image in (box * images).T:
        s = d - image[:, None, None]
        r = np.sqrt(np.sum(s**2, axis=0))
        inner = np.maximum(r, 1e-12)
        near = 1.0 / inner**3 - _slow_force(inner, 0.5 / alpha)
        if not image.any():
            near += 1.0 / (inner**2 + softening**2) ** 1.5 - 1.0 / inner**3
            np.fill_diagonal(near, 0.0)
        direct -= np.sum(near * s, axis=2)
    waves = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij")).reshape(3, -1)
    for wave in waves.T[np.any(waves.T, axis=1)]:
        k = 2.0 * np.pi / box * wave
        k2 = float(k @ k)
        phase = np.tensordot(k, d, axes=1)
        direct -= 4.0 * np.pi / box**3 * np.exp(-k2 / (4.0 * alpha**2)) / k2 * k[:, None] * np.sin(phase).sum(axis=1)
    gravity = Gravity(n, box, 64, softening, 1.0)
    key, order = gravity.order(x)
    pull = np.empty_like(x)
    pull[:, order] = gravity(np.ascontiguousarray(x[:, order]), key)
    error = np.linalg.norm(pull - direct, axis=0) / np.linalg.norm(direct, axis=0)
    out["clustered particles, median"] = float(np.median(error))
    out["clustered particles, 95 per cent below"] = float(np.quantile(error, 0.95))
    return out


if __name__ == "__main__":
    for name, value in check_forces().items():
        print(f"relative error of the force, {name}: {value:.4f}")
