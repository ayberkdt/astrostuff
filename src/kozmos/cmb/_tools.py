"""Pieces that several modules need: spherical Bessel functions for many orders at once, Gauss-Legendre nodes, a unit."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from kozmos.core.constants import SPEED_OF_LIGHT

Array = NDArray[np.float64]

HUBBLE_100 = 1e5 / SPEED_OF_LIGHT.value  # 100 km/s/Mpc in 1/Mpc


def spherical_bessel_table(orders: NDArray[np.int64], x: Array) -> tuple[Array, Array]:
    """j_l(x) and j_l'(x) for increasing orders l and all x >= 0, each of shape (orders, x).

    Above x = l_max the three-term recurrence is stable upwards, below it is run downwards (Miller's algorithm) and
    normalized with j_0 or j_1; numbers are rescaled before they overflow.
    """
    top = int(orders[-1]) + 1
    row = {int(ell): i for i, ell in enumerate(orders)}
    j, d = np.zeros((orders.size, x.size)), np.zeros((orders.size, x.size))
    up = x > top
    z = x[up]
    if z.size:
        before, now = np.sin(z) / z, np.sin(z) / z**2 - np.cos(z) / z
        if 0 in row:
            j[row[0], up], d[row[0], up] = before, -now
        for ell in range(1, top):
            if ell in row:
                j[row[ell], up], d[row[ell], up] = now, before - (ell + 1) / z * now
            before, now = now, (2 * ell + 1) / z * now - before
    down = np.flatnonzero(~up)
    z = np.where(x[down] > 0.0, x[down], 1.0)
    above, now = np.zeros(z.size), np.full(z.size, 1e-280)
    for ell in range(top + 60 + int(1.5 * top**0.5), 0, -1):
        below = (2 * ell + 1) / z * now - above
        if ell in row:
            j[row[ell], down], d[row[ell], down] = now, below - (ell + 1) / z * now
        large = np.abs(below) > 1e200
        if large.any():
            below, now = np.where(large, 1e-200 * below, below), np.where(large, 1e-200 * now, now)
            rows = np.flatnonzero(orders >= ell)
            j[np.ix_(rows, down[large])] *= 1e-200
            d[np.ix_(rows, down[large])] *= 1e-200
        above, now = now, below
    j0 = np.sinc(z / np.pi)
    j1 = np.where(z > 1e-2, (j0 - np.cos(z)) / z, z / 3.0 - z**3 / 30.0)
    scale = np.where(np.abs(j0) >= np.abs(j1), j0 / now, j1 / above)
    j[:, down] *= scale
    d[:, down] *= scale
    if 0 in row:
        j[row[0], down], d[row[0], down] = j0, -j1
    zero = x == 0.0
    j[:, zero] = d[:, zero] = 0.0
    if 0 in row:
        j[row[0], zero] = 1.0
    if 1 in row:
        d[row[1], zero] = 1.0 / 3.0
    return j, d


def gauss_legendre(number: int) -> tuple[Array, Array]:
    """Nodes and weights of the Gauss-Legendre rule of even order, by Newton's method for all nodes at once.

    Fast also for thousands of nodes, where the eigenvalue method of NumPy takes minutes.
    """
    if number < 2 or number % 2:
        raise ValueError("the number of nodes must be even")
    x = np.cos(np.pi * (np.arange(1, number // 2 + 1) - 0.25) / (number + 0.5))
    for _ in range(6):
        before, now = np.ones_like(x), x.copy()
        for ell in range(1, number):
            before, now = now, ((2 * ell + 1) * x * now - ell * before) / (ell + 1)
        slope = number * (x * now - before) / (x * x - 1.0)
        step = now / slope
        x -= step
        if np.max(np.abs(step)) < 1e-15:
            break
    weight = 2.0 / ((1.0 - x * x) * slope**2)
    return np.concatenate([x, -x[::-1]]), np.concatenate([weight, weight[::-1]])
