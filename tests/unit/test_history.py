"""Distances from an expansion history given as a function."""

from __future__ import annotations

import numpy as np
import pytest

from kozmos.cosmology.distances import Cosmology, comoving_distance_mpc, distance_modulus, e_function
from kozmos.cosmology.history import comoving_distance_hubble_units, distance_modulus_shape


def _matter_only(z):
    return (1.0 + z) ** 1.5


def test_einstein_de_sitter_closed_form():
    z = np.array([0.0, 1e-6, 0.013, 0.5, 2.33, 1100.0])
    exact = -2.0 * np.expm1(-0.5 * np.log1p(z))
    assert np.allclose(comoving_distance_hubble_units(z, _matter_only), exact, rtol=1e-11, atol=1e-18)


def test_agrees_with_the_distances_of_the_library():
    cosmology = Cosmology.flat(70.0, 0.31, w=-0.9, wa=0.2)
    z = np.random.default_rng(1).uniform(0.001, 3.0, 40)
    ours = comoving_distance_hubble_units(z, lambda x: e_function(x, cosmology)) * 299_792.458 / 70.0
    assert np.allclose(ours, comoving_distance_mpc(z, cosmology), rtol=1e-9)
    offset = distance_modulus(z, cosmology) - distance_modulus_shape(z, lambda x: e_function(x, cosmology))
    assert np.ptp(offset) < 1e-8


def test_shape_order_and_heliocentric_redshift():
    z = np.array([[0.4, 0.1], [0.1, 2.0]])
    d = comoving_distance_hubble_units(z, _matter_only)
    assert d.shape == z.shape and d[0, 1] == d[1, 0]
    assert isinstance(float(comoving_distance_hubble_units(0.3, _matter_only)), float)
    with_hel = distance_modulus_shape(0.5, _matter_only, 0.51) - distance_modulus_shape(0.5, _matter_only)
    assert with_hel == pytest.approx(5.0 * np.log10(1.51 / 1.5), rel=1e-12)
    assert distance_modulus_shape(0.0, _matter_only) == -np.inf


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="not negative"):
        comoving_distance_hubble_units(-0.1, _matter_only)
    with pytest.raises(ValueError, match="positive"):
        comoving_distance_hubble_units(1.0, lambda z: 1.0 - 2.0 * z)
    with pytest.raises(ValueError, match="one value"):
        comoving_distance_hubble_units(1.0, lambda z: 1.0)
