"""What every function of plain numbers has to do, whatever it computes.

``valid_calls.json`` holds one valid call for each function that takes single numbers or arrays of them; it was made by
``verification/valid_calls.py`` from the calls of the other tests. Five properties are checked for all of them: arrays are
treated element by element; one bad number among good ones is refused as it is when it comes alone; a missing number is refused
or stays missing; whole numbers may be given as integers; a list is as good as an array.
"""

from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

TABLE = json.loads((Path(__file__).parent / "valid_calls.json").read_text(encoding="utf-8"))
BAD = (float("nan"), -1.0, 0.0, 2.0, float("inf"), -float("inf"))
# potentials that also take series and exact numbers, so that they calculate with whatever is given; a list cannot be squared
ANY_NUMBER = ("kozmos.galaxies.potentials:", "kozmos.mechanics.axisymmetric:")


def _function(name: str):
    module, _, plain = name.partition(":")
    return getattr(importlib.import_module(module), plain)


def _arrays(name: str) -> list[str]:
    """Arguments of the call that may be arrays."""
    annotations = _function(name).__annotations__
    return [n for n, v in TABLE[name].items() if str(annotations[n]).startswith("ArrayLike") and v is not None]


def _parts(result) -> list[np.ndarray]:
    return [np.asarray(p, dtype=float) for p in (result if isinstance(result, tuple) else (result,))]


def _try(function, arguments: dict):
    """The result, or None if the arguments are refused."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            return _parts(function(**arguments))
        except ValueError:
            return None


@pytest.mark.parametrize("name", TABLE)
def test_arrays_are_treated_element_by_element(name):
    function, call = _function(name), TABLE[name]
    for argument in _arrays(name):
        values, alone = [], []
        for factor in (1.0, 1.01, 0.99):
            result = _try(function, {**call, argument: call[argument] * factor})
            if result is not None:
                values.append(call[argument] * factor)
                alone.append(result)
        together = _try(function, {**call, argument: np.array(values)})
        assert together is not None, argument
        for i, part in enumerate(together):
            single = np.array([r[i] for r in alone])
            assert part.shape in (single.shape, ()), (
                argument
            )  # a part that this argument does not touch may stay single
            np.testing.assert_allclose(
                part, single, rtol=1e-12, atol=1e-13 * np.nanmax(np.abs(single), initial=0.0), err_msg=argument
            )


@pytest.mark.parametrize("name", TABLE)
def test_one_bad_number_among_good_ones_is_refused(name):
    function, call = _function(name), TABLE[name]
    for argument in _arrays(name):
        good = call[argument]
        for bad in BAD:
            if _try(function, {**call, argument: bad}) is None:
                for values in ([good, bad, good], [bad, good], [good, bad]):
                    assert _try(function, {**call, argument: np.array(values)}) is None, f"{argument} = {values}"


@pytest.mark.parametrize("name", TABLE)
def test_a_missing_number_is_refused_or_stays_missing(name):
    function, call = _function(name), TABLE[name]
    for argument in _arrays(name):
        alone = _try(function, {**call, argument: float("nan")})
        assert alone is None or any(np.isnan(p) for p in alone), argument
        among = _try(function, {**call, argument: np.array([call[argument], float("nan")])})
        assert (among is None) == (alone is None), argument
        if among is not None:
            pairs = [np.broadcast_to(p, 2) for p in among]
            assert any(np.isnan(p[1]) for p in pairs) and all(np.isfinite(p[0]) for p in pairs), argument


@pytest.mark.parametrize("name", TABLE)
def test_whole_numbers_may_be_integers(name):
    function, call = _function(name), TABLE[name]
    for argument in _arrays(name):
        for whole in {round(call[argument]), 1, 2, 3}:
            if abs(whole) >= 2**53:
                continue
            as_float = _try(function, {**call, argument: np.array([float(whole)] * 2)})
            as_integer = _try(function, {**call, argument: np.array([whole] * 2)})
            assert (as_float is None) == (as_integer is None), f"{argument} = {whole}"
            for a, b in zip(as_float or [], as_integer or [], strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-14, err_msg=f"{argument} = {whole}")


@pytest.mark.parametrize("name", [n for n in TABLE if not n.startswith(ANY_NUMBER)])
def test_a_list_is_as_good_as_an_array(name):
    function, call = _function(name), TABLE[name]
    for argument in _arrays(name):
        values = [call[argument], call[argument]]
        array, as_list = (_try(function, {**call, argument: v}) for v in (np.array(values), values))
        assert (array is None) == (as_list is None), argument
        for a, b in zip(array or [], as_list or [], strict=True):
            np.testing.assert_array_equal(a, b, err_msg=argument)
