"""The page ``verification/README.md`` says what the records say, and the records belong to the present library."""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "verification"
KEYS = set(
    re.findall(
        r"^@\w+\{(\w+),", "\n".join(p.read_text(encoding="utf-8") for p in ROOT.glob("bibliography/*.bib")), re.M
    )
)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"verification_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(name: str) -> dict:
    return json.loads((FOLDER / "results" / f"{name}.json").read_text(encoding="utf-8"))


def test_the_tables_of_the_page_are_those_of_the_records():
    report = _script("report")
    text = report.PAGE.read_text(encoding="utf-8")
    assert report.written(text) == text, "run python verification/report.py"


def test_every_measurement_has_a_source():
    found = _record("measurements")
    rows = [*found["predictions"], *found["data sets"], *found["repeated"]]
    assert len(found["predictions"]) == 16
    for row in rows:
        keys = re.findall(r"\[(\w+)\]", row["source"])
        assert keys and set(keys) <= KEYS, row["name"]


def test_the_convergence_record_is_that_of_the_present_problems(monkeypatch):
    import sys

    module = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location("verification_convergence", FOLDER / "convergence.py")
    )
    monkeypatch.setitem(sys.modules, "verification_convergence", module)  # its dataclass asks for the module
    module.__spec__.loader.exec_module(module)
    found = _record("convergence")
    assert list(found) == [problem.name for problem in module.PROBLEMS]
    assert all(row["holds"] for row in found.values())
    for problem in module.PROBLEMS:
        row = found[problem.name]
        assert (row["compared with"], row["promised"]) == (problem.exact, problem.order)


@pytest.mark.parametrize("name", ["no_difference", "units_expected", "careless_expected"])
def test_exceptions_name_functions_that_exist(name):
    """A reason for something that has been removed or renamed is out of date."""
    for label, reason in json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8")).items():
        module, _, plain = label.split(" | ")[0].partition(":")
        assert reason, label
        thing = importlib.import_module(module)
        if name == "no_difference" and reason.startswith("the function has been replaced since"):
            assert not hasattr(thing, plain), label
            continue
        for part in plain.split("."):
            thing = getattr(thing, part)


def test_no_function_has_the_wrong_unit():
    found = _record("units")
    expected = json.loads((FOLDER / "units_expected.json").read_text(encoding="utf-8"))
    assert set(found["does not scale"]) | set(found["as documented"]) <= set(expected)


def test_the_second_lot_was_drawn_after_the_first():
    first, second = _record("planted_1"), _record("planted_2")
    for lot in (first, second):
        whole = lot["in the code"]
        assert (
            whole["found"] + len([x for x in lot["not found"] + lot["not reached"] if " | table | " not in x])
            == whole["errors"]
        )
        assert sum(r["errors"] for r in lot["by package"].values()) == whole["errors"]
    assert first["in the code"]["found"] >= first["with the tests of that time"]["in the code"]["found"]


def test_a_comparison_in_which_the_unwritten_tolerance_decides_is_refused():
    """``tests/conftest.py``: a density of 1e-24 that is wrong by a factor of two would pass."""
    density = 1e-24
    with pytest.raises(AssertionError, match=r"write abs=0\.0"):
        assert 2.0 * density == pytest.approx(density, rel=1e-3)
    with pytest.raises(AssertionError, match=r"write abs=0\.0"):
        assert np.array([1.0, 2.0 * density]) == pytest.approx(np.array([1.0, density]), rel=1e-3)
    assert 2.0 * density != pytest.approx(density, rel=1e-3, abs=0.0)
    assert 1.0001 == pytest.approx(1.0, rel=1e-3) and 0.0 == pytest.approx(0.0, rel=1e-3)
