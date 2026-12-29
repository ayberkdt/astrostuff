"""Lower bounds of ``projects/cosmic_limits`` and ``projects/hubble_constant`` proved again from their files, with the
interval arithmetic of uncertis."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("uncertis", reason="uncertis is not installed (https://github.com/ayberkdt/uncertis)")
SCRIPT = Path(__file__).resolve().parents[2] / "projects" / "cosmic_limits" / "certificate.py"
_spec = importlib.util.spec_from_file_location("cosmic_limits_certificate", SCRIPT)
certificate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(certificate)


def _content(name: str, kind: str) -> dict:
    return json.loads(certificate.path_of(name, kind).read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", certificate.CLASSES)
@pytest.mark.parametrize("name", certificate.SAMPLES)
def test_no_history_of_the_class_is_better(name, kind):
    content = _content(name, kind)
    bound = certificate.proved_bound(content)
    assert content["claimed lower bound"] <= bound.lo <= content["value at the point"]
    assert bound.width < 1e-6


def test_changed_files_do_not_pass():
    content = _content("none", "field")
    good = certificate.proved_bound(content).lo
    multipliers = [float.fromhex(v) for v in content["multipliers"]]
    largest = multipliers.index(max(multipliers))

    def with_multiplier(value: float) -> dict:
        return {**content, "multipliers": [(value if i == largest else v).hex() for i, v in enumerate(multipliers)]}

    # another multiplier is allowed but proves less; a negative one is refused
    assert certificate.proved_bound(with_multiplier(1.01 * max(multipliers))).lo < good - 1e-3
    with pytest.raises(ValueError, match="negative"):
        certificate.proved_bound(with_multiplier(-1.0))
    # histories in which matter is not matter
    light = list(reversed(content["radiation at the nodes"]))
    with pytest.raises(ValueError, match="convex"):
        certificate.proved_bound({**content, "radiation at the nodes": light})


@pytest.mark.parametrize("kind", ["field", "nec"])
def test_the_price_of_the_distance_ladder(kind):
    folder = SCRIPT.parents[1] / "hubble_constant" / "results" / "certificates"
    content = json.loads((folder / f"ladder_{kind}.json").read_text(encoding="utf-8"))
    bound = certificate.proved_bound(content)
    assert content["claimed lower bound"] <= bound.lo <= content["value at the point"]
    # five standard deviations and more for every dark energy of the class
    assert bound.lo - content["chi2 of a history of the class without the ladder"] > 34.0
