"""Lower bounds of ``projects/cosmic_limits``, ``projects/hubble_constant`` and ``projects/star_formation_history`` proved
again from their files, with the interval arithmetic of uncertis."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("uncertis", reason="uncertis is not installed (https://github.com/ayberkdt/uncertis)")
PROJECTS = Path(__file__).resolve().parents[2] / "projects"


def _module(project: str, name: str = "certificate"):
    spec = importlib.util.spec_from_file_location(f"{project}_{name}", PROJECTS / project / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


certificate = _module("cosmic_limits")
stars = _module("star_formation_history")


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
    folder = PROJECTS / "hubble_constant" / "results" / "certificates"
    content = json.loads((folder / f"ladder_{kind}.json").read_text(encoding="utf-8"))
    bound = certificate.proved_bound(content)
    assert content["claimed lower bound"] <= bound.lo <= content["value at the point"]
    # five standard deviations and more for every dark energy of the class
    assert bound.lo - content["chi2 of a history of the class without the ladder"] > 34.0


@pytest.mark.parametrize("survey", stars.SURVEYS)
def test_no_star_formation_history_closes_the_gap(survey):
    content = json.loads(stars.path_of(survey).read_text(encoding="utf-8"))
    cells = stars.cells_of(content)
    history = stars.explicit_chi_square(content, cells)
    assert history.hi <= content["explicit history"]["claimed chi-square"]
    rises = []
    for claim in content["claims"]:
        bound = stars.proved_bound(content, claim, cells)
        assert claim["claimed lower bound"] <= bound.lo <= claim["smallest chi-square of the search"]
        rises.append(bound.lo - history.hi)
    assert rises[0] > 7.0  # all formed stars are seen
    assert rises[1] > 4.0  # the upper limit of the share
    table = _module("star_formation_history", "tables")
    rows = [row for part in table.INFRARED.values() for row in part] + table.STELLAR_MASS[survey]
    for row, (low, high, value, _) in zip(rows, stars._numbers(content["rates"] + content["masses"]), strict=True):
        assert (low, high) == row[:2]
        assert value == pytest.approx(10.0 ** row[2])


def test_a_wrong_proof_about_stars_is_refused():
    content = json.loads(stars.path_of("Muzzin 2013").read_text(encoding="utf-8"))
    cells = stars.cells_of(content)
    claim = content["claims"][0]
    u = [float.fromhex(v) for v in claim["multipliers"]]
    largest = max(range(len(content["rates"])), key=lambda i: u[i])
    u[largest] *= 1.02
    with pytest.raises(ValueError, match="not proved between"):
        stars.proved_bound(content, {**claim, "multipliers": [v.hex() for v in u]}, cells)
    # a smaller share than the one that was claimed
    smaller = {**claim, "share of the stars that are seen, at least": 0.95}
    with pytest.raises(ValueError, match="not proved between"):
        stars.proved_bound(content, smaller, cells)
