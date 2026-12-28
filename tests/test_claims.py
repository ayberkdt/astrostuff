"""The claim files are complete: known functions, one test for each claim, and a table that is current."""

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "claims").glob("*.method.json"))]


def test_every_claim_is_about_a_function_that_exists():
    assert METHODS
    for method in METHODS:
        (implementation,) = method["implementations"]
        module, _, name = implementation["symbol"].rpartition(".")
        assert callable(getattr(importlib.import_module(module), name))
        assert implementation["symbol"] == f"kozmos.{method['method_id']}"


def test_every_claim_has_a_test_and_every_test_a_claim():
    declared = {claim["claim_id"] for method in METHODS for claim in method["required_claims"]}
    marks = re.compile(r'ykn_claim\("([^"]+)"\)')
    shown = [
        name
        for path in (ROOT / "tests" / "claims").glob("test_*.py")
        for name in marks.findall(path.read_text(encoding="utf-8"))
    ]
    assert sorted(shown) == sorted(declared)


def test_the_table_is_current():
    result = subprocess.run(
        [sys.executable, ROOT / "claims" / "make_table.py"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
