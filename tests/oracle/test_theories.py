"""The maps of assumptions in ``theories/``, checked in exact algebra by YKN (https://github.com/ayberkdt/YKN).

YKN is no dependency of the library and is not on the package index; without it these tests are skipped.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ykn", reason="YKN is not installed (python -m pip install git+https://github.com/ayberkdt/YKN)")
THEORIES = Path(__file__).resolve().parents[2] / "theories"


def _ykn(*arguments: str) -> tuple[int, str]:
    run = subprocess.run(
        [sys.executable, "-m", "ykn", "theory", *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    return run.returncode, " ".join(run.stdout.split())


@pytest.mark.parametrize("path", sorted(THEORIES.glob("*.theory.toml")), ids=lambda p: p.name.split(".")[0])
def test_every_result_follows_from_its_assumptions(path):
    code, output = _ykn("check", str(path))
    assert code == 0, output
    assert "follows:" in output and "NOT follow" not in output


def test_what_the_maps_say_without_the_symmetry():
    _, spin = _ykn("needs", str(THEORIES / "galaxy_spin.theory.toml"), "conserved")
    assert "with tide instead" in spin and "l.x' = r.y*r.z*(T2 - T3)" in spin
    _, wrong = _ykn("needs", str(THEORIES / "light_ring.theory.toml"), "r = 2*m")
    assert "it does NOT follow" in wrong
