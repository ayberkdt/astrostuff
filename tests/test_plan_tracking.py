"""Machine check of the plan register.

Rule: every plan is either active (``plan/active/<slug>/``) or archived (``plan/archive/<date>_<slug>/``), is listed in
``plan/plans.json``, and ``plan/PLANS.md`` is generated from that register. Archived plans are read-only: their
content must match the frozen SHA-256. Every relative Markdown link under ``plan/`` and in ``README.md`` resolves.
The checker is ``plan/tools/check_plans.py``; the tests below run it on the repository and on broken copies.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_plans", ROOT / "plan" / "tools" / "check_plans.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_plans = _load_checker()


def test_repository_plan_register_is_consistent():
    errors, _ = check_plans.check()
    assert not errors, "\n".join(errors)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A copy of plan/ and bibliography/ (plan documents link into it), a minimal README, the checker pointed at it."""
    shutil.copytree(ROOT / "plan", tmp_path / "plan")
    shutil.copytree(ROOT / "bibliography", tmp_path / "bibliography")
    (tmp_path / "README.md").write_text("[plan](plan/00_README.md)\n", encoding="utf-8")
    monkeypatch.setattr(check_plans, "ROOT", tmp_path)
    monkeypatch.setattr(check_plans, "PLAN", tmp_path / "plan")
    monkeypatch.setattr(check_plans, "REGISTER", tmp_path / "plan" / "plans.json")
    monkeypatch.setattr(check_plans, "PLANS_MD", tmp_path / "plan" / "PLANS.md")
    return tmp_path


def _errors(fragment: str) -> list[str]:
    errors, _ = check_plans.check()
    return [e for e in errors if fragment in e]


def test_sandbox_copy_is_consistent(sandbox):
    errors, _ = check_plans.check()
    assert not errors, "\n".join(errors)


def test_changed_archive_is_detected(sandbox):
    archived = next(p for p in check_plans.load_register()["plans"] if p["state"] == "archived")
    folder = sandbox / archived["path"]
    target = next(f for f in folder.rglob("*") if f.is_file())
    target.write_text(target.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    assert _errors("changed since it was frozen")


def test_unregistered_folder_is_detected(sandbox):
    (sandbox / "plan" / "active" / "stray").mkdir()
    assert _errors("plan/active/stray is not in plans.json")


def test_stale_register_page_is_detected(sandbox):
    page = sandbox / "plan" / "PLANS.md"
    page.write_text(page.read_text(encoding="utf-8") + "\nhand edit\n", encoding="utf-8")
    assert _errors("PLANS.md is out of date")


def test_broken_link_is_detected(sandbox):
    (sandbox / "plan" / "00_README.md").write_text("[gone](active/nowhere.md)\n", encoding="utf-8")
    assert _errors("link to active/nowhere.md does not resolve")


def test_archive_moves_freezes_and_registers(sandbox, capsys):
    folder = sandbox / "plan" / "active" / "demo"
    folder.mkdir()
    (folder / "ROADMAP.md").write_text("# Demo\n\n## Phase 1: Only phase (done)\n", encoding="utf-8")
    register = check_plans.load_register()
    register["plans"].append(
        {
            "id": "PLAN-DEMO",
            "title": "Demo",
            "state": "active",
            "path": "plan/active/demo",
            "entry": "ROADMAP.md",
            "opened": "2026-12-20",
            "tracker": {"kind": "roadmap", "path": "ROADMAP.md"},
        }
    )
    check_plans.REGISTER.write_text(json.dumps(register, indent=2) + "\n", encoding="utf-8")
    assert check_plans.main(["--write"]) == 0

    assert check_plans.main(["--archive", "PLAN-DEMO", "--reason", "completed"]) == 0
    entry = next(p for p in check_plans.load_register()["plans"] if p["id"] == "PLAN-DEMO")
    assert entry["state"] == "archived" and entry["reason"] == "completed"
    assert not folder.exists() and (sandbox / entry["path"] / "ROADMAP.md").is_file()
    assert entry["sha256"] == check_plans.digest(sandbox / entry["path"])
    assert "archived PLAN-DEMO" in capsys.readouterr().out


def test_digest_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    lf.mkdir()
    crlf.mkdir()
    (lf / "a.md").write_bytes(b"one\ntwo\n")
    (crlf / "a.md").write_bytes(b"one\r\ntwo\r\n")
    assert check_plans.digest(lf) == check_plans.digest(crlf)
