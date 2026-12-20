"""Check and maintain the plan register: ``plan/plans.json`` -> ``plan/PLANS.md``.

Every plan lives in exactly one place: ``plan/active/<slug>/`` while it is being executed, and
``plan/archive/<YYYY-MM-DD>_<slug>/`` once it is closed. The register ``plan/plans.json`` lists every plan with its
state; ``plan/PLANS.md`` is generated from it and shows progress read from each active plan's tracker.

Usage (from the repository root):
    python plan/tools/check_plans.py                     # check; exit code 1 if there is an error
    python plan/tools/check_plans.py --write             # regenerate plan/PLANS.md, then check
    python plan/tools/check_plans.py --archive PLAN-X --reason completed|superseded|abandoned [--superseded-by PLAN-Y]
                                                         # move an active plan to the archive and freeze it

Checks: register fields and states; every folder under active/ and archive/ is registered and every entry has its
folder; archive folder names carry the closing date; archived content matches its frozen SHA-256 (line endings
normalised, so the digest is the same on every operating system); trackers are valid (a backlog is checked by the
plan's own validator); PLANS.md is current; every relative Markdown link under plan/ and in README.md resolves.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "plan"
REGISTER = PLAN / "plans.json"
PLANS_MD = PLAN / "PLANS.md"
STATES = {"active", "archived"}
REASONS = {"completed", "superseded", "abandoned"}
ARCHIVE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_[a-z0-9][a-z0-9.-]*$")
PHASE_HEADING = re.compile(r"^## Phase (\d+): (.+?)(?: \((done|partial|started)\))?$", re.M)
LINK = re.compile(r"\]\(([^)#\s]+)(#[^)\s]*)?\)")
WIDTH = 80


def load_register() -> dict:
    return json.loads(REGISTER.read_text(encoding="utf-8"))


def digest(folder: Path) -> str:
    """SHA-256 over the relative paths and contents of every file in a folder, line endings normalised to LF."""
    h = hashlib.sha256()
    for file in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(file.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        h.update(file.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _load_backlog_validator(path: Path):
    spec = importlib.util.spec_from_file_location(f"_backlog_validator_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def progress(plan: dict) -> str:
    """One-line progress summary read from the plan's tracker."""
    tracker = plan.get("tracker", {})
    folder = ROOT / plan["path"]
    if tracker.get("kind") == "roadmap":
        phases = PHASE_HEADING.findall((folder / tracker["path"]).read_text(encoding="utf-8"))
        done = sum(1 for _, _, s in phases if s == "done")
        going = sum(1 for _, _, s in phases if s in ("partial", "started"))
        return f"phases: {done} done, {going} in progress, {len(phases) - done - going} not started (of {len(phases)})"
    if tracker.get("kind") == "backlog":
        tasks = json.loads((folder / tracker["path"]).read_text(encoding="utf-8"))["tasks"]
        labels = {"PASS": "PASS", "WAIVED": "waived", "IN_PROGRESS": "in progress", "BLOCKED": "blocked"}
        labels |= {"FAILED": "failed", "NOT_STARTED": "not started"}
        count = {s: sum(1 for t in tasks if t["status"] == s) for s in labels}
        shown = [f"{count[s]} {label}" for s, label in labels.items() if count[s] or s in ("PASS", "NOT_STARTED")]
        return f"tasks: {', '.join(shown)} (of {len(tasks)})"
    return "no tracker"


def render(register: dict) -> str:
    """Generate the text of plan/PLANS.md."""
    plans = register["plans"]
    active = sorted((p for p in plans if p["state"] == "active"), key=lambda p: p["opened"])
    archived = sorted((p for p in plans if p["state"] == "archived"), key=lambda p: p["closed"], reverse=True)
    out = [
        "# Plan register",
        "",
        "Generated from `plan/plans.json` by `python plan/tools/check_plans.py --write`; do not edit by hand.",
        "How plans move between the two sections: [00_README.md](00_README.md).",
        "",
        f"## Active ({len(active)})",
        "",
        "| ID | Title | Opened | Progress | Start here |",
        "|---|---|---|---|---|",
    ]
    for p in active:
        entry = f"{p['path'].removeprefix('plan/')}/{p['entry']}"
        out.append(f"| {p['id']} | {p['title']} | {p['opened']} | {progress(p)} | [{p['entry']}]({entry}) |")
    out += [
        "",
        f"## Archive ({len(archived)})",
        "",
        "| ID | Title | Closed | Reason | Superseded by |",
        "|---|---|---|---|---|",
    ]
    for p in archived:
        entry = f"{p['path'].removeprefix('plan/')}/{p['entry']}"
        out.append(
            f"| {p['id']} | [{p['title']}]({entry}) | {p['closed']} | {p['reason']} | {p.get('superseded_by') or '—'} |"
        )
    return "\n".join(out) + "\n"


def check(register: dict | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Each message says what is wrong and how to fix it."""
    register = load_register() if register is None else register
    errors: list[str] = []
    warnings: list[str] = []
    plans = register.get("plans", [])
    ids = [p.get("id") for p in plans]
    for dupe in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"plan id {dupe} is used twice. Fix: give each plan a unique id in plans.json.")
    known = set(ids)
    registered_paths = set()

    for p in plans:
        pid = p.get("id", "?")
        missing = [k for k in ("id", "title", "state", "path", "entry", "opened") if not p.get(k)]
        if missing:
            errors.append(f"{pid}: missing fields {missing}. Fix: fill them in plans.json.")
            continue
        registered_paths.add(p["path"])
        folder = ROOT / p["path"]
        if p["state"] not in STATES:
            errors.append(f"{pid}: state {p['state']!r} is unknown. Fix: use active or archived.")
            continue
        area = "plan/active/" if p["state"] == "active" else "plan/archive/"
        if not p["path"].startswith(area) or p["path"].count("/") != 2:
            errors.append(f"{pid}: path {p['path']} is not a folder directly under {area}. Fix: move the folder.")
        if not folder.is_dir():
            errors.append(f"{pid}: folder {p['path']} does not exist. Fix: create it or correct 'path'.")
            continue
        if not (folder / p["entry"]).is_file():
            errors.append(f"{pid}: entry file {p['entry']} not found in {p['path']}. Fix: correct 'entry'.")
        if p["state"] == "active":
            tracker = p.get("tracker", {})
            if tracker.get("kind") not in ("roadmap", "backlog"):
                errors.append(f"{pid}: active plan has no tracker. Fix: add tracker kind roadmap or backlog.")
            elif not (folder / tracker.get("path", "")).is_file():
                errors.append(f"{pid}: tracker file {tracker.get('path')} not found. Fix: correct tracker.path.")
            elif tracker["kind"] == "backlog":
                validator = folder / tracker.get("validator", "")
                if not validator.is_file():
                    errors.append(f"{pid}: backlog validator not found. Fix: set tracker.validator.")
                else:
                    b_errors, b_warnings = _load_backlog_validator(validator).validate()
                    errors += [f"{pid} backlog: {e}" for e in b_errors]
                    warnings += [f"{pid} backlog: {w}" for w in b_warnings]
            elif tracker["kind"] == "roadmap" and "(of 0)" in progress(p):
                errors.append(f"{pid}: roadmap has no '## Phase N: Title' headings. Fix: check tracker.path.")
            for k in ("closed", "reason", "sha256", "superseded_by"):
                if p.get(k):
                    errors.append(f"{pid}: active plan carries archive field '{k}'. Fix: remove it.")
        else:
            name = ARCHIVE_NAME.match(Path(p["path"]).name)
            if not p.get("closed"):
                errors.append(f"{pid}: archived plan has no 'closed' date. Fix: add it (YYYY-MM-DD).")
            elif not name or name.group(1) != p["closed"]:
                errors.append(f"{pid}: archive folder must be named {p['closed']}_<slug>. Fix: rename the folder.")
            if p.get("reason") not in REASONS:
                errors.append(f"{pid}: reason {p.get('reason')!r} is unknown. Fix: use one of {sorted(REASONS)}.")
            if p.get("reason") == "superseded" and p.get("superseded_by") not in known:
                errors.append(f"{pid}: superseded_by {p.get('superseded_by')!r} is not a plan id. Fix: correct it.")
            if not p.get("sha256"):
                errors.append(f"{pid}: archive is not frozen. Fix: record its SHA-256 (see 00_README.md).")
            elif digest(folder) != p["sha256"]:
                errors.append(
                    f"{pid}: archived content changed since it was frozen. Fix: restore it with git; an archive is "
                    "read-only. A correction goes into a new plan."
                )

    for area in ("active", "archive"):
        for folder in sorted(d for d in (PLAN / area).iterdir() if d.is_dir()) if (PLAN / area).is_dir() else []:
            rel = f"plan/{area}/{folder.name}"
            if rel not in registered_paths:
                errors.append(f"folder {rel} is not in plans.json. Fix: register it or move it out of plan/{area}/.")

    if not PLANS_MD.is_file() or PLANS_MD.read_text(encoding="utf-8").replace("\r\n", "\n") != render(register):
        errors.append("plan/PLANS.md is out of date. Fix: run python plan/tools/check_plans.py --write.")

    for file in sorted([*PLAN.rglob("*.md"), ROOT / "README.md"]):
        for match in LINK.finditer(file.read_text(encoding="utf-8")):
            target = match.group(1)
            if not re.match(r"^[a-z]+:", target) and not (file.parent / target).exists():
                where = file.relative_to(ROOT).as_posix()
                errors.append(f"{where}: link to {target} does not resolve. Fix: correct the link.")
    return errors, warnings


def archive(plan_id: str, reason: str, superseded_by: str | None) -> None:
    """Move an active plan to plan/archive/<today>_<slug>, freeze it and update the register."""
    register = load_register()
    plan = next((p for p in register["plans"] if p["id"] == plan_id), None)
    if plan is None or plan["state"] != "active":
        raise SystemExit(f"{plan_id} is not an active plan in plans.json.")
    if reason not in REASONS:
        raise SystemExit(f"reason must be one of {sorted(REASONS)}.")
    today = dt.date.today().isoformat()
    source = ROOT / plan["path"]
    target = PLAN / "archive" / f"{today}_{source.name}"
    shutil.move(source, target)
    plan.pop("tracker", None)
    plan.update(state="archived", path=f"plan/archive/{target.name}", closed=today, reason=reason)
    if superseded_by:
        plan["superseded_by"] = superseded_by
    plan["sha256"] = digest(target)
    REGISTER.write_text(json.dumps(register, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PLANS_MD.write_text(render(register), encoding="utf-8")
    print(f"archived {plan_id} -> plan/archive/{target.name}")


def _emit(prefix: str, text: str) -> None:
    lines = textwrap.wrap(text, WIDTH - 9) or [""]
    print(f"{prefix:<8} {lines[0]}")
    for line in lines[1:]:
        print(" " * 9 + line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and maintain the plan register.")
    parser.add_argument("--write", action="store_true", help="regenerate plan/PLANS.md before checking")
    parser.add_argument("--archive", metavar="ID", help="move an active plan to the archive")
    parser.add_argument("--reason", choices=sorted(REASONS), help="why the plan is archived")
    parser.add_argument("--superseded-by", metavar="ID", help="plan that replaces the archived one")
    args = parser.parse_args(argv)
    if args.archive:
        if not args.reason:
            parser.error("--archive needs --reason")
        archive(args.archive, args.reason, args.superseded_by)
    if args.write:
        PLANS_MD.write_text(render(load_register()), encoding="utf-8")
    register = load_register()
    errors, warnings = check(register)
    active = sum(p.get("state") == "active" for p in register["plans"])
    print(f"Checked {len(register['plans'])} plans: {active} active, {len(register['plans']) - active} archived.")
    for e in errors:
        _emit("ERROR", e)
    for w in warnings:
        _emit("WARNING", w)
    if errors:
        _emit("RESULT", f"FAIL: {len(errors)} errors, {len(warnings)} warnings. Next: fix the first ERROR above.")
        return 1
    _emit("RESULT", f"PASS: 0 errors, {len(warnings)} warnings. Next: none; the register is consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
