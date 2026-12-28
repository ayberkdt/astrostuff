"""Deterministic consistency check for agent/backlog.json (standard library only).

Usage: python plan/active/expansion/agent/validate_backlog.py     (from the repository root; any working directory works)
Also run by plan/tools/check_plans.py through validate().
Exit code 0: no errors. Exit code 1: at least one error. Warnings do not fail.

Checks: unique ids; every dependency exists; graph acyclic; spec file exists; gate_ids match the gate IDs written in
'acceptance' and each exists in some work-package spec; every gate in the specs is referenced by some task (warning);
priority monotonic (a task is never scheduled in an earlier phase than a task it depends on); status values valid;
evidence present for any status other than NOT_STARTED.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE = {"G0": 0, "G1": 1, "G2": 2, "G3": 3, "G4": 4}
STATUS = {"NOT_STARTED", "IN_PROGRESS", "BLOCKED", "FAILED", "WAIVED", "PASS"}
GATE = re.compile(r"\b[A-Z]{2}-V\d\d\b")
WIDTH = 80


def _emit(prefix: str, text: str) -> None:
    """Print one finding wrapped at WIDTH columns, continuation lines aligned under the message."""
    lines = textwrap.wrap(text, WIDTH - 9) or [""]
    print(f"{prefix:<8} {lines[0]}")
    for line in lines[1:]:
        print(" " * 9 + line)


def validate() -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for the backlog next to this script."""
    backlog = json.loads((ROOT / "agent" / "backlog.json").read_text(encoding="utf-8"))
    tasks = backlog["tasks"]
    errors: list[str] = []
    warnings: list[str] = []

    ids = [t["id"] for t in tasks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"duplicate ids {dupes}. Fix: give each task a unique id.")
    by_id = {t["id"]: t for t in tasks}

    spec_gates: set[str] = set()
    for spec in (ROOT / "work_packages").glob("WP*.md"):
        spec_gates |= set(GATE.findall(spec.read_text(encoding="utf-8")))

    referenced: set[str] = set()
    for t in tasks:
        tid = t["id"]
        deps = list(t["depends_on"]) + [d for group in t.get("depends_on_any", []) for d in group]
        for d in deps:
            if d not in by_id:
                errors.append(
                    f"{tid}: depends on unknown task {d}. Fix: add {d} or remove it from the dependency list."
                )
        if not (ROOT / t["spec"]).exists():
            errors.append(f"{tid}: spec file {t['spec']} not found. Fix: correct the 'spec' path.")
        written = sorted(set(GATE.findall(t["acceptance"])))
        if sorted(t.get("gate_ids", [])) != written:
            errors.append(
                f"{tid}: gate_ids {t.get('gate_ids')} differ from the acceptance text {written}. Fix: copy the gate IDs of 'acceptance' into 'gate_ids'."
            )
        for g in written:
            referenced.add(g)
            if g not in spec_gates:
                errors.append(
                    f"{tid}: gate {g} is not defined in any work-package spec. Fix: add a {g} row to the spec's gate table or correct the ID."
                )
        if t["priority"] not in PHASE:
            errors.append(
                f"{tid}: priority {t['priority']!r} is not a single phase. Fix: use one of {', '.join(sorted(PHASE))}."
            )
        if t["status"] not in STATUS:
            errors.append(f"{tid}: status {t['status']!r} is unknown. Fix: use one of {', '.join(sorted(STATUS))}.")
        if t["status"] != "NOT_STARTED" and not t.get("evidence"):
            errors.append(
                f"{tid}: status {t['status']} has no evidence. Fix: add the run ID or report path to 'evidence'."
            )
        for d in t["depends_on"]:
            if d in by_id and t["priority"] in PHASE and by_id[d]["priority"] in PHASE:
                if PHASE[by_id[d]["priority"]] > PHASE[t["priority"]]:
                    errors.append(
                        f"{tid} ({t['priority']}) depends on {d}, scheduled later ({by_id[d]['priority']}). Fix: move {tid} later or {d} earlier."
                    )
        for group in t.get("depends_on_any", []):
            known = [d for d in group if d in by_id and by_id[d]["priority"] in PHASE]
            if known and min(PHASE[by_id[d]["priority"]] for d in known) > PHASE.get(t["priority"], 9):
                errors.append(
                    f"{tid}: every alternative in {group} is scheduled later. Fix: move one alternative to {t['priority']} or earlier."
                )

    for g in sorted(spec_gates - referenced):
        warnings.append(f"gate {g} is defined in a spec but no task checks it. Fix: name it in a task's acceptance.")

    state: dict[str, int] = {}

    def visit(node: str, path: list[str]) -> None:
        if state.get(node) == 1:
            errors.append(f"dependency cycle {' -> '.join(path + [node])}. Fix: remove one edge of the cycle.")
            return
        if state.get(node) == 2 or node not in by_id:
            return
        state[node] = 1
        t = by_id[node]
        for d in list(t["depends_on"]) + [d for g in t.get("depends_on_any", []) for d in g]:
            visit(d, path + [node])
        state[node] = 2

    for tid in by_id:
        visit(tid, [])
    return errors, warnings


def main() -> int:
    tasks = json.loads((ROOT / "agent" / "backlog.json").read_text(encoding="utf-8"))["tasks"]
    errors, warnings = validate()
    referenced = {g for t in tasks for g in t.get("gate_ids", [])}
    spec_gates: set[str] = set()
    for spec in (ROOT / "work_packages").glob("WP*.md"):
        spec_gates |= set(GATE.findall(spec.read_text(encoding="utf-8")))

    print(f"Checked {len(tasks)} tasks; {len(referenced & spec_gates)} of {len(spec_gates)} spec gates are referenced.")
    for e in errors:
        _emit("ERROR", e)
    for w in warnings:
        _emit("WARNING", w)
    if errors:
        nxt = "fix the first ERROR above and run this script again."
        _emit("RESULT", f"FAIL: {len(errors)} errors, {len(warnings)} warnings. Next: {nxt}")
        return 1
    nxt = "none; backlog is consistent." if not warnings else "optional: resolve the warnings."
    _emit("RESULT", f"PASS: 0 errors, {len(warnings)} warnings. Next: {nxt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
