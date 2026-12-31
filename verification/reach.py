"""Which tests run which function, and with which numbers: the material for the other checks.

The tests run once under ``sys.monitoring``. For every test the functions of the library that it enters are noted, also those
that its shared fixtures enter, and for every public function up to six calls are kept with arguments and result. Before every
test the library forgets the tables that it keeps, so that a test is not left out because an earlier one had filled them. The
functions that run while the library is loaded are noted by themselves.

    python verification/reach.py        # about 20 minutes; writes verification/cache/reach.json and calls.pickle
    python verification/reach.py --add tests/unit/test_stars.py     # only these tests; the rest of the record stays

Needs Python 3.12 or newer for ``sys.monitoring``, as the library does.
"""

from __future__ import annotations

import importlib
import json
import pickle
import pkgutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = str(ROOT / "src")
CACHE = ROOT / "verification" / "cache"
TOOL = 4
CALLS, LARGEST = 6, 2_000_000  # calls kept per function, bytes of their arguments


def named(code) -> str | None:
    """``kozmos.module:qualname`` of the outermost function that holds this code; None outside of the library."""
    if not code.co_filename.startswith(SOURCE):
        return None
    module = code.co_filename[len(SOURCE) + 1 : -3].replace("/", ".").replace("\\", ".").removesuffix(".__init__")
    outer = code.co_qualname.split(".<locals>")[0]
    return None if outer.startswith("<") else f"{module}:{outer}"


def forget() -> None:
    """Empty every table that a function of the library keeps."""
    for name, module in list(sys.modules.items()):
        if name.startswith("kozmos"):
            for thing in list(vars(module).values()):
                if hasattr(thing, "cache_clear"):
                    thing.cache_clear()


class Reach:
    """A pytest plugin that watches which functions run."""

    def __init__(self) -> None:
        self.now: set[str] = set()
        self.tests: dict[str, dict] = {}
        self.shared: dict[int, tuple[set[str], float]] = {}
        self.calls: dict[str, list] = {}
        self.waiting: dict[int, tuple] = {}  # frame -> name, arguments, their names, code
        self.dropped: dict[str, str] = {}
        monitor = sys.monitoring
        monitor.use_tool_id(TOOL, "reach")
        monitor.register_callback(TOOL, monitor.events.PY_START, self.entered)
        monitor.register_callback(TOOL, monitor.events.PY_RETURN, self.left)
        monitor.register_callback(TOOL, monitor.events.PY_UNWIND, self.failed)
        monitor.set_events(TOOL, monitor.events.PY_START | monitor.events.PY_RETURN | monitor.events.PY_UNWIND)

    # ---- events of the interpreter

    def entered(self, code, offset: int):
        name = named(code)
        if name is not None:
            self.now.add(name)
            plain = name.partition(":")[2]
            if "<locals>" not in code.co_qualname and plain[0] != "_" and "." not in plain:
                self.keep(name, code, sys._getframe(1))
        return sys.monitoring.DISABLE

    def keep(self, name: str, code, frame) -> None:
        if len(self.calls.setdefault(name, [])) >= CALLS:
            return
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        if code.co_flags & 0x04 or code.co_flags & 0x08:  # *args or **kwargs
            self.dropped[name] = "takes any number of arguments"
            return
        here = frame.f_locals
        try:
            given = pickle.dumps(tuple(here[n] for n in names), protocol=5)
        except Exception as problem:
            self.dropped.setdefault(name, f"arguments cannot be kept: {type(problem).__name__}")
            return
        if len(given) < LARGEST:
            self.waiting[id(frame)] = (name, given, names, code)

    def left(self, code, offset: int, value):
        found = self.waiting.pop(id(sys._getframe(1)), None)
        if found is None or found[3] is not code:
            return sys.monitoring.DISABLE
        name, given, names, _ = found
        try:
            result = pickle.dumps(value, protocol=5)
        except Exception as problem:
            self.dropped.setdefault(name, f"result cannot be kept: {type(problem).__name__}")
            return None
        if len(result) < LARGEST:
            self.calls[name].append({"names": names, "given": given, "result": result})
        return None

    def failed(self, code, offset: int, problem) -> None:
        """A call that ended with an error has no result, and the next call may get the same address for its frame."""
        self.waiting.pop(id(sys._getframe(1)), None)

    # ---- events of pytest

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope == "function":
            return (yield)
        before, self.now = self.now, set()
        sys.monitoring.restart_events()
        begin = time.perf_counter()
        try:
            return (yield)
        finally:
            self.shared[id(fixturedef)] = (self.now, time.perf_counter() - begin)
            self.now = before
            sys.monitoring.restart_events()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        self.now, self.waiting = set(), {}
        self.passed = True
        forget()
        sys.monitoring.restart_events()
        begin = time.perf_counter()
        result = yield
        seconds, reached = time.perf_counter() - begin, set(self.now)
        for definitions in item._fixtureinfo.name2fixturedefs.values():
            functions, setup = self.shared.get(id(definitions[-1]), (set(), 0.0))
            reached |= functions
            seconds += setup
        self.tests[item.nodeid] = {"seconds": round(seconds, 4), "passed": self.passed, "functions": sorted(reached)}
        return result

    def pytest_runtest_logreport(self, report):
        if report.failed or report.skipped:
            self.passed = False


def main() -> int:
    watcher = Reach()
    kozmos = importlib.import_module("kozmos")
    if not str(kozmos.__file__).startswith(SOURCE):
        raise SystemExit(f"kozmos is imported from {kozmos.__file__}; set PYTHONPATH={SOURCE}")
    for found in pkgutil.walk_packages(kozmos.__path__, "kozmos."):
        importlib.import_module(found.name)
    loading = sorted(watcher.now)
    add, chosen = "--add" in sys.argv[1:], [a for a in sys.argv[1:] if a != "--add"]
    status = pytest.main(
        ["-m", "not network", "-p", "no:cacheprovider", "-q", "--no-header", *(chosen or [str(ROOT / "tests")])],
        plugins=[watcher],
    )
    sys.monitoring.set_events(TOOL, 0)
    CACHE.mkdir(exist_ok=True)
    if add:
        before = json.loads((CACHE / "reach.json").read_text(encoding="utf-8"))
        watcher.tests = {**before["tests"], **watcher.tests}
        watcher.dropped = {**before["not kept"], **watcher.dropped}
        watcher.calls = {**watcher.calls, **pickle.loads((CACHE / "calls.pickle").read_bytes())}
    text = json.dumps({"tests": watcher.tests, "not kept": watcher.dropped, "loading": loading}, indent=0)
    (CACHE / "reach.json").write_text(text + "\n", encoding="utf-8")
    (CACHE / "calls.pickle").write_bytes(pickle.dumps(watcher.calls))
    print(
        f"{len(watcher.tests)} tests, {len(set().union(*(t['functions'] for t in watcher.tests.values())))} functions entered, "
        f"calls of {sum(bool(v) for v in watcher.calls.values())} public functions kept"
    )
    return int(status)


if __name__ == "__main__":
    sys.exit(main())
