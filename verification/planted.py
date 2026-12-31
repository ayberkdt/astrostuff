"""Do the tests notice a mistake? Errors are planted by lot, one at a time, and the tests run again.

For every function and method of the library a few places are drawn where the code is changed as people err: an operation, the
order of two terms, a sign, a digit, a name, a comparison, a function such as sin for cos, a term that is forgotten. For tables
of numbers one entry is changed by one per cent. Then the tests that run this code (``reach.py`` knows them) are repeated, the
quick ones first, until one fails. The share of errors that are found is an estimate of how likely a mistake in this library is
noticed; the errors that are not found show where a test is missing.

Nobody chooses the errors: lot, function and seed decide. The tests were improved after lot 1, so only a lot that was drawn
later says how good they are.

    python verification/reach.py                       # once, before
    python verification/planted.py --lot 1             # hours; continues where it stopped
    python verification/planted.py --lot 1 --only kozmos.stars
    python verification/planted.py --lot 1 --again     # the slow tests for the errors that the quick ones did not find
    python verification/planted.py --lot 1 --repeat    # all errors that were not found once more, after a new test was written
    python verification/planted.py --lot 1 --report    # what was found, and what was not
    python verification/planted.py --lot 2 --each 1    # one error for each function instead of two
    python verification/planted.py --lot 3 --each 1 --sample 450    # only so many of them, chosen by lot as well

An error that changes nothing, such as a factor 2 on a tolerance, cannot be found. Those that were read and judged to be of
this kind are listed with the reason in ``no_difference.json``; they count neither way. Nor do errors in functions that run only
while the library is loaded, because an exchange afterwards comes too late.

Works on systems with ``fork``. The code of a function is exchanged in a child process, so no file is changed.
"""

from __future__ import annotations

import argparse
import ast
import copy
import functools
import importlib
import json
import math
import os
import resource
import select
import signal
import sys
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
CACHE = ROOT / "verification" / "cache"
SEED = 20261231
PER_FUNCTION = 2
BUDGET = 40.0  # seconds of tests per error, beyond the quickest test
LEFT_OUT = ("kozmos.archives", "kozmos.visualization", "kozmos._sources")  # downloads, pictures, bookkeeping

SWAPPED_OPERATION = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.Pow: ast.Mult}
SWAPPED_COMPARISON = {
    ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq
}  # fmt: skip
SWAPPED_FUNCTION = {
    "sin": "cos", "cos": "sin", "tan": "sin", "arcsin": "arccos", "arccos": "arcsin", "arctan": "arcsin", "sinh": "cosh",
    "cosh": "sinh", "tanh": "sinh", "log": "log10", "log10": "log", "log2": "log", "log1p": "log", "exp": "expm1",
    "expm1": "exp", "sqrt": "square", "max": "min", "min": "max", "maximum": "minimum", "minimum": "maximum", "sum": "mean",
    "mean": "sum", "cumsum": "cumprod", "floor": "ceil", "ceil": "floor", "argmin": "argmax", "argmax": "argmin",
    "std": "var", "var": "std", "median": "mean", "any": "all", "all": "any",
}  # fmt: skip
QUIET = (
    "axis",
    "dtype",
    "ndmin",
    "decimals",
    "indent",
    "maxiter",
    "max_iter",
    "max_nfev",
    "ndim",
    "keepdims",
    "stacklevel",
)


# ---- where an error can go ---------------------------------------------------------------------------------------------


class Places(ast.NodeVisitor):
    """All places of one function where an error of each kind fits. Messages, annotations and indices are left alone."""

    def __init__(self) -> None:
        self.found: dict[str, list[tuple[int, str]]] = {}
        self.own: set[str] = set()  # arguments and variables of the function
        self.count = 0

    def look(self, function: ast.FunctionDef) -> None:
        self.own = {a.arg for n in ast.walk(function) if isinstance(n, ast.arguments) for a in (*n.args, *n.kwonlyargs)}
        self.own |= {n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.own.discard("self")
        self.visit(function)
        if len(self.own) < 2:
            self.found.pop("name", None)

    def visit(self, node: ast.AST) -> None:
        if hasattr(node, "lineno"):  # operators and contexts are single objects that all expressions share
            self.count += 1
            node.place = self.count  # type: ignore[attr-defined]
        super().visit(node)

    def add(self, kind: str, node: ast.AST, detail: str = "") -> None:
        self.found.setdefault(kind, []).append((node.place, detail))  # type: ignore[attr-defined]

    def visit_Raise(self, node: ast.Raise) -> None:
        pass

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        pass

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)

    def visit_arg(self, node: ast.arg) -> None:
        pass

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for statement in node.body:
            self.visit(statement)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.body)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg not in QUIET:
            self.visit(node.value)

    def visit_Expr(self, node: ast.Expr) -> None:
        if not isinstance(node.value, ast.Constant):
            self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        words = (ast.List, ast.Tuple, ast.JoinedStr, ast.ListComp)
        plain = not any(
            isinstance(side, words) or isinstance(side, ast.Constant) and isinstance(side.value, str)
            for side in (node.left, node.right)
        )
        if plain and type(node.op) in SWAPPED_OPERATION:
            self.add("operation", node)
            self.add("forgotten", node)
            if isinstance(node.op, ast.Sub | ast.Div):
                self.add("order", node)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if type(node.op) in SWAPPED_OPERATION:
            self.add("operation", node)
        self.visit(node.value)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.USub) and not isinstance(node.operand, ast.Constant):
            self.add("sign", node)
        elif isinstance(node.op, ast.USub):
            self.add("sign", node)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) == 1 and type(node.ops[0]) in SWAPPED_COMPARISON:
            self.add("comparison", node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if type(node.value) in (int, float) and math.isfinite(node.value):
            self.add("number", node)

    def visit_Call(self, node: ast.Call) -> None:
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        if name in SWAPPED_FUNCTION and (isinstance(node.func, ast.Attribute) or name in ("max", "min", "any", "all")):
            self.add("function", node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id in self.own:
            self.add("name", node, node.id)


def other_number(value: float, rng: np.random.Generator) -> float:
    """The number with two digits exchanged or one digit off, or a wrong power of ten."""
    if isinstance(value, int):
        return value + int(rng.choice([-1, 1])) if abs(value) < 100 or rng.random() < 0.5 else value * 10
    if value == 0.0:
        return 1.0
    text = f"{value!r}"
    digits = [i for i, c in enumerate(text.split("e")[0]) if c.isdigit()]
    pairs = [(i, j) for i, j in zip(digits, digits[1:], strict=False) if text[i] != text[j] and j == i + 1]
    choice = rng.random()
    if pairs and choice < 0.5:
        i, j = pairs[int(rng.integers(len(pairs)))]
        text = text[:i] + text[j] + text[i] + text[j + 1 :]
        return float(text)
    if choice < 0.75:
        i = digits[int(rng.integers(len(digits)))]
        return float(text[:i] + str((int(text[i]) + int(rng.choice([1, 9]))) % 10) + text[i + 1 :])
    return value * float(rng.choice([0.1, 10.0]))


class Change(ast.NodeTransformer):
    """Exchange one numbered node."""

    def __init__(self, place: int, new) -> None:
        self.place, self.new = place, new

    def visit(self, node: ast.AST) -> ast.AST:
        if getattr(node, "place", None) == self.place:
            return ast.copy_location(self.new(node), node)
        return self.generic_visit(node)


def changed(
    function: ast.FunctionDef, kind: str, place: int, names: list[str], rng
) -> tuple[ast.FunctionDef, str, str]:
    """The function with one error, and the piece of code before and after."""
    pieces: list[str] = []

    def new(node):
        pieces.append(ast.unparse(node))
        out = copy.deepcopy(node)
        if kind == "operation":
            out.op = SWAPPED_OPERATION[type(node.op)]()
        elif kind == "order":
            out.left, out.right = out.right, out.left
        elif kind == "forgotten":
            out = out.left if isinstance(node.op, ast.Pow | ast.Sub | ast.Div) or rng.random() < 0.5 else out.right
        elif kind == "sign":
            out = out.operand
        elif kind == "comparison":
            out.ops = [SWAPPED_COMPARISON[type(node.ops[0])]()]
        elif kind == "number":
            out = ast.Constant(other_number(node.value, rng))
        elif kind == "function":
            if isinstance(out.func, ast.Attribute):
                out.func.attr = SWAPPED_FUNCTION[out.func.attr]
            else:
                out.func.id = SWAPPED_FUNCTION[out.func.id]
        elif kind == "name":
            others = [n for n in names if n != node.id]
            out = ast.Name(others[int(rng.integers(len(others)))], ast.Load())
        pieces.append(ast.unparse(ast.fix_missing_locations(ast.copy_location(out, node))))
        return out

    out = ast.fix_missing_locations(Change(place, new).visit(copy.deepcopy(function)))
    return out, pieces[0], pieces[1]


# ---- drawing errors ----------------------------------------------------------------------------------------------------


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(SOURCE).with_suffix("").parts).removesuffix(".__init__")


def functions_of(tree: ast.Module) -> list[tuple[str, ast.FunctionDef]]:
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            out += [(f"{node.name}.{m.name}", m) for m in node.body if isinstance(m, ast.FunctionDef)]
    return out


def code_of(module: types.CodeType, name: str, line: int) -> types.CodeType | None:
    for constant in module.co_consts:
        if isinstance(constant, types.CodeType):
            if constant.co_qualname == name and constant.co_firstlineno == line:
                return constant
            if (inner := code_of(constant, name, line)) is not None:
                return inner
    return None


def plain_function(module: str, name: str):
    """The function behind decorators such as ``property`` and ``lru_cache``."""
    holder = importlib.import_module(module)
    *classes, last = name.split(".")
    for c in classes:
        holder = getattr(holder, c)
    thing = vars(holder)[last] if classes else getattr(holder, last)
    for _ in range(5):
        if isinstance(thing, types.FunctionType) and not hasattr(thing, "__wrapped__"):
            return thing
        if isinstance(thing, property):
            thing = thing.fget
        elif isinstance(thing, staticmethod | classmethod):
            thing = thing.__func__
        elif isinstance(thing, functools.cached_property):
            thing = thing.func
        elif hasattr(thing, "__wrapped__"):
            thing = thing.__wrapped__
        else:
            break
    return thing if isinstance(thing, types.FunctionType) else None


def drawn(lot: int, only: str = "", per_function: int = PER_FUNCTION) -> list[dict]:
    """The errors of one lot. The draw for a function depends on nothing but its text, its name, the lot and the seed."""
    out = []
    for path in sorted((SOURCE / "kozmos").rglob("*.py")):
        module = module_name(path)
        if module.startswith(LEFT_OUT) or not module.startswith(only or "kozmos"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, function in functions_of(tree):
            places = Places()
            places.look(function)
            kinds = sorted(places.found)
            weight = np.array(
                [0.3 if k == "name" else 1.0 for k in kinds]
            )  # most of them are found because nothing runs
            rng = np.random.default_rng([SEED, lot, zlib.crc32(f"{module}:{name}".encode())])
            taken: set[tuple[str, int]] = set()
            for _ in range(40):
                if len(taken) == per_function or not kinds:
                    break
                kind = str(rng.choice(kinds, p=weight / weight.sum()))
                options = places.found[kind]
                place, _ = options[int(rng.integers(len(options)))]
                if (kind, place) in taken:
                    continue
                new, before, after = changed(function, kind, place, sorted(places.own), rng)
                if before == after:
                    continue
                taken.add((kind, place))
                out.append({"module": module, "function": name, "kind": kind, "place": place, "path": str(path),
                            "line": _line(function, place), "before": before, "after": after, "new": new, "tree": tree})  # fmt: skip
    return out


def _line(function: ast.FunctionDef, place: int) -> int:
    return next(getattr(n, "lineno", function.lineno) for n in ast.walk(function) if getattr(n, "place", None) == place)


def planted_code(error: dict) -> types.CodeType | None:
    """The code object of the function with its error."""
    old = next(f for n, f in functions_of(error["tree"]) if n == error["function"])

    class Exchange(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            return error["new"] if node is old else self.generic_visit(node)

    tree = Exchange().visit(_shallow(error["tree"], old))
    line = min([d.lineno for d in old.decorator_list] + [old.lineno])
    return code_of(compile(ast.fix_missing_locations(tree), error["path"], "exec"), error["function"], line)


def _shallow(tree: ast.Module, keep: ast.FunctionDef) -> ast.Module:
    """A copy of the module in which one function is the same object, so that it can be found again."""
    body = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and keep in node.body:
            twin = copy.copy(node)
            twin.body = list(node.body)
            body.append(twin)
        else:
            body.append(node)
    return ast.Module(body=body, type_ignores=[])


# ---- numbers in tables -------------------------------------------------------------------------------------------------


def tables(only: str = "") -> list[tuple[str, str, int]]:
    """Module, name and size of every table or single number that is not a whole number, at the top of a module."""
    out = []
    for path in sorted((SOURCE / "kozmos").rglob("*.py")):
        module = module_name(path)
        if module.startswith(LEFT_OUT) or not module.startswith(only or "kozmos"):
            continue
        names = {
            t.id
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.Assign | ast.AnnAssign)
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            for t in ast.walk(target)
            if isinstance(t, ast.Name)
        }
        here = importlib.import_module(module)
        for name in sorted(names):
            size = len(_numbers(getattr(here, name, None)))
            if size:
                out.append((module, name, size))
    return out


def _numbers(thing, way: tuple = ()) -> list[tuple]:
    """Ways to all floating-point numbers that are neither 0 nor 1 in nested containers."""
    if isinstance(thing, float) and math.isfinite(thing) and thing not in (0.0, 1.0):
        return [way]
    if isinstance(thing, np.ndarray) and thing.dtype.kind == "f":
        return [(*way, i) for i in np.flatnonzero(np.isfinite(thing) & (thing != 0.0) & (thing != 1.0)).tolist()]
    if isinstance(thing, dict):
        return [w for key, value in thing.items() for w in _numbers(value, (*way, key))]
    if isinstance(thing, list | tuple):
        return [w for i, value in enumerate(thing) for w in _numbers(value, (*way, i))]
    return []


def _with_error(thing, way: tuple):
    """The container with one number that is one per cent too large."""
    if not way:
        return thing * 1.01
    if isinstance(thing, np.ndarray):
        thing.setflags(write=True)
        thing.flat[way[0]] *= 1.01
        return thing
    if isinstance(thing, dict):
        thing[way[0]] = _with_error(thing[way[0]], way[1:])
        return thing
    parts = list(thing)
    parts[way[0]] = _with_error(parts[way[0]], way[1:])
    return type(thing)(*parts) if hasattr(thing, "_fields") else type(thing)(parts)


def drawn_tables(lot: int, only: str = "", per_function: int = PER_FUNCTION) -> list[dict]:
    out = []
    for module, name, _ in tables(only):
        rng = np.random.default_rng([SEED, lot, zlib.crc32(f"{module}:{name}".encode())])
        ways = _numbers(getattr(importlib.import_module(module), name))
        for i in rng.choice(len(ways), size=min(per_function, len(ways)), replace=False):
            out.append({"module": module, "function": name, "kind": "table", "place": int(i), "way": ways[int(i)], "line": 0,
                        "before": f"{name}{list(ways[int(i)])}", "after": "1 % more"})  # fmt: skip
    return out


# ---- running the tests -------------------------------------------------------------------------------------------------


class Runner:
    """A pytest plugin that uses the collected tests once per error, each time in a child process."""

    def __init__(
        self, errors: list[dict], reach: dict, record: Path, stage: str, before: dict[str, int] | None = None
    ) -> None:
        self.errors, self.reach, self.record, self.stage = errors, reach, record, stage
        self.before = before  # how many tests have seen an error; now it is the turn of the others

    def pytest_runtestloop(self, session) -> bool:
        items = {item.nodeid: item for item in session.items}
        running: dict[int, tuple[int, int, float, float, dict]] = {}
        workers = int(os.environ.get("WORKERS", "1"))
        waiting = list(self.errors)
        done, begin = 0, time.time()
        while waiting or running:
            while waiting and len(running) < workers:
                error = waiting.pop(0)
                chosen, seconds, total = self.tests_for(error, items)
                error["tests"] = [len(chosen) + (self.before[label(error)] if self.before else 0), total]
                if not chosen:
                    self.write(error, "not reached", "", 0.0)
                    done += 1
                    continue
                out, into = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(out)
                    self.child(error, chosen, into)
                os.close(into)
                running[out] = (pid, out, time.time(), 6.0 * seconds + 20.0, error)
            for out in select.select(list(running), [], [], 1.0)[0] if running else []:
                pid, _, since, _, error = running.pop(out)
                with os.fdopen(out) as pipe:
                    verdict, _, where = (pipe.read() or "found\tthe process died").partition("\t")
                os.waitpid(pid, 0)
                self.write(error, verdict, where, time.time() - since)
                done += 1
                if done % 50 == 0:
                    print(f"{done} of {len(self.errors)} after {time.time() - begin:.0f} s", flush=True)
            for out, (pid, _, since, limit, error) in list(running.items()):
                if time.time() - since > limit:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    os.close(out)
                    del running[out]
                    self.write(error, "found", "the tests did not end", time.time() - since)
                    done += 1
        return True

    def tests_for(self, error: dict, items: dict) -> tuple[list, float, int]:
        """The quickest tests that run the function, or those that run a function that uses the table."""
        if error["kind"] == "table":
            table = getattr(importlib.import_module(error["module"]), error["function"])
            users = {
                f"{name}:{function}"
                for name, module in list(sys.modules.items())
                if name.startswith("kozmos") and vars(module).get(error["function"]) is table
                for function, f in self.functions(name)
                if error["function"] in _used(f)
            }
        else:
            users = {f"{error['module']}:{error['function']}"}
        direct = {n for n, item in items.items() if error["kind"] == "table" and error["function"] in _names(item)}
        fitting = sorted(
            (t["seconds"], name)
            for name, t in self.reach.items()
            if t["passed"] and name in items and (users & t["set"] or name in direct)
        )
        chosen, total = [], 0.0
        for seconds, name in fitting[self.before[label(error)] :] if self.before else fitting:
            if chosen and total + seconds > BUDGET and not self.before:
                break
            chosen.append(items[name])
            total += seconds
        return chosen, total, len(fitting)

    @staticmethod
    @functools.cache
    def functions(module: str) -> list:
        path = SOURCE / Path(*module.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        return functions_of(ast.parse(path.read_text(encoding="utf-8")))

    def child(self, error: dict, chosen: list, into: int) -> None:
        """Plant the error, run the tests and say what happened. Never returns."""
        from _pytest.runner import runtestprotocol

        verdict = "found\tthe error could not be planted"
        try:
            quiet = os.open(os.devnull, os.O_WRONLY)
            os.dup2(quiet, 1)
            os.dup2(quiet, 2)
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
            if error["kind"] == "table":
                module = importlib.import_module(error["module"])
                old = getattr(module, error["function"])
                new = _with_error(old, tuple(error["way"]))
                for other in list(sys.modules.values()):  # those of the tests as well
                    if getattr(other, "__dict__", {}).get(error["function"]) is old:
                        setattr(other, error["function"], new)
            else:
                function, code = plain_function(error["module"], error["function"]), planted_code(error)
                if function is None or code is None or code.co_freevars != function.__code__.co_freevars:
                    raise LookupError("no such function")
                same = code.co_code == function.__code__.co_code and code.co_consts == function.__code__.co_consts
                if same and code.co_names == function.__code__.co_names:
                    raise LookupError("nothing changed")
                function.__code__ = code
            verdict = "not found\t"
            for item, after in zip(chosen, [*chosen[1:], None], strict=True):
                if any(r.failed for r in runtestprotocol(item, log=False, nextitem=after)):
                    verdict = f"found\t{item.nodeid}"
                    break
        except LookupError as problem:
            verdict = f"not planted\t{problem}"
        except BaseException as problem:
            verdict = f"found\t{type(problem).__name__} outside of a test"
        os.write(into, verdict.encode()[:4000])
        os._exit(0)

    def write(self, error: dict, verdict: str, where: str, seconds: float) -> None:
        kept = {k: v for k, v in error.items() if k not in ("new", "tree", "path")}
        with self.record.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {**kept, "verdict": verdict, "by": where, "seconds": round(seconds, 2), "stage": self.stage},
                    default=str,
                )
                + "\n"
            )


def _names(item) -> set[str]:
    """All names that the text of a test contains."""
    code, out = [getattr(getattr(item, "function", None), "__code__", None)], set()
    while code:
        if (c := code.pop()) is not None:
            out |= {*c.co_names, *c.co_freevars}
            code += [k for k in c.co_consts if isinstance(k, types.CodeType)]
    return out


def _used(function: ast.FunctionDef) -> set[str]:
    return {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}


# ---- report ------------------------------------------------------------------------------------------------------------


def label(row: dict) -> str:
    return f"{row['module']}:{row['function']} | {row['kind']} | {row['before']} -> {row['after']}"


def interval(found: int, total: int) -> tuple[float, float]:
    """Wilson's 95 % interval of a share."""
    if total == 0:
        return 0.0, 1.0
    z, p = 1.959964, found / total
    middle, half = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (middle - half) / (1 + z * z / total), (middle + half) / (1 + z * z / total)


def _harmless() -> dict[str, str]:
    """Label of every error that was judged to change nothing, and why."""
    path = ROOT / "verification" / "no_difference.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _loading() -> set[str]:
    """Functions that run while the library is loaded, and in no test."""
    path = CACHE / "reach.json"
    if not path.exists():
        return set()
    seen = json.loads(path.read_text(encoding="utf-8"))
    return set(seen.get("loading", ())) - {f for test in seen["tests"].values() for f in test["functions"]}


def summary(rows: list[dict]) -> dict:
    known, loading = _harmless(), _loading()
    rows = [r for r in rows if r["kind"] == "table" or f"{r['module']}:{r['function']}" not in loading]
    counted = [r for r in rows if r["verdict"] in ("found", "not found", "not reached") and label(r) not in known]

    def share(some: list[dict]) -> dict:
        found = sum(r["verdict"] == "found" for r in some)
        low, high = interval(found, len(some))
        return {"errors": len(some), "found": found, "share": round(found / max(len(some), 1), 4),
                "95 % interval": [round(low, 4), round(high, 4)]}  # fmt: skip

    packages = sorted({r["module"].split(".")[1] if "." in r["module"] else "kozmos" for r in counted})
    code = [r for r in counted if r["kind"] != "table"]
    return {
        "in the code": share(code),
        "in tables": share([r for r in counted if r["kind"] == "table"]),
        "change nothing": len([r for r in rows if label(r) in known]),
        "by kind": {k: share([r for r in code if r["kind"] == k]) for k in sorted({r["kind"] for r in code})},
        "by package": {p: share([r for r in code if (r["module"] + ".").split(".")[1] == p]) for p in packages},
        "not found": [label(r) for r in counted if r["verdict"] == "not found"],
        "not reached": [label(r) for r in counted if r["verdict"] == "not reached"],
    }


def _rows(record: Path) -> list[dict]:
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()] if record.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=int, default=1)
    parser.add_argument("--only", default="")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--each", type=int, default=PER_FUNCTION)
    options = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    record = CACHE / f"planted_{options.lot}.jsonl"
    if not options.report:
        reach = json.loads((CACHE / "reach.json").read_text(encoding="utf-8"))["tests"]
        for test in reach.values():
            test["set"] = set(test["functions"])
        loading = _loading()
        errors = drawn(options.lot, options.only, options.each) + drawn_tables(options.lot, options.only, options.each)
        errors = [e for e in errors if e["kind"] == "table" or f"{e['module']}:{e['function']}" not in loading]
        if 0 < options.sample < len(errors):
            chosen = np.random.default_rng([SEED, options.lot]).permutation(len(errors))[: options.sample]
            errors = [errors[i] for i in sorted(chosen)]
        done = {label(row): row for row in _rows(record)}
        before, stage = None, "again" if options.again else "repeat" if options.repeat else "first"
        if options.again:
            harmless = _harmless()
            left = {k: r["tests"] for k, r in done.items() if r["verdict"] == "not found" and k not in harmless}
            before = {k: seen for k, (seen, all_tests) in left.items() if seen < all_tests}
            errors = [e for e in errors if label(e) in before]
        elif options.repeat:
            harmless = _harmless()
            missed = {k for k, r in done.items() if r["verdict"] in ("not found", "not reached") and k not in harmless}
            errors = [e for e in errors if label(e) in missed]
        else:
            errors = [e for e in errors if label(e) not in done]
        print(f"lot {options.lot}: {len(errors)} errors to plant, {len(done)} done before", flush=True)
        pytest.main(
            [str(ROOT / "tests"), "-o", "addopts=", "-m", "not network", "-p", "no:cacheprovider", "-p", "no:terminal"],
            plugins=[Runner(errors, reach, record, stage, before)],
        )
    rows = _rows(record)
    then = summary(list({label(row): row for row in rows if row.get("stage") != "repeat"}.values()))
    now = summary(list({label(row): row for row in rows}.values()))  # the last word on every error
    out = {"with the tests of that time": {k: then[k] for k in ("in the code", "in tables")}, **now}
    (ROOT / "verification" / "results").mkdir(exist_ok=True)
    path = ROOT / "verification" / "results" / f"planted_{options.lot}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("not found", "not reached")}, indent=1))


if __name__ == "__main__":
    main()
