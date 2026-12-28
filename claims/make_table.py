"""Write the table of claims into claims/README.md, or say whether it is current.

    python claims/make_table.py            exit code 1 if the table is not what the claim files say
    python claims/make_table.py --write

The table is read from the claim files (*.method.json); it does not say whether a claim is shown. That is the answer of
``ykn test``, from the tests in tests/claims/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = HERE / "README.md"
BEGIN, END = "<!-- claims: begin -->", "<!-- claims: end -->"


def claims() -> list[tuple[str, str, str, int]]:
    """Return (function, name of the claim, statement, number of cases) for every claim, in the order of the files."""
    found = []
    for path in sorted(HERE.glob("*.method.json")):
        method = json.loads(path.read_text(encoding="utf-8"))
        for claim in method["required_claims"]:
            cases = 1
            for values in claim["scope"].values():
                cases *= len(next(iter(values.values())))
            found.append((method["method_id"], claim["claim_id"].split("#")[1], claim["proposition"], cases))
    return found


def table() -> str:
    """Return the table in Markdown."""
    rows = [f"| `{method}` | {name} | {text} | {cases} |" for method, name, text, cases in claims()]
    return "\n".join(["| Function | Claim | Statement | Cases |", "|---|---|---|---|", *rows])


def main() -> int:
    """Compare or rewrite the part of the README between the two marks."""
    text = README.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    new = f"{head}{BEGIN}\n{table()}\n{END}{rest.split(END)[1]}"
    if "--write" in sys.argv[1:]:
        README.write_text(new, encoding="utf-8")
        return 0
    if new != text:
        print("claims/README.md is not current: python claims/make_table.py --write")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
