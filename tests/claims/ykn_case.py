"""``observe_scenario`` of YKN, or nothing where YKN is not installed: the tests in this folder run either way."""

from __future__ import annotations

from typing import Any

try:
    from ykn.evidence.pytest_plugin import observe_scenario
except ImportError:  # YKN is no dependency of the library

    def observe_scenario(**case: Any) -> None:
        """Without YKN the test is an ordinary test and leaves no record."""


__all__ = ["observe_scenario"]
