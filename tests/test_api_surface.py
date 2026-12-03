"""The public API table in docs/api.md matches the ``__all__`` of every module it lists."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| `(qascade[\w.]*)` \| (.+) \|$")


def documented_modules() -> dict[str, set[str]]:
    table: dict[str, set[str]] = {}
    for line in (ROOT / "docs" / "api.md").read_text(encoding="utf-8").splitlines():
        match = ROW.match(line.strip())
        if match:
            table[match.group(1)] = set(re.findall(r"`([^`]+)`", match.group(2)))
    return table


def test_table_is_found() -> None:
    assert "qascade" in documented_modules()


@pytest.mark.parametrize("module", sorted(documented_modules()))
def test_documented_names_equal_all(module: str) -> None:
    exported = set(importlib.import_module(module).__all__)
    assert documented_modules()[module] == exported


def test_exceptions_are_exported_at_top_level() -> None:
    import qascade
    from qascade import exceptions

    for name in exceptions.__all__:
        assert getattr(qascade, name) is getattr(exceptions, name)
