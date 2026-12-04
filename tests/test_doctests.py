"""Doctests of the public modules, and a check that every public name has an Examples section."""

from __future__ import annotations

import doctest
import importlib
import inspect
import re
from types import ModuleType
from typing import Any

import pytest

# Modules whose docstring examples are run as doctests and whose public names must have an
# Examples section. qascade.execution is left out for now: it is being changed by the engine
# work and its examples will be added after that merges.
EXAMPLE_MODULES = [
    "qascade.boosting",
    "qascade.learners",
    "qascade.losses",
    "qascade.optimizers",
    "qascade.circuits",
    "qascade.callbacks",
    "qascade.serialization",
    "qascade.exceptions",
    "qascade.interop",
]

_EXAMPLES_SECTION = re.compile(r"^[ \t]*Examples[ \t]*\n[ \t]*-{3,}[ \t]*$", re.MULTILINE)


def _public_objects(module: ModuleType) -> list[tuple[str, Any]]:
    """Public classes and functions in ``__all__``, with the public methods and properties
    each public class defines itself (inherited members are not included)."""
    found: list[tuple[str, Any]] = []
    for name in module.__all__:
        obj = getattr(module, name)
        if not (inspect.isclass(obj) or inspect.isfunction(obj)):
            continue  # constants such as FORMAT_VERSION have no docstring to check
        found.append((name, obj))
        if inspect.isclass(obj):
            for attr_name, attr in vars(obj).items():
                if attr_name.startswith("_"):
                    continue
                if isinstance(attr, property | staticmethod | classmethod) or inspect.isfunction(
                    attr
                ):
                    found.append((f"{name}.{attr_name}", attr))
    return found


@pytest.mark.parametrize("module_name", EXAMPLE_MODULES)
def test_doctests(module_name: str) -> None:
    module = importlib.import_module(module_name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    assert result.attempted > 0
    assert result.failed == 0


@pytest.mark.parametrize("module_name", EXAMPLE_MODULES)
def test_public_names_have_examples(module_name: str) -> None:
    module = importlib.import_module(module_name)
    missing = []
    for qualname, obj in _public_objects(module):
        # inspect.getdoc falls back to the docstring of the overridden method, so an override
        # without its own docstring counts as documented when its base method has an example.
        doc = inspect.getdoc(obj) or ""
        if not _EXAMPLES_SECTION.search(doc):
            missing.append(qualname)
    assert not missing, f"{module_name}: no Examples section in {missing}"
