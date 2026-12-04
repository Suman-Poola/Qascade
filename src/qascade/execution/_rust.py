"""Optional Rust backend of the statevector engine: discovery and backend selection.

The Rust code lives in the separate package ``qascade-rust`` (import name ``qascade_rust``). The
compiled circuit passes it flat arrays built in ``_statevector.py``; this module only decides
whether and how it is used.
"""

from __future__ import annotations

import os
from functools import lru_cache
from types import ModuleType
from typing import Any

__all__ = [
    "BACKENDS",
    "ENV_VAR",
    "INTERFACE_VERSION",
    "check_backend",
    "check_num_threads",
    "load_rust",
    "resolve_backend",
    "rust_problem",
]

#: Accepted values of ``backend`` and of the environment variable.
BACKENDS = ("auto", "numpy", "rust")
#: Environment variable that replaces ``backend="auto"`` (not an explicit ``"numpy"``/``"rust"``).
ENV_VAR = "QASCADE_STATEVECTOR_BACKEND"
#: Layout of the arrays shared with ``qascade_rust``; its ``INTERFACE_VERSION`` must equal this.
INTERFACE_VERSION = 1


@lru_cache(maxsize=1)
def _import() -> tuple[ModuleType | None, str | None]:
    """Import ``qascade_rust`` once; return the module, or None and the reason it cannot be used."""
    try:
        import qascade_rust  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        return None, f"the package qascade-rust is not installed ({exc})"
    found = getattr(qascade_rust, "INTERFACE_VERSION", None)
    if found != INTERFACE_VERSION:
        return None, (
            f"the installed qascade-rust has interface version {found!r} but this Qascade needs "
            f"{INTERFACE_VERSION}; install a matching release"
        )
    return qascade_rust, None


def rust_problem() -> str | None:
    """Why the Rust backend cannot be used, or None when it can."""
    return _import()[1]


def load_rust() -> Any:
    """Return the ``qascade_rust`` module, or raise ImportError saying how to install it."""
    module, problem = _import()
    if module is None:
        raise ImportError(
            f"backend='rust' needs the Rust extension, but {problem}. "
            "Install it with `pip install qascade[rust]`, or use backend='numpy' (or 'auto')."
        )
    return module


def check_backend(backend: object, name: str = "backend") -> str:
    """Validate a backend name."""
    if backend not in BACKENDS:
        raise ValueError(f"{name} must be one of {list(BACKENDS)}; got {backend!r}.")
    return str(backend)


def check_num_threads(num_threads: object) -> int | None:
    """Validate ``num_threads``: None or a positive integer."""
    if num_threads is None:
        return None
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError(f"num_threads must be a positive integer or None; got {num_threads!r}.")
    return int(num_threads)


def resolve_backend(requested: str) -> str:
    """Turn a ``backend`` setting into ``"numpy"`` or ``"rust"``.

    ``"auto"`` becomes the value of the environment variable ``QASCADE_STATEVECTOR_BACKEND`` when
    it is set and non-empty, and then ``"rust"`` if the extension is importable with a matching
    interface version, else ``"numpy"``. An explicit ``"numpy"`` or ``"rust"`` is never overridden.
    ``"rust"`` without a usable extension raises ImportError.
    """
    requested = check_backend(requested)
    if requested == "auto":
        env = os.environ.get(ENV_VAR, "").strip().lower()
        if env:
            requested = check_backend(env, ENV_VAR)
    if requested == "auto":
        return "rust" if rust_problem() is None else "numpy"
    if requested == "rust":
        load_rust()
    return requested
