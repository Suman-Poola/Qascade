"""Saving and loading fitted Qascade models.

A model is stored as one zip file with two members:

``manifest.json``
    Human-readable metadata: the format version, the versions of Qascade, Qiskit,
    scikit-learn, NumPy and Python that wrote the file, the fully qualified class name and the
    constructor parameters (values that JSON cannot hold are replaced by their ``repr``).
``model.joblib``
    The model, written with :func:`joblib.dump`.

Backend objects (the ``estimator`` and ``pass_manager`` parameters) are never written. Weak
learners drop them in ``__getstate__``; the booster's own parameters are cleared on a shallow
copy before it is pickled. Pass them again to :func:`load_model` to re-attach them.

.. warning::
   The file contains a pickle. Loading it can execute arbitrary code, so only load files from
   a source you trust.
"""

from __future__ import annotations

import copy
import json
import platform
import warnings
import zipfile
from importlib import metadata
from os import PathLike
from typing import TYPE_CHECKING, Any

import joblib

from qascade._version import __version__
from qascade.exceptions import QascadeError

if TYPE_CHECKING:  # annotation-only imports: they would load Qiskit with this module
    from qiskit.primitives import BaseEstimatorV2

    from qascade._typing import PassManagerLike
    from qascade.execution import ExpectationEngine

__all__ = ["FORMAT_VERSION", "load_model", "save_model"]

#: Version of the on-disk layout. Increase it when the layout changes incompatibly.
FORMAT_VERSION = 1

_MANIFEST = "manifest.json"
_MODEL = "model.joblib"
_BACKEND_PARAMS = ("estimator", "pass_manager")


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:  # pragma: no cover - dependency is always installed
        return "unknown"


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return repr(value)
    return value


def _major_minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def _is_deprecated_default(value: Any) -> bool:
    """Whether a parameter still has the ``"deprecated"`` default (it was never set)."""
    return isinstance(value, str) and value == "deprecated"


def _without_backends(model: Any) -> Any:
    """Return ``model`` itself, or a shallow copy with backend parameters set to ``None``."""
    if not hasattr(model, "get_params"):
        return model
    params = model.get_params(deep=False)
    held = [
        name
        for name in _BACKEND_PARAMS
        if params.get(name) is not None and not _is_deprecated_default(params[name])
    ]
    if not held:
        return model
    clean = copy.copy(model)
    for name in held:
        setattr(clean, name, None)
    return clean


def save_model(model: Any, path: str | PathLike[str]) -> None:
    """Write a fitted model to a zip file.

    The archive holds ``manifest.json`` (format version, library versions, class name and
    parameters) and ``model.joblib``. The ``estimator`` and ``pass_manager`` objects are not
    saved; supply them to :func:`load_model` instead.

    Parameters
    ----------
    model : estimator instance
        A fitted Qascade estimator or weak learner. Any scikit-learn estimator whose
        ``get_params`` returns the constructor parameters also works.
    path : str or path-like
        Destination file. An existing file is overwritten.

    Notes
    -----
    The file contains a pickle. It must only be loaded from a trusted source; see
    :func:`load_model`.

    Examples
    --------
    >>> from qascade import serialization
    >>> serialization.FORMAT_VERSION
    1
    """
    cls = type(model)
    params = model.get_params(deep=False) if hasattr(model, "get_params") else {}
    manifest = {
        "format_version": FORMAT_VERSION,
        "versions": {
            "qascade": __version__,
            "qiskit": _package_version("qiskit"),
            "scikit-learn": _package_version("scikit-learn"),
            "numpy": _package_version("numpy"),
            "python": platform.python_version(),
        },
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "params": {name: _jsonable(value) for name, value in params.items()},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_MANIFEST, json.dumps(manifest, indent=2, sort_keys=True))
        with archive.open(_MODEL, "w", force_zip64=True) as member:
            joblib.dump(_without_backends(model), member)


def load_model(
    path: str | PathLike[str],
    *,
    estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
    pass_manager: PassManagerLike | None = None,
) -> Any:
    """Load a model written by :func:`save_model`.

    Parameters
    ----------
    path : str or path-like
        File written by :func:`save_model`.
    estimator : BaseEstimatorV2, ExpectationEngine or None, default=None
        Attached to the model's ``estimator`` parameter and to every weak learner that has an
        ``attach`` method. ``None`` keeps the default exact statevector engine.
    pass_manager : PassManager or None, default=None
        Attached in the same way as ``estimator``.

    Returns
    -------
    model : estimator instance
        The restored model.

    Raises
    ------
    QascadeError
        If the file is not a zip archive, lacks ``manifest.json`` or ``model.joblib``, has an
        unreadable manifest, or was written with an unknown format version.

    Warns
    -----
    UserWarning
        If the file was written by a different Qascade major or minor version.

    Notes
    -----
    **Security.** The file contains a pickle. Loading it can run arbitrary code, so only load
    files from a source you trust.

    Examples
    --------
    >>> from qascade import serialization
    >>> callable(serialization.load_model)
    True
    """
    if not zipfile.is_zipfile(path):
        raise QascadeError(
            f"{path} is not a Qascade model file (not a zip archive). Files are written "
            "with qascade.serialization.save_model or model.save."
        )
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        missing = [name for name in (_MANIFEST, _MODEL) if name not in names]
        if missing:
            raise QascadeError(f"{path} is not a Qascade model file: missing {', '.join(missing)}.")
        try:
            manifest = json.loads(archive.read(_MANIFEST))
            version = manifest["format_version"]
        except (ValueError, KeyError, TypeError) as exc:
            raise QascadeError(f"{path} has an unreadable {_MANIFEST}: {exc!r}.") from exc
        if version != FORMAT_VERSION:
            hint = (
                "Upgrade Qascade to load it."
                if isinstance(version, int) and version > FORMAT_VERSION
                else "The file is not supported."
            )
            raise QascadeError(
                f"{path} uses model format version {version!r}, but this Qascade "
                f"({__version__}) reads version {FORMAT_VERSION}. {hint}"
            )
        saved = str(manifest.get("versions", {}).get("qascade", "unknown"))
        if _major_minor(saved) != _major_minor(__version__):
            warnings.warn(
                f"{path} was written by Qascade {saved}, but this is Qascade {__version__}. "
                "The model may not load or behave identically.",
                UserWarning,
                stacklevel=2,
            )
        with archive.open(_MODEL) as member:
            model = joblib.load(member)

    _attach(model, estimator, pass_manager)
    return model


def _attach(model: Any, estimator: Any, pass_manager: Any) -> None:
    if hasattr(model, "get_params"):
        params = model.get_params(deep=False)
        for name, value in (("estimator", estimator), ("pass_manager", pass_manager)):
            # A booster's deprecated backend parameters stay unset; its learners are
            # re-attached below.
            if name in params and not _is_deprecated_default(params[name]):
                setattr(model, name, value)
    if hasattr(model, "attach"):
        model.attach(estimator=estimator, pass_manager=pass_manager)
    for stage in getattr(model, "estimators_", []):
        for learner in stage:
            if hasattr(learner, "attach"):
                learner.attach(estimator=estimator, pass_manager=pass_manager)
