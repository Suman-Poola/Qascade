"""Ready-made monitors for the ``monitor`` argument of the boosters' ``fit``.

A monitor is a callable ``monitor(i, model, info)`` that ``fit`` calls after every stage; see
:meth:`qascade.QNNBoostRegressor.fit`.
"""

from __future__ import annotations

import os
import tempfile
from os import PathLike
from typing import Any

from qascade.serialization import save_model

__all__ = ["Checkpoint"]


class Checkpoint:
    """Monitor that saves the model while it is being fitted.

    After every ``every`` stages the model is written with
    :func:`~qascade.serialization.save_model` to a temporary file in the same directory and then
    moved over ``path`` with :func:`os.replace`, so a crash or an interrupt never leaves a
    corrupt checkpoint: ``path`` always holds the last complete one. A checkpoint never stops
    fitting (it returns ``None``).

    To resume, load the checkpoint, turn on ``warm_start`` and call ``fit`` again with the same
    data (and the same ``sample_weight``)::

        model = load_model(path, estimator=my_estimator)  # estimator only for backends
        model.set_params(warm_start=True)
        model.fit(X, y)

    To combine a checkpoint with your own monitor, call both; the checkpoint returns ``None``,
    so the custom monitor decides whether to stop::

        checkpoint = Checkpoint("run.qascade", every=5)
        model.fit(X, y, monitor=lambda i, m, info: checkpoint(i, m, info) or stop_rule(info))

    Parameters
    ----------
    path : str or path-like
        Checkpoint file. An existing file is replaced.
    every : int, default=1
        Save after stages ``every``, ``2 * every``, and so on (the number of stages so far).

    Attributes
    ----------
    n_saved : int
        Number of checkpoints written so far.

    Examples
    --------
    >>> import tempfile
    >>> from sklearn.datasets import make_regression
    >>> from sklearn.tree import DecisionTreeRegressor
    >>> from qascade.boosting import QNNBoostRegressor
    >>> from qascade.callbacks import Checkpoint
    >>> from qascade.serialization import load_model
    >>> X, y = make_regression(20, n_features=2, random_state=0)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     checkpoint = Checkpoint(f"{tmp}/run.qascade", every=1)
    ...     model = QNNBoostRegressor(
    ...         weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
    ...     )
    ...     _ = model.fit(X, y, monitor=checkpoint)
    ...     restored = load_model(checkpoint.path)
    ...     print(checkpoint.n_saved, restored.n_estimators_)
    2 2
    """

    def __init__(self, path: str | PathLike[str], every: int = 1) -> None:
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError(f"every must be a positive integer, got {every!r}.")
        self.path = os.fspath(path)
        self.every = every
        self.n_saved = 0

    def __call__(self, i: int, model: Any, info: dict[str, Any]) -> None:
        """Save the model if ``i + 1`` is a multiple of ``every``; never stops fitting."""
        if (i + 1) % self.every:
            return None
        directory = os.path.dirname(os.path.abspath(self.path))
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".qascade-", suffix=".tmp")
        os.close(fd)
        try:
            save_model(model, tmp)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        self.n_saved += 1
        return None
