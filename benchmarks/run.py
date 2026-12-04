"""Benchmark the statevector engine and boosted QNN fitting.

Run from the repository root::

    python benchmarks/run.py            # engine: 4, 6, 8, 10 qubits; fit: 4 and 6 qubits
    python benchmarks/run.py --quick    # 4 and 6 qubits only, 3 repeats
    python benchmarks/run.py --backend all   # NumPy, Rust on 1 thread, Rust on all threads

Every timing is the minimum over repeats, measured with BLAS and OpenMP limited to one thread
(Rust threads are set by ``--backend``: ``rust`` uses one, ``rust-all`` every core).
See ``docs/benchmarks.md`` for what is measured and how to compare two commits.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from sklearn.datasets import make_regression
from threadpoolctl import threadpool_limits

import qascade
from qascade import QNNBoostRegressor, QNNRegressor
from qascade.circuits import angle_feature_map, qcnn_ansatz
from qascade.execution import StatevectorEngine

#: ``--backend`` choices: the engines to time, as (label, StatevectorEngine arguments).
BACKENDS: dict[str, tuple[tuple[str, dict[str, Any]], ...]] = {
    "numpy": (("numpy", {"backend": "numpy"}),),
    "rust": (("rust-1", {"backend": "rust", "num_threads": 1}),),
    "rust-all": (("rust-all", {"backend": "rust"}),),
    "all": (
        ("numpy", {"backend": "numpy"}),
        ("rust-1", {"backend": "rust", "num_threads": 1}),
        ("rust-all", {"backend": "rust"}),
    ),
}
ENGINE_QUBITS = (4, 6, 8, 10)
QUICK_QUBITS = (4, 6)
FIT_QUBITS = (4, 6)
BATCH_SIZES = (32, 300)


def build_circuit(n_qubits: int) -> tuple[QuantumCircuit, SparsePauliOp, list[Any], int]:
    """Build the default QCNN: angle feature map followed by the QCNN ansatz.

    Returns the circuit, the readout observable, the parameter order and the number of
    feature parameters (the first columns of the parameter order).
    """
    feature_map = angle_feature_map(n_qubits, n_qubits)
    ansatz = qcnn_ansatz(n_qubits)
    circuit = QuantumCircuit(n_qubits)
    circuit.compose(feature_map, inplace=True)
    circuit.compose(ansatz, inplace=True)
    readout = ansatz.metadata.get("readout_qubits", range(n_qubits))
    observable = SparsePauliOp.from_sparse_list(
        [("Z", [q], 1.0 / len(readout)) for q in readout], n_qubits
    )
    parameters = [*feature_map.parameters, *ansatz.parameters]
    return circuit, observable, parameters, len(feature_map.parameters)


def best_time(func: Callable[[], object], repeats: int) -> float:
    """Return the fastest of ``repeats`` timed calls to ``func``, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times)


def bench_engine(
    n_qubits: int, repeats: int, label: str = "numpy", engine_args: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Time ``value_and_gradient``, the weighted gradient and ``expectation`` on the default QCNN.

    One row per batch size. ``label`` and ``engine_args`` select the engine (see ``BACKENDS``).
    """
    circuit, observable, parameters, n_features = build_circuit(n_qubits)
    engine = StatevectorEngine(**(engine_args or {"backend": "numpy"}))
    compiled = engine.compile(circuit, observable, parameters)
    wrt = list(range(n_features, len(parameters)))
    rows = []
    for batch in BATCH_SIZES:
        values = np.random.default_rng(0).uniform(0.0, 3.0, (batch, len(parameters)))
        values[:, n_features:] = values[0, n_features:]  # one weight vector, as in training
        weights = np.random.default_rng(1).normal(size=batch)
        rows.append(
            {
                "backend": label,
                "qubits": n_qubits,
                "batch": batch,
                "value_and_gradient_s": best_time(
                    partial(compiled.value_and_gradient, values, wrt), repeats
                ),
                "weighted_gradient_s": best_time(
                    partial(
                        compiled.value_and_weighted_gradient, values, wrt, lambda _, w=weights: w
                    ),
                    repeats,
                ),
                "expectation_s": best_time(partial(compiled.expectation, values), repeats),
            }
        )
    return rows


def bench_fit(
    n_qubits: int, repeats: int, label: str = "numpy", engine_args: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Time fitting a three-stage booster with QNN weak learners on synthetic regression data."""
    engine = StatevectorEngine(**(engine_args or {"backend": "numpy"}))
    X, y = make_regression(300, n_features=n_qubits, noise=5, random_state=0)
    fit_times = []
    stages = 0
    for _ in range(repeats):
        model = QNNBoostRegressor(
            n_estimators=3,
            weak_learner=QNNRegressor(n_qubits=n_qubits, max_iter=10, estimator=engine),
            random_state=0,
        )
        start = time.perf_counter()
        model.fit(X, y)
        fit_times.append(time.perf_counter() - start)
        stages = len(model.estimators_)
    total = min(fit_times)
    return {
        "backend": label,
        "qubits": n_qubits,
        "stages": stages,
        "fit_s": total,
        "per_stage_s": total / stages,
    }


def bench_single_fit(
    n_qubits: int, repeats: int, label: str = "numpy", engine_args: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Time one ``QNNRegressor.fit`` (50 optimiser iterations) on synthetic regression data."""
    engine = StatevectorEngine(**(engine_args or {"backend": "numpy"}))
    X, y = make_regression(300, n_features=n_qubits, noise=5, random_state=0)
    times = []
    for _ in range(repeats):
        model = QNNRegressor(n_qubits=n_qubits, max_iter=50, estimator=engine, random_state=0)
        start = time.perf_counter()
        model.fit(X, y)
        times.append(time.perf_counter() - start)
    return {"backend": label, "qubits": n_qubits, "fit_s": min(times)}


def git_commit() -> str | None:
    """Return the commit of the git checkout in the current directory, or None."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def environment() -> dict[str, Any]:
    """Describe the machine and library versions the timings were taken with."""
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "threads": 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "qiskit": version("qiskit"),
        "qascade": qascade.__version__,
        "git_commit": git_commit(),
    }


def _ratio(base: float | None, other: float) -> str:
    return "" if base is None else f"{base / other:.1f}x"


def _fit_table(rows: list[dict[str, Any]], title: str) -> list[str]:
    labels = list(dict.fromkeys(r["backend"] for r in rows))
    extra = [lab for lab in labels if lab != "numpy" and "numpy" in labels]
    head = ["Qubits", *(f"{lab} (s)" for lab in labels), *(f"{lab} speed-up" for lab in extra)]
    out = ["", title, "", "| " + " | ".join(head) + " |", "|---:" * len(head) + "|"]
    for qubits in dict.fromkeys(r["qubits"] for r in rows):
        at = {r["backend"]: r for r in rows if r["qubits"] == qubits}
        base = at["numpy"]["fit_s"] if "numpy" in at else None
        cells = [str(qubits), *(f"{at[lab]['fit_s']:.2f}" for lab in labels)]
        cells += [_ratio(base, at[lab]["fit_s"]) for lab in extra]
        out.append("| " + " | ".join(cells) + " |")
    return out


def markdown_tables(
    engine_rows: list[dict[str, Any]],
    fit_rows: list[dict[str, Any]],
    single_fit_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render the engine and fit results as Markdown tables.

    With several backends, each row shows the time per backend and the speed-up over NumPy.
    """
    labels = list(dict.fromkeys(r["backend"] for r in engine_rows))
    ratio_labels = [lab for lab in labels if lab != "numpy" and "numpy" in labels]
    header = ["Qubits", "Batch", "Quantity", *(f"{lab} (ms)" for lab in labels)]
    header += [f"{lab} speed-up" for lab in ratio_labels]
    align = "|---:|---:|:--" + "|---:" * (len(header) - 3) + "|"
    lines = ["| " + " | ".join(header) + " |", align]
    quantities = (
        ("value_and_gradient_s", "value + gradient"),
        ("weighted_gradient_s", "weighted gradient"),
        ("expectation_s", "expectation"),
    )
    for qubits, batch in dict.fromkeys((r["qubits"], r["batch"]) for r in engine_rows):
        at = {r["backend"]: r for r in engine_rows if (r["qubits"], r["batch"]) == (qubits, batch)}
        for field, name in quantities:
            times = {lab: at[lab][field] for lab in labels}
            cells = [str(qubits), str(batch), name, *(f"{t * 1e3:.2f}" for t in times.values())]
            cells += [_ratio(times.get("numpy"), times[lab]) for lab in ratio_labels]
            lines.append("| " + " | ".join(cells) + " |")
    lines += _fit_table(fit_rows, "Three-stage `QNNBoostRegressor` fit, 10 iterations per stage:")
    if single_fit_rows:
        lines += _fit_table(single_fit_rows, "One `QNNRegressor` fit, 50 iterations:")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the benchmarks, print Markdown and optionally write JSON."""
    parser = argparse.ArgumentParser(description="Benchmark Qascade's engine and fitting.")
    parser.add_argument("--quick", action="store_true", help="4 and 6 qubits only, 3 repeats")
    parser.add_argument("--repeats", type=int, help="timed repeats per measurement (default 5)")
    parser.add_argument("--output", type=Path, help="also write the results to this JSON file")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="numpy",
        help="engines to time: numpy (default), rust (1 thread), rust-all (every core), or all "
        "three with speed-ups over NumPy",
    )
    args = parser.parse_args(argv)
    repeats = args.repeats if args.repeats is not None else (3 if args.quick else 5)
    if repeats < 1:
        parser.error("--repeats must be at least 1")

    engine_qubits = QUICK_QUBITS if args.quick else ENGINE_QUBITS
    engines = BACKENDS[args.backend]
    with threadpool_limits(limits=1):
        engine_rows = [
            row
            for q in engine_qubits
            for label, engine_args in engines
            for row in bench_engine(q, repeats, label, engine_args)
        ]
        fit_rows = [
            bench_fit(q, repeats, label, engine_args)
            for q in FIT_QUBITS
            for label, engine_args in engines
        ]
        single_rows = [
            bench_single_fit(q, repeats, label, engine_args)
            for q in FIT_QUBITS
            for label, engine_args in engines
        ]

    print(markdown_tables(engine_rows, fit_rows, single_rows))
    if args.output is not None:
        report = {
            "environment": environment(),
            "engine": engine_rows,
            "fit": fit_rows,
            "single_fit": single_rows,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
