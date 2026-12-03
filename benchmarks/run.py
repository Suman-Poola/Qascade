"""Benchmark the statevector engine and boosted QNN fitting.

Run from the repository root::

    python benchmarks/run.py            # engine: 4, 6, 8, 10 qubits; fit: 4 and 6 qubits
    python benchmarks/run.py --quick    # 4 and 6 qubits only, 3 repeats

Every timing is the minimum over repeats, measured with BLAS and OpenMP limited to one thread.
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


def bench_engine(n_qubits: int, repeats: int) -> list[dict[str, Any]]:
    """Time ``value_and_gradient`` and ``expectation`` on the default QCNN for each batch size."""
    circuit, observable, parameters, n_features = build_circuit(n_qubits)
    compiled = StatevectorEngine().compile(circuit, observable, parameters)
    wrt = list(range(n_features, len(parameters)))
    rows = []
    for batch in BATCH_SIZES:
        values = np.random.default_rng(0).uniform(0.0, 3.0, (batch, len(parameters)))
        values[:, n_features:] = values[0, n_features:]  # one weight vector, as in training
        rows.append(
            {
                "qubits": n_qubits,
                "batch": batch,
                "value_and_gradient_s": best_time(
                    partial(compiled.value_and_gradient, values, wrt), repeats
                ),
                "expectation_s": best_time(partial(compiled.expectation, values), repeats),
            }
        )
    return rows


def bench_fit(n_qubits: int, repeats: int) -> dict[str, Any]:
    """Time fitting a three-stage booster with QNN weak learners on synthetic regression data."""
    X, y = make_regression(300, n_features=n_qubits, noise=5, random_state=0)
    fit_times = []
    stages = 0
    for _ in range(repeats):
        model = QNNBoostRegressor(
            n_estimators=3,
            weak_learner=QNNRegressor(n_qubits=n_qubits, max_iter=10),
            random_state=0,
        )
        start = time.perf_counter()
        model.fit(X, y)
        fit_times.append(time.perf_counter() - start)
        stages = len(model.estimators_)
    total = min(fit_times)
    return {"qubits": n_qubits, "stages": stages, "fit_s": total, "per_stage_s": total / stages}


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


def markdown_tables(engine_rows: list[dict[str, Any]], fit_rows: list[dict[str, Any]]) -> str:
    """Render the engine and fit results as two Markdown tables."""
    lines = [
        "| Qubits | Batch | Value + gradient (ms) | Expectation (ms) |",
        "|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['qubits']} | {r['batch']} | {r['value_and_gradient_s'] * 1e3:.2f} "
        f"| {r['expectation_s'] * 1e3:.2f} |"
        for r in engine_rows
    ]
    lines += ["", "| Qubits | Stages | Total fit (s) | Per stage (s) |", "|---:|---:|---:|---:|"]
    lines += [
        f"| {r['qubits']} | {r['stages']} | {r['fit_s']:.2f} | {r['per_stage_s']:.2f} |"
        for r in fit_rows
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the benchmarks, print Markdown and optionally write JSON."""
    parser = argparse.ArgumentParser(description="Benchmark Qascade's engine and fitting.")
    parser.add_argument("--quick", action="store_true", help="4 and 6 qubits only, 3 repeats")
    parser.add_argument("--repeats", type=int, help="timed repeats per measurement (default 5)")
    parser.add_argument("--output", type=Path, help="also write the results to this JSON file")
    args = parser.parse_args(argv)
    repeats = args.repeats if args.repeats is not None else (3 if args.quick else 5)
    if repeats < 1:
        parser.error("--repeats must be at least 1")

    engine_qubits = QUICK_QUBITS if args.quick else ENGINE_QUBITS
    with threadpool_limits(limits=1):
        engine_rows = [row for q in engine_qubits for row in bench_engine(q, repeats)]
        fit_rows = [bench_fit(q, repeats) for q in FIT_QUBITS]

    print(markdown_tables(engine_rows, fit_rows))
    if args.output is not None:
        report = {"environment": environment(), "engine": engine_rows, "fit": fit_rows}
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
