"""The Rust backend of StatevectorEngine agrees with the NumPy reference engine.

Skipped unless the optional extension ``qascade-rust`` is installed.
"""

from __future__ import annotations

import pickle
import zlib

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import SparsePauliOp, random_unitary

from qascade import QNNBoostRegressor, QNNRegressor
from qascade.circuits import (
    angle_feature_map,
    build_qcnn,
    hardware_efficient_ansatz,
    iqp_feature_map,
    zz_feature_map,
)
from qascade.execution import StatevectorEngine, _rust, _statevector
from tests.test_execution_statevector import (
    monomial_circuit,
    random_circuit,
    random_observable,
    z_label,
)

qascade_rust = pytest.importorskip("qascade_rust")

NUMPY = StatevectorEngine(backend="numpy")
RUST = StatevectorEngine(backend="rust")


def close(actual, expected, tol=1e-12):
    """Agreement to ``tol`` relative to the largest magnitude (at least 1)."""
    expected = np.asarray(expected)
    scale = max(1.0, float(np.abs(expected).max(initial=0.0)))
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol * scale)


# ------------------------------------------------------------------------------ circuits
def _qcnn(n, **kwargs):
    qc, features, weights, obs = build_qcnn(n, **kwargs)
    return qc, [obs], [*features, *weights], len(features)


def _reuploaded_hea(n):
    """Hardware-efficient ansatz with data re-uploading: features, ansatz, features, ansatz."""
    features = angle_feature_map(n, n)
    qc = QuantumCircuit(n)
    qc.compose(features, inplace=True)
    qc.compose(hardware_efficient_ansatz(n, depth=2, parameter_prefix="u"), inplace=True)
    qc.compose(features, inplace=True)
    qc.compose(hardware_efficient_ansatz(n, depth=1, parameter_prefix="v"), inplace=True)
    obs = [SparsePauliOp(z_label(n, q)) for q in range(min(n, 3))]
    return (
        qc,
        obs,
        [*features.parameters, *sorted(set(qc.parameters) - set(features.parameters), key=str)],
        n,
    )


def _zz_qcnn(n):
    qc = QuantumCircuit(n)
    qc.compose(zz_feature_map(n, n, reps=2), inplace=True)
    ansatz = hardware_efficient_ansatz(n, depth=1)
    qc.compose(ansatz, inplace=True)
    obs = [SparsePauliOp(z_label(n, 0)), SparsePauliOp(z_label(n, n - 1))]
    feats = [p for p in qc.parameters if p.name.startswith("x")]
    return qc, obs, [*feats, *[p for p in qc.parameters if p not in feats]], n


def _iqp(n):
    qc = QuantumCircuit(n)
    qc.compose(iqp_feature_map(n, n), inplace=True)
    qc.compose(hardware_efficient_ansatz(n, depth=1), inplace=True)
    feats = [p for p in qc.parameters if p.name.startswith("x")]
    return (
        qc,
        [SparsePauliOp(z_label(n, 1))],
        [*feats, *[p for p in qc.parameters if p not in feats]],
        n,
    )


def _random(n, seed, observables=1):
    rng = np.random.default_rng(seed)
    qc = random_circuit(n, 14, rng, num_parameters=4)
    obs = [random_observable(n, rng) for _ in range(observables)]
    return qc, obs, list(qc.parameters), 0


def _every_fixed_gate(n):
    """Dense 3-qubit unitaries, composite instructions and every fixed gate kind."""
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    qc.rx(w[0], 0)
    for gate in ("s", "sdg", "t", "x", "h"):
        getattr(qc, gate)(1)
    qc.cz(0, 2)
    qc.ry(w[1], 1)
    qc.cx(0, 1)
    qc.swap(1, 2)
    qc.ccx(0, 1, 2)
    qc.rzz(w[2], 0, 2)
    qc.append(UnitaryGate(random_unitary(8, seed=1)), [2, 0, 1])
    qc.rxx(w[0], 1, 2)
    qc.ryy(w[1], 0, 1)
    qc.rzx(w[2], 2, 0)
    qc.p(w[0], 2)
    sub = QuantumCircuit(2)
    sub.h(0)
    sub.cx(0, 1)
    qc.append(sub.to_instruction(), [2, 0])
    qc.global_phase = 0.7
    qc.rz(0.3, 0)  # bound angle: a diagonal fixed gate
    return (
        qc,
        [SparsePauliOp(["XZI" + "I" * (n - 3), "IYY" + "I" * (n - 3)], [0.5, -1.2])],
        list(qc.parameters),
        0,
    )


def _monomial(n, seed):
    rng = np.random.default_rng(seed)
    qc = monomial_circuit(n, 18, rng)
    return qc, [random_observable(n, rng)], list(qc.parameters), 0


CASES = {
    **{f"qcnn{n}": (_qcnn, n) for n in range(2, 11)},
    "qcnn6-two-axes-unshared": (lambda n: _qcnn(n, axes=("ry", "rx"), share_weights=False), 6),
    "hea-reuploading3": (_reuploaded_hea, 3),
    "hea-reuploading5": (_reuploaded_hea, 5),
    "hea-reuploading8": (_reuploaded_hea, 8),
    "zz4": (_zz_qcnn, 4),
    "zz7": (_zz_qcnn, 7),
    "iqp5": (_iqp, 5),
    "iqp8": (_iqp, 8),
    "random3": (lambda n: _random(n, 1), 3),
    "random5-multi": (lambda n: _random(n, 2, observables=3), 5),
    "random7-tensor": (lambda n: _random(n, 3), 7),
    "random8-multi-tensor": (lambda n: _random(n, 4, observables=2), 8),
    "every-fixed-gate4": (_every_fixed_gate, 4),
    "every-fixed-gate7": (_every_fixed_gate, 7),
    "monomial7": (lambda n: _monomial(n, 5), 7),
    "monomial9": (lambda n: _monomial(n, 6), 9),
}


def _build(name):
    factory, n = CASES[name]
    qc, observables, parameters, n_data = factory(n)
    return qc, observables, parameters, n_data


def _values(rng, parameters, n_data, n_rows, mode):
    """Per-row values, or per-row data columns with one shared weight vector ('shared')."""
    values = rng.uniform(-3, 3, size=(n_rows, len(parameters)))
    if mode == "shared" and n_data:
        values[:, n_data:] = values[0, n_data:]
    elif mode == "shared":
        values[:, len(parameters) // 2 :] = values[0, len(parameters) // 2 :]
    return values


def _compile_both(qc, observables, parameters, single):
    obs = observables[0] if single else observables
    return NUMPY.compile(qc, obs, parameters), RUST.compile(qc, obs, parameters)


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("mode", ["rows", "shared"])
def test_values_gradients_and_weighted_gradients_agree(name, mode, monkeypatch):
    qc, observables, parameters, n_data = _build(name)
    rng = np.random.default_rng(zlib.crc32((name + mode).encode()) % 10_000)
    for single in (True, False):
        if not single and len(observables) == 1 and name.startswith("random"):
            continue
        reference, rust = _compile_both(qc, observables, parameters, single)
        assert (reference.backend, rust.backend) == ("numpy", "rust")
        n_rows = 7
        values = _values(rng, parameters, n_data, n_rows, mode)
        wrt = [j for j in range(len(parameters)) if j % 3 != 1] or [0]
        close(rust.expectation(values), reference.expectation(values))
        v_r, g_r = rust.value_and_gradient(values, wrt)
        v_n, g_n = reference.value_and_gradient(values, wrt)
        close(v_r, v_n)
        close(g_r, g_n)
        weights = rng.normal(size=v_n.shape)
        for factor in (1e18, 0.0):  # per-row weighted gradient, then collapse where it applies
            monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", factor)
            out_r, gw_r = rust.value_and_weighted_gradient(values, wrt, lambda v, w=weights: w)
            out_n, gw_n = reference.value_and_weighted_gradient(values, wrt, lambda v, w=weights: w)
            close(out_r, out_n)
            close(gw_r, gw_n)
        # Several calls, then identical resource accounting.
        assert rust.usage == reference.usage
        assert rust.execution_cost(5, gradient=True, wrt=wrt) == reference.execution_cost(
            5, gradient=True, wrt=wrt
        )


@pytest.mark.parametrize("n_qubits", [3, 6, 7])
@pytest.mark.parametrize("multi", [False, True])
def test_collapse_path_is_used_and_agrees(n_qubits, multi, monkeypatch):
    qc, features, weights_p, obs = build_qcnn(n_qubits)
    params = [*features, *weights_p]
    observables = [obs, SparsePauliOp(z_label(n_qubits, 0))] if multi else obs
    reference, rust = NUMPY.compile(qc, observables, params), RUST.compile(qc, observables, params)
    rng = np.random.default_rng(n_qubits)
    n_rows = 3 * 2**n_qubits
    values = rng.uniform(-3, 3, size=(n_rows, len(params)))
    values[:, len(features) :] = rng.normal(size=len(weights_p))
    wrt = list(range(len(features), len(params)))
    position, needed = rust._needed(tuple(wrt))
    constant = _statevector._constant_columns(values)
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    assert rust._can_collapse(values, position, needed, constant)
    weights = rng.normal(size=(n_rows, 2) if multi else n_rows)
    weights[rng.random(n_rows) < 0.2] = 0.0
    out_r, g_r = rust.value_and_weighted_gradient(values, wrt, lambda v: weights)
    out_n, g_n = reference.value_and_weighted_gradient(values, wrt, lambda v: weights)
    close(out_r, out_n)
    close(g_r, g_n)
    # The Jacobian route gives the same weighted gradient.
    _, jac = rust.value_and_gradient(values, wrt)
    close(g_r, np.einsum("nk,nkg->g", weights, jac) if multi else weights @ jac, tol=1e-10)


def test_max_batch_size_is_irrelevant_to_rust():
    qc, observables, parameters, n_data = _build("qcnn5")
    values = _values(np.random.default_rng(0), parameters, n_data, 20, "rows")
    a = StatevectorEngine(backend="rust", max_batch_size=3).compile(qc, observables[0], parameters)
    b = StatevectorEngine(backend="rust").compile(qc, observables[0], parameters)
    np.testing.assert_array_equal(a.expectation(values), b.expectation(values))


def test_no_trainable_rotation_and_empty_wrt():
    qc, observables, parameters, n_data = _build("qcnn4")
    values = _values(np.random.default_rng(1), parameters, n_data, 5, "rows")
    reference, rust = _compile_both(qc, observables, parameters, True)
    _, g = rust.value_and_gradient(values, [])
    assert g.shape == (5, 0)
    _, gw = rust.value_and_weighted_gradient(values, [], lambda v: np.ones_like(v))
    assert gw.shape == (0,)
    # Differentiating only a data column (shared by many gates) accumulates correctly.
    close(rust.value_and_gradient(values, [0])[1], reference.value_and_gradient(values, [0])[1])


# ------------------------------------------------------------------------------ threads
@pytest.mark.parametrize("name", ["qcnn4", "qcnn8", "hea-reuploading5", "random5-multi"])
def test_results_are_bit_identical_for_any_thread_count(name, monkeypatch):
    qc, observables, parameters, n_data = _build(name)
    rng = np.random.default_rng(11)
    values = _values(rng, parameters, n_data, 37, "rows")
    wrt = list(range(len(parameters)))
    obs = observables if len(observables) > 1 else observables[0]
    weights = rng.normal(size=(37, len(observables)) if len(observables) > 1 else 37)
    runs = []
    for threads in (1, 2, 4):
        compiled = StatevectorEngine(backend="rust", num_threads=threads).compile(
            qc, obs, parameters
        )
        assert compiled._program.num_threads == threads
        monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 1e18)
        runs.append(
            (
                compiled.expectation(values),
                *compiled.value_and_gradient(values, wrt),
                *compiled.value_and_weighted_gradient(values, wrt, lambda v: weights),
            )
        )
    for other in runs[1:]:
        for a, b in zip(runs[0], other, strict=True):
            np.testing.assert_array_equal(a, b)


def test_collapse_is_bit_identical_for_any_thread_count(monkeypatch):
    qc, features, weights_p, obs = build_qcnn(4)
    params = [*features, *weights_p]
    rng = np.random.default_rng(3)
    values = rng.uniform(-3, 3, size=(100, len(params)))
    values[:, len(features) :] = rng.normal(size=len(weights_p))
    wrt = list(range(len(features), len(params)))
    weights = rng.normal(size=100)
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    results = [
        StatevectorEngine(backend="rust", num_threads=t)
        .compile(qc, obs, params)
        .value_and_weighted_gradient(values, wrt, lambda v: weights)[1]
        for t in (1, 3)
    ]
    np.testing.assert_array_equal(results[0], results[1])


def test_default_thread_count_matches_explicit():
    qc, observables, parameters, n_data = _build("qcnn6")
    values = _values(np.random.default_rng(2), parameters, n_data, 21, "rows")
    default = RUST.compile(qc, observables[0], parameters)
    explicit = StatevectorEngine(backend="rust", num_threads=2).compile(
        qc, observables[0], parameters
    )
    assert default._program.num_threads is None
    np.testing.assert_array_equal(default.expectation(values), explicit.expectation(values))


# ------------------------------------------------------------------------------ learners
def test_learner_and_booster_fits_agree_on_both_backends():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(60, 3))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    predictions = []
    for backend in ("numpy", "rust"):
        engine = StatevectorEngine(backend=backend)
        learner = QNNRegressor(n_qubits=3, max_iter=8, random_state=0, estimator=engine).fit(X, y)
        booster = QNNBoostRegressor(
            weak_learner=QNNRegressor(n_qubits=3, max_iter=5, random_state=0, estimator=engine),
            n_estimators=3,
            random_state=0,
        ).fit(X, y)
        predictions.append((learner.predict(X), booster.predict(X), learner.usage_))
    np.testing.assert_allclose(predictions[0][0], predictions[1][0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(predictions[0][1], predictions[1][1], rtol=0, atol=1e-10)
    assert predictions[0][2] == predictions[1][2]


# ------------------------------------------------------------------------------ selection
@pytest.fixture
def fresh_import(monkeypatch):
    monkeypatch.delenv(_rust.ENV_VAR, raising=False)
    original = _rust._import
    original.cache_clear()
    yield
    original.cache_clear()


def test_auto_uses_rust_when_available(fresh_import):
    engine = StatevectorEngine()
    assert engine.backend == "auto"
    assert engine.resolved_backend == "rust"
    assert "using='rust'" in repr(engine)
    qc, observables, parameters, _ = _build("qcnn3")
    assert engine.compile(qc, observables[0], parameters).backend == "rust"


def test_explicit_numpy_and_rust(fresh_import):
    qc, observables, parameters, _ = _build("qcnn3")
    assert StatevectorEngine(backend="numpy").compile(qc, observables[0], parameters).backend == (
        "numpy"
    )
    assert StatevectorEngine(backend="rust", num_threads=2).compile(
        qc, observables[0], parameters
    ).backend == ("rust")
    assert repr(StatevectorEngine(backend="rust", num_threads=2)).endswith(
        "backend='rust', num_threads=2)"
    )


def test_environment_variable_replaces_auto_only(fresh_import, monkeypatch):
    monkeypatch.setenv(_rust.ENV_VAR, "numpy")
    assert StatevectorEngine().resolved_backend == "numpy"
    assert StatevectorEngine(backend="auto").resolved_backend == "numpy"
    assert StatevectorEngine(backend="rust").resolved_backend == "rust"  # explicit wins
    qc, observables, parameters, _ = _build("qcnn3")
    assert StatevectorEngine().compile(qc, observables[0], parameters).backend == "numpy"
    monkeypatch.setenv(_rust.ENV_VAR, "RUST")
    assert StatevectorEngine().resolved_backend == "rust"
    monkeypatch.setenv(_rust.ENV_VAR, "")
    assert StatevectorEngine().resolved_backend == "rust"
    monkeypatch.setenv(_rust.ENV_VAR, "fortran")
    with pytest.raises(ValueError, match=_rust.ENV_VAR):
        StatevectorEngine().resolved_backend  # noqa: B018


def test_invalid_settings():
    with pytest.raises(ValueError, match="backend"):
        StatevectorEngine(backend="cuda")
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="num_threads"):
            StatevectorEngine(num_threads=bad)


def test_missing_extension(fresh_import, monkeypatch):
    monkeypatch.setattr(_rust, "_import", lambda: (None, "the package qascade-rust is missing"))
    assert StatevectorEngine().resolved_backend == "numpy"
    assert StatevectorEngine(backend="numpy").resolved_backend == "numpy"
    with pytest.raises(ImportError, match=r"pip install qascade\[rust\]"):
        StatevectorEngine(backend="rust")
    monkeypatch.setenv(_rust.ENV_VAR, "rust")
    with pytest.raises(ImportError, match=r"pip install qascade\[rust\]"):
        StatevectorEngine().resolved_backend  # noqa: B018


def test_interface_version_mismatch(fresh_import, monkeypatch):
    monkeypatch.setattr(_rust, "INTERFACE_VERSION", qascade_rust.INTERFACE_VERSION + 1)
    assert StatevectorEngine().resolved_backend == "numpy"
    with pytest.raises(ImportError, match="interface version"):
        StatevectorEngine(backend="rust")


def test_rust_module_surface():
    assert qascade_rust.INTERFACE_VERSION == _rust.INTERFACE_VERSION == 1
    assert isinstance(qascade_rust.__version__, str)
    assert qascade_rust.default_num_threads() >= 1


# ------------------------------------------------------------------------------ pickling
def test_engine_pickle_round_trip_keeps_backend_settings(fresh_import):
    engine = StatevectorEngine(max_qubits=12, backend="rust", num_threads=3)
    clone = pickle.loads(pickle.dumps(engine))
    assert (clone.backend, clone.num_threads, clone.max_qubits) == ("rust", 3, 12)
    assert clone.resolved_backend == "rust"
    auto = pickle.loads(pickle.dumps(StatevectorEngine()))
    assert auto.backend == "auto"


def test_compiled_circuit_pickle_rebuilds_the_program(fresh_import, monkeypatch):
    qc, observables, parameters, n_data = _build("qcnn4")
    compiled = StatevectorEngine(backend="rust", num_threads=2).compile(
        qc, observables[0], parameters
    )
    values = _values(np.random.default_rng(4), parameters, n_data, 6, "rows")
    expected = compiled.expectation(values)
    clone = pickle.loads(pickle.dumps(compiled))
    assert clone.backend == "rust"
    assert clone._program is not compiled._program
    np.testing.assert_array_equal(clone.expectation(values), expected)
    blob = pickle.dumps(compiled)
    monkeypatch.setattr(_rust, "_import", lambda: (None, "gone"))
    fallback = pickle.loads(blob)  # the extension is missing where it is loaded: NumPy
    assert fallback.backend == "numpy"
    close(fallback.expectation(values), expected)


def test_learner_pickle_with_rust_engine(fresh_import):
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, size=(30, 3))
    y = X[:, 0] - X[:, 1]
    # The default learner uses the built-in engine, which is "auto": Rust here.
    model = QNNRegressor(n_qubits=3, max_iter=3, random_state=0).fit(X, y)
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(clone.predict(X), model.predict(X))
    # A custom engine is never stored (existing behaviour); attach() restores it.
    custom = QNNRegressor(
        n_qubits=3, max_iter=3, random_state=0, estimator=StatevectorEngine(backend="rust")
    ).fit(X, y)
    restored = pickle.loads(pickle.dumps(custom)).attach(
        estimator=StatevectorEngine(backend="rust")
    )
    np.testing.assert_allclose(restored.predict(X), custom.predict(X), rtol=0, atol=1e-12)
