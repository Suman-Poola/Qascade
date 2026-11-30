"""Tests for qascade.execution: resource accounting, circuit analysis and engine resolution."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import RXGate
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Pauli, SparsePauliOp

from qascade.exceptions import NotSupportedError
from qascade.execution import (
    CompiledCircuit,
    ExpectationEngine,
    PrimitiveEngine,
    ResourceUsage,
    StatevectorEngine,
    resolve_engine,
)
from qascade.execution._analysis import (
    _affine_angle,
    analyze_circuit,
    check_observable,
    resolve_parameters,
)
from qascade.execution._base import _positive_int

# --------------------------------------------------------------------------- ResourceUsage


def test_resource_usage_arithmetic():
    a = ResourceUsage(1, 2, 3)
    b = ResourceUsage(10, 20, 30)
    assert a + b == ResourceUsage(11, 22, 33)
    assert a == ResourceUsage(1, 2, 3)  # __add__ does not mutate
    c = a.copy()
    c += b
    assert c == ResourceUsage(11, 22, 33)
    assert a == ResourceUsage(1, 2, 3)  # the copy is independent
    assert sum([a, b]) == ResourceUsage(11, 22, 33)  # __radd__ with 0
    assert sum([a, b], ResourceUsage()) == ResourceUsage(11, 22, 33)
    assert a.as_dict() == {
        "expectation_evaluations": 1,
        "gradient_evaluations": 2,
        "circuit_executions": 3,
    }
    assert ResourceUsage() == ResourceUsage(0, 0, 0)


def test_resource_usage_rejects_other_types():
    a = ResourceUsage(1, 1, 1)
    with pytest.raises(TypeError):
        _ = a + 1
    with pytest.raises(TypeError):
        _ = 1 + a
    with pytest.raises(TypeError):
        _ = True + a
    with pytest.raises(TypeError):
        a += 1


# --------------------------------------------------------------------------- parameters


def _two_param_circuit():
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(1)
    qc.rx(b, 0)
    qc.ry(a, 0)
    return qc, a, b


def test_resolve_parameters_default_and_explicit():
    qc, a, b = _two_param_circuit()
    assert resolve_parameters(qc, None) == (a, b)  # Qiskit's sorted order
    assert resolve_parameters(qc, [b, a]) == (b, a)
    extra = Parameter("unused")
    assert resolve_parameters(qc, (a, extra, b)) == (a, extra, b)


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda a, b: [a], ValueError, "missing circuit parameters"),
        (lambda a, b: [a, b, a], ValueError, "repeated names"),
        (lambda a, b: [a, b, Parameter("a")], ValueError, "repeated names"),
        (lambda a, b: [a, "b"], TypeError, "Parameter objects"),
        (lambda a, b: a, TypeError, "sequence"),
        (lambda a, b: "ab", TypeError, "sequence"),
    ],
)
def test_resolve_parameters_errors(make, error, match):
    qc, a, b = _two_param_circuit()
    with pytest.raises(error, match=match):
        resolve_parameters(qc, make(a, b))


# --------------------------------------------------------------------------- affine angles


def test_affine_extraction():
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(2)
    qc.rx(2 * p + 0.3, 0)
    qc.ry(-p, 1)
    qc.rz(p / 4 - 1, 0)
    qc.rzz(q, 0, 1)
    qc.p(0.5 * q, 1)
    analysis = analyze_circuit(qc, [q, p])
    got = [(r.name, r.parameter_index, r.coefficient, r.offset) for r in analysis.rotations]
    expected = [
        ("rx", 1, 2.0, 0.3),
        ("ry", 1, -1.0, 0.0),
        ("rz", 1, 0.25, -1.0),
        ("rzz", 0, 1.0, 0.0),
        ("p", 0, 0.5, 0.0),
    ]
    assert len(got) == len(expected)
    for (n1, i1, a1, b1), (n2, i2, a2, b2) in zip(got, expected, strict=True):
        assert (n1, i1) == (n2, i2)
        assert a1 == pytest.approx(a2, abs=1e-14)
        assert b1 == pytest.approx(b2, abs=1e-14)
    np.testing.assert_array_equal(analysis.shift_counts, [2, 3])
    assert analysis.gradient_blocker is None
    assert [i.kind for i in analysis.instructions] == ["rotation"] * 5
    assert analysis.rotations[3].paulis == ("Z", "Z")


@pytest.mark.parametrize(
    ("angle", "match"),
    [
        (lambda p, q: p * q, "exactly one"),
        (lambda p, q: p + q, "exactly one"),
        (lambda p, q: p**2, "not an affine"),
        (lambda p, q: p.sin(), "not an affine"),
        (lambda p, q: p.exp() * 0.5, "not an affine"),
    ],
)
def test_non_affine_angles_are_unsupported(angle, match):
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rx(angle(p, q), 0)
    analysis = analyze_circuit(qc)
    info = analysis.instructions[1]
    assert info.kind == "unsupported"
    assert info.has_parameters
    assert match in info.reason
    assert "'rx'" in info.reason
    assert analysis.gradient_blocker is info
    assert analysis.rotations == ()


def test_affine_check_rejects_inconsistent_expression():
    # An object that claims a constant derivative but is not affine (defensive check).
    p = Parameter("p")

    class Fake:
        parameters = frozenset({p})

        def gradient(self, _):
            return 1.0

        def bind(self, mapping):
            value = next(iter(mapping.values()))
            return 0.0 if value == 0.0 else 5.0

    result = _affine_angle(Fake())
    assert isinstance(result, str)
    assert "not an affine" in result


def test_affine_check_rejects_complex_and_failing_expressions():
    p = Parameter("p")

    class Complex:
        parameters = frozenset({p})

        def gradient(self, _):
            return 1j

        def bind(self, mapping):
            return 0.0

    class Failing(Complex):
        def gradient(self, _):
            raise ZeroDivisionError

    class NonNumeric(Complex):
        def gradient(self, _):
            return "x"

    class Infinite(Complex):
        def gradient(self, _):
            return float("inf")

    for fake in (Complex(), Failing(), NonNumeric(), Infinite()):
        result = _affine_angle(fake)
        assert isinstance(result, str)


def test_zero_coefficient_rotation_is_fixed():
    p = Parameter("p")
    qc = QuantumCircuit(1)
    qc.rx(0 * p + 0.7, 0)
    analysis = analyze_circuit(qc)
    info = analysis.instructions[0]
    assert info.kind == "fixed"
    assert not info.has_parameters
    assert isinstance(info.operation, RXGate)
    assert float(info.operation.params[0]) == pytest.approx(0.7)
    assert analysis.rotations == ()
    assert analysis.gradient_blocker is None
    np.testing.assert_array_equal(analysis.shift_counts, [0])


def test_instruction_kinds():
    p = Parameter("p")
    sub = QuantumCircuit(2)
    sub.cx(0, 1)
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.barrier()
    qc.delay(10, 0)
    qc.rx(0.3, 0)  # bound rotation: fixed
    qc.append(sub.to_instruction(), [0, 1])
    qc.crx(p, 0, 1)
    qc.measure(0, 0)
    qc.reset(1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    infos = analyze_circuit(qc).instructions
    kinds = [(i.name, i.kind, i.has_parameters) for i in infos]
    sub_name = sub.to_instruction().name  # auto-generated, e.g. "circuit-123"
    assert kinds[4] == (infos[4].operation.name, "fixed", False)
    assert infos[4].operation.name.startswith(sub_name.split("-")[0])
    assert kinds[:4] + kinds[5:] == [
        ("h", "fixed", False),
        ("barrier", "no_op", False),
        ("delay", "no_op", False),
        ("rx", "fixed", False),
        ("crx", "unsupported", True),
        ("measure", "non_unitary", False),
        ("reset", "non_unitary", False),
        ("if_else", "non_unitary", False),
    ]
    blocker = analyze_circuit(qc).gradient_blocker
    assert blocker is not None
    assert blocker.name == "crx"
    assert "crx" in blocker.reason
    assert "qubits [0, 1]" in blocker.reason


def test_parameterised_control_flow_blocks_gradients():
    p = Parameter("p")
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rx(p, 0)
    analysis = analyze_circuit(qc)
    blocker = analysis.gradient_blocker
    assert blocker is not None
    assert blocker.kind == "non_unitary"
    assert "control-flow" in blocker.reason


def test_parameterised_delay_and_generic_gates_are_unsupported():
    p = Parameter("p")
    qc = QuantumCircuit(1)
    qc.u(p, 0.1, 0.2, 0)
    qc.rv(p, 0, 0, 0)
    analysis = analyze_circuit(qc)
    assert [i.kind for i in analysis.instructions] == ["unsupported", "unsupported"]
    assert "not one of the supported Pauli rotations" in analysis.instructions[0].reason


def test_analyze_circuit_type_errors():
    with pytest.raises(TypeError, match="QuantumCircuit"):
        analyze_circuit("not a circuit")


# --------------------------------------------------------------------------- observables


def test_check_observable_conversions_and_simplification():
    obs = check_observable(SparsePauliOp(["XZ", "XZ", "IY"], [0.5, 0.25, 1.0]), 2)
    assert isinstance(obs, SparsePauliOp)
    assert obs.coeffs.dtype.kind in "fc"
    np.testing.assert_allclose(obs.to_matrix(), SparsePauliOp(["XZ", "IY"], [0.75, 1]).to_matrix())
    assert check_observable("ZX", 2) == SparsePauliOp("ZX")
    assert check_observable(Pauli("-Y"), 1) == SparsePauliOp("Y", -1.0)
    # i*X*Y-type terms that combine to a Hermitian operator are accepted.
    herm = SparsePauliOp(["XY", "YX"], [1j, -1j]) + SparsePauliOp(["XY", "YX"], [-1j, 1j])
    check_observable(herm + SparsePauliOp("ZZ"), 2)


def test_check_observable_errors():
    with pytest.raises(TypeError, match="SparsePauliOp"):
        check_observable(np.eye(2), 1)
    with pytest.raises(ValueError, match="acts on 2 qubits"):
        check_observable(SparsePauliOp("ZZ"), 3)
    with pytest.raises(ValueError, match="not Hermitian"):
        check_observable(SparsePauliOp(["XY", "YX"], [1j, -1j]), 2)
    a = Parameter("a")
    with pytest.raises(TypeError, match="symbolic"):
        check_observable(SparsePauliOp(["Z"], np.array([a], dtype=object)), 1)


# --------------------------------------------------------------------------- base class


class _Dummy(CompiledCircuit):
    def __init__(self, parameters, counts, gradient=True):
        super().__init__(parameters, np.asarray(counts))
        self._gradient = gradient

    @property
    def supports_gradient(self):
        return self._gradient

    def _expectation(self, values):
        return values.sum(axis=1)

    def _value_and_gradient(self, values, wrt):
        return values.sum(axis=1), np.ones((len(values), len(wrt)))


def test_compiled_circuit_validation():
    params = tuple(ParameterVector("v", 3))
    c = _Dummy(params, [1, 2, 0])
    assert c.num_parameters == 3
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        c.expectation(np.zeros(3))
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        c.expectation(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="NaN"):
        c.expectation([[0.0, np.nan, 0.0]])
    with pytest.raises(ValueError, match="real numeric"):
        c.expectation([["a", "b", "c"]])
    with pytest.raises(ValueError, match="out of range"):
        c.value_and_gradient(np.zeros((1, 3)), [3])
    with pytest.raises(ValueError, match="out of range"):
        c.value_and_gradient(np.zeros((1, 3)), [-1])
    with pytest.raises(ValueError, match="repeated"):
        c.value_and_gradient(np.zeros((1, 3)), [0, 0])
    with pytest.raises(TypeError, match="integer"):
        c.value_and_gradient(np.zeros((1, 3)), [0.5])
    with pytest.raises(TypeError, match="booleans"):
        c.value_and_gradient(np.zeros((1, 3)), [True])
    with pytest.raises(TypeError, match="sequence"):
        c.value_and_gradient(np.zeros((1, 3)), "01")
    with pytest.raises(TypeError, match="sequence"):
        c.value_and_gradient(np.zeros((1, 3)), 1)
    with pytest.raises(ValueError, match="one entry per parameter"):
        _Dummy(params, [1, 2])
    assert c.usage == ResourceUsage()


def test_compiled_circuit_accounting_and_wrt_types():
    params = tuple(ParameterVector("v", 3))
    c = _Dummy(params, [1, 2, 0])
    c.expectation(np.zeros((4, 3)))
    assert c.usage == ResourceUsage(4, 0, 4)
    v, g = c.value_and_gradient(np.zeros((5, 3)), np.array([1, 0]))
    assert g.shape == (5, 2)
    # 5 samples * (1 + 2 * (2 + 1)) shifted occurrences
    assert c.usage == ResourceUsage(9, 5, 4 + 35)
    c.value_and_gradient(np.zeros((2, 3)), range(3))
    assert c.usage.circuit_executions == 39 + 2 * (1 + 2 * 3)
    c.value_and_gradient(np.zeros((2, 3)), [])
    assert c.usage.circuit_executions == 39 + 14 + 2
    # Empty batches cost nothing.
    before = c.usage.copy()
    assert c.expectation(np.zeros((0, 3))).shape == (0,)
    v, g = c.value_and_gradient(np.zeros((0, 3)), [2])
    assert v.shape == (0,)
    assert g.shape == (0, 1)
    assert c.usage == before


def test_compiled_circuit_gradient_unsupported_default_message():
    c = _Dummy(tuple(ParameterVector("v", 1)), [1], gradient=False)
    with pytest.raises(NotSupportedError, match="spsa"):
        c.value_and_gradient(np.zeros((1, 1)), [0])
    assert c.usage == ResourceUsage()


def test_positive_int():
    assert _positive_int(np.int64(3), "x") == 3
    with pytest.raises(TypeError):
        _positive_int(True, "x")
    with pytest.raises(TypeError):
        _positive_int(2.5, "x")
    with pytest.raises(ValueError, match="positive"):
        _positive_int(0, "x")


# --------------------------------------------------------------------------- resolve_engine


def test_resolve_engine():
    engine = resolve_engine(None)
    assert isinstance(engine, StatevectorEngine)
    assert engine.exact
    estimator = StatevectorEstimator()
    pm = object.__new__(type("PM", (), {"run": lambda self, c: c}))
    primitive = resolve_engine(estimator, pass_manager=pm, precision=0.01)
    assert isinstance(primitive, PrimitiveEngine)
    assert primitive.estimator is estimator
    assert primitive.pass_manager is pm
    assert primitive.precision == 0.01
    assert resolve_engine(engine) is engine
    assert resolve_engine(primitive) is primitive
    assert isinstance(engine, ExpectationEngine)


def test_resolve_engine_errors():
    with pytest.raises(TypeError, match="BaseEstimatorV2"):
        resolve_engine("statevector")
    with pytest.raises(ValueError, match="precision only apply"):
        resolve_engine(None, precision=0.1)
    with pytest.raises(ValueError, match="pass_manager and precision"):
        resolve_engine(StatevectorEngine(), pass_manager=object(), precision=0.1)
