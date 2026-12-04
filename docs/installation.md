# Installation

Qascade needs Python 3.11 or newer. Its required dependencies are NumPy, SciPy, scikit-learn,
joblib and Qiskit.

```bash
pip install --pre qascade
```

`--pre` is needed while the only release is a release candidate (`0.1.0rc1`); from 0.1.0 on,
`pip install qascade` is enough.

## Optional extras

| Extra | Command | Adds |
|-------|---------|------|
| `aer` | `pip install "qascade[aer]"` | Qiskit Aer simulators, usable as an `estimator`. |
| `ibm` | `pip install "qascade[ibm]"` | IBM Quantum Runtime primitives and fake backends. |
| `rust` | `pip install "qascade[rust]"` | `qascade-rust`, a compiled statevector engine: several times faster on one core and spread over all cores. |

Aer and IBM Runtime are never imported by Qascade itself; they are only needed if you pass
their primitives as `estimator`.

### The Rust engine

`qascade` itself is pure Python and never needs a compiler. The `rust` extra installs the
separate package `qascade-rust`, built from the `rust/` directory of this repository, which
does the statevector simulation in Rust. It ships as one stable-ABI wheel per platform for
Python 3.11 and later. Once it is installed, `StatevectorEngine` uses it automatically
(`backend="auto"`) and gives the same results as the NumPy engine to about 1e-12. See
[Engines and Qiskit backends](user-guide.md#engines-and-qiskit-backends) for the `backend`
and `num_threads` options and the environment variable `QASCADE_STATEVECTOR_BACKEND`.

To build it from source you need a Rust toolchain and [maturin](https://www.maturin.rs):

```bash
pip install maturin
cd rust
maturin develop --release
```

## From source

```bash
git clone https://github.com/Suman-Poola/Qascade
cd Qascade
pip install -e ".[dev]"
```

The `dev` extra installs the test, documentation and linting tools. To build this
documentation locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Checking the install

```python
import qascade

print(qascade.__version__)
```
