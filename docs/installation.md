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

Aer and IBM Runtime are never imported by Qascade itself; they are only needed if you pass
their primitives as `estimator`.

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
