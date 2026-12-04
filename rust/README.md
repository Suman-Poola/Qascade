# qascade-rust

A Rust statevector engine for [Qascade](https://github.com/Suman-Poola/Qascade), which boosts
small quantum circuits with a scikit-learn API. `qascade-rust` is optional: Qascade works without
it, using its NumPy engine. When this package is installed, `StatevectorEngine` uses it
automatically and gives the same results (to about 1e-12) several times faster, using all cores.

## What it does

Qascade analyses the circuit and fuses its fixed gates in Python. This package then does the
statevector work for a batch of parameter rows: the forward pass, the observables, adjoint
gradients per sample, and the loss-weighted gradient that the learners use. Rows are independent,
so they run in parallel with [Rayon](https://github.com/rayon-rs/rayon); sums over rows are taken
in a fixed order, so results do not depend on the number of threads.

It exposes one class, `qascade_rust.Program`, built from flat arrays, plus `INTERFACE_VERSION`
(the array layout shared with Qascade, checked on import) and `__version__`. It is not meant to be
used directly.

## Install

```bash
pip install qascade[rust]      # or: pip install qascade qascade-rust
```

Wheels are stable-ABI (abi3) wheels: one per platform covers Python 3.11 and later. Then

```python
from qascade.execution import StatevectorEngine

StatevectorEngine()  # backend="auto": Rust when installed
StatevectorEngine(backend="rust")  # error if it is not installed
StatevectorEngine(backend="numpy")  # the reference engine
StatevectorEngine(num_threads=4)  # threads used by Rust (default: all cores)
```

The environment variable `QASCADE_STATEVECTOR_BACKEND` (`auto`, `numpy` or `rust`) replaces
`"auto"`.

## Build from source

You need a Rust toolchain (stable, 1.85 or later; on Windows the MSVC toolchain with the Visual
Studio Build Tools) and [maturin](https://www.maturin.rs):

```bash
pip install maturin
cd rust
maturin develop --release     # builds and installs into the active environment
cargo test                    # unit tests of the engine
```

## License

Apache-2.0, as Qascade.
