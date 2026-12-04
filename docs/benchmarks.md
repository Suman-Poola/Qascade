# Benchmarks

Qascade ships a small benchmark script, `benchmarks/run.py`, that times the statevector engine
and the fitting of a boosted QNN regressor. It is the yardstick for performance changes: run it
before and after a change and compare the two.

## What is measured

**Engine.** On the default QCNN (an angle feature map followed by the QCNN ansatz, with the
readout observable), the script compiles the circuit with `StatevectorEngine` and times
`value_and_gradient` (with respect to the ansatz weights) and `expectation`. It does this for
4, 6, 8 and 10 qubits and for batches of 32 and 300 parameter sets. The feature angles differ
between rows and the weights are the same in every row, as in training and prediction.

**Fit.** It fits `QNNBoostRegressor` with three stages and `QNNRegressor` weak learners
(10 optimiser iterations) on 300 synthetic regression samples, for 4 and 6 qubits. It reports
the total fit time and the time per stage (total divided by the number of fitted stages).

Every timing is the minimum over repeats, which removes most of the effect of one-off slowdowns.
BLAS and OpenMP are limited to one thread (`threadpoolctl`) so that results do not depend on how
many cores the machine has free. The JSON output also records the date, platform, CPU count,
Python, NumPy, SciPy, scikit-learn, Qiskit and Qascade versions, and the git commit.

The benchmarks are there to show whether a change helps, so they focus on the hot paths that
training spends its time in. They are not accuracy tests.

## Running it

From the repository root, with Qascade installed (`pip install -e ".[dev]"`):

```bash
python benchmarks/run.py                        # full run (engine 4-10 qubits, fit 4 and 6)
python benchmarks/run.py --quick                # 4 and 6 qubits only, 3 repeats
python benchmarks/run.py --repeats 10 --output benchmarks.json
```

| Option | Meaning |
|---|---|
| `--quick` | Only 4 and 6 qubits, and 3 repeats unless `--repeats` is given. |
| `--repeats N` | Timed repeats per measurement (default 5). |
| `--output PATH` | Also write the results and environment as JSON. |
| `--backend NAME` | Engines to time: `numpy` (default), `rust` (one thread), `rust-all` (every core) or `all`, which prints each time and the speed-up over NumPy. Rust needs `qascade-rust`. |

A Markdown table of the results is always printed to standard output.

## Comparing two commits

Use the same script and the same Python environment for both runs, so that only the Qascade
code differs. A separate worktree keeps your checkout clean:

```bash
git worktree add ../qascade-before <before-commit>
git worktree add ../qascade-after <after-commit>
cd ../qascade-before && PYTHONPATH=src python /path/to/run.py --quick --output before.json
cd ../qascade-after  && PYTHONPATH=src python /path/to/run.py --quick --output after.json
```

Here `/path/to/run.py` is the copy of `benchmarks/run.py` from the commit you are measuring. If
the older commit does not have the script, copy it from the newer one. Setting `PYTHONPATH` makes
sure the code under test is the one in that worktree. Check that the `git_commit` and `qascade`
fields in the two JSON files are what you expect.

Run the two measurements back to back, with the same load on the machine, and close other heavy
programs first.

## Caveats

- **Single thread,** except the `rust-all` column, which uses every core. BLAS stays on one
  thread throughout, and `n_jobs` is not used.
- **Machine-dependent.** Absolute times depend on the CPU, the Python build and the NumPy build.
  Only compare numbers taken on the same machine.
- **Noisy.** Shared machines and laptops on battery vary by tens of percent between runs. Use
  more repeats for a decision (`--repeats 10` or more), and treat differences smaller than the
  run-to-run spread as no change.
- **Fit timings include Python overhead** from scikit-learn and the optimiser, not only circuit
  simulation.
- **`--quick` is for a quick check**, not for a final comparison.

## Reference results

From one full run (`--backend all`, 5 repeats) at commit `62b5bf9`, on a laptop on mains power
with no other heavy programs running:

- Date: 2026-12-04 (UTC)
- OS: Windows 11 (`Windows-10-10.0.26300-SP0`)
- CPU count: 12 logical cores; `rust-all` uses all of them
- Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Qiskit 2.6.3, `qascade-rust` 0.1.0

**Engine** (the QCNN with 4 to 10 qubits; times in milliseconds)

| Qubits | Batch | Quantity | numpy (ms) | rust-1 (ms) | rust-all (ms) | rust-1 speed-up | rust-all speed-up |
|---:|---:|:--|---:|---:|---:|---:|---:|
| 4 | 32 | value + gradient | 0.74 | 0.18 | 0.12 | 4.0x | 6.4x |
| 4 | 32 | weighted gradient | 0.73 | 0.20 | 0.15 | 3.7x | 5.0x |
| 4 | 32 | expectation | 0.26 | 0.08 | 0.06 | 3.3x | 4.6x |
| 4 | 300 | value + gradient | 2.12 | 1.18 | 0.39 | 1.8x | 5.4x |
| 4 | 300 | weighted gradient | 1.49 | 0.80 | 0.75 | 1.9x | 2.0x |
| 4 | 300 | expectation | 0.74 | 0.43 | 0.14 | 1.7x | 5.2x |
| 6 | 32 | value + gradient | 2.91 | 1.57 | 0.41 | 1.9x | 7.2x |
| 6 | 32 | weighted gradient | 6.85 | 1.65 | 0.43 | 4.1x | 16.0x |
| 6 | 32 | expectation | 0.94 | 0.56 | 0.15 | 1.7x | 6.1x |
| 6 | 300 | value + gradient | 38.24 | 6.89 | 1.57 | 5.6x | 24.4x |
| 6 | 300 | weighted gradient | 26.75 | 6.08 | 2.63 | 4.4x | 10.2x |
| 6 | 300 | expectation | 5.57 | 1.63 | 0.77 | 3.4x | 7.2x |
| 8 | 32 | value + gradient | 14.03 | 6.84 | 1.11 | 2.0x | 12.6x |
| 8 | 32 | weighted gradient | 22.61 | 7.18 | 1.42 | 3.1x | 15.9x |
| 8 | 32 | expectation | 6.58 | 1.18 | 0.45 | 5.6x | 14.5x |
| 8 | 300 | value + gradient | 147.11 | 55.57 | 7.20 | 2.6x | 20.4x |
| 8 | 300 | weighted gradient | 130.05 | 32.43 | 7.97 | 4.0x | 16.3x |
| 8 | 300 | expectation | 48.05 | 8.77 | 2.37 | 5.5x | 20.3x |
| 10 | 32 | value + gradient | 96.69 | 22.30 | 4.98 | 4.3x | 19.4x |
| 10 | 32 | weighted gradient | 93.66 | 33.06 | 5.58 | 2.8x | 16.8x |
| 10 | 32 | expectation | 35.56 | 5.52 | 1.75 | 6.4x | 20.3x |
| 10 | 300 | value + gradient | 949.55 | 313.80 | 48.61 | 3.0x | 19.5x |
| 10 | 300 | weighted gradient | 975.75 | 310.53 | 48.82 | 3.1x | 20.0x |
| 10 | 300 | expectation | 263.07 | 73.30 | 14.22 | 3.6x | 18.5x |

**Fit**

Three-stage `QNNBoostRegressor` fit, 10 iterations per stage:

| Qubits | numpy (s) | rust-1 (s) | rust-all (s) | rust-1 speed-up | rust-all speed-up |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.09 | 0.08 | 0.05 | 1.1x | 1.8x |
| 6 | 0.55 | 0.35 | 0.16 | 1.6x | 3.5x |

One `QNNRegressor` fit, 50 iterations:

| Qubits | numpy (s) | rust-1 (s) | rust-all (s) | rust-1 speed-up | rust-all speed-up |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.14 | 0.08 | 0.04 | 1.9x | 3.9x |
| 6 | 0.88 | 0.47 | 0.13 | 1.9x | 6.8x |

On one thread, Rust is 1.7 to 6.4 times faster than NumPy on these engine operations; on all
cores it is 2 to 24 times faster, with the largest gains at 8 and 10 qubits and large batches.
Small fits gain less (1.1 to 1.9 times on one thread) because scikit-learn, the optimiser and
the boosting loop, which stay in Python, take a large share of their time.
