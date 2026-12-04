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

- **Single thread.** The numbers describe single-core performance. Multi-threaded or
  multi-process speed-ups will not show up here.
- **Machine-dependent.** Absolute times depend on the CPU, the Python build and the NumPy build.
  Only compare numbers taken on the same machine.
- **Noisy.** Shared machines and laptops on battery vary by tens of percent between runs. Use
  more repeats for a decision (`--repeats 10` or more), and treat differences smaller than the
  run-to-run spread as no change.
- **Fit timings include Python overhead** from scikit-learn and the optimiser, not only circuit
  simulation.
- **`--quick` is for a quick check**, not for a final comparison.

## Reference results

From one `--quick` run on the following machine, with Qascade `0.1.0rc1` at commit `3179c99`:

- Date: 2026-12-03 (UTC)
- OS: Windows 11 (`Windows-10-10.0.26300-SP0`)
- CPU count: 12, one thread used for the timings
- Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Qiskit 2.6.2

The machine is shared with other jobs at the moment, so these numbers are indicative only.

**Engine**

| Qubits | Batch | Value + gradient (ms) | Expectation (ms) |
|---:|---:|---:|---:|
| 4 | 32 | 3.56 | 1.29 |
| 4 | 300 | 10.90 | 1.88 |
| 6 | 32 | 13.76 | 3.82 |
| 6 | 300 | 83.97 | 23.04 |

**Fit**

| Qubits | Stages | Total fit (s) | Per stage (s) |
|---:|---:|---:|---:|
| 4 | 3 | 0.46 | 0.15 |
| 6 | 3 | 2.83 | 0.94 |
