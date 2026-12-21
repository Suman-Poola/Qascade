# Contributing to Qascade

Thank you for your interest in Qascade. Bug reports, feature requests, documentation fixes and
code contributions are all welcome. By taking part you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs, requesting features, asking for help

Use [GitHub Issues](https://github.com/Suman-Poola/Qascade/issues) for all three.

- **Bug:** use the bug report template. Include the Qascade, Qiskit, scikit-learn and Python
  versions, your OS, the backend or estimator you used, and a minimal reproducer.
- **Feature:** use the feature request template and describe the problem you want to solve.
- **Support:** open an issue and describe what you tried and what you expected.
- **Security problems:** do not open a public issue; see [SECURITY.md](SECURITY.md).

## Development setup

Requires Python 3.11 or newer (3.11 is the oldest supported version).

```bash
git clone https://github.com/Suman-Poola/Qascade.git
cd Qascade
python -m venv .venv            # or: uv venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

The `dev` extra installs the test and docs dependencies and the lint, type-check and build tools.

## Common tasks

```bash
pytest                          # full test suite
pytest -m "not slow"            # skip slow tests
pytest -m aer                   # only tests that need qiskit-aer
pytest -m ibm                   # only tests that use IBM Runtime fake backends (no network)
pytest -n auto --cov=qascade --cov-branch --cov-report=term   # parallel, with coverage

ruff check .                    # lint
ruff format .                   # format (use `ruff format --check .` to only check)
mypy                            # type-check (configured in pyproject.toml)

mkdocs serve                    # build the docs and serve them locally
mkdocs build --strict           # what CI runs; warnings are errors
```

`pre-commit run --all-files` runs the lint, format and type checks together.

## Rust engine

The optional `qascade-rust` package in `rust/` needs a stable Rust toolchain (1.85 or later;
install it with [rustup](https://rustup.rs), and on Windows the MSVC toolchain). Build and install
it into your environment with [maturin](https://www.maturin.rs), then run the Rust and Python tests:

```bash
pip install maturin
maturin develop --release -m rust/Cargo.toml   # build and install qascade_rust
pytest tests/test_execution_rust.py             # Python tests of the Rust backend
QASCADE_STATEVECTOR_BACKEND=numpy pytest        # the suite with the NumPy engine forced

cd rust
cargo fmt --check                               # formatting
cargo clippy --all-targets -- -D warnings       # lint
cargo test                                      # unit tests of the engine
```

CI runs the same checks in the **Rust engine** job, and the **Rust wheels** workflow builds the
wheels (see `rust/README.md` for releasing them).

## Continuous integration

Every push to `main` and every pull request runs the lint, test, docs and build jobs. Two more
jobs cover the edges of the supported versions. The **lowest direct dependencies** job installs
each direct dependency at the minimum version in `pyproject.toml` and runs the tests, so a floor
that no longer works is caught. To reproduce it locally, run
`uv pip install --resolution lowest-direct -e ".[test]"` in a fresh environment.
The **nightly** workflow (04:00 UTC) runs the tests on Python 3.14 with pre-release dependencies
and checks the links in the Markdown files. A nightly failure usually means an upstream change;
if it persists, open an issue.

## Benchmarks

Changes that affect performance should show their effect. Run the quick benchmark before and
after the change, and include both Markdown tables in the pull request:

```bash
python benchmarks/run.py --quick
```

See [docs/benchmarks.md](docs/benchmarks.md) for what is measured and how to read the numbers.

## Coding standards

- **Docstrings:** NumPy style, on every public module, class, function and method.
- **Type hints:** full annotations on all code under `src/`; `mypy` runs in strict mode.
- **Tests:** every change comes with tests. Fixes should include a test that fails without the fix.
- **Coverage:** total coverage must stay at or above 90% (enforced by `fail_under` in
  `pyproject.toml`).
- **Style:** `ruff` (line length 100) decides formatting and import order; do not fight it.
- **Markers:** mark slow tests `@pytest.mark.slow`, tests needing Aer `@pytest.mark.aer`, and
  tests needing IBM Runtime `@pytest.mark.ibm`. Optional dependencies must be imported lazily in
  library code.
- **Design decisions:** significant choices are recorded in [DECISIONS.md](DECISIONS.md).

## Deprecating a parameter

Public parameters follow the rules in [docs/api.md](docs/api.md#api-stability). To deprecate a
parameter, follow the pattern used in 0.5 (`boosting.py` and `learners.py` in that release):

- **Default:** change the default to the string `"deprecated"`, and allow that value in
  `_parameter_constraints` with `Hidden(StrOptions({"deprecated"}))`, so it stays out of the
  documented constraints.
- **Warning:** when the parameter is set, warn with a `FutureWarning` that names the version it
  was deprecated in, the version it will be removed in, and the replacement, for example
  "The parameter learning_rate of QNNRegressor was deprecated in qascade 0.5 and will be removed
  in 1.0. Use learning_rate_init instead."
- **Forwarding:** keep the old parameter working until it is removed. Forward its value to the
  replacement, and raise a `ValueError` if both are set.
- **Docs:** add a numpydoc note to the parameter, `.. deprecated:: 0.5`, with the replacement.
- **Tests:** check the warning with `pytest.warns(FutureWarning)`, and check the forwarded value.
- **Changelog:** add an entry under `### Deprecated` in `CHANGELOG.md` that names the parameters
  and the replacement.
- **Removal:** when the parameter is removed, saved models must still load: drop or migrate the
  old attribute in `__setstate__`, and list the removal under `### Removed`.

## Pull request process

1. Open an issue first for anything non-trivial, so the approach can be agreed before you write code.
2. Fork the repository and create a branch from `main`.
3. Make your change with tests and docs, and add an entry under `[Unreleased]` in `CHANGELOG.md`
   for user-visible changes.
4. Make sure `pytest`, `ruff check .`, `ruff format --check .` and `mypy` pass locally.
5. Open a pull request against `main` and fill in the template. CI must pass before merge.
6. Respond to review comments; the maintainer will merge when everything is resolved.

## Release process (maintainer)

1. Update `__version__` in `src/qascade/_version.py`.
2. In `CHANGELOG.md`, rename `[Unreleased]` to the new version and date, and start a fresh
   `[Unreleased]` section.
3. Commit, push to `main`, and wait for CI to pass.
4. Tag the commit `vX.Y.Z` (the tag without the `v` must equal the version in `_version.py`) and
   push the tag.
5. The tag triggers the release workflow: it builds the package, publishes it to PyPI (after the
   maintainer approves the `pypi` environment, if it has a required reviewer), checks that it
   installs from PyPI on Linux, Windows and macOS, and creates the GitHub release for the tag.
   Pre-release tags such as `v0.1.0rc1` are published to PyPI too, marked as pre-releases.
