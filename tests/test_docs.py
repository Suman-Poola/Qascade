"""Run the ```python blocks of the documentation so the examples cannot rot.

Each file's blocks run in order in one shared namespace, with the working
directory set to a temporary directory. A block is skipped when the line
directly before its opening fence is ``<!-- docs-test: skip -->``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC_FILES = [
    "README.md",
    "docs/index.md",
    "docs/installation.md",
    "docs/user-guide.md",
    "docs/tutorials/first-model.md",
    "docs/tutorials/ibm-hardware.md",
    "docs/tutorials/custom-circuits.md",
    "docs/tutorials/classical-baselines.md",
]
SKIP_MARKER = "<!-- docs-test: skip -->"
# Files whose blocks take more than ~20 s in total.
SLOW_FILES = {
    "README.md",
    "docs/user-guide.md",
    "docs/tutorials/ibm-hardware.md",
}


def extract_blocks(text: str) -> list[tuple[int, str]]:
    """Return (first line number, source) of each runnable python block."""
    blocks: list[tuple[int, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            skip = i > 0 and lines[i - 1].strip() == SKIP_MARKER
            start = i + 2  # 1-based number of the first code line
            body: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                body.append(lines[i])
                i += 1
            if not skip:
                blocks.append((start, "\n".join(body) + "\n"))
        i += 1
    return blocks


def test_extractor() -> None:
    f = "```"
    lines = ["a", f"{f}python", "x = 1", f, SKIP_MARKER, f"{f}python", "boom", f]
    lines += [f"{f}bash", "ls", f]
    text = "\n".join(lines)
    assert extract_blocks(text) == [(3, "x = 1\n")]


@pytest.mark.parametrize(
    "doc",
    [pytest.param(d, marks=pytest.mark.slow) if d in SLOW_FILES else d for d in DOC_FILES],
)
def test_doc_code_blocks_run(doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    path = ROOT / doc
    blocks = extract_blocks(path.read_text(encoding="utf-8"))
    assert blocks, f"no python blocks found in {doc}"
    namespace: dict[str, object] = {"__name__": "__docs__"}
    for line, source in blocks:
        code = compile(source, f"{doc}:{line}", "exec")
        try:
            exec(code, namespace)
        except Exception as exc:
            raise AssertionError(
                f"{doc}: code block starting at line {line} failed: {exc!r}"
            ) from exc


EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_script_runs(script: Path, tmp_path: Path) -> None:
    """Each script in examples/ runs to completion.

    A copy runs from a temporary directory: the scripts save their figure next to themselves,
    and the tests must not overwrite the committed images.
    """
    copy = tmp_path / script.name
    copy.write_bytes(script.read_bytes())
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, str(copy)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
