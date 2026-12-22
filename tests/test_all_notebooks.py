"""Check that every notebook in docs runs without errors.

Notebooks that match a pattern in the optional file ``.testignore`` are skipped.
This file is identical in every repo and comes from the repo-baseline skill.
"""

from pathlib import Path
from typing import cast

import nbclient
import nbformat
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
TESTIGNORE = ROOT / ".testignore"
IGNORED = TESTIGNORE.read_text(encoding="utf-8").split("\n") if TESTIGNORE.is_file() else []
PATTERNS = [line.strip() for line in IGNORED if line.strip()]
NOTEBOOKS = [path for path in sorted(DOCS.glob("*.ipynb")) if not any(path.match(p) for p in PATTERNS)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_runs(path):
    """Execute a notebook from its own directory; any cell error fails the test."""
    notebook = cast(nbformat.NotebookNode, nbformat.read(path, as_version=4))
    nbclient.NotebookClient(notebook, timeout=600, resources={"metadata": {"path": DOCS}}).execute()
