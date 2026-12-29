"""Check that the version and changelog are ready for a release.

- __version__ must be newer than every version tag on the origin remote.
- The first CHANGELOG.rst section must be "X.Y.Z (YYYY-MM-DD)" for that version.

Only the standard library is used, so no environment is needed to run this.
This file is identical in every repo and comes from the repo-baseline skill.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
# not the project name, because the name on pypi.org can be different
REPO = PYPROJECT["tool"]["setuptools"]["dynamic"]["version"]["attr"].split(".")[0]
VERSION = r"(\d+)\.(\d+)\.(\d+)"


def parse(text: str) -> tuple[int, ...] | None:
    """Return X.Y.Z or vX.Y.Z as a tuple of integers, or None for anything else."""
    match = re.fullmatch("v?" + VERSION, text)
    return tuple(int(part) for part in match.groups()) if match else None


def package_version() -> str:
    """Return __version__ without importing the package."""
    text = (ROOT / REPO / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "(.+)"$', text, re.MULTILINE)
    if match is None:
        sys.exit(f"❌ no __version__ found in {REPO}/__init__.py")
    return match.group(1)


def released_versions() -> list[tuple[int, ...]]:
    """Return every version tagged on origin; local tags can be out of date."""
    command = ["git", "ls-remote", "--tags", "--refs", "origin"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"❌ could not read the tags on origin:\n{result.stderr.strip()}")
    tags = [line.rsplit("/", 1)[-1] for line in result.stdout.splitlines()]
    return [version for version in map(parse, tags) if version is not None]


def changelog_problem(version: str) -> str | None:
    """Return what is wrong with the newest CHANGELOG.rst section, or None."""
    text = (ROOT / "CHANGELOG.rst").read_text(encoding="utf-8")
    match = re.search(r"^(.+)\n-{3,}$", text, re.MULTILINE)
    heading = match.group(1).strip() if match else ""
    dated = re.fullmatch(re.escape(version) + r" \((\d{4}-\d{2}-\d{2})\)", heading)
    if dated is None:
        return f'CHANGELOG.rst starts with "{heading}", but __version__ needs "{version} (YYYY-MM-DD)"'
    try:
        date.fromisoformat(dated.group(1))
    except ValueError:
        return f"{dated.group(1)} in CHANGELOG.rst is not a valid date"
    return None


def main() -> None:
    """Exit with an error at the first problem; the changelog is only compared with a new version."""
    version = package_version()
    where = f"__version__ in {REPO}/__init__.py"

    current = parse(version)
    if current is None:
        sys.exit(f"❌ {where} is {version}, which is not X.Y.Z")
    newest = max(released_versions(), default=(0, 0, 0))
    if current <= newest:
        sys.exit(f"❌ {where} is {version}, but {'.'.join(map(str, newest))} is already released; increase it")

    problem = changelog_problem(version)
    if problem is not None:
        sys.exit(f"❌ {problem}")
    print(f"✅ {version} is ready to release")


if __name__ == "__main__":
    main()
