"""Check that generated files stay ignored by the tracked ``.gitignore``."""

import subprocess
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IGNORED_GENERATED_FILES = ("proofs/equations.json",)


@pytest.mark.parametrize("path", IGNORED_GENERATED_FILES)
def test_generated_file_is_ignored_by_the_tracked_gitignore(path: str) -> None:
    result = subprocess.run(
        args=["git", "check-ignore", "--verbose", "--no-index", path],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    source = result.stdout.split(sep=":", maxsplit=1)[0]
    assert source == ".gitignore"
