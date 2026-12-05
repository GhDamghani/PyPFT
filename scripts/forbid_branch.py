"""Refuse commits on, and pushes to, the branches that change only by merge.

``main`` changes only by merging ``develop``, and ``develop`` only by merging a
feature branch's pull request; on GitHub, rulesets enforce both. This module is the
local counterpart, run as two pre-commit hooks:

- ``commit`` (pre-commit and pre-merge-commit) fails while ``HEAD`` is on a
  protected branch (a detached ``HEAD`` is
  allowed: it is not a branch);
- ``push`` fails when the ref being pushed to is a protected branch, read from
  ``PRE_COMMIT_REMOTE_BRANCH``, which pre-commit sets for every pushed ref.

It depends on nothing outside the standard library, like ``strip_notebook.py``, so
it runs under a bare interpreter.

Usage:
    python scripts/forbid_branch.py commit|push
"""

import argparse
import os
import subprocess
import sys

# ========================================================================================
# Constants
# ========================================================================================

PROTECTED_BRANCHES = frozenset({"main", "develop"})
REMOTE_BRANCH_VARIABLE = "PRE_COMMIT_REMOTE_BRANCH"
BRANCH_REF_PREFIX = "refs/heads/"
DESCRIPTION = "Refuse commits on, and pushes to, main and develop."


# ========================================================================================
# Checks
# ========================================================================================


def current_branch() -> str | None:
    """Return the checked-out branch's short name, or ``None`` on a detached ``HEAD``.

    :return: The branch name, or ``None``.
    :rtype: str | None
    """
    result = subprocess.run(
        args=["git", "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    name = result.stdout.strip()
    return name or None


def is_protected_ref(ref: str | None) -> bool:
    """Tell whether ``ref`` names a protected branch, as a short name or a full ref.

    :param ref: A branch name, a ``refs/heads/...`` ref, or ``None``.
    :type ref: str | None
    :return: ``True`` for a protected branch.
    :rtype: bool
    """
    if not ref:
        return False
    return ref.removeprefix(BRANCH_REF_PREFIX) in PROTECTED_BRANCHES


def main(argv: list[str] | None = None) -> int:
    """Run one check and return its exit status.

    :param argv: Command-line arguments, ``sys.argv[1:]`` when ``None``.
    :type argv: list[str] | None
    :return: ``0`` when allowed, ``1`` when refused.
    :rtype: int
    """
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("stage", choices=["commit", "push"])
    stage = parser.parse_args(args=argv).stage
    if stage == "commit":
        branch = current_branch()
        if is_protected_ref(ref=branch):
            print(
                f"Committing on {branch!r} is not allowed: commit on a feature "
                "branch and open a pull request.",
                file=sys.stderr,
            )
            return 1
        return 0
    target = os.environ.get(REMOTE_BRANCH_VARIABLE)
    if is_protected_ref(ref=target):
        print(
            f"Pushing to {target!r} is not allowed: it changes only by merging a "
            "pull request on GitHub.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
