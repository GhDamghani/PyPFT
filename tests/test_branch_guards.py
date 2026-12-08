"""The branch workflow's tracked files agree: workflows and the local guards.

``main`` changes only by merging ``develop``. The maintainer's rulesets (kept outside
the repository) require checks by job name, so those names must stay as they are.
"""

import fnmatch
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

# ========================================================================================
# Constants
# ========================================================================================

REPO_ROOT = Path(__file__).parent.parent
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
FORBID_BRANCH_PATH = REPO_ROOT / "scripts" / "forbid_branch.py"
JOB_NAME_PATTERN = re.compile(pattern=r"^    name: (.+)$", flags=re.MULTILINE)
REQUIRED_CHECKS = (
    "Quality gate (development Python, minimum dependencies)",
    "Tests matrix",
    "Source branch is develop",
    "Release version is new",
)
RELEASE_NOTES_DIR = REPO_ROOT / "release_notes"


# ========================================================================================
# Helpers
# ========================================================================================


def _workflow_job_names() -> set[str]:
    names = set()
    for path in WORKFLOW_DIR.glob(pattern="*.yml"):
        names.update(JOB_NAME_PATTERN.findall(path.read_text(encoding="utf-8")))
    return names


def _load_forbid_branch() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name="forbid_branch", location=FORBID_BRANCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module)
    return module


# ========================================================================================
# Workflows
# ========================================================================================


@pytest.mark.parametrize(argnames="name", argvalues=REQUIRED_CHECKS)
def test_required_check_is_a_workflow_job(name: str) -> None:
    """A check the rulesets require must be a job some workflow runs."""
    assert name in _workflow_job_names()


@pytest.mark.parametrize(argnames="filename", argvalues=["ci.yml", "tests.yml"])
def test_ci_runs_on_pushes_to_both_branches(filename: str) -> None:
    """CI runs on pushes to ``develop`` as well as ``main``."""
    text = (WORKFLOW_DIR / filename).read_text(encoding="utf-8")
    assert "branches: [main, develop]" in text


def test_source_check_runs_from_the_base_branch() -> None:
    """``pull_request_target`` runs ``main``'s copy and checks out nothing."""
    text = (WORKFLOW_DIR / "main-source.yml").read_text(encoding="utf-8")
    assert "pull_request_target:" in text
    assert "actions/checkout" not in text
    assert "head.ref != 'develop'" in text
    assert "head.repo.full_name != github.repository" in text


def test_release_version_check_runs_no_pull_request_code() -> None:
    """``pull_request_target`` checks out the base and runs only its script."""
    text = (WORKFLOW_DIR / "release-version.yml").read_text(encoding="utf-8")
    assert "pull_request_target:" in text
    assert "ref: ${{ github.event.pull_request.base.sha }}" in text
    assert "persist-credentials: false" in text
    assert "./scripts/Test-ReleaseVersion.ps1" in text


def test_every_push_to_main_publishes() -> None:
    """A merge into ``main`` is a release: ``publish.yml`` runs on its pushes."""
    text = (WORKFLOW_DIR / "publish.yml").read_text(encoding="utf-8")
    assert "push:\n    branches: [main]" in text
    assert "release:\n    types" not in text
    assert "./scripts/New-GitHubRelease.ps1" in text
    assert "environment:\n      name: pypi" in text


def test_current_version_has_a_release_note() -> None:
    """The version in ``pyproject.toml`` has its ``release_notes/<version>.md``."""
    match = re.search(
        pattern=r'(?m)^version = "(\d+\.\d+\.\d+)"',
        string=(REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
    )
    assert match is not None
    assert (RELEASE_NOTES_DIR / f"{match.group(1)}.md").is_file()


# ========================================================================================
# forbid_branch.py
# ========================================================================================


@pytest.mark.parametrize(
    argnames=("ref", "expected"),
    argvalues=[
        ("main", True),
        ("develop", True),
        ("refs/heads/main", True),
        ("refs/heads/develop", True),
        ("feature/main", False),
        ("develop-notes", False),
        ("branch-workflow", False),
        ("", False),
        (None, False),
    ],
)
def test_is_protected_ref(ref: str | None, expected: bool) -> None:
    """Only the two branches themselves are protected, by short or full name."""
    assert _load_forbid_branch().is_protected_ref(ref=ref) is expected


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        args=["git", "-C", str(repo), *args], check=True, capture_output=True
    )


def _run_forbid(repo: Path, stage: str, env_branch: str | None = None) -> int:
    env = dict(os.environ)
    env.pop("PRE_COMMIT_REMOTE_BRANCH", None)
    if env_branch is not None:
        env["PRE_COMMIT_REMOTE_BRANCH"] = env_branch
    return subprocess.run(
        args=[sys.executable, str(FORBID_BRANCH_PATH), stage],
        cwd=repo,
        env=env,
        capture_output=True,
        check=False,
    ).returncode


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a one-commit repository on ``main``."""
    _git(tmp_path, "init", "--quiet", "--initial-branch=main")
    _git(
        tmp_path,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "--quiet",
        "--allow-empty",
        "-m",
        "start",
    )
    return tmp_path


@pytest.mark.parametrize(
    argnames=("branch", "expected"),
    argvalues=[("main", 1), ("develop", 1), ("feature", 0)],
)
def test_commit_check_on_branch(repo: Path, branch: str, expected: int) -> None:
    """Commits are refused on ``main``/``develop`` and allowed on a feature branch."""
    if branch != "main":
        _git(repo, "switch", "--quiet", "-c", branch)
    assert _run_forbid(repo=repo, stage="commit") == expected


def test_commit_check_allows_detached_head(repo: Path) -> None:
    """A detached ``HEAD`` is not a branch, so it is not refused."""
    _git(repo, "switch", "--quiet", "--detach")
    assert _run_forbid(repo=repo, stage="commit") == 0


@pytest.mark.parametrize(
    argnames=("target", "expected"),
    argvalues=[
        ("refs/heads/main", 1),
        ("refs/heads/develop", 1),
        ("refs/heads/feature", 0),
        (None, 0),
    ],
)
def test_push_check(repo: Path, target: str | None, expected: int) -> None:
    """Pushes are refused to ``main``/``develop`` whatever branch is checked out."""
    assert _run_forbid(repo=repo, stage="push", env_branch=target) == expected


# ========================================================================================
# Agent-neutral guards
# ========================================================================================

AGENT_GUARDS_PATH = REPO_ROOT / "scripts" / "agent_guards.json"
PRE_COMMIT_CONFIG_PATH = REPO_ROOT / ".pre-commit-config.yaml"
AUTO_MERGE_FLAG = "--auto"


def _forbidden_commands() -> list[str]:
    return json.loads(AGENT_GUARDS_PATH.read_text(encoding="utf-8"))[
        "forbidden_commands"
    ]


def test_hooks_cover_commit_merge_and_push() -> None:
    """The git hooks bind every agent: commits, merge commits and pushes."""
    text = PRE_COMMIT_CONFIG_PATH.read_text(encoding="utf-8")
    assert (
        "default_install_hook_types: [pre-commit, pre-merge-commit, pre-push]" in text
    )
    assert "stages: [pre-commit, pre-merge-commit]" in text
    assert "stages: [pre-push]" in text


@pytest.mark.parametrize(
    argnames="command",
    argvalues=[
        "git push origin main",
        "git push origin HEAD:develop",
        "git merge develop",
        "gh pr merge 12",
        f"gh pr create {AUTO_MERGE_FLAG}",
    ],
)
def test_agent_guards_forbid_maintainer_commands(command: str) -> None:
    """Each maintainer-only command matches a pattern of the agent-neutral list."""
    assert any(fnmatch.fnmatchcase(command, p) for p in _forbidden_commands())


def test_agent_guards_allow_feature_branch_push() -> None:
    """Pushing a feature branch stays allowed."""
    command = "git push -u origin branch-workflow"
    assert not any(fnmatch.fnmatchcase(command, p) for p in _forbidden_commands())


def test_agents_md_states_the_rules() -> None:
    """``AGENTS.md``, read by agents of any vendor, names the forbidden actions."""
    text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for phrase in ("never merges", "never enables auto-merge", "`develop`", "`main`"):
        assert phrase in text
