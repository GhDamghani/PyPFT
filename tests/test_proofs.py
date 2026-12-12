"""Run the claims of ``proofs/`` tagged ``fast``: each must hold, each control must fail.

The full set runs with ``proofs/run_proofs.py``. The proofs need the ``proofs``
dependency group (``uv sync --group proofs``); without SymPy this module is skipped.
"""

import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("sympy")

PROOFS_DIRECTORY = Path(__file__).resolve().parents[1] / "proofs"
README = PROOFS_DIRECTORY / "README.md"
TESTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(PROOFS_DIRECTORY))

import registry  # noqa: E402
import run_proofs  # noqa: E402
from registry import Claim, Style  # noqa: E402

ALL_CLAIMS = run_proofs.load_claims()
FAST_CLAIMS = [item for item in ALL_CLAIMS if item.fast]
TABLE_PATTERN = re.compile(r"^\|.*\|$", flags=re.MULTILINE)


def _claim_id(item: Claim) -> str:
    return item.name


def _normalized_rows(table: str) -> list[list[str]]:
    """The cells of a Markdown table without padding or the delimiter row."""
    rows = []
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not all(set(cell) <= {"-", ":"} for cell in cells):
            rows.append(cells)
    return rows


def test_every_claim_module_registers_claims_and_controls() -> None:
    assert any(item.control for item in ALL_CLAIMS)
    assert any(not item.control for item in ALL_CLAIMS)
    assert any(item.control for item in FAST_CLAIMS)


def test_claim_names_are_unique_and_name_their_functions() -> None:
    names = [item.name for item in ALL_CLAIMS]
    assert len(names) == len(set(names))
    for item in ALL_CLAIMS:
        assert item.check.__name__ == registry.function_name(item.name)
        assert item.name.split("/")[0] == item.equation


def test_every_claim_has_a_statement_and_a_paper_location() -> None:
    for item in ALL_CLAIMS:
        assert item.statement
        assert item.check.__doc__ is not None
        if not item.control:
            assert f"Eq. ``<<{item.equation}>>``" in item.check.__doc__


def test_claim_modules_follow_the_paper_order() -> None:
    for module in run_proofs.claim_modules():
        sections = [
            tuple(int(part) for part in item.section.split("."))
            for item in registry.CLAIMS
            if item.check.__module__ == module
        ]
        assert sections == sorted(sections), module


def test_every_numerical_test_exists() -> None:
    for item in ALL_CLAIMS:
        for test in item.tested_by:
            path, function = test.split("::")
            source = (TESTS_DIRECTORY / path).read_text(encoding="utf-8")
            assert f"def {function}(" in source, test


def test_registry_refuses_a_misnamed_or_duplicate_claim() -> None:
    def misnamed() -> bool:
        """A claim."""
        return True

    with pytest.raises(ValueError, match="must be named"):
        registry.claim(
            name="other", equation="other", section="1.1", style=Style.SYMBOLIC
        )(misnamed)
    taken = ALL_CLAIMS[0]

    def duplicate() -> bool:
        """A claim."""
        return True

    duplicate.__name__ = registry.function_name(taken.name)
    with pytest.raises(ValueError, match="registered twice"):
        registry.claim(
            name=taken.name,
            equation=taken.equation,
            section=taken.section,
            style=taken.style,
        )(duplicate)


@pytest.mark.parametrize("item", FAST_CLAIMS, ids=_claim_id)
def test_fast_claim_behaves_as_required(item: Claim) -> None:
    ok, note = run_proofs.outcome(item)
    assert ok, note


def test_readme_claim_table_is_generated() -> None:
    readme_tables = TABLE_PATTERN.findall(README.read_text(encoding="utf-8"))
    generated = _normalized_rows(run_proofs.markdown_table(ALL_CLAIMS))
    assert _normalized_rows("\n".join(readme_tables)) == generated


def test_equation_numbers_are_optional(tmp_path: Path) -> None:
    assert run_proofs.equation_numbers(tmp_path / "equations.json") == {}
    numbers = tmp_path / "equations.json"
    numbers.write_text('{"hankel": 12}')
    assert run_proofs.equation_numbers(numbers) == {"hankel": "12"}
