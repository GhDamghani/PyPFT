"""Run the claims of ``proofs/`` tagged ``fast``: each must hold, each control must fail.

The full set runs as its own step of the quality gate (``proofs/run_proofs.py``). The
proofs need the ``proofs`` dependency group (``uv sync --group proofs``); without SymPy
this module is skipped.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("sympy")

PROOFS_DIRECTORY = Path(__file__).resolve().parents[1] / "proofs"
sys.path.insert(0, str(PROOFS_DIRECTORY))

import run_proofs  # noqa: E402
from registry import CLAIMS, Claim  # noqa: E402

FAST_CLAIMS = [item for item in CLAIMS if item.fast]


def _claim_id(item: Claim) -> str:
    return f"{'control-' if item.control else ''}{item.equation}-S{item.section}"


def test_every_claim_module_registers_claims_and_controls() -> None:
    assert any(item.control for item in CLAIMS)
    assert any(not item.control for item in CLAIMS)
    assert any(item.control for item in FAST_CLAIMS)


@pytest.mark.parametrize("item", FAST_CLAIMS, ids=_claim_id)
def test_fast_claim_behaves_as_required(item: Claim) -> None:
    ok, note = run_proofs.outcome(item)
    assert ok, note


def test_equation_numbers_are_optional(tmp_path: Path) -> None:
    assert run_proofs.equation_numbers(tmp_path / "equations.json") == {}
    numbers = tmp_path / "equations.json"
    numbers.write_text('{"hankel": 12}')
    assert run_proofs.equation_numbers(numbers) == {"hankel": "12"}
