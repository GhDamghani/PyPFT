"""Run every SymPy proof and print one line per claim: ``python proofs/run_proofs.py``.

``--fast`` runs only the claims tagged ``fast``. Equation numbers are read from the
optional ``equations.json`` next to this file (a ``{key: number}`` map written by the
paper's build); without it each claim is labeled by its key. Exit status 0 only when
every claim holds and every control fails.
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROOFS_DIRECTORY = Path(__file__).resolve().parent
EQUATIONS_FILE = PROOFS_DIRECTORY / "equations.json"

sys.path.insert(0, str(PROOFS_DIRECTORY))

import claims_bessel  # noqa: E402,F401
import claims_discrete  # noqa: E402,F401
import claims_prolate  # noqa: E402,F401
from registry import CLAIMS, Claim  # noqa: E402


def equation_numbers(path: Path = EQUATIONS_FILE) -> dict[str, str]:
    """Return the paper's ``{key: number}`` map, or an empty one without the file."""
    if not path.is_file():
        return {}
    return {key: str(value) for key, value in json.loads(path.read_text()).items()}


def outcome(item: Claim) -> tuple[bool, str]:
    """Run one claim; return whether it behaved as required and an error note."""
    try:
        holds = bool(item.check())
    except Exception as error:  # a proof that cannot run is a failed proof
        holds, note = False, f" ({type(error).__name__}: {error})"
    else:
        note = ""
    return holds != item.control, note  # a control passes when its check fails


def main(argv: list[str] | None = None) -> int:
    """Run the claims and print a table; return the process exit status."""
    parser = argparse.ArgumentParser(description="Run the SymPy proofs of the paper.")
    parser.add_argument("--fast", action="store_true", help="only claims tagged fast")
    arguments = parser.parse_args(argv)
    numbers = equation_numbers()
    selected = [item for item in CLAIMS if item.fast or not arguments.fast]
    failures = 0
    for item in selected:
        label = numbers.get(item.equation, item.equation)
        start = time.perf_counter()
        ok, note = outcome(item)
        failures += not ok
        print(
            f"{'PASS' if ok else 'FAIL'}  {label:<28} S{item.section:<7} "
            f"{time.perf_counter() - start:5.1f}s  {item.statement}{note}",
            flush=True,
        )
    print(f"{len(selected) - failures}/{len(selected)} claims behaved as required")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
