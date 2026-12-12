"""Run the SymPy proofs and print one line per claim: ``python proofs/run_proofs.py``.

Every ``claims_*.py`` next to this file is imported, in name order. ``--fast`` runs only
the claims tagged ``fast``; ``--name PATTERN`` only those whose name matches the
``fnmatch`` pattern. ``--list`` prints the claims without running them and
``--markdown`` prints the README's claim table. Equation numbers are read from the
optional ``equations.json`` next to this file (a ``{key: number}`` map written by the
paper's build); without it each claim is labeled by its key. Exit status 0 only when
every claim run holds and every control run fails.
"""

import argparse
import fnmatch
import importlib
import json
import sys
import time
from pathlib import Path

PROOFS_DIRECTORY = Path(__file__).resolve().parent
EQUATIONS_FILE = PROOFS_DIRECTORY / "equations.json"
CLAIM_MODULE_PATTERN = "claims_*.py"
NO_TEST = "—"

sys.path.insert(0, str(PROOFS_DIRECTORY))

from registry import CLAIMS, Claim  # noqa: E402


def claim_modules(directory: Path = PROOFS_DIRECTORY) -> list[str]:
    """The names of the claim modules in ``directory``, in name order."""
    return sorted(path.stem for path in directory.glob(CLAIM_MODULE_PATTERN))


def load_claims() -> list[Claim]:
    """Import every claim module and return the registered claims, ordered by paper
    section (numerically), then by registration order within a section."""
    for module in claim_modules():
        importlib.import_module(module)
    return sorted(
        CLAIMS, key=lambda item: tuple(int(part) for part in item.section.split("."))
    )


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


def markdown_table(claims: list[Claim]) -> str:
    """The README's claim table, one row per claim, unpadded (the repository's table
    prettifier pads it)."""
    rows = ["| name | key | section | module | style | tier | numerical test |"]
    rows.append("| --- | --- | --- | --- | --- | --- | --- |")
    for item in claims:
        tests = "<br>".join(f"`{test}`" for test in item.tested_by) or NO_TEST
        rows.append(
            f"| `{item.name}` | `{item.equation}` | {item.section} "
            f"| `{item.check.__module__}.py` | {item.style.value} | {item.tier} "
            f"| {tests} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """Run, list or tabulate the claims; return the process exit status."""
    parser = argparse.ArgumentParser(description="Run the SymPy proofs of the paper.")
    parser.add_argument("--fast", action="store_true", help="only claims tagged fast")
    parser.add_argument("--name", help="only claims whose name matches this pattern")
    parser.add_argument("--list", action="store_true", help="list, do not run")
    parser.add_argument(
        "--markdown", action="store_true", help="print the README's claim table"
    )
    arguments = parser.parse_args(argv)
    selected = [
        item
        for item in load_claims()
        if (item.fast or not arguments.fast)
        and (arguments.name is None or fnmatch.fnmatchcase(item.name, arguments.name))
    ]
    if arguments.markdown:
        sys.stdout.reconfigure(encoding="utf-8")  # the table holds non-ASCII dashes
        print(markdown_table(selected))
        return 0
    numbers = equation_numbers()
    if arguments.list:
        for item in selected:
            label = numbers.get(item.equation, item.equation)
            print(
                f"{item.name:<34} {label:<28} S{item.section:<5} "
                f"{item.style.value:<20} {item.tier}"
            )
        return 0
    failures = 0
    for item in selected:
        label = numbers.get(item.equation, item.equation)
        start = time.perf_counter()
        ok, note = outcome(item)
        failures += not ok
        print(
            f"{'PASS' if ok else 'FAIL'}  {item.name:<34} {label:<28} "
            f"S{item.section:<5} {time.perf_counter() - start:5.1f}s{note}",
            flush=True,
        )
    print(f"{len(selected) - failures}/{len(selected)} claims behaved as required")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
