"""Every tracked Markdown table is prettified (``scripts/prettify_markdown_tables.py``)."""

import importlib.util
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "scripts" / "prettify_markdown_tables.py"

_spec = importlib.util.spec_from_file_location("prettify_markdown_tables", SCRIPT)
assert _spec is not None and _spec.loader is not None
prettify_markdown_tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prettify_markdown_tables)


def test_table_is_padded_to_its_widest_cells() -> None:
    text = "| a | bb |\n|-|-|\n| ccc | d |\n"
    expected = "| a   | bb  |\n| --- | --- |\n| ccc | d   |\n"
    assert prettify_markdown_tables.prettify(text) == expected


def test_alignment_markers_are_kept_and_applied() -> None:
    text = "| left | center | right |\n|:-|:-:|-:|\n| a | b | c |"
    expected = (
        "| left | center | right |\n"
        "| ---- | :----: | ----: |\n"
        "| a    |   b    |     c |"
    )
    assert prettify_markdown_tables.prettify(text) == expected


def test_escaped_pipes_and_code_spans_stay_in_their_cell() -> None:
    text = "| x | y |\n|-|-|\n| `a|b` | c \\| d |"
    expected = "| x     | y      |\n| ----- | ------ |\n| `a|b` | c \\| d |"
    assert prettify_markdown_tables.prettify(text) == expected


def test_tables_in_code_fences_are_left_alone() -> None:
    text = "```text\n| a | bb |\n|-|-|\n```\n"
    assert prettify_markdown_tables.prettify(text) == text


def test_prettify_is_idempotent() -> None:
    once = prettify_markdown_tables.prettify("| a | bb |\n|-|-:|\n| ccc | d |")
    assert prettify_markdown_tables.prettify(once) == once


def test_every_tracked_markdown_file_is_prettified() -> None:
    names = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    unpretty = [
        name
        for name in names
        if (text := (REPOSITORY / name).read_text(encoding="utf-8"))
        != prettify_markdown_tables.prettify(text)
    ]
    assert (
        not unpretty
    ), f"run `python scripts/prettify_markdown_tables.py` to prettify: {unpretty}"
