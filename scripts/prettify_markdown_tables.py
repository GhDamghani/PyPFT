"""Prettify the tables of Markdown files.

Run as ``python scripts/prettify_markdown_tables.py``.

Every pipe table is rewritten with one space of padding inside each cell, every
column padded to its widest cell, and the delimiter row filled with dashes to the
column's width (keeping its ``:`` alignment markers) -- the format of the
``markdown-table-prettify`` editor extension. Cells are aligned as their delimiter
asks (left, center or right). Tables inside fenced code blocks are left alone.

With no paths, every Markdown file tracked by git is processed. ``--check`` rewrites
nothing and exits 1 if any file would change. Standard library only, so it runs
without the project environment (it is a pre-commit hook).
"""

import argparse
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

FENCE = re.compile(r"^\s*(```|~~~)")
DELIMITER_CELL = re.compile(r"^:?-+:?$")
MIN_WIDTH = 3


def display_width(text: str) -> int:
    """Return the width of ``text`` in monospace columns (wide characters count 2)."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def split_row(line: str) -> list[str]:
    r"""Split a table row into stripped cells, honoring ``\|`` and code spans."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells, current, in_code, index = [], "", False, 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            current += body[index] + body[index + 1]
            index += 2
            continue
        if char == "`":
            in_code = not in_code
        if char == "|" and not in_code:
            cells.append(current.strip())
            current = ""
        else:
            current += char
        index += 1
    cells.append(current.strip())
    return cells


def is_row(line: str) -> bool:
    """Return whether ``line`` looks like a pipe-table row."""
    return line.lstrip().startswith("|")


def is_delimiter(cells: list[str]) -> bool:
    """Return whether the cells form a table's delimiter row."""
    return all(DELIMITER_CELL.match(cell) for cell in cells)


def alignment(cell: str) -> str:
    """Return ``"left"``, ``"center"`` or ``"right"`` for a delimiter cell."""
    if cell.startswith(":") and cell.endswith(":"):
        return "center"
    return "right" if cell.endswith(":") else "left"


def pad(text: str, width: int, align: str) -> str:
    """Pad ``text`` to ``width`` columns, aligned as asked."""
    space = width - display_width(text)
    if align == "right":
        return " " * space + text
    if align == "center":
        return " " * (space // 2) + text + " " * (space - space // 2)
    return text + " " * space


def delimiter(width: int, align: str) -> str:
    """Return a delimiter cell of ``width`` columns."""
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    if align == "right":
        return "-" * (width - 1) + ":"
    return "-" * width


def format_table(lines: list[str]) -> list[str]:
    """Return the prettified rows of one table (header, delimiter, body)."""
    indent = lines[0][: len(lines[0]) - len(lines[0].lstrip())]
    rows = [split_row(line) for line in lines]
    count = len(rows[1])
    rows = [(row + [""] * count)[:count] for row in rows]
    aligns = [alignment(cell) for cell in rows[1]]
    widths = [
        max(
            [MIN_WIDTH]
            + [display_width(row[col]) for i, row in enumerate(rows) if i != 1]
        )
        for col in range(count)
    ]
    output = []
    for i, row in enumerate(rows):
        if i == 1:
            cells = [delimiter(w, a) for w, a in zip(widths, aligns, strict=True)]
        else:
            cells = [pad(c, w, a) for c, w, a in zip(row, widths, aligns, strict=True)]
        output.append(indent + "| " + " | ".join(cells) + " |")
    return output


def prettify(text: str) -> str:
    """Return ``text`` with every pipe table outside code fences prettified."""
    lines = text.split("\n")
    output: list[str] = []
    index, fence = 0, None
    while index < len(lines):
        line = lines[index]
        match = FENCE.match(line)
        if match:
            if fence is None:
                fence = match.group(1)
            elif match.group(1) == fence:
                fence = None
        if (
            fence is None
            and is_row(line)
            and index + 1 < len(lines)
            and is_row(lines[index + 1])
            and is_delimiter(split_row(lines[index + 1]))
        ):
            end = index + 2
            while end < len(lines) and is_row(lines[end]):
                end += 1
            output.extend(format_table(lines[index:end]))
            index = end
            continue
        output.append(line)
        index += 1
    return "\n".join(output)


def tracked_markdown() -> list[Path]:
    """Return every Markdown file git tracks in the current repository."""
    result = subprocess.run(
        ["git", "ls-files", "*.md"], capture_output=True, text=True, check=True
    )
    return [Path(name) for name in result.stdout.splitlines()]


def main(argv: list[str] | None = None) -> int:
    """Prettify (or with ``--check``, check) the given or tracked Markdown files."""
    parser = argparse.ArgumentParser(description="Prettify Markdown tables.")
    parser.add_argument("--check", action="store_true", help="only report changes")
    parser.add_argument("paths", nargs="*", type=Path)
    arguments = parser.parse_args(argv)
    changed = []
    for path in arguments.paths or tracked_markdown():
        raw = path.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"
        text = raw.replace("\r\n", "\n")
        pretty = prettify(text)
        if pretty != text:
            changed.append(path)
            if not arguments.check:
                path.write_bytes(pretty.replace("\n", newline).encode("utf-8"))
    for path in changed:
        verb = "would prettify" if arguments.check else "prettified"
        print(f"{verb} {path}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
