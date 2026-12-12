"""The claim registry: every proof is a function returning ``True`` when its identity
holds.

A claim is registered with ``@claim(...)``. Its ``name`` is unique, its function is
named after it (``/`` becomes ``__``, ``-`` becomes ``_``), and its ``statement`` is
the first paragraph of the function's docstring, so the identity is written once.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

CLAIMS: list["Claim"] = []

CONTROL_SUFFIX = "/control"


class Style(Enum):
    """How a claim is proved (``proofs/README.md``, "What a claim is")."""

    SYMBOLIC = "symbolic"
    SYMBOLIC_SIZES = "symbolic sizes"
    EXACT_FINITE_RANGE = "exact, finite range"
    TERM_BY_TERM = "term by term"
    GENERIC_MATRIX = "generic matrix"


@dataclass(frozen=True)
class Claim:
    """One identity of the paper, its location and the function that proves it.

    ``name`` is unique: the paper key ``equation`` alone, ``<equation>/<variant>`` when
    several claims share the key, and ``<claim name>/control`` for a control.
    ``scope`` is the finite range or truncation the proof covers (empty when fully
    symbolic). ``control`` marks a deliberately false identity, which must not be
    provable; ``fast`` marks a claim cheap enough for the pytest suite; ``tested_by``
    names the tests under ``tests/`` that check the same identity numerically.
    """

    name: str
    equation: str
    section: str
    style: Style
    scope: str
    statement: str
    check: Callable[[], bool]
    control: bool = False
    fast: bool = False
    tested_by: tuple[str, ...] = ()

    @property
    def tier(self) -> str:
        """``control``, ``fast`` or ``full``: the README's tier column."""
        if self.control:
            return "control"
        return "fast" if self.fast else "full"


def function_name(name: str) -> str:
    """The Python name of the function proving the claim called ``name``."""
    return name.replace("/", "__").replace("-", "_")


def first_paragraph(docstring: str | None) -> str:
    """The first paragraph of ``docstring``, its lines joined by single spaces."""
    if not docstring:
        return ""
    paragraph = inspect.cleandoc(docstring).split("\n\n", maxsplit=1)[0]
    return " ".join(paragraph.split())


def claim(
    *,
    name: str,
    equation: str,
    section: str,
    style: Style,
    scope: str = "",
    control: bool = False,
    fast: bool = False,
    tested_by: tuple[str, ...] = (),
) -> Callable[[Callable[[], bool]], Callable[[], bool]]:
    """Register a function as the proof of one identity (or, with ``control``, of a
    deliberately wrong one, to show the proofs can fail).

    :raises ValueError: when ``name`` is taken, the function is not named after it, a
        control's name does not end in ``/control`` (or a claim's does), or the
        function has no docstring.
    """

    def register(function: Callable[[], bool]) -> Callable[[], bool]:
        if any(item.name == name for item in CLAIMS):
            raise ValueError(f"claim name {name!r} is registered twice")
        if function.__name__ != function_name(name):
            raise ValueError(
                f"the proof of {name!r} must be named {function_name(name)!r}, "
                f"not {function.__name__!r}"
            )
        if control != name.endswith(CONTROL_SUFFIX):
            raise ValueError(
                f"{name!r}: exactly the controls end their name in {CONTROL_SUFFIX!r}"
            )
        statement = first_paragraph(function.__doc__)
        if not statement:
            raise ValueError(f"the proof of {name!r} has no docstring")
        CLAIMS.append(
            Claim(
                name=name,
                equation=equation,
                section=section,
                style=style,
                scope=scope,
                statement=statement,
                check=function,
                control=control,
                fast=fast,
                tested_by=tested_by,
            )
        )
        return function

    return register
