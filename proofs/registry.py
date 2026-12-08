"""A tiny registry: every proof is a function returning ``True`` when its identity holds."""

from collections.abc import Callable
from dataclasses import dataclass

CLAIMS: list["Claim"] = []


@dataclass(frozen=True)
class Claim:
    """One identity of the paper, its location and the function that proves it.

    ``control`` marks a deliberately false identity, which must not be provable;
    ``fast`` marks a claim cheap enough for the pytest suite.
    """

    equation: str
    section: str
    statement: str
    check: Callable[[], bool]
    control: bool = False
    fast: bool = False


def claim(
    *,
    equation: str,
    section: str,
    statement: str,
    control: bool = False,
    fast: bool = False,
) -> Callable[[Callable[[], bool]], Callable[[], bool]]:
    """Register a function as the proof of one identity (or, with ``control``, of a
    deliberately wrong one, to show the proofs can fail)."""

    def register(function: Callable[[], bool]) -> Callable[[], bool]:
        CLAIMS.append(
            Claim(
                equation=equation,
                section=section,
                statement=statement,
                check=function,
                control=control,
                fast=fast,
            )
        )
        return function

    return register
