"""``.zenodo.json`` describes the same software as ``CITATION.cff``.

Zenodo reads ``.zenodo.json`` when it archives a GitHub Release; these tests keep its
title, creators, license, keywords and description in step with ``CITATION.cff``.
"""

import json
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ZENODO_FILE = _REPO_ROOT / ".zenodo.json"
_CITATION_FILE = _REPO_ROOT / "CITATION.cff"

_TOP_LEVEL_SCALAR = r"^{key}:\s*(.+?)\s*$"
_ABSTRACT_PATTERN = re.compile(r"^abstract:\s*>-\n((?:  .*\n)+)", re.MULTILINE)
_AUTHORS_PATTERN = re.compile(r"^authors:\n((?:  .*\n)+)", re.MULTILINE)
_KEYWORDS_PATTERN = re.compile(r"^keywords:\n((?:  - .*\n)+)", re.MULTILINE)
_ALIAS_PATTERN = re.compile(r"alias:\s*(\S+)")


def _zenodo() -> dict:
    return json.loads(_ZENODO_FILE.read_text(encoding="utf-8"))


def _citation() -> str:
    return _CITATION_FILE.read_text(encoding="utf-8")


def _citation_scalar(key: str) -> str:
    match = re.search(_TOP_LEVEL_SCALAR.format(key=key), _citation(), re.MULTILINE)
    assert match is not None, f"{_CITATION_FILE.name} has no top-level {key!r}"
    return match.group(1)


def _citation_block(pattern: re.Pattern[str], name: str) -> str:
    match = pattern.search(_citation())
    assert match is not None, f"{_CITATION_FILE.name} has no {name!r} block"
    return match.group(1)


def test_zenodo_record_is_software() -> None:
    """The archived record is typed as software."""
    assert _zenodo()["upload_type"] == "software"


def test_zenodo_title_matches_citation() -> None:
    """Both files give the same title."""
    assert _zenodo()["title"] == _citation_scalar("title")


def test_zenodo_license_matches_citation() -> None:
    """Both files give the same SPDX license."""
    assert _zenodo()["license"] == _citation_scalar("license")


def test_zenodo_creators_match_citation_authors() -> None:
    """Zenodo's creators are ``CITATION.cff``'s authors, in order."""
    aliases = _ALIAS_PATTERN.findall(_citation_block(_AUTHORS_PATTERN, "authors"))
    assert [creator["name"] for creator in _zenodo()["creators"]] == aliases


def test_zenodo_keywords_match_citation() -> None:
    """Both files list the same keywords, in order."""
    block = _citation_block(_KEYWORDS_PATTERN, "keywords")
    keywords = [line.strip()[2:].strip() for line in block.splitlines()]
    assert _zenodo()["keywords"] == keywords


def test_zenodo_description_matches_citation_abstract() -> None:
    """Zenodo's description is ``CITATION.cff``'s folded abstract."""
    block = _citation_block(_ABSTRACT_PATTERN, "abstract")
    abstract = " ".join(line.strip() for line in block.splitlines())
    assert _zenodo()["description"] == abstract
