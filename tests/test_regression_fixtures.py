"""Tests for the stored regression fixtures and their generator.

Each family is recomputed once, in the slow tier, through the generator's own
``compute_*`` function and must match its stored file; fast tests elsewhere compare
the current code against the stored values.
"""

import json
from pathlib import Path

import pytest

from .fixture_store import load_fixture, make_regression_fixtures

_FAMILIES = sorted(make_regression_fixtures.FAMILIES)


@pytest.mark.parametrize("name", _FAMILIES)
def test_every_family_is_stored_with_its_name_and_version(name: str) -> None:
    stored = load_fixture(name)
    assert stored["family"] == name
    assert stored["pypft_version"]
    assert {"inputs", "values"} <= stored.keys()


def test_every_stored_file_belongs_to_a_family() -> None:
    stored = {
        path.name for path in make_regression_fixtures.FIXTURE_DIRECTORY.iterdir()
    }
    expected = {
        family.filename for family in make_regression_fixtures.FAMILIES.values()
    }
    assert stored == expected


@pytest.mark.slow
@pytest.mark.parametrize("name", _FAMILIES)
def test_recomputing_a_family_matches_its_stored_file(name: str) -> None:
    stored = load_fixture(name)
    computed = make_regression_fixtures.document(name)
    assert make_regression_fixtures.values_match(stored["inputs"], computed["inputs"])
    assert make_regression_fixtures.values_match(
        stored["values"],
        computed["values"],
        make_regression_fixtures.FAMILIES[name].rtol,
    )


def test_check_mode_reports_a_tampered_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(make_regression_fixtures, "FIXTURE_DIRECTORY", tmp_path)
    arguments = ["--family", "kernel_oracle"]
    assert make_regression_fixtures.main(argv=arguments) == 0
    assert make_regression_fixtures.main(argv=["--check", *arguments]) == 0

    path = tmp_path / make_regression_fixtures.FAMILIES["kernel_oracle"].filename
    document = json.loads(path.read_text(encoding="utf-8"))
    document["values"]["forward"]["real"][0][0] += 1e-6
    path.write_text(json.dumps(document), encoding="utf-8")
    assert make_regression_fixtures.main(argv=["--check", *arguments]) == 1


@pytest.mark.parametrize(
    ("stored", "computed", "expected"),
    [
        (1.0, 1.0 + 1e-12, True),
        (1.0, 1.0 + 1e-6, False),
        ({"a": [1, 2.0]}, {"a": [1, 2.0]}, True),
        ({"a": [1, 2.0]}, {"a": [1]}, False),
        ({"a": 1}, {"b": 1}, False),
        ("x", "x", True),
    ],
)
def test_values_match(stored, computed, expected) -> None:
    assert make_regression_fixtures.values_match(stored, computed) is expected
