"""Tests for ``pypft.cache``: its directory, its files and clearing it."""

import sys
from pathlib import Path

import numpy as np
import pytest

from pypft import cache
from pypft.cache import (
    CACHE_APP_NAME,
    CACHE_DIRECTORY_VARIABLE,
    CacheWarning,
    cache_directory,
    clear_cache,
    load_arrays,
    store_arrays,
)

NAMESPACE = "test"
KEY = (3, 0.1, None, (2, 1.5))


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the cache at a fresh directory."""
    target = tmp_path / "cache"
    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(target))
    return target


# ======================================================================================
# The directory
# ======================================================================================


def test_variable_replaces_the_directory(directory: Path) -> None:
    assert cache_directory() == directory


@pytest.mark.parametrize(
    ("platform", "variables", "expected"),
    [
        (
            "win32",
            {"LOCALAPPDATA": "C:/local"},
            Path("C:/local", CACHE_APP_NAME, "Cache"),
        ),
        ("darwin", {}, Path("~", "Library", "Caches", CACHE_APP_NAME)),
        ("linux", {"XDG_CACHE_HOME": "/xdg"}, Path("/xdg", CACHE_APP_NAME)),
        ("linux", {}, Path("~", ".cache", CACHE_APP_NAME)),
    ],
)
def test_platform_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform: str,
    variables: dict[str, str],
    expected: Path,
) -> None:
    monkeypatch.delenv(CACHE_DIRECTORY_VARIABLE, raising=False)
    for name in ("LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    resolved = Path(str(expected).replace("~", str(tmp_path), 1))
    assert cache_directory() == resolved


def test_clear_cache_deletes_the_directory(directory: Path) -> None:
    store_arrays(namespace=NAMESPACE, key=KEY, arrays={"a": np.arange(3)})
    assert directory.is_dir()
    clear_cache()
    assert not directory.exists()


def test_clear_cache_without_a_directory(directory: Path) -> None:
    clear_cache()
    assert not directory.exists()


# ======================================================================================
# Files
# ======================================================================================


def test_stored_arrays_read_back(directory: Path) -> None:
    arrays = {"real": np.linspace(0, 1, 5), "complex": np.array([1 + 2j, 3j])}
    store_arrays(namespace=NAMESPACE, key=KEY, arrays=arrays)
    loaded = load_arrays(namespace=NAMESPACE, key=KEY)
    assert loaded is not None
    assert set(loaded) == set(arrays)
    for name, value in arrays.items():
        np.testing.assert_array_equal(loaded[name], value)
    assert not list(directory.rglob(f"*{cache.PART_SUFFIX}"))


def test_missing_key_reads_nothing(directory: Path) -> None:
    store_arrays(namespace=NAMESPACE, key=KEY, arrays={"a": np.arange(3)})
    assert load_arrays(namespace=NAMESPACE, key=KEY + (1,)) is None
    assert load_arrays(namespace="other", key=KEY) is None


def test_another_version_reads_nothing(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_arrays(namespace=NAMESPACE, key=KEY, arrays={"a": np.arange(3)})
    monkeypatch.setattr(cache, "_package_version", lambda: "0.0.0")
    assert load_arrays(namespace=NAMESPACE, key=KEY) is None


def test_unreadable_file_warns_and_reads_nothing(directory: Path) -> None:
    store_arrays(namespace=NAMESPACE, key=KEY, arrays={"a": np.arange(3)})
    (path,) = directory.rglob(f"*{cache.CACHE_SUFFIX}")
    path.write_bytes(b"not an npz file")
    with pytest.warns(CacheWarning, match="could not read"):
        assert load_arrays(namespace=NAMESPACE, key=KEY) is None


def test_unwritable_directory_warns(directory: Path) -> None:
    # A file where the namespace's directory should be.
    directory.mkdir()
    (directory / NAMESPACE).write_text("blocking")
    with pytest.warns(CacheWarning, match="could not write"):
        store_arrays(namespace=NAMESPACE, key=KEY, arrays={"a": np.arange(3)})
