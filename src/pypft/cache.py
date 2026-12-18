r"""The disk cache of expensive, parameter-determined arrays.

Building a plan computes arrays that depend only on its parameters: the Bessel
kernels of the discrete Hankel transform (``pypft.dht``'s cached strategies) and
the prolates and fits of a ``pypft.prolate.ProlatePlan``. They are stored once, as
``.npz`` files (``allow_pickle=False``) under ``cache_directory()``, and read back
by every later build with the same parameters, in this process or another.

The cache is on by default. Its directory is the platform's per-user cache
directory followed by ``CACHE_APP_NAME``, or the ``CACHE_DIRECTORY_VARIABLE``
environment variable when it is set:

- Windows: ``%LOCALAPPDATA%\pypft\Cache``;
- macOS: ``~/Library/Caches/pypft``;
- elsewhere: ``$XDG_CACHE_HOME/pypft``, ``~/.cache/pypft`` without it.

``clear_cache()`` deletes it. A file is keyed by a hash of its namespace, its
parameters, the installed ``pypft`` version and ``CACHE_FORMAT_VERSION``, so a new
release never reads an older release's arrays. A file is written to a temporary
``.part`` file in the same directory and renamed when complete, so a reader never
sees a partial file. A cache that cannot be read or written warns
``CacheWarning`` and the arrays are computed as if it were empty.
"""

import hashlib
import os
import shutil
import sys
import tempfile
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

__all__ = [
    "CACHE_APP_NAME",
    "CACHE_DIRECTORY_VARIABLE",
    "CACHE_FORMAT_VERSION",
    "CacheWarning",
    "cache_directory",
    "clear_cache",
]

#: The directory name under the platform's per-user cache directory.
CACHE_APP_NAME = "pypft"
#: An environment variable that, when set, replaces the default cache directory.
CACHE_DIRECTORY_VARIABLE = "PYPFT_CACHE_DIR"
#: Raised whenever the layout of a cached file changes, so no older file is read.
CACHE_FORMAT_VERSION = 1
#: The suffix of a cached file, and of a file being written.
CACHE_SUFFIX = ".npz"
PART_SUFFIX = ".part"
#: The version recorded in the key when ``pypft`` is not installed as a package.
UNKNOWN_VERSION = "unknown"
#: ``warnings.warn``'s stacklevel pointing at the code that asked for the arrays.
_WARNING_STACKLEVEL = 3


class CacheWarning(UserWarning):
    """The disk cache could not be read or written; the arrays were computed."""


def cache_directory() -> Path:
    """Return the directory of the disk cache, whether or not it exists yet.

    :returns: ``CACHE_DIRECTORY_VARIABLE``'s value when set, else the platform's
        per-user cache directory followed by ``CACHE_APP_NAME``.
    :rtype: pathlib.Path

    """
    override = os.environ.get(CACHE_DIRECTORY_VARIABLE)
    if override:
        return Path(override)
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / CACHE_APP_NAME / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / CACHE_APP_NAME
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / CACHE_APP_NAME


def clear_cache() -> None:
    """Delete the disk cache's directory and everything in it.

    Nothing happens when the directory does not exist. The next build recomputes
    and stores its arrays.

    :raises OSError: If a file in the directory cannot be deleted.

    """
    directory = cache_directory()
    if directory.exists():
        shutil.rmtree(path=directory)


def _package_version() -> str:
    """Return the installed ``pypft`` version, or ``UNKNOWN_VERSION``."""
    try:
        return version(CACHE_APP_NAME)
    except PackageNotFoundError:
        return UNKNOWN_VERSION


def _path(namespace: str, key: tuple[object, ...]) -> Path:
    """Return the file of ``key`` in ``namespace``'s subdirectory."""
    text = repr((namespace, _package_version(), CACHE_FORMAT_VERSION, key))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return cache_directory() / namespace / f"{digest}{CACHE_SUFFIX}"


def load_arrays(
    namespace: str, key: tuple[object, ...]
) -> dict[str, np.ndarray] | None:
    """Return the arrays stored under ``key``, or ``None`` when there are none.

    :param namespace: The subdirectory, one per kind of array.
    :type namespace: str
    :param key: The parameters the arrays depend on: ints, floats, strings,
        ``None`` and tuples of them, whose ``repr`` is exact.
    :type key: tuple[object, ...]
    :returns: The arrays by name, or ``None``.
    :rtype: dict[str, np.ndarray] | None

    """
    path = _path(namespace=namespace, key=key)
    if not path.is_file():
        return None
    try:
        with np.load(file=path, allow_pickle=False) as stored:
            return {name: stored[name] for name in stored.files}
    except (OSError, ValueError) as error:
        warnings.warn(
            f"could not read the cached file {path} ({error}); computing instead",
            CacheWarning,
            stacklevel=_WARNING_STACKLEVEL,
        )
        return None


def store_arrays(
    namespace: str, key: tuple[object, ...], arrays: dict[str, np.ndarray]
) -> None:
    """Store ``arrays`` under ``key``; warn ``CacheWarning`` if it cannot.

    :param namespace: The subdirectory, one per kind of array.
    :type namespace: str
    :param key: See ``load_arrays``.
    :type key: tuple[object, ...]
    :param arrays: The arrays by name.
    :type arrays: dict[str, np.ndarray]

    """
    path = _path(namespace=namespace, key=key)
    part = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            suffix=PART_SUFFIX, prefix=path.stem, dir=path.parent
        )
        part = Path(name)
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(src=part, dst=path)
    except OSError as error:
        if part is not None:
            part.unlink(missing_ok=True)
        warnings.warn(
            f"could not write the cached file {path} ({error}); it is recomputed "
            "on the next build",
            CacheWarning,
            stacklevel=_WARNING_STACKLEVEL,
        )
