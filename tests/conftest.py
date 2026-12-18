"""Shared pytest configuration and constants.

Every OS in CI (``windows-latest``/``ubuntu-latest``/``macos-latest``) runs headless, with
no display server available for an interactive backend (e.g. ``TkAgg``) to attach to.
``pypft.viz``'s tests are the first in this suite to actually create ``matplotlib``
figures, so the backend must be forced once, before any test module imports
``matplotlib.pyplot``.

``NOTEBOOK_PATHS`` is shared by the notebook style and backend-mention lints.

The disk cache (``pypft.cache``) points at a temporary directory for the whole
session, deleted at its end, so the suite neither reads nor fills the user's cache.
"""

import os
import shutil
import tempfile
from pathlib import Path

import matplotlib

from pypft.cache import CACHE_DIRECTORY_VARIABLE

matplotlib.use("Agg")

_SESSION_CACHE_DIRECTORY = tempfile.mkdtemp(prefix="pypft-test-cache-")
os.environ[CACHE_DIRECTORY_VARIABLE] = _SESSION_CACHE_DIRECTORY


def pytest_unconfigure() -> None:
    """Delete the session's disk cache."""
    shutil.rmtree(path=_SESSION_CACHE_DIRECTORY, ignore_errors=True)


# ========================================================================================
# Constants
# ========================================================================================

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"

#: Every tutorial notebook: the notebook style rules (``test_notebook_style.py``) and
#: the backend-mention rule (``test_no_backend_mentions.py``) are enforced on each.
NOTEBOOK_PATHS = tuple(sorted(NOTEBOOKS_DIR.glob(pattern="*.ipynb")))
