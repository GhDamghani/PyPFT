"""Access to the stored regression fixtures under ``tests/regression/``.

``scripts/make_regression_fixtures.py`` is the only code that computes them; it is
imported here as a module (``scripts/`` is not a package) so that tests read the
stored values and the slow tier recomputes them through the very same functions.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "make_regression_fixtures.py"
)


def _load_script() -> ModuleType:
    """Import ``scripts/make_regression_fixtures.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        name="make_regression_fixtures", location=_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module)
    return module


make_regression_fixtures = _load_script()
load_fixture = make_regression_fixtures.load_fixture
decode_complex = make_regression_fixtures.decode_complex
