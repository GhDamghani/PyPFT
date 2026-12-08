"""Parametrization over every array library an array-API path runs on.

NumPy always runs. ``array_api_strict`` (a dev dependency) is the CPU stand-in for
every other library: a minimal, strictly standard namespace, so a call outside the
array API fails there even where NumPy would accept it. CuPy and PyTorch run when
importable and are skipped otherwise, never expected to fail.

``over_backends`` parametrizes a test's ``library`` argument by library name;
``to_library``/``to_numpy`` move test data in and out.
"""

import importlib.util
from typing import Any

import numpy as np
import pytest

#: The argument name every backend-parametrized test uses.
BACKEND_ARGNAME = "library"

NUMPY = "numpy"
ARRAY_API_STRICT = "array_api_strict"
CUPY = "cupy"
TORCH = "torch"

#: Every library, NumPy first. PyTorch precedes CuPy: on Windows, PyTorch's complex
#: CUDA matmul crashes the process once CuPy has loaded its own CUDA libraries first
#: (PyTorch 2.14.1+cu130 with cupy-cuda13x 14.2.0), a conflict between the two
#: packages' bundled CUDA libraries that this order avoids.
BACKENDS = (NUMPY, ARRAY_API_STRICT, TORCH, CUPY)

#: The libraries other than NumPy, which reach PyPFT through ``array-api-compat``.
NON_NUMPY_BACKENDS = BACKENDS[1:]


def _available(name: str) -> bool:
    """Tell whether library ``name`` is importable."""
    return name == NUMPY or importlib.util.find_spec(name) is not None


def backend_params(names: tuple[str, ...] = BACKENDS) -> list:
    """Every library in ``names`` as a ``pytest.param``, skipped when missing."""
    return [
        pytest.param(
            name,
            id=name,
            marks=pytest.mark.skipif(
                condition=not _available(name), reason=f"{name} is not installed"
            ),
        )
        for name in names
    ]


def over_backends(names: tuple[str, ...] = BACKENDS) -> pytest.MarkDecorator:
    """Parametrize a test's ``library`` argument over the libraries in ``names``."""
    return pytest.mark.parametrize(
        argnames=BACKEND_ARGNAME, argvalues=backend_params(names=names)
    )


def to_library(values: np.ndarray, *, library: str) -> Any:
    """Copy a NumPy array into ``library``, on its default device."""
    if library == NUMPY:
        return values
    module = importlib.import_module(library)
    if library == TORCH:
        device = "cuda" if module.cuda.is_available() else "cpu"
        return module.asarray(values, device=device)
    return module.asarray(values)


def to_numpy(values: Any) -> np.ndarray:
    """Copy an array of any library back to a NumPy array on the CPU."""
    if isinstance(values, np.ndarray):
        return values
    if hasattr(values, "get"):  # CuPy
        return values.get()
    if hasattr(values, "cpu"):  # PyTorch
        return values.cpu().numpy()
    return np.asarray(values)
