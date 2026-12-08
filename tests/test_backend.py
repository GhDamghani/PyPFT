"""Tests for ``pypft.backend``, the array-API seam."""

import sys

import numpy as np
import pytest

from pypft import backend

from .backends import NON_NUMPY_BACKENDS, over_backends, to_library


def test_a_numpy_array_uses_numpy_itself():
    """A NumPy input never goes through ``array-api-compat``."""
    values = np.zeros(shape=3)

    assert backend.array_namespace(value=values) is np
    assert backend.device(value=values) == backend.NUMPY_DEVICE


def test_a_numpy_array_needs_no_optional_package(monkeypatch):
    """Without ``array-api-compat``, NumPy still works."""
    monkeypatch.setitem(sys.modules, "array_api_compat", None)
    values = np.zeros(shape=3)

    backend.type_is_array(value=values)
    assert backend.array_namespace(value=values) is np


@over_backends(names=NON_NUMPY_BACKENDS)
def test_another_library_needs_array_api_compat(monkeypatch, library):
    """A non-NumPy array without ``array-api-compat`` names the extra to install."""
    values = to_library(values=np.zeros(shape=2), library=library)
    monkeypatch.setitem(sys.modules, "array_api_compat", None)

    with pytest.raises(backend.BackendUnavailableError, match=backend.GPU_EXTRA):
        backend.array_namespace(value=values)


@over_backends(names=NON_NUMPY_BACKENDS)
def test_another_library_gets_its_own_namespace(library):
    """The namespace of a non-NumPy array is its own library's, never NumPy."""
    values = to_library(values=np.zeros(shape=2), library=library)

    backend.type_is_array(value=values)
    assert backend.array_namespace(value=values) is not np


@pytest.mark.parametrize(argnames="value", argvalues=[[1.0, 2.0], 3.0, "array"])
def test_type_is_array_rejects_a_non_array(value):
    """A list, a scalar or a string is not an array."""
    with pytest.raises(TypeError, match="array-API"):
        backend.type_is_array(value=value)


@over_backends()
def test_from_numpy_copies_into_the_namespace_dtype_and_device(library):
    """A plan's NumPy array lands in the target namespace, dtype and device."""
    like = to_library(values=np.zeros(shape=2), library=library)
    namespace = backend.array_namespace(value=like)

    copy = backend.from_numpy(
        value=np.arange(3.0),
        namespace=namespace,
        device=backend.device(value=like),
        dtype=namespace.complex128,
    )

    assert backend.array_namespace(value=copy) is namespace
    assert copy.dtype == namespace.complex128
    assert backend.device(value=copy) == backend.device(value=like)
