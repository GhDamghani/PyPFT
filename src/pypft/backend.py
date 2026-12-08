"""The array-API seam: which array library a call's input belongs to.

PyPFT builds every plan on the CPU, in ``float64`` NumPy arrays: Bessel zeros,
kernels and weights come from SciPy, which has no other backend. Applying a plan
is different: its arithmetic (batched ``matmul``, broadcasting, axis moves) is
written against the array API standard, so the same apply function runs on any
array library that implements it -- NumPy, CuPy, PyTorch, JAX -- on the input's
own device. The plan's arrays are copied to that namespace and device once and
cached there by the caller.

A NumPy input never leaves NumPy: ``array_namespace`` returns ``numpy`` itself,
with nothing optional imported, so the CPU path is unchanged. Any other array
needs the optional ``array-api-compat`` package, installed by PyPFT's ``gpu``
extra (``pip install "pypft[gpu]"``); the array library itself (CuPy, PyTorch)
is the caller's own choice and is never a PyPFT dependency.

Rule for an apply function written against this seam: no ``np.`` call on its
input or its result, only ``xp.``, where ``xp = array_namespace(values)``.
"""

from collections.abc import Hashable
from types import ModuleType
from typing import Any

import numpy as np

#: The optional extra that installs ``array-api-compat``.
GPU_EXTRA = "gpu"

#: The device key of a NumPy array: NumPy arrays live on the CPU only.
NUMPY_DEVICE = "cpu"


class BackendUnavailableError(ImportError):
    """Raised for a non-NumPy array when ``array-api-compat`` is not installed."""


def _array_api_compat() -> ModuleType:
    """Import ``array-api-compat``, or explain how to install it.

    :returns: The ``array_api_compat`` module.
    :rtype: ModuleType
    :raises BackendUnavailableError: If ``array-api-compat`` is not installed.

    """
    try:
        import array_api_compat
    except ImportError as error:
        raise BackendUnavailableError(
            "a non-NumPy array needs the optional array-api-compat package: "
            f'install it with pip install "pypft[{GPU_EXTRA}]"'
        ) from error
    return array_api_compat


def is_numpy_array(value: Any) -> bool:
    """Tell whether ``value`` is a NumPy array.

    :param value: Any object.
    :type value: Any
    :returns: ``True`` if ``value`` is a ``numpy.ndarray``.
    :rtype: bool

    """
    return isinstance(value, np.ndarray)


def type_is_array(value: Any) -> None:
    """Type-validator for an array of any array-API library.

    A NumPy array always passes. Any other object passes only when
    ``array-api-compat`` recognizes it as an array of a supported library.

    :param value: The value to be validated.
    :type value: Any
    :raises TypeError: If ``value`` is not an array.
    :raises BackendUnavailableError: If ``value`` is not a NumPy array and
        ``array-api-compat`` is not installed.

    """
    if is_numpy_array(value):
        return
    if not _array_api_compat().is_array_api_obj(value):
        raise TypeError(
            "value must be an array of an array-API library, got "
            f"{type(value).__name__}"
        )


def array_namespace(value: Any) -> ModuleType:
    """Return the array namespace ``value``'s arithmetic is written against.

    :param value: An array, already type-validated by ``type_is_array``.
    :type value: Any
    :returns: ``numpy`` for a NumPy array; otherwise ``array-api-compat``'s
        namespace for ``value``'s library.
    :rtype: ModuleType
    :raises BackendUnavailableError: If ``value`` is not a NumPy array and
        ``array-api-compat`` is not installed.

    """
    if is_numpy_array(value):
        return np
    return _array_api_compat().array_namespace(value)


def device(value: Any) -> Hashable:
    """Return the device ``value`` lives on, usable as a cache key.

    :param value: An array, already type-validated by ``type_is_array``.
    :type value: Any
    :returns: ``NUMPY_DEVICE`` for a NumPy array; otherwise ``value``'s own
        device object.
    :rtype: Hashable
    :raises BackendUnavailableError: If ``value`` is not a NumPy array and
        ``array-api-compat`` is not installed.

    """
    if is_numpy_array(value):
        return NUMPY_DEVICE
    return _array_api_compat().device(value)


def from_numpy(
    value: np.ndarray, *, namespace: ModuleType, device: Hashable, dtype: Any
) -> Any:
    """Copy a plan's NumPy array into ``namespace`` on ``device``.

    :param value: The NumPy array to copy.
    :type value: np.ndarray
    :param namespace: The target array namespace, from ``array_namespace``.
    :type namespace: ModuleType
    :param device: The target device, from ``device``.
    :type device: Hashable
    :param dtype: The target dtype, a member of ``namespace``.
    :type dtype: Any
    :returns: The copy.
    :rtype: Any

    """
    if namespace is np:
        # NumPy before 2.0 takes no device argument; its only device is the CPU.
        return np.asarray(value, dtype=dtype)
    return namespace.asarray(value, dtype=dtype, device=device)
