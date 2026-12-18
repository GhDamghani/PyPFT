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

``ArrayNamespace`` and ``Array`` are that namespace's and its arrays' static types:
protocols listing the functions and operations the apply code uses, with the
array API standard's signatures, so a type checker checks every ``xp.`` call.
"""

from collections.abc import Hashable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import numpy as np

from pypft._array_api import Array, ArrayNamespace, FFTNamespace

__all__ = [
    "Array",
    "ArrayNamespace",
    "BackendUnavailableError",
    "Device",
    "FFTNamespace",
    "GPU_EXTRA",
    "NUMPY_DEVICE",
    "array_namespace",
    "device",
    "from_numpy",
    "is_numpy_array",
    "type_is_array",
]

#: The optional extra that installs ``array-api-compat``.
GPU_EXTRA = "gpu"


@dataclass(frozen=True)
class Device:
    """The device an array lives on, hashable whatever its library.

    Equal and hashed by ``key`` alone, so it can key a cache of per-device
    copies; ``native`` is the library's own device object, passed back to that
    library. Some libraries' device objects are not hashable (CuPy's), so the
    key falls back to the object's type and ``repr``.

    :param key: A hashable identity of the device.
    :type key: Hashable
    :param native: The library's own device object.
    :type native: Any
    """

    key: Hashable
    native: Any = field(compare=False, hash=False)

    @classmethod
    def of(cls, native: Any) -> "Device":
        """Wrap a library's device object.

        :param native: The library's own device object.
        :type native: Any
        :returns: The wrapped device.
        :rtype: Device

        """
        try:
            hash(native)
        except TypeError:
            return cls(key=(type(native).__qualname__, repr(native)), native=native)
        return cls(key=native, native=native)


#: The device of every NumPy array: NumPy arrays live on the CPU only.
NUMPY_DEVICE = Device(key="cpu", native="cpu")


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


def array_namespace(value: Any) -> ArrayNamespace:
    """Return the array namespace ``value``'s arithmetic is written against.

    :param value: An array, already type-validated by ``type_is_array``.
    :type value: Any
    :returns: ``numpy`` for a NumPy array; otherwise ``array-api-compat``'s
        namespace for ``value``'s library.
    :rtype: ArrayNamespace
    :raises BackendUnavailableError: If ``value`` is not a NumPy array and
        ``array-api-compat`` is not installed.

    """
    if is_numpy_array(value):
        return np
    # array-api-compat is untyped: its namespace is trusted to be one.
    namespace: ArrayNamespace = _array_api_compat().array_namespace(value)
    return namespace


def device(value: Any) -> Device:
    """Return the device ``value`` lives on, usable as a cache key.

    :param value: An array, already type-validated by ``type_is_array``.
    :type value: Any
    :returns: ``NUMPY_DEVICE`` for a NumPy array; otherwise ``value``'s own
        device, wrapped.
    :rtype: Device
    :raises BackendUnavailableError: If ``value`` is not a NumPy array and
        ``array-api-compat`` is not installed.

    """
    if is_numpy_array(value):
        return NUMPY_DEVICE
    return Device.of(native=_array_api_compat().device(value))


def from_numpy(
    value: np.ndarray, *, namespace: ArrayNamespace, device: Device, dtype: Any
) -> Array:
    """Copy a plan's NumPy array into ``namespace`` on ``device``.

    :param value: The NumPy array to copy.
    :type value: np.ndarray
    :param namespace: The target array namespace, from ``array_namespace``.
    :type namespace: ArrayNamespace
    :param device: The target device, from ``device``.
    :type device: Device
    :param dtype: The target dtype, a member of ``namespace``.
    :type dtype: Any
    :returns: The copy.
    :rtype: Array

    """
    return namespace.asarray(value, dtype=dtype, device=device.native)
