"""Static types of the array API that ``pypft.backend``'s apply code is written against.

``pypft.backend.array_namespace`` returns either ``numpy`` itself or
``array-api-compat``'s namespace for another library. Neither carries per-function
types a type checker can read through a plain module type, so this module states
them as protocols: ``Array``, the array operations the apply code uses, and
``ArrayNamespace``, the namespace functions it calls. Each lists only what PyPFT's
apply code uses, with the array API standard's signatures, and grows with it.

The ``numpy`` module (2.0 or newer) satisfies ``ArrayNamespace`` structurally, and
NumPy's and ``array_api_strict``'s arrays satisfy ``Array``, which
``tests/test_backend_typing.py`` has the type checker confirm. A parameter NumPy's
own types restrict to an ``ndarray`` is typed ``Any`` here, so that NumPy still
conforms. The protocols have no run-time role: nothing is checked against them
when a plan is applied.
"""

from typing import Any, Final, Literal, Protocol

import numpy as np


class Array(Protocol):
    """An array of any array-API library, as far as PyPFT's apply code uses it."""

    @property
    def shape(self) -> tuple[Any, ...]:
        """The array's shape; a lazy library may leave sizes ``None``."""
        ...

    @property
    def ndim(self) -> int:
        """The number of axes."""
        ...

    @property
    def dtype(self) -> Any:
        """The array's dtype, an object of its own library."""
        ...

    def __array__(self) -> np.ndarray:
        """Convert to a NumPy array.

        Every array library defines it, CuPy's only to refuse implicit copies to
        the host; it is listed so that NumPy's function types accept an ``Array``.
        """
        ...

    def __float__(self) -> float:
        """Convert a zero-dimensional array to a Python ``float``."""
        ...

    def __getitem__(self, key: Any, /) -> Any:
        """Index the array."""
        ...

    def __add__(self, other: Any, /) -> Any:
        """Add elementwise."""
        ...

    def __radd__(self, other: Any, /) -> Any:
        """Add elementwise, reflected."""
        ...

    def __sub__(self, other: Any, /) -> Any:
        """Subtract elementwise."""
        ...

    def __rsub__(self, other: Any, /) -> Any:
        """Subtract elementwise, reflected."""
        ...

    def __mul__(self, other: Any, /) -> Any:
        """Multiply elementwise."""
        ...

    def __rmul__(self, other: Any, /) -> Any:
        """Multiply elementwise, reflected."""
        ...

    def __truediv__(self, other: Any, /) -> Any:
        """Divide elementwise."""
        ...

    def __rtruediv__(self, other: Any, /) -> Any:
        """Divide elementwise, reflected."""
        ...

    def __pow__(self, other: Any, /) -> Any:
        """Raise to a power elementwise."""
        ...

    def __neg__(self) -> Any:
        """Negate elementwise."""
        ...

    def __matmul__(self, other: Any, /) -> Any:
        """Multiply as matrices."""
        ...

    def __gt__(self, other: Any, /) -> Any:
        """Compare elementwise."""
        ...

    def __lt__(self, other: Any, /) -> Any:
        """Compare elementwise."""
        ...


class FFTNamespace(Protocol):
    """The array API's ``fft`` extension, as far as PyPFT uses it."""

    def fft(
        self,
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """``fft.fft``: the one-dimensional discrete Fourier transform."""
        ...

    def ifft(
        self,
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """``fft.ifft``: the one-dimensional inverse discrete Fourier transform."""
        ...


class ArrayNamespace(Protocol):
    """An array-API namespace, as far as PyPFT's apply code uses it.

    The dtypes are typed ``Any``: each library has its own dtype objects. Its
    attributes are ``Final`` so that a module, whose attributes a type checker sees
    as mutable, can satisfy it.
    """

    #: The ``float64`` dtype.
    float64: Final[Any]

    #: The ``complex128`` dtype.
    complex128: Final[Any]

    #: The ``int64`` dtype.
    int64: Final[Any]

    #: The ``fft`` extension.
    fft: Final[FFTNamespace]

    def abs(self, x: Array, /) -> Array:
        """``abs``: the elementwise absolute value."""
        ...

    def all(self, x: Array, /) -> object:
        """``all`` over every axis: whether every element is true.

        Typed ``object``, NumPy's ``bool`` scalar included: it is only tested with
        ``bool``.
        """
        ...

    def any(self, x: Array, /) -> object:
        """``any`` over every axis: whether some element is true.

        Typed ``object``, NumPy's ``bool`` scalar included: it is only tested with
        ``bool``.
        """
        ...

    def asarray(self, obj: Any, /, *, dtype: Any = None, device: Any = None) -> Array:
        """``asarray``: convert ``obj`` to an array of ``dtype`` on ``device``."""
        ...

    def astype(self, x: Any, dtype: Any, /, *, copy: bool = True) -> Array:
        """``astype``: copy ``x``, an ``Array``, to ``dtype``.

        ``x`` is typed ``Any``: NumPy's own types take an ``ndarray`` only.
        """
        ...

    def concat(self, arrays: tuple[Array, ...], /, *, axis: int | None = 0) -> Array:
        """``concat``: join arrays along an existing axis."""
        ...

    def conj(self, x: Array, /) -> Array:
        """``conj``: the elementwise complex conjugate."""
        ...

    def expand_dims(self, x: Array, /, *, axis: int) -> Array:
        """``expand_dims``: insert an axis of size one at ``axis``."""
        ...

    def isfinite(self, x: Array, /) -> Array:
        """``isfinite``: whether each element is finite."""
        ...

    def matmul(self, x1: Array, x2: Array, /) -> Array:
        """``matmul``: the matrix product, batched over leading axes."""
        ...

    def max(self, x: Array, /) -> Array:
        """``max`` over every axis: the largest element."""
        ...

    def moveaxis(
        self,
        x: Any,
        source: int | tuple[int, ...],
        destination: int | tuple[int, ...],
        /,
    ) -> Array:
        """``moveaxis``: move ``x``'s axes ``source`` to positions ``destination``.

        ``x``, an ``Array``, is typed ``Any``: NumPy's own types take an ``ndarray``
        only.
        """
        ...

    def ones_like(self, x: Array, /) -> Array:
        """``ones_like``: ones of ``x``'s shape, dtype and device."""
        ...

    def permute_dims(self, x: Array, axes: tuple[int, ...], /) -> Array:
        """``permute_dims``: reorder the axes."""
        ...

    def real(self, x: Array, /) -> Array:
        """``real``: the elementwise real part."""
        ...

    def reshape(self, x: Array, shape: tuple[int, ...], /) -> Array:
        """``reshape``: the same elements in a new shape."""
        ...

    def roll(self, x: Array, /, shift: int, *, axis: int | None = None) -> Array:
        """``roll``: shift elements cyclically along ``axis``."""
        ...

    def sqrt(self, x: Array, /) -> Array:
        """``sqrt``: the elementwise square root."""
        ...

    def sum(self, x: Array, /, *, axis: int) -> Array:
        """``sum``: the sum along ``axis``."""
        ...

    def take(self, x: Array, indices: Array, /, *, axis: int | None = None) -> Array:
        """``take``: the elements at ``indices`` along ``axis``."""
        ...

    def where(self, condition: Array, x1: Array, x2: Array, /) -> Array:
        """``where``: ``x1`` where ``condition`` is true, else ``x2``."""
        ...

    def zeros(
        self, shape: tuple[int, ...], *, dtype: Any = None, device: Any = None
    ) -> Array:
        """``zeros``: an array of zeros of ``shape``, ``dtype`` and ``device``."""
        ...

    def zeros_like(self, x: Array, /) -> Array:
        """``zeros_like``: zeros of ``x``'s shape, dtype and device."""
        ...
