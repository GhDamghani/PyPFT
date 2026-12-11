"""The operator's public functions and their shared validation."""

from enum import Enum, auto
from typing import Any

import numpy as np

from pypft.axes import DEFAULT_BATCH_AXIS, POLAR_SAMPLE_NDIM, _validate_batch_axis
from pypft.backend import array_namespace, is_numpy_array, type_is_array
from pypft.methods import PixelGrid, PolarSampleLayout
from pypft.utils.validators import (
    EnumValidator,
    FloatValidator,
    NumpyValidator,
)

from ._operator import BaseNufft, CufinufftNufft, FinufftNufft, NaiveNufft


class NufftImplementation(Enum):
    """Selectable strategies for the non-uniform discrete Fourier operator.

    ``NAIVE`` and ``FINUFFT`` take NumPy arrays; ``CUFINUFFT`` runs on a CUDA GPU
    and takes NumPy arrays, CuPy arrays and PyTorch CUDA tensors, returning the
    input's own library on its own device.
    """

    NAIVE = auto()
    FINUFFT = auto()
    CUFINUFFT = auto()


_IMPLEMENTATIONS: dict[NufftImplementation, type[BaseNufft]] = {
    NufftImplementation.NAIVE: NaiveNufft,
    NufftImplementation.FINUFFT: FinufftNufft,
    NufftImplementation.CUFINUFFT: CufinufftNufft,
}

DEFAULT_NUFFT_IMPLEMENTATION = NufftImplementation.FINUFFT
"""Picked by ``benchmarks/run_nufft_benchmarks.py`` at ``DEFAULT_TOLERANCE``, on a
128 x 128 image and a 128-ring x 128-spoke uniform polar trajectory: the forward
operator takes 6.0 ms with ``FINUFFT`` against ``NAIVE``'s 6.4 s, the adjoint 6.4 ms
against 7.1 s, a batch of 8 9.4 ms against 6.4 s, and the exponential sum at 16384
scattered points 7.4 ms against 7.0 s. ``NAIVE`` is the exact reference.

``CUFINUFFT`` is faster still on an RTX 5060 Ti (a batch of 8 in a CuPy array: the
forward operator 2.0 ms, the adjoint 3.4 ms, 10 least-squares iterations 48 ms,
against ``FINUFFT``'s 9.7 ms, 10.6 ms and 236 ms; PyTorch within 10% of CuPy; from
NumPy, through the copies, 3.8 ms, 4.3 ms and 112 ms), but needs ``cufinufft``, the
CUDA 12 runtime and a GPU, so it is never the default."""

DEFAULT_TOLERANCE = 1e-12
"""The relative accuracy requested of ``FINUFFT``: well below any reconstruction
error, and far above double precision's ``1e-16``, which ``finufft`` cannot reach."""


def kspace_points(layout: PolarSampleLayout) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Cartesian frequencies of a polar layout's samples.

    :param layout: The k-space samples.
    :type layout: pypft.methods.PolarSampleLayout
    :returns: ``(kx, ky)``, each ``(n_radial, n_angular)``: ``kx = r cos(angle)``,
        ``ky = r sin(angle)``, ``y`` growing by image row.
    :rtype: tuple[np.ndarray, np.ndarray]
    :raises TypeError: If ``layout`` is not a ``PolarSampleLayout``.

    """
    if not isinstance(layout, PolarSampleLayout):
        raise TypeError(
            f"layout must be a PolarSampleLayout, got {type(layout).__name__}"
        )
    radii = layout.radii
    angles = layout.angles[np.newaxis, :]
    return radii * np.cos(angles), radii * np.sin(angles)


def _type_is_pixel_grid(value: PixelGrid) -> None:
    """Type-validator for a ``PixelGrid``.

    :param value: The value to be validated.
    :type value: PixelGrid
    :raises TypeError: If ``value`` is not a ``PixelGrid``.

    """
    if not isinstance(value, PixelGrid):
        raise TypeError(f"grid must be a PixelGrid, got {type(value).__name__}")


def _validate_options(
    tolerance: float, implementation: NufftImplementation
) -> type[BaseNufft]:
    """Validate the shared options and resolve the strategy class."""
    FloatValidator.type_is_float(value=tolerance)
    FloatValidator.value_is_positive(value=tolerance)
    EnumValidator.type_is_enum(value=implementation)
    EnumValidator.value_is_enum_member(
        value=implementation, enum_class=NufftImplementation
    )
    return _IMPLEMENTATIONS[implementation]


def _columns(
    values: Any,
    shape: tuple[int, ...],
    name: str,
    batch_axis: int,
    strategy: type[BaseNufft],
) -> tuple[Any, bool]:
    """Validate a sample-or-batch array of ``shape`` and flatten it to columns.

    :returns: ``(points, batch)`` complex columns in ``values``' own library, and
        whether ``values`` is a batch.
    :raises TypeError: If ``values`` is not an array, or not a NumPy array for a
        strategy that takes NumPy arrays only.
    :raises ValueError: If ``values`` has the wrong rank, shape, batch axis, or is
        not finite.

    """
    type_is_array(value=values)
    if not is_numpy_array(value=values) and not strategy.takes_array_api:
        raise TypeError(
            f"{name} must be a NumPy array for this implementation, got "
            f"{type(values).__name__}; CUFINUFFT takes CuPy and PyTorch arrays"
        )
    # The rank and batch-axis rules depend on the shape alone.
    sizes = tuple(int(size) for size in values.shape)
    _validate_batch_axis(
        values=np.broadcast_to(np.empty(()), sizes), batch_axis=batch_axis
    )
    if sizes[:POLAR_SAMPLE_NDIM] != shape:
        raise ValueError(
            f"{name} must have sample shape {shape}, got {sizes[:POLAR_SAMPLE_NDIM]}"
        )
    batched = len(sizes) > POLAR_SAMPLE_NDIM
    if is_numpy_array(value=values):
        NumpyValidator.value_is_finite(value=values)
        columns = values.reshape(shape[0] * shape[1], -1).astype(complex, copy=False)
        return columns, batched
    xp = array_namespace(value=values)
    if not bool(xp.all(xp.isfinite(values))):
        raise ValueError(f"{name} must be finite")
    columns = xp.reshape(values, (shape[0] * shape[1], -1))
    return xp.astype(columns, xp.complex128), batched


def _samples(columns: Any, shape: tuple[int, ...], batched: bool) -> Any:
    """Reshape ``(points, batch)`` columns back to ``shape`` with an optional batch."""
    xp = array_namespace(value=columns)
    if batched:
        return xp.reshape(columns, shape + (columns.shape[1],))
    return xp.reshape(columns, shape)


def nufft_forward(
    image: Any,
    *,
    grid: PixelGrid,
    layout: PolarSampleLayout,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> Any:
    """Compute ``A f``, a pixel image's Fourier transform at k-space samples.

    :param image: The image, ``(height, width)`` or ``(height, width, batch)``, real
        or complex; a CuPy or PyTorch CUDA array with ``CUFINUFFT``.
    :type image: Any
    :param grid: The image's pixel grid.
    :type grid: pypft.methods.PixelGrid
    :param layout: Where the k-space samples sit, in radians per length unit.
    :type layout: pypft.methods.PolarSampleLayout
    :param batch_axis: The batch axis, after the sample axes.
    :type batch_axis: int
    :param tolerance: The relative accuracy requested of an approximation.
    :type tolerance: float
    :param implementation: The strategy computing the sums.
    :type implementation: NufftImplementation
    :returns: The k-space samples, ``(n_radial, n_angular[, batch])``, complex, in
        ``image``'s library and on its device.
    :rtype: Any
    :raises TypeError: If any argument has the wrong type, including a non-NumPy
        array with ``NAIVE`` or ``FINUFFT``.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` or
        ``cufinufft`` and it is not installed.

    """
    _type_is_pixel_grid(value=grid)
    kx, ky = kspace_points(layout=layout)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=image,
        shape=grid.shape,
        name="image",
        batch_axis=batch_axis,
        strategy=strategy,
    )
    samples = strategy.forward(
        image=columns, grid=grid, kx=kx.ravel(), ky=ky.ravel(), tolerance=tolerance
    )
    return _samples(columns=samples, shape=kx.shape, batched=batched)


def nufft_adjoint(
    values: Any,
    *,
    layout: PolarSampleLayout,
    grid: PixelGrid,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> Any:
    """``A^H c``: the adjoint of ``nufft_forward``, onto the pixels of ``grid``.

    ``A^H c (x_q) = h^2 sum_j c_j exp(+i k_j . x_q)``. Not an inverse: a
    reconstruction weights the samples first or solves a least-squares problem.

    :param values: The k-space samples, ``(n_radial, n_angular[, batch])``; a CuPy
        or PyTorch CUDA array with ``CUFINUFFT``.
    :type values: Any
    :param layout: Where the k-space samples sit, in radians per length unit.
    :type layout: pypft.methods.PolarSampleLayout
    :param grid: The image's pixel grid.
    :type grid: pypft.methods.PixelGrid
    :param batch_axis: The batch axis, after the sample axes.
    :type batch_axis: int
    :param tolerance: The relative accuracy requested of an approximation.
    :type tolerance: float
    :param implementation: The strategy computing the sums.
    :type implementation: NufftImplementation
    :returns: The image, ``(height, width[, batch])``, complex, in ``values``'
        library and on its device.
    :rtype: Any
    :raises TypeError: If any argument has the wrong type, including a non-NumPy
        array with ``NAIVE`` or ``FINUFFT``.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` or
        ``cufinufft`` and it is not installed.

    """
    _type_is_pixel_grid(value=grid)
    kx, ky = kspace_points(layout=layout)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=values,
        shape=kx.shape,
        name="values",
        batch_axis=batch_axis,
        strategy=strategy,
    )
    image = strategy.adjoint(
        values=columns, grid=grid, kx=kx.ravel(), ky=ky.ravel(), tolerance=tolerance
    )
    return _samples(columns=image, shape=grid.shape, batched=batched)


def nufft_exponential_sum(
    values: Any,
    *,
    layout: PolarSampleLayout,
    x: np.ndarray,
    y: np.ndarray,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> Any:
    """``sum_j c_j exp(+i k_j . x)`` at arbitrary image points.

    On a ``PixelGrid``'s own pixels, ``h^2`` times this is ``nufft_adjoint``.

    :param values: The k-space samples, ``(n_radial, n_angular[, batch])``; a CuPy
        or PyTorch CUDA array with ``CUFINUFFT``.
    :type values: Any
    :param layout: Where the k-space samples sit, in radians per length unit.
    :type layout: pypft.methods.PolarSampleLayout
    :param x: The points' ``x`` coordinates, any shape.
    :type x: np.ndarray
    :param y: The points' ``y`` coordinates (growing by image row), ``x``'s shape.
    :type y: np.ndarray
    :param batch_axis: The batch axis, after the sample axes.
    :type batch_axis: int
    :param tolerance: The relative accuracy requested of an approximation.
    :type tolerance: float
    :param implementation: The strategy computing the sums.
    :type implementation: NufftImplementation
    :returns: The sums, ``x.shape`` plus the batch axis if ``values`` has one, in
        ``values``' library and on its device.
    :rtype: Any
    :raises TypeError: If any argument has the wrong type, including a non-NumPy
        array with ``NAIVE`` or ``FINUFFT``.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` or
        ``cufinufft`` and it is not installed.

    """
    kx, ky = kspace_points(layout=layout)
    NumpyValidator.type_is_ndarray(value=x)
    NumpyValidator.type_is_ndarray(value=y)
    NumpyValidator.value1_shape_matches_value2(value1=x, value2=y)
    NumpyValidator.value_is_finite(value=x)
    NumpyValidator.value_is_finite(value=y)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=values,
        shape=kx.shape,
        name="values",
        batch_axis=batch_axis,
        strategy=strategy,
    )
    sums = strategy.exponential_sum(
        values=columns,
        kx=kx.ravel(),
        ky=ky.ravel(),
        x=x.ravel().astype(float),
        y=y.ravel().astype(float),
        tolerance=tolerance,
    )
    return _samples(columns=sums, shape=x.shape, batched=batched)
