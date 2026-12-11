"""The NUFFT method: the non-uniform discrete Fourier operator of a pixel image.

MR reconstructions built on the non-uniform FFT model the image as pixels on a
``pypft.methods.PixelGrid`` and its k-space as that image's Fourier transform at
the measured points, any trajectory::

    (A f)(k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q),

PyPFT's convention (no ``2 pi`` in the exponent, ``k`` in radians per length unit,
angles measured on image coordinates as ``pypft.geometry`` does), ``h`` the pixel
size. ``nufft_forward`` computes ``A``, ``nufft_adjoint`` its adjoint ``A^H`` on the
same pixels, and ``nufft_exponential_sum`` the sum ``sum_j c_j exp(+i k_j . x)`` at
any points. Every implementation (``NufftImplementation``) computes the same sums,
``NAIVE`` exactly and ``FINUFFT`` to the relative ``tolerance`` asked for: a
tolerance bounds the distance to the discrete sum, never to the continuous Fourier
transform the pixels approximate.

``FINUFFT`` needs the optional ``finufft`` package (``pip install "pypft[nufft]"``);
without it, it raises ``NufftUnavailableError``.
"""

from enum import Enum, auto

import numpy as np

from pypft.axes import DEFAULT_BATCH_AXIS, POLAR_SAMPLE_NDIM, _validate_batch_axis
from pypft.methods import PixelGrid, PolarSampleLayout
from pypft.utils.validators import (
    EnumValidator,
    FloatValidator,
    NumpyValidator,
)

from ._operator import (
    NUFFT_EXTRA,
    BaseNufft,
    FinufftNufft,
    NaiveNufft,
    NufftUnavailableError,
)

__all__ = [
    "DEFAULT_NUFFT_IMPLEMENTATION",
    "DEFAULT_TOLERANCE",
    "NUFFT_EXTRA",
    "NufftImplementation",
    "NufftUnavailableError",
    "kspace_points",
    "nufft_adjoint",
    "nufft_exponential_sum",
    "nufft_forward",
]


class NufftImplementation(Enum):
    """Selectable strategies for the non-uniform discrete Fourier operator."""

    NAIVE = auto()
    FINUFFT = auto()


_IMPLEMENTATIONS: dict[NufftImplementation, type[BaseNufft]] = {
    NufftImplementation.NAIVE: NaiveNufft,
    NufftImplementation.FINUFFT: FinufftNufft,
}

DEFAULT_NUFFT_IMPLEMENTATION = NufftImplementation.FINUFFT
"""Picked by ``benchmarks/run_nufft_benchmarks.py`` at ``DEFAULT_TOLERANCE``, on a
128 x 128 image and a 128-ring x 128-spoke uniform polar trajectory: the forward
operator takes 6.0 ms with ``FINUFFT`` against ``NAIVE``'s 6.4 s, the adjoint 6.4 ms
against 7.1 s, a batch of 8 9.4 ms against 6.4 s, and the exponential sum at 16384
scattered points 7.4 ms against 7.0 s. ``NAIVE`` is the exact reference."""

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
    values: np.ndarray, shape: tuple[int, ...], name: str, batch_axis: int
) -> tuple[np.ndarray, bool]:
    """Validate a sample-or-batch array of ``shape`` and flatten it to columns.

    :returns: ``(points, batch)`` complex columns, and whether ``values`` is a batch.
    :raises ValueError: If ``values`` has the wrong rank, shape, batch axis, or is
        not finite.

    """
    _validate_batch_axis(values=values, batch_axis=batch_axis)
    if values.shape[:POLAR_SAMPLE_NDIM] != shape:
        raise ValueError(
            f"{name} must have sample shape {shape}, got "
            f"{values.shape[:POLAR_SAMPLE_NDIM]}"
        )
    NumpyValidator.value_is_finite(value=values)
    batched = values.ndim > POLAR_SAMPLE_NDIM
    columns = values.reshape(shape[0] * shape[1], -1).astype(complex, copy=False)
    return columns, batched


def _samples(columns: np.ndarray, shape: tuple[int, ...], batched: bool) -> np.ndarray:
    """Reshape ``(points, batch)`` columns back to ``shape`` with an optional batch."""
    if batched:
        return columns.reshape(shape + (columns.shape[1],))
    return columns.reshape(shape)


def nufft_forward(
    image: np.ndarray,
    *,
    grid: PixelGrid,
    layout: PolarSampleLayout,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> np.ndarray:
    """Compute ``A f``, a pixel image's Fourier transform at k-space samples.

    :param image: The image, ``(height, width)`` or ``(height, width, batch)``, real
        or complex.
    :type image: np.ndarray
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
    :returns: The k-space samples, ``(n_radial, n_angular[, batch])``, complex.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` and it is
        not installed.

    """
    _type_is_pixel_grid(value=grid)
    kx, ky = kspace_points(layout=layout)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=image, shape=grid.shape, name="image", batch_axis=batch_axis
    )
    samples = strategy.forward(
        image=columns, grid=grid, kx=kx.ravel(), ky=ky.ravel(), tolerance=tolerance
    )
    return _samples(columns=samples, shape=kx.shape, batched=batched)


def nufft_adjoint(
    values: np.ndarray,
    *,
    layout: PolarSampleLayout,
    grid: PixelGrid,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> np.ndarray:
    """``A^H c``: the adjoint of ``nufft_forward``, onto the pixels of ``grid``.

    ``A^H c (x_q) = h^2 sum_j c_j exp(+i k_j . x_q)``. Not an inverse: a
    reconstruction weights the samples first or solves a least-squares problem.

    :param values: The k-space samples, ``(n_radial, n_angular[, batch])``.
    :type values: np.ndarray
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
    :returns: The image, ``(height, width[, batch])``, complex.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` and it is
        not installed.

    """
    _type_is_pixel_grid(value=grid)
    kx, ky = kspace_points(layout=layout)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=values, shape=kx.shape, name="values", batch_axis=batch_axis
    )
    image = strategy.adjoint(
        values=columns, grid=grid, kx=kx.ravel(), ky=ky.ravel(), tolerance=tolerance
    )
    return _samples(columns=image, shape=grid.shape, batched=batched)


def nufft_exponential_sum(
    values: np.ndarray,
    *,
    layout: PolarSampleLayout,
    x: np.ndarray,
    y: np.ndarray,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    tolerance: float = DEFAULT_TOLERANCE,
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION,
) -> np.ndarray:
    """``sum_j c_j exp(+i k_j . x)`` at arbitrary image points.

    On a ``PixelGrid``'s own pixels, ``h^2`` times this is ``nufft_adjoint``.

    :param values: The k-space samples, ``(n_radial, n_angular[, batch])``.
    :type values: np.ndarray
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
    :returns: The sums, ``x.shape`` plus the batch axis if ``values`` has one.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.
    :raises NufftUnavailableError: If ``implementation`` needs ``finufft`` and it is
        not installed.

    """
    kx, ky = kspace_points(layout=layout)
    NumpyValidator.type_is_ndarray(value=x)
    NumpyValidator.type_is_ndarray(value=y)
    NumpyValidator.value1_shape_matches_value2(value1=x, value2=y)
    NumpyValidator.value_is_finite(value=x)
    NumpyValidator.value_is_finite(value=y)
    strategy = _validate_options(tolerance=tolerance, implementation=implementation)
    columns, batched = _columns(
        values=values, shape=kx.shape, name="values", batch_axis=batch_axis
    )
    sums = strategy.exponential_sum(
        values=columns,
        kx=kx.ravel(),
        ky=ky.ravel(),
        x=x.ravel().astype(float),
        y=y.ravel().astype(float),
        tolerance=tolerance,
    )
    if batched:
        return sums.reshape(x.shape + (sums.shape[1],))
    return sums.reshape(x.shape)
