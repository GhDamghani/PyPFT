"""``NufftPlan``: the NUFFT method's ``PolarFourierPlan``.

The forward map is the operator ``A`` (``nufft_forward``). Neither inverse is
exact, since a pixel image's Fourier sum is only a model of the k-space; the
plan offers the two standard ones:

- ``NufftInverse.DENSITY_COMPENSATED`` (the DC-NUDFT): ``f = A^H W y`` with
  ``W = w / (h^2 (2 pi)^2)``, ``w`` the density compensation weights, i.e.
  ``f(x) = (2 pi)^-2 sum_j w_j y_j exp(i k_j . x)``, gridding's limit without its
  interpolation kernel.
- ``NufftInverse.LEAST_SQUARES`` (the LS-NUDFT): the pixel image minimizing
  ``||W^1/2 (A f - y)||^2 + regularization ||f||^2``, solved by conjugate
  gradients on the normal equations ``(A^H W A + regularization) f = A^H W y``
  started from zero (the minimum-norm solution), the limit iterative NUFFT
  reconstruction converges to. With ``W`` scaled as above ``A^H W A`` is close to
  the identity for well-sampled k-space, so ``regularization`` is dimensionless.

With ``NufftImplementation.CUFINUFFT`` both maps, the conjugate gradients
included, run in the input's own library on its own device (a CuPy array or a
PyTorch CUDA tensor); ``evaluate_image`` and the density weights stay NumPy.
"""

import warnings
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import numpy as np

from pypft.axes import DEFAULT_BATCH_AXIS
from pypft.backend import array_namespace, device, from_numpy
from pypft.methods import PixelGrid, PolarSampleLayout
from pypft.utils.validators import (
    EnumValidator,
    FloatValidator,
    IntValidator,
    NumpyValidator,
)

from ._density import (
    DensityCompensation,
    cell_area_weights,
    pipe_menon_weights,
    voronoi_weights,
)
from ._functions import (
    DEFAULT_NUFFT_IMPLEMENTATION,
    DEFAULT_TOLERANCE,
    NufftImplementation,
    _columns,
    _samples,
    _type_is_pixel_grid,
    _validate_options,
    kspace_points,
)
from ._operator import BaseNufft

#: The default iteration cap of the least-squares inverse.
DEFAULT_MAX_ITERATIONS = 100
#: The default relative residual ``||r|| / ||A^H W y||`` the least-squares inverse
#: stops at.
DEFAULT_CG_TOLERANCE = 1e-10
#: The stack level that points a warning raised while solving at the caller.
_SOLVE_STACKLEVEL = 4
#: The stack level that points a construction warning at the caller.
_BUILD_STACKLEVEL = 4


class NufftInverse(Enum):
    """The two reconstructions of a pixel image from k-space samples."""

    DENSITY_COMPENSATED = auto()
    LEAST_SQUARES = auto()


class NufftConvergenceWarning(UserWarning):
    """The least-squares inverse stopped at its iteration cap."""


class PixelNyquistWarning(UserWarning):
    """Some k-space samples lie past the pixel grid's Nyquist frequency."""


@dataclass(frozen=True)
class NufftPlan:
    """The NUFFT reconstruction between a pixel image and any k-space samples.

    :param kspace_layout: Where the k-space samples sit, in radians per length unit.
    :type kspace_layout: pypft.methods.PolarSampleLayout
    :param image_grid: The pixels of the image.
    :type image_grid: pypft.methods.PixelGrid
    :param inverse: Which reconstruction ``image_from_kspace`` computes.
    :type inverse: NufftInverse
    :param density: The samples' weights, used by both inverses.
    :type density: DensityCompensation
    :param regularization: The least-squares inverse's Tikhonov weight, ``>= 0``.
    :type regularization: float
    :param max_iterations: The least-squares inverse's iteration cap.
    :type max_iterations: int
    :param cg_tolerance: The least-squares inverse's relative residual target.
    :type cg_tolerance: float
    :param tolerance: The operator's relative accuracy.
    :type tolerance: float
    :param implementation: The operator's strategy.
    :type implementation: NufftImplementation
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value, or ``density`` does
        not apply to the layout.
    :warns PixelNyquistWarning: If a sample lies past ``pi / pixel_size`` along
        ``x`` or ``y``, where the pixel image aliases it.

    """

    kspace_layout: PolarSampleLayout
    image_grid: PixelGrid
    inverse: NufftInverse = NufftInverse.DENSITY_COMPENSATED
    density: DensityCompensation = DensityCompensation.CELL_AREA
    regularization: float = 0.0
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    cg_tolerance: float = DEFAULT_CG_TOLERANCE
    tolerance: float = DEFAULT_TOLERANCE
    implementation: NufftImplementation = DEFAULT_NUFFT_IMPLEMENTATION
    _weights: np.ndarray = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the parameters and compute the density weights."""
        kx, ky = kspace_points(layout=self.kspace_layout)
        _type_is_pixel_grid(value=self.image_grid)
        for value, enum_class in (
            (self.inverse, NufftInverse),
            (self.density, DensityCompensation),
        ):
            EnumValidator.type_is_enum(value=value)
            EnumValidator.value_is_enum_member(value=value, enum_class=enum_class)
        FloatValidator.type_is_float(value=self.regularization)
        FloatValidator.value_is_non_negative(value=self.regularization)
        IntValidator.type_is_int(value=self.max_iterations)
        IntValidator.value_is_positive(value=self.max_iterations)
        FloatValidator.type_is_float(value=self.cg_tolerance)
        FloatValidator.value_is_positive(value=self.cg_tolerance)
        strategy = _validate_options(
            tolerance=self.tolerance, implementation=self.implementation
        )
        nyquist = np.pi / self.image_grid.pixel_size
        if max(np.max(np.abs(kx)), np.max(np.abs(ky))) > nyquist:
            warnings.warn(
                f"k-space samples reach past the pixel grid's Nyquist frequency "
                f"{nyquist:.4g}; the pixel image aliases them",
                PixelNyquistWarning,
                stacklevel=_BUILD_STACKLEVEL,
            )
        if self.density is DensityCompensation.CELL_AREA:
            weights = cell_area_weights(
                radii=self.kspace_layout.radii, angles=self.kspace_layout.angles
            )
        elif self.density is DensityCompensation.VORONOI:
            weights = voronoi_weights(kx=kx, ky=ky)
        else:
            weights = pipe_menon_weights(
                strategy=strategy,
                grid=self.image_grid,
                kx=kx.ravel(),
                ky=ky.ravel(),
                tolerance=self.tolerance,
            ).reshape(kx.shape)
        object.__setattr__(self, "_weights", weights)

    # ----------------------------------------------------------------------------------
    # The layouts and the weights
    # ----------------------------------------------------------------------------------

    @property
    def image_layout(self) -> PixelGrid:
        """The pixels of the image."""
        return self.image_grid

    @property
    def density_weights(self) -> np.ndarray:
        """The samples' density weights ``w``, ``(n_radial, n_angular)``.

        In squared radians per squared length unit.
        """
        return self._weights.copy()

    @property
    def _strategy(self) -> type[BaseNufft]:
        """The operator's strategy class."""
        return _validate_options(
            tolerance=self.tolerance, implementation=self.implementation
        )

    def _flat_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the samples' frequencies, flat."""
        kx, ky = kspace_points(layout=self.kspace_layout)
        return kx.ravel(), ky.ravel()

    def _scaled_weights(self, like: Any) -> Any:
        """``W = w / (h^2 (2 pi)^2)``, one column, in ``like``'s library and device."""
        scale = self.image_grid.pixel_size**2 * (2.0 * np.pi) ** 2
        xp = array_namespace(value=like)
        return from_numpy(
            value=self._weights.reshape(-1, 1) / scale,
            namespace=xp,
            device=device(value=like),
            dtype=xp.float64,
        )

    # ----------------------------------------------------------------------------------
    # The transforms
    # ----------------------------------------------------------------------------------

    def kspace_from_image(
        self, values: Any, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> Any:
        """Compute ``A f``, the image's Fourier sum at the k-space samples.

        :param values: The image, ``(height, width[, batch])``, real or complex; a
            CuPy or PyTorch CUDA array with ``CUFINUFFT``.
        :type values: Any
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: The k-space samples, ``(n_radial, n_angular[, batch])``, in
            ``values``' library and on its device.
        :rtype: Any
        :raises TypeError: If ``values`` is not an array, or not a NumPy array for
            ``NAIVE`` or ``FINUFFT``.
        :raises ValueError: If ``values`` has the wrong shape or is not finite.

        """
        columns, batched = _columns(
            values=values,
            shape=self.image_grid.shape,
            name="image",
            batch_axis=batch_axis,
            strategy=self._strategy,
        )
        kx, ky = self._flat_points()
        samples = self._strategy.forward(
            image=columns, grid=self.image_grid, kx=kx, ky=ky, tolerance=self.tolerance
        )
        return _samples(
            columns=samples, shape=self.kspace_layout.radii.shape, batched=batched
        )

    def image_from_kspace(
        self, values: Any, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> Any:
        """Reconstruct the pixel image with the plan's ``inverse``.

        :param values: The k-space samples, ``(n_radial, n_angular[, batch])``; a
            CuPy or PyTorch CUDA array with ``CUFINUFFT``.
        :type values: Any
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: The image, ``(height, width[, batch])``, complex, in ``values``'
            library and on its device.
        :rtype: Any
        :raises TypeError: If ``values`` is not an array, or not a NumPy array for
            ``NAIVE`` or ``FINUFFT``.
        :raises ValueError: If ``values`` has the wrong shape or is not finite.
        :warns NufftConvergenceWarning: If the least-squares inverse reaches
            ``max_iterations`` before ``cg_tolerance``.

        """
        columns, batched = _columns(
            values=values,
            shape=self.kspace_layout.radii.shape,
            name="values",
            batch_axis=batch_axis,
            strategy=self._strategy,
        )
        image = self._density_compensated(columns=columns)
        if self.inverse is NufftInverse.LEAST_SQUARES:
            image = self._least_squares(right=image)
        return _samples(columns=image, shape=self.image_grid.shape, batched=batched)

    def evaluate_image(
        self,
        values: np.ndarray,
        *,
        x: np.ndarray,
        y: np.ndarray,
        batch_axis: int = DEFAULT_BATCH_AXIS,
    ) -> np.ndarray:
        """Evaluate the density-compensated image at any points.

        ``(2 pi)^-2 sum_j w_j y_j exp(i k_j . x)``, a continuous function, unlike the
        least-squares image, which exists on its pixels only.

        :param values: The k-space samples, ``(n_radial, n_angular[, batch])``.
        :type values: np.ndarray
        :param x: The points' ``x`` coordinates, any shape.
        :type x: np.ndarray
        :param y: The points' ``y`` coordinates (growing by image row).
        :type y: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: The image values, ``x.shape`` plus the batch axis if any.
        :rtype: np.ndarray
        :raises TypeError: If any argument is not a NumPy array.
        :raises ValueError: If the plan's inverse is ``LEAST_SQUARES``, or an
            argument has an invalid value.

        """
        if self.inverse is not NufftInverse.DENSITY_COMPENSATED:
            raise ValueError(
                "only the DENSITY_COMPENSATED image exists away from its pixels"
            )
        NumpyValidator.type_is_ndarray(value=values)
        for points in (x, y):
            NumpyValidator.type_is_ndarray(value=points)
            NumpyValidator.value_is_finite(value=points)
        NumpyValidator.value1_shape_matches_value2(value1=x, value2=y)
        columns, batched = _columns(
            values=values,
            shape=self.kspace_layout.radii.shape,
            name="values",
            batch_axis=batch_axis,
            strategy=self._strategy,
        )
        kx, ky = self._flat_points()
        weighted = columns * (self._weights.reshape(-1, 1) / (2.0 * np.pi) ** 2)
        sums = self._strategy.exponential_sum(
            values=weighted,
            kx=kx,
            ky=ky,
            x=x.ravel().astype(float),
            y=y.ravel().astype(float),
            tolerance=self.tolerance,
        )
        if batched:
            return sums.reshape(x.shape + (sums.shape[1],))
        return sums.reshape(x.shape)

    # ----------------------------------------------------------------------------------
    # The inverses, on ``(points, batch)`` columns
    # ----------------------------------------------------------------------------------

    def _adjoint(self, columns: Any) -> Any:
        """Apply ``A^H`` to k-space columns."""
        kx, ky = self._flat_points()
        return self._strategy.adjoint(
            values=columns, grid=self.image_grid, kx=kx, ky=ky, tolerance=self.tolerance
        )

    def _forward(self, columns: Any) -> Any:
        """Apply ``A`` to image columns."""
        kx, ky = self._flat_points()
        return self._strategy.forward(
            image=columns, grid=self.image_grid, kx=kx, ky=ky, tolerance=self.tolerance
        )

    def _density_compensated(self, columns: Any) -> Any:
        """``A^H W y``."""
        return self._adjoint(columns=self._scaled_weights(like=columns) * columns)

    def _least_squares(self, right: Any) -> Any:
        """Solve ``(A^H W A + regularization) f = A^H W y`` by conjugate gradients.

        Started from zero, so without regularization the iteration converges to the
        minimum-norm least-squares image; every column stops at its own residual.
        """
        xp = array_namespace(value=right)
        weights = self._scaled_weights(like=right)

        def normal(image: Any) -> Any:
            kspace = self._forward(columns=image)
            return self._adjoint(columns=weights * kspace) + self.regularization * image

        def column_energy(columns: Any) -> Any:
            return xp.sum(xp.abs(columns) ** 2, axis=0)

        def masked_ratio(numerator: Any, denominator: Any, active: Any) -> Any:
            """``numerator / denominator`` on active columns, ``0`` elsewhere."""
            safe = xp.where(active, denominator, xp.ones_like(denominator))
            return xp.where(active, numerator / safe, xp.zeros_like(numerator))

        right_energy = column_energy(columns=right)
        target = self.cg_tolerance**2 * right_energy
        solution = xp.zeros_like(right)
        residual = right
        direction = right
        energy = right_energy
        for _ in range(self.max_iterations):
            active = energy > target
            if not bool(xp.any(active)):
                return solution
            image = normal(image=direction)
            curvature = xp.real(xp.sum(xp.conj(direction) * image, axis=0))
            step = masked_ratio(numerator=energy, denominator=curvature, active=active)
            solution = solution + step * direction
            residual = residual - step * image
            new_energy = column_energy(columns=residual)
            ratio = masked_ratio(
                numerator=new_energy, denominator=energy, active=active
            )
            direction = xp.where(active, residual + ratio * direction, direction)
            energy = xp.where(active, new_energy, energy)
        if bool(xp.any(energy > target)):
            reached = float(xp.sqrt(xp.max(energy / right_energy)))
            warnings.warn(
                f"the least-squares inverse stopped after {self.max_iterations} "
                f"iterations at relative residual {reached:.3g}",
                NufftConvergenceWarning,
                stacklevel=_SOLVE_STACKLEVEL,
            )
        return solution
