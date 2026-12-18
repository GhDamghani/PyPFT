"""Putting data on a ``BesselZeroGrid``: Cartesian images and uniform polar arrays.

``sample_cartesian`` evaluates an ordinary image at the grid's own points;
``resample_uniform_polar``/``resample_uniform_polar_frequency`` interpolate uniform
polar data (a ``pypft.geometry.cartesian_to_polar`` result, or radially acquired
k-space) along each spoke onto ``BesselZeroGrid.r``/``.rho``. ``DESIGN_NOTES.md``,
"Grid: the spatial row index is a spoke, and the transform identifies it with a
harmonic," explains why uniform polar data is not on the grid as it is.
"""

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from pypft.axes import PolarAxis, _value_is_polar_sample_or_batch
from pypft.bessel_zero.grid import (
    BesselZeroGrid,
    LimitKind,
    _type_is_bessel_zero_grid,
)
from pypft.dft import harmonics as _angular_harmonics
from pypft.utils.validators import FloatValidator, NumpyValidator

#: The fewest uniform radial samples a cubic spline can be fitted through.
_MIN_UNIFORM_RADIAL_SAMPLES = 2
#: ``AngularUpsamplingWarning``'s stack level: past ``_validate_uniform_polar``,
#: ``_resample_uniform_polar_onto`` and the public resampler, to the user's call.
_UPSAMPLING_STACKLEVEL = 4


class AngularUpsamplingWarning(UserWarning):
    """Raised when uniform polar data has fewer spokes than the grid it is put on."""


class RadiusCoverageError(ValueError):
    """Raised when a grid reaches past the radius that uniform polar data covers."""


# ======================================================================================
# The production sampler
# ======================================================================================


def sample_cartesian(image: np.ndarray, grid: BesselZeroGrid) -> np.ndarray:
    """Resample a Cartesian image onto ``grid``'s own, non-uniform sample points.

    Unlike ``pypft.geometry.cartesian_to_polar`` (a *uniform* radial axis, used there
    only as the first illustration of what "polar" means for an image), this is the
    sampler that actually feeds the transform -- each spoke is evaluated at its own
    radii, so the result is on the grid rather than on uniform rings: a single
    ``cv2.remap`` call at
    ``grid.r``/``grid.theta``, using the same angle convention as ``pypft.geometry``
    (measured directly on image coordinates, with no ``y``-flip).

    :param image: A ``(height, width)`` grayscale Cartesian image.
    :type image: np.ndarray
    :param grid: The grid to sample onto.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :returns: A ``(n_angular, n_radial)`` array of ``image`` resampled at ``grid.r``,
        ``grid.theta``.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.

    """
    NumpyValidator.type_is_ndarray(value=image)
    NumpyValidator.value_is_2d(value=image)
    NumpyValidator.value_is_finite(value=image)
    _type_is_bessel_zero_grid(value=grid)

    height, width = image.shape
    center_x, center_y = width / 2.0, height / 2.0
    # grid.theta is 1-D (n_angular,); broadcasting it against grid.r's own
    # (n_angular, n_radial) shape gives every row its own angle, matching how the
    # angular index also selects the row's Bessel order in grid.r itself.
    map_x = (center_x + grid.r * np.cos(grid.theta)[:, np.newaxis]).astype(np.float32)
    map_y = (center_y + grid.r * np.sin(grid.theta)[:, np.newaxis]).astype(np.float32)
    return cv2.remap(
        src=image.astype(np.float64),
        map1=map_x,
        map2=map_y,
        interpolation=cv2.INTER_LINEAR,
    )


def _uniform_polar_radii(n_radial: int, radius: float) -> np.ndarray:
    """Compute the radii of a uniform polar array, in ``cartesian_to_polar``'s way.

    ``pypft.geometry.cartesian_to_polar`` places radial sample ``k`` at
    ``k * radius / n_radial``, ``k = 0 .. n_radial - 1``, with ``radius`` the largest
    circle inscribed in the image (``min(height, width) / 2``): the first sample is
    the center itself, and the last falls one step short of ``radius``.

    :param n_radial: The number of uniform radial samples.
    :type n_radial: int
    :param radius: The radius the uniform samples cover.
    :type radius: float
    :returns: The ``(n_radial,)`` uniform radii.
    :rtype: np.ndarray

    """
    return np.arange(n_radial) * (radius / n_radial)


@dataclass(frozen=True, eq=False)
class _ResampleTarget:
    """One side of a grid a uniform polar array is resampled onto.

    :param radii: The grid's radii on this side, ``grid.r`` or ``grid.rho``.
    :type radii: np.ndarray
    :param extent: The largest radius the grid needs a sample at, in the same
        domain as the data's ``radius``.
    :type extent: float
    :param extent_name: How ``extent`` is named in the error message.
    :type extent_name: str
    :param caller: The public resampler's name, for the error messages.
    :type caller: str

    """

    radii: np.ndarray
    extent: float
    extent_name: str
    caller: str


def _space_target(grid: BesselZeroGrid) -> _ResampleTarget:
    """Return the space side of ``grid``: ``grid.r`` out to ``grid.R``."""
    return _ResampleTarget(
        radii=grid.r,
        extent=grid.R,
        extent_name="grid.R",
        caller="resample_uniform_polar",
    )


def _frequency_target(grid: BesselZeroGrid) -> _ResampleTarget:
    """Return the frequency side of ``grid``: ``grid.rho`` out to its largest value."""
    radii = grid.rho
    return _ResampleTarget(
        radii=radii,
        extent=float(np.max(a=radii)),
        extent_name="max(grid.rho)",
        caller="resample_uniform_polar_frequency",
    )


def _validate_uniform_polar(
    values: np.ndarray,
    grid: BesselZeroGrid,
    radius: float,
    *,
    target: _ResampleTarget,
) -> None:
    """Validate uniform polar data against the grid it is put on.

    Shared by ``resample_uniform_polar`` and ``resample_uniform_polar_frequency``
    through ``_resample_uniform_polar_onto``, so both accept exactly the same input
    and the angular-upsampling warning reaches the user's call at one fixed depth.

    :param values: A uniform polar array, ``(radial, angular)`` or a batch
        ``(radial, angular, batch)``.
    :type values: np.ndarray
    :param grid: The grid the data is put on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param radius: The radius the uniform samples cover.
    :type radius: float
    :param target: The side of the grid the data is put on.
    :type target: _ResampleTarget
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample nor a batch, has fewer
        than two radial samples, no spokes, or a non-finite element, or ``radius``
        is not strictly positive.
    :raises RadiusCoverageError: If ``target.extent`` exceeds ``radius``.
    :raises NotImplementedError: If ``grid.limit_kind`` is not
        ``LimitKind.SPACE_LIMITED``.

    """
    NumpyValidator.type_is_ndarray(value=values)
    _value_is_polar_sample_or_batch(value=values)
    NumpyValidator.value_is_finite(value=values)
    _type_is_bessel_zero_grid(value=grid)
    FloatValidator.type_is_float(value=radius)
    FloatValidator.value_is_positive(value=radius)
    if grid.limit_kind is not LimitKind.SPACE_LIMITED:
        raise NotImplementedError(
            f"{target.caller} only supports LimitKind.SPACE_LIMITED grids"
        )
    n_radial, n_spokes = values.shape[PolarAxis.RADIAL], values.shape[PolarAxis.ANGULAR]
    if n_radial < _MIN_UNIFORM_RADIAL_SAMPLES:
        raise ValueError(
            f"values must have at least {_MIN_UNIFORM_RADIAL_SAMPLES} radial samples, "
            f"got {n_radial}"
        )
    if n_spokes == 0:
        raise ValueError("values must have at least one spoke, got 0")
    if target.extent > radius:
        raise RadiusCoverageError(
            f"{target.extent_name}={target.extent} exceeds the radius={radius} "
            "the uniform samples cover"
        )
    if n_spokes < grid.n_angular:
        warnings.warn(
            message=(
                f"values has {n_spokes} spokes, fewer than grid.n_angular="
                f"{grid.n_angular}: interpolating across spokes cannot add the "
                f"angular detail the data does not hold."
            ),
            category=AngularUpsamplingWarning,
            stacklevel=_UPSAMPLING_STACKLEVEL,
        )


def _resample_matching_spokes(
    values: np.ndarray, grid_radii: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """Interpolate each spoke along the radius alone, onto that spoke's grid radii.

    :param values: The uniform polar array, with exactly one spoke per row of
        ``grid_radii``.
    :type values: np.ndarray
    :param grid_radii: The grid's radii in the data's domain, ``grid.r`` or
        ``grid.rho``, ``(n_angular, n_radial)``.
    :type grid_radii: np.ndarray
    :param radii: The uniform radii of ``values``' radial axis.
    :type radii: np.ndarray
    :returns: The array resampled at ``grid_radii``, in the ``(radial, angular[,
        batch])`` layout.
    :rtype: np.ndarray

    """
    spokes = [
        # One cubic spline per spoke, fitted along the radius (axis 0) of that
        # spoke's own samples; a complex array is fitted as one complex spline,
        # so its real and imaginary parts are interpolated together.
        CubicSpline(x=radii, y=values[:, spoke, ...], axis=0)(grid_radii[spoke])
        for spoke in range(grid_radii.shape[0])
    ]
    return np.stack(arrays=spokes, axis=PolarAxis.ANGULAR)


def _resample_other_spokes(
    values: np.ndarray, grid: BesselZeroGrid, grid_radii: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """Interpolate along the radius and, periodically, across the spokes.

    :param values: The uniform polar array, with any number of spokes.
    :type values: np.ndarray
    :param grid: The grid to resample onto.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param grid_radii: The grid's radii in the data's domain, ``grid.r`` or
        ``grid.rho``.
    :type grid_radii: np.ndarray
    :param radii: The uniform radii of ``values``' radial axis.
    :type radii: np.ndarray
    :returns: The array resampled at ``grid_radii``/``grid.theta``, in the
        ``(radial, angular[, batch])`` layout.
    :rtype: np.ndarray

    """
    n_spokes = values.shape[PolarAxis.ANGULAR]
    # The data's own spokes, in the same centered order as every stored angular axis.
    angles = _angular_harmonics(n_spokes) * (2.0 * np.pi / n_spokes)
    # One radial spline through every data spoke (and batch element) at once.
    radial = CubicSpline(x=radii, y=values, axis=PolarAxis.RADIAL)
    # A periodic spline needs its first spoke repeated one full turn later.
    closed_angles = np.append(arr=angles, values=angles[0] + 2.0 * np.pi)

    spokes = []
    for spoke, angle in enumerate(grid.theta):
        # Every data spoke at this grid spoke's radii, then across the spokes at its
        # angle; a periodic spline wraps any angle onto the data's own turn.
        on_radii = radial(grid_radii[spoke])
        closed = np.concatenate(
            (on_radii, on_radii[:, :1, ...]), axis=PolarAxis.ANGULAR
        )
        angular = CubicSpline(
            x=closed_angles, y=closed, axis=PolarAxis.ANGULAR, bc_type="periodic"
        )
        spokes.append(angular(angle))
    return np.stack(arrays=spokes, axis=PolarAxis.ANGULAR)


def resample_uniform_polar(
    values: np.ndarray, grid: BesselZeroGrid, *, radius: float
) -> np.ndarray:
    """Interpolate uniform polar data along each spoke onto ``grid``'s sample points.

    ``values`` is on a uniform polar grid: the same equally spaced radii on every
    spoke, in exactly ``pypft.geometry.cartesian_to_polar``'s convention -- radial
    sample ``k`` at ``k * radius / n``, ``k = 0 .. n - 1`` for ``n`` uniform radial
    samples -- and uniform spokes on a centered angular axis. For a
    ``cartesian_to_polar`` result, ``radius`` is ``min(height, width) / 2`` of the
    source image, so
    ``resample_uniform_polar(cartesian_to_polar(image, ...), grid, radius=...)`` is
    the documented path from a uniform polar image to
    ``BesselZeroPlan.kspace_from_image``. Sampling the source image directly with
    ``sample_cartesian`` avoids the second interpolation when the Cartesian image is at
    hand.

    When ``values`` has exactly ``grid.n_angular`` spokes, they are the grid's own
    spokes, and each one is interpolated along the radius alone with a cubic spline.
    Otherwise the spokes are interpolated as well, with a periodic cubic spline
    across the angle, which adds angular interpolation error on top of the radial
    one. Either way a complex array is interpolated as one complex spline, its real
    and imaginary parts together. Grid radii past the last uniform sample, by less
    than one uniform radial step since the grid stays inside ``grid.R <= radius``,
    are extrapolated from the outermost spline piece.

    Measured, interpolating along each spoke gives the same
    ``BesselZeroPlan.kspace_from_image`` result as sampling on the grid directly; see
    ``DESIGN_NOTES.md``, "Grid: the spatial row index is a spoke, and the transform
    identifies it with a harmonic."

    :param values: A uniform polar array, ``(radial, angular)`` or a batch
        ``(radial, angular, batch)``, real or complex, with at least two radial
        samples and a centered angular axis.
    :type values: np.ndarray
    :param grid: The space-limited grid to resample onto.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param radius: The radius the uniform samples cover, in the same unit as
        ``grid.R``.
    :type radius: float
    :returns: ``values`` resampled at ``grid.r``/``grid.theta``, of shape
        ``(grid.n_radial, grid.n_angular[, batch])``:
        ``BesselZeroPlan.kspace_from_image``'s input shape.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample nor a batch, has fewer
        than two radial samples, no spokes, or a non-finite element, or ``radius``
        is not strictly positive.
    :raises RadiusCoverageError: If ``grid.R`` exceeds ``radius``: the grid would need
        samples the data does not have.
    :raises NotImplementedError: If ``grid.limit_kind`` is not
        ``LimitKind.SPACE_LIMITED``.

    """
    _type_is_bessel_zero_grid(value=grid)
    return _resample_uniform_polar_onto(
        values=values,
        grid=grid,
        radius=radius,
        target=_space_target(grid=grid),
    )


def resample_uniform_polar_frequency(
    values: np.ndarray, grid: BesselZeroGrid, *, radius: float
) -> np.ndarray:
    """Interpolate uniform polar frequency data along each spoke onto ``grid.rho``.

    The frequency-domain counterpart of ``resample_uniform_polar``, for data that is
    uniform polar in the frequency domain, such as radially acquired k-space
    (``pypft.acquisition.RadialKSpace.values``): radial sample ``k`` of ``n`` sits at
    frequency ``k * radius / n`` on every spoke, ``radius`` in radians per unit of
    length (the unit of ``grid.R``), and the spokes are uniform on a centered angular
    axis. The result is on ``BesselZeroPlan.image_from_kspace``'s input grid,
    ``grid.rho``/``grid.psi``. Spokes and complex values are handled exactly as in
    ``resample_uniform_polar``; frequency radii past the last uniform sample, by less
    than one uniform step, are extrapolated from the outermost spline piece.

    The frequency grid reaches farther on high-order spokes, up to about
    ``(n_radial + n_angular / 4) * pi / grid.R``, and the data must cover that.
    ``pypft.prolate.ProlatePlan`` reads the same data without the exact path's
    spoke-to-harmonic identification; ``DESIGN_NOTES.md``, "PFT: the exact path on
    uniform polar data," measures the identification's cost on measured k-space.

    :param values: A uniform polar frequency-domain array, ``(radial, angular)`` or a
        batch ``(radial, angular, batch)``, real or complex, with at least two radial
        samples and a centered angular axis.
    :type values: np.ndarray
    :param grid: The space-limited grid to resample onto.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param radius: The frequency radius the uniform samples cover, in radians per
        unit of ``grid.R``.
    :type radius: float
    :returns: ``values`` resampled at ``grid.rho``/``grid.psi``, of shape
        ``(grid.n_radial, grid.n_angular[, batch])``:
        ``BesselZeroPlan.image_from_kspace``'s input shape.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample nor a batch, has fewer
        than two radial samples, no spokes, or a non-finite element, or ``radius``
        is not strictly positive.
    :raises RadiusCoverageError: If the largest ``grid.rho`` exceeds ``radius``: the
        grid would need samples the data does not have.
    :raises NotImplementedError: If ``grid.limit_kind`` is not
        ``LimitKind.SPACE_LIMITED``.

    """
    # The grid's radii are read before the shared validation, so its type comes first.
    _type_is_bessel_zero_grid(value=grid)
    return _resample_uniform_polar_onto(
        values=values,
        grid=grid,
        radius=radius,
        target=_frequency_target(grid=grid),
    )


def _resample_uniform_polar_onto(
    values: np.ndarray,
    grid: BesselZeroGrid,
    *,
    radius: float,
    target: _ResampleTarget,
) -> np.ndarray:
    """Validate uniform polar data and interpolate it onto one of the grid's domains.

    Both public resamplers call this directly, so the angular-upsampling warning
    reaches the user's call at one fixed stack depth.

    :param values: The uniform polar array.
    :type values: np.ndarray
    :param grid: The grid to resample onto.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param radius: The radius the uniform samples cover.
    :type radius: float
    :param target: The side of the grid to resample onto.
    :type target: _ResampleTarget
    :returns: The array resampled at ``target.radii``/``grid.theta``.
    :rtype: np.ndarray

    """
    _validate_uniform_polar(
        values=values,
        grid=grid,
        radius=radius,
        target=target,
    )
    n_radial, n_spokes = values.shape[PolarAxis.RADIAL], values.shape[PolarAxis.ANGULAR]
    radii = _uniform_polar_radii(n_radial=n_radial, radius=radius)
    if n_spokes == grid.n_angular:
        return _resample_matching_spokes(
            values=values, grid_radii=target.radii, radii=radii
        )
    return _resample_other_spokes(
        values=values, grid=grid, grid_radii=target.radii, radii=radii
    )
