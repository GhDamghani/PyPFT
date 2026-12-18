"""What every polar Fourier transform method shares: its sample layouts and its plan.

PyPFT ships several discretizations of the same transform -- a polar image to polar
k-space through angular harmonics -- as peers, none of them the default. Each method
is a *plan*: an immutable object built once from its parameters that maps samples in
one ``PolarSampleLayout`` to samples in another. ``PolarFourierPlan`` names the part
every method has (samples in, samples out); everything else a method offers (its
grid's checks, its domain chain, ...) stays on its own plan class.

A plan satisfies ``PolarFourierPlan`` structurally: no method inherits from another,
so adding a method touches no other. Arrays follow ``pypft.axes``: the two sample axes
``(radial, angular)``, then an optional batch axis. A cylindrical or spherical system
gets its own Protocol by the same pattern rather than generalizing this one.

A method that reconstructs onto ordinary pixels rather than polar samples uses a
``PixelGrid`` as its image layout; its image arrays are ``(rows, cols)``, then the
optional batch axis.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from pypft.axes import DEFAULT_BATCH_AXIS, PolarAxis
from pypft.dft import harmonics as _angular_harmonics
from pypft.utils.validators import FloatValidator, IntValidator, NumpyValidator

# ======================================================================================
# Sample layouts
# ======================================================================================


@runtime_checkable
class PolarSampleLayout(Protocol):
    """Where each sample of a ``(radial, angular)`` array sits in the plane.

    ``radii[k, i]`` is the radius of sample ``values[k, i]`` and ``angles[i]`` the
    angle of spoke ``i``, in ``pypft.geometry``'s image-coordinate convention on a
    centered angular axis. Spokes share one angle each; their radii may differ from
    spoke to spoke.
    """

    @property
    def radii(self) -> np.ndarray:
        """The radius of every sample, ``(n_radial, n_angular)``."""
        ...

    @property
    def angles(self) -> np.ndarray:
        """The angle of every spoke, ``(n_angular,)``."""
        ...


@dataclass(frozen=True, eq=False)
class PolarPoints:
    """A ``PolarSampleLayout`` given by its sample points directly.

    :param radii: The radius of every sample, ``(n_radial, n_angular)``.
    :type radii: np.ndarray
    :param angles: The angle of every spoke, ``(n_angular,)``.
    :type angles: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``radii`` is not 2-D, ``angles`` is not 1-D, or their
        angular lengths differ.

    """

    radii: np.ndarray
    angles: np.ndarray

    def __post_init__(self) -> None:
        """Validate both arrays once, right after construction."""
        NumpyValidator.type_is_ndarray(value=self.radii)
        NumpyValidator.value_is_2d(value=self.radii)
        NumpyValidator.type_is_ndarray(value=self.angles)
        NumpyValidator.value_is_1d(value=self.angles)
        NumpyValidator.value1_axis_length_matches_value2(
            value1=self.radii, axis1=PolarAxis.ANGULAR, value2=self.angles, axis2=0
        )


@dataclass(frozen=True)
class UniformPolarGrid:
    """A uniform polar grid: the same equally spaced radii on every uniform spoke.

    Radial sample ``k`` sits at ``k * radius / n_radial``, ``k = 0 .. n_radial - 1``,
    exactly ``pypft.geometry.cartesian_to_polar``'s convention, and spoke ``i`` at
    ``harmonics(n_angular)[i] * 2 * pi / n_angular``. Measured radial k-space
    (``pypft.acquisition``) and ``cartesian_to_polar`` results are on this layout.

    :param n_radial: The number of radial samples per spoke.
    :type n_radial: int
    :param n_angular: The number of spokes.
    :type n_angular: int
    :param radius: The radius the samples cover; the last sample falls one step
        short of it.
    :type radius: float
    :raises TypeError: If any field has the wrong type.
    :raises ValueError: If any field is not strictly positive.

    """

    n_radial: int
    n_angular: int
    radius: float

    def __post_init__(self) -> None:
        """Validate every field once, right after construction."""
        IntValidator.type_is_int(value=self.n_radial)
        IntValidator.value_is_positive(value=self.n_radial)
        IntValidator.type_is_int(value=self.n_angular)
        IntValidator.value_is_positive(value=self.n_angular)
        FloatValidator.type_is_float(value=self.radius)
        FloatValidator.value_is_positive(value=self.radius)

    @property
    def radii(self) -> np.ndarray:
        """The radius of every sample, ``(n_radial, n_angular)``."""
        ring = np.arange(self.n_radial) * (self.radius / self.n_radial)
        return np.repeat(a=ring[:, np.newaxis], repeats=self.n_angular, axis=1)

    @property
    def angles(self) -> np.ndarray:
        """The angle of every spoke, ``(n_angular,)``, centered."""
        return _angular_harmonics(self.n_angular) * (2.0 * np.pi / self.n_angular)


@dataclass(frozen=True)
class PixelGrid:
    """A Cartesian pixel grid centered on the origin, in the image convention.

    Pixel ``(row, col)`` sits at ``x = (col - width / 2) * pixel_size`` and
    ``y = (row - height / 2) * pixel_size``, the center ``pypft.geometry`` uses, so
    for an even size the origin falls on a pixel. Rows grow downward on screen, and
    ``angles`` follow ``pypft.geometry``'s convention, ``atan2(y, x)`` on image
    coordinates. Arrays on this grid are ``(rows, cols[, batch])``.

    :param height: The number of pixel rows.
    :type height: int
    :param width: The number of pixel columns.
    :type width: int
    :param pixel_size: The side of one pixel, in the image's length unit.
    :type pixel_size: float
    :raises TypeError: If any field has the wrong type.
    :raises ValueError: If any field is not strictly positive.

    """

    height: int
    width: int
    pixel_size: float

    def __post_init__(self) -> None:
        """Validate every field once, right after construction."""
        IntValidator.type_is_int(value=self.height)
        IntValidator.value_is_positive(value=self.height)
        IntValidator.type_is_int(value=self.width)
        IntValidator.value_is_positive(value=self.width)
        FloatValidator.type_is_float(value=self.pixel_size)
        FloatValidator.value_is_positive(value=self.pixel_size)

    @property
    def shape(self) -> tuple[int, int]:
        """The shape of a single image on this grid, ``(height, width)``."""
        return (self.height, self.width)

    @property
    def x(self) -> np.ndarray:
        """The ``x`` coordinate of every pixel, ``(height, width)``."""
        column = (np.arange(self.width) - self.width / 2.0) * self.pixel_size
        return np.broadcast_to(column[np.newaxis, :], self.shape).copy()

    @property
    def y(self) -> np.ndarray:
        """The ``y`` coordinate of every pixel, ``(height, width)``, growing by row."""
        row = (np.arange(self.height) - self.height / 2.0) * self.pixel_size
        return np.broadcast_to(row[:, np.newaxis], self.shape).copy()

    @property
    def radii(self) -> np.ndarray:
        """The distance of every pixel from the origin, ``(height, width)``."""
        return np.hypot(self.x, self.y)

    @property
    def angles(self) -> np.ndarray:
        """The angle of every pixel, ``(height, width)``, in ``[-pi, pi]``."""
        return np.arctan2(self.y, self.x)


# ======================================================================================
# The plan every method provides
# ======================================================================================


@runtime_checkable
class PolarFourierPlan(Protocol):
    """A discrete polar Fourier transform between two sample layouts.

    A plan is immutable and built from its parameters only, so it can key a cache.
    ``kspace_from_image`` is the forward transform, ``image_from_kspace`` the inverse;
    both take a single sample ``(radial, angular)`` or a batch ``(radial, angular,
    batch)`` on the matching layout; on a ``PixelGrid`` image layout the image side
    is ``(rows, cols[, batch])`` instead.
    """

    @property
    def image_layout(self) -> PolarSampleLayout | PixelGrid:
        """Where the image-side samples sit."""
        ...

    @property
    def kspace_layout(self) -> PolarSampleLayout:
        """Where the k-space-side samples sit."""
        ...

    def kspace_from_image(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Transform image samples into k-space samples."""
        ...

    def image_from_kspace(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Transform k-space samples into image samples."""
        ...
