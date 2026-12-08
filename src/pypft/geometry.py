"""The Cartesian <-> polar bridge for ordinary (uniformly-sampled) images.

``cartesian_to_polar``/``polar_to_cartesian`` wrap ``cv2.warpPolar`` (forward and
inverse) so a plain image can be viewed on a polar grid and back, at whatever
resolution the caller asks for. The result is on a **uniform** polar grid: the same
equally spaced radii on every spoke, i.e. true rings. That is the ordinary polar
grid an image or a polar acquisition naturally comes on.

**It is not the transform's own sampling grid.** ``pypft.bessel_zero.BesselZeroGrid``
has the same uniform, centered spokes for the same ``n_angular``, but places the radii
along each spoke differently, from the zeros of ``J_{|p|}`` for that spoke's angular
sample index ``p`` (``r_pk``), so a uniform polar array is not on it. To transform such
data as an approximation of the continuous Fourier transform, interpolate it along each
spoke onto ``BesselZeroGrid.r`` first, with
``pypft.bessel_zero.resample_uniform_polar``, or sample the source image there directly
with ``pypft.bessel_zero.sample_cartesian``; see ``DESIGN_NOTES.md``, "Grid: the spatial
row index is a spoke, and the transform identifies it with a harmonic."

Two more things happen at this boundary, once per direction:

- **Layout.** ``cv2.warpPolar`` lays its polar array out ``(angular, radial[,
  channel])`` -- the reference implementation's convention. PyPFT's own
  convention is the opposite, ``(radial, angular[, channel])``
  (``pypft.axes.PolarAxis``), so every crossing of this boundary transposes
  deliberately.
- **Angular convention.** ``warpPolar``'s angular axis is in natural
  (ascending-from-zero) order; PyPFT's own convention is centered
  (``pypft.axes._center_angular``). ``cartesian_to_polar`` centers on the way
  in, ``polar_to_cartesian`` un-centers on the way out, so nothing downstream
  of this module has to think about it again.
"""

import cv2
import numpy as np

from pypft.axes import PolarAxis, _center_angular, _uncenter_angular
from pypft.utils.validators import IntValidator, NumpyValidator

#: ``cv2.warpPolar``'s interpolation mode: a straight (non-logarithmic), uniformly
#: spaced radial axis.
_WARP_POLAR_FLAGS = cv2.WARP_POLAR_LINEAR

#: ``cv2.warpPolar``'s inverse-map mode. ``WARP_FILL_OUTLIERS`` selects a
#: constant (zero) border: without it the inverse map uses a transparent
#: border, leaving every destination pixel it cannot interpolate as
#: uninitialized memory.
_WARP_POLAR_INVERSE_FLAGS = (
    _WARP_POLAR_FLAGS | cv2.WARP_INVERSE_MAP | cv2.WARP_FILL_OUTLIERS
)


def _center_and_max_radius(
    height: int, width: int
) -> tuple[tuple[float, float], float]:
    """Compute the image center and the largest fully-inscribed radius.

    :param height: The image height, in pixels.
    :type height: int
    :param width: The image width, in pixels.
    :type width: int
    :returns: The ``(x, y)`` center and the radius of the largest circle that
        fits inside the image.
    :rtype: tuple[tuple[float, float], float]

    """
    center = (width / 2.0, height / 2.0)
    max_radius = min(height, width) / 2.0
    return center, max_radius


def _outside_inscribed_circle(height: int, width: int) -> np.ndarray:
    """Mark the pixels that lie outside the largest inscribed circle.

    :param height: The image height, in pixels.
    :type height: int
    :param width: The image width, in pixels.
    :type width: int
    :returns: A ``(height, width)`` boolean mask, ``True`` wherever a pixel's
        distance from the image center exceeds the inscribed radius.
    :rtype: np.ndarray

    """
    (center_x, center_y), max_radius = _center_and_max_radius(
        height=height, width=width
    )
    rows, cols = np.ogrid[0:height, 0:width]
    return np.hypot(cols - center_x, rows - center_y) > max_radius


def cartesian_to_polar(image: np.ndarray, n_radial: int, n_angular: int) -> np.ndarray:
    """Resample a Cartesian image onto a uniform polar grid.

    The radii are equally spaced from the center out to the largest circle inscribed
    in the image, and the same on every spoke, so each row is a ring: radial sample
    ``k`` sits at ``k * radius / n_radial``, ``k = 0 .. n_radial - 1``, with
    ``radius = min(height, width) / 2``. The result is not on a
    ``pypft.bessel_zero.BesselZeroGrid``;
    ``pypft.bessel_zero.resample_uniform_polar(polar, grid, radius=min(height, width) /
    2)`` interpolates it along each spoke onto ``BesselZeroGrid.r`` before transforming
    it.

    :param image: A ``(height, width[, channel])`` Cartesian image.
    :type image: np.ndarray
    :param n_radial: The number of (uniformly spaced) radial samples.
    :type n_radial: int
    :param n_angular: The number of angular samples.
    :type n_angular: int
    :returns: A ``(n_radial, n_angular[, channel])`` polar-resampled image, on
        PyPFT's ``(radial, angular)`` layout with a centered angular axis.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.

    """
    NumpyValidator.type_is_ndarray(value=image)
    NumpyValidator.value_is_at_least_1d(value=image)
    IntValidator.type_is_int(value=n_radial)
    IntValidator.value_is_positive(value=n_radial)
    IntValidator.type_is_int(value=n_angular)
    IntValidator.value_is_positive(value=n_angular)

    height, width = image.shape[:2]
    center, max_radius = _center_and_max_radius(height=height, width=width)

    # warpPolar's dsize is (width, height) and it lays its own output out
    # (angular, radial[, channel]) -- moveaxis undoes that to PyPFT's layout.
    warped = cv2.warpPolar(
        src=image,
        dsize=(n_radial, n_angular),
        center=center,
        maxRadius=max_radius,
        flags=_WARP_POLAR_FLAGS,
    )
    polar = np.moveaxis(a=warped, source=0, destination=1)
    return _center_angular(values=polar, axis=PolarAxis.ANGULAR)


def polar_to_cartesian(polar: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resample a uniform polar image back onto a Cartesian grid.

    The exact inverse of ``cartesian_to_polar`` when given the source image's
    own ``height``/``width`` -- both the layout transpose and the angular
    centering are undone before delegating to ``cv2.warpPolar``'s inverse map.

    Pixels outside the largest inscribed circle have no polar samples behind
    them and are always ``0``, so every output pixel is deterministic.

    :param polar: A ``(n_radial, n_angular[, channel])`` polar image, on
        PyPFT's ``(radial, angular)`` layout with a centered angular axis
        (i.e. as produced by ``cartesian_to_polar``).
    :type polar: np.ndarray
    :param height: The desired output image height, in pixels.
    :type height: int
    :param width: The desired output image width, in pixels.
    :type width: int
    :returns: A ``(height, width[, channel])`` Cartesian image.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.

    """
    NumpyValidator.type_is_ndarray(value=polar)
    NumpyValidator.value_is_at_least_1d(value=polar)
    IntValidator.type_is_int(value=height)
    IntValidator.value_is_positive(value=height)
    IntValidator.type_is_int(value=width)
    IntValidator.value_is_positive(value=width)

    center, max_radius = _center_and_max_radius(height=height, width=width)

    uncentered = _uncenter_angular(values=polar, axis=PolarAxis.ANGULAR)
    warped = np.moveaxis(
        a=uncentered, source=0, destination=1
    )  # back to warpPolar's own layout
    cartesian = cv2.warpPolar(
        src=warped,
        dsize=(width, height),
        center=center,
        maxRadius=max_radius,
        flags=_WARP_POLAR_INVERSE_FLAGS,
    )
    cartesian[_outside_inscribed_circle(height=height, width=width)] = 0
    return cartesian
