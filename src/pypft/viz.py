"""Figures for polar arrays of any method, as ``Axes``/``Figure`` objects.

Every function here takes ``(values, layout)``-style input -- a ``(radial, angular)``
array and, where positions matter, a ``pypft.methods.PolarSampleLayout`` -- so it
serves every method alike. Method-specific wrappers (the Bessel-zero method's domain
signals and traced transforms) live with their method, in ``pypft.bessel_zero.viz``.

``plot_polar`` renders one array as a (magnitude, phase) pair of index-table images:
a gamma-enhanced magnitude (``matplotlib.colors.PowerNorm``, never a hand-rolled
``**gamma``, so the colorbar's tick values stay in the original units) and a phase
map. Every array is treated as complex-valued, since a real image can still carry a
phase after a transform round trip. ``render_cartesian`` interpolates an array whose
angular axis is a physical angle onto an ordinary Cartesian pixel grid via
``scipy.interpolate.griddata``, purely for display: its output is an approximation and
must never be fed back into a transform.

Nothing here writes to disk: every figure stays open until the caller closes it.
Under ``pytest.ini_options: filterwarnings = ["error"]`` matplotlib's "more than 20
figures have been opened" ``RuntimeWarning`` is a test failure, so callers that make
many figures must close them.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import PowerNorm
from scipy.interpolate import griddata

from pypft.axes import POLAR_SAMPLE_NDIM
from pypft.methods import PolarSampleLayout
from pypft.utils.validators import IntValidator, MatplotlibValidator, NumpyValidator

#: Gamma applied to every magnitude plot via ``matplotlib.colors.PowerNorm`` --
#: compresses the large dynamic range typical of a complex-valued array's magnitude
#: so structure away from the peak stays visible.
_MAGNITUDE_GAMMA = 0.3

#: The fixed color range for every phase plot -- ``np.angle``'s own output range,
#: pinned explicitly rather than left to ``matplotlib``'s auto-scaling. See
#: ``DESIGN_NOTES.md``, "Visualization: phase color range is pinned to
#: ``[-pi, pi]``," for why (a degenerate-``Normalize`` failure mode for any
#: exactly-constant phase).
_PHASE_VMIN = -np.pi
_PHASE_VMAX = np.pi

#: The number of ``Axes`` ``plot_polar`` draws onto: magnitude, then phase.
_PANEL_COUNT = 2


def _new_axes() -> Axes:
    """Create a fresh, single ``Axes`` on its own ``Figure``."""
    _, ax = plt.subplots()
    return ax


def _type_is_layout(value: PolarSampleLayout) -> None:
    """Type-validator for ``pypft.methods.PolarSampleLayout``.

    :param value: The value to be validated.
    :type value: pypft.methods.PolarSampleLayout
    :raises TypeError: If the value does not provide ``radii`` and ``angles``.

    """
    if not isinstance(value, PolarSampleLayout):
        raise TypeError(
            f"value must be a PolarSampleLayout, got {type(value).__name__}"
        )


# ======================================================================================
# Index-table plots
# ======================================================================================


def plot_polar(
    values: np.ndarray,
    *,
    title: str = "",
    magnitude_cmap: str | None = None,
    ax: tuple[Axes, Axes] | None = None,
) -> tuple[Axes, Axes]:
    """Plot a polar array as a (magnitude, phase) pair of index-table images.

    :param values: A single sample ``(radial, angular)``, real or complex.
    :type values: np.ndarray
    :param title: What both panel titles start with.
    :type title: str
    :param magnitude_cmap: The magnitude panel's colormap, or ``None`` for
        ``matplotlib``'s default. The phase panel always uses the cyclic
        ``"twilight"``.
    :type magnitude_cmap: str | None
    :param ax: The ``(magnitude_ax, phase_ax)`` pair to render onto, or ``None`` to
        create both.
    :type ax: tuple[Axes, Axes] | None
    :returns: The ``(magnitude_ax, phase_ax)`` pair used.
    :rtype: tuple[Axes, Axes]
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is not a single sample.

    """
    NumpyValidator.type_is_ndarray(value=values)
    NumpyValidator.value_has_ndim_in(value=values, ndims=(POLAR_SAMPLE_NDIM,))
    if ax is None:
        _, (magnitude_ax, phase_ax) = plt.subplots(
            nrows=1, ncols=_PANEL_COUNT, figsize=(8, 4)
        )
    else:
        # Validated as a pair before unpacking, so a wrong length is a TypeError.
        if not (isinstance(ax, tuple) and len(ax) == _PANEL_COUNT):
            if isinstance(ax, tuple):
                raise TypeError(
                    f"ax must be a tuple of two Axes, got a tuple of length {len(ax)}"
                )
            raise TypeError(f"ax must be a tuple of two Axes, got {type(ax).__name__}")
        magnitude_ax, phase_ax = ax
        MatplotlibValidator.type_is_axes(value=magnitude_ax)
        MatplotlibValidator.type_is_axes(value=phase_ax)
    magnitude = np.abs(values)
    magnitude_ax.imshow(
        magnitude,
        aspect="auto",
        origin="lower",
        cmap=magnitude_cmap,
        norm=PowerNorm(gamma=_MAGNITUDE_GAMMA, vmin=0.0, vmax=magnitude.max()),
    )
    magnitude_ax.set_xlabel("angular index")
    magnitude_ax.set_ylabel("radial index")
    magnitude_ax.set_title(f"{title} magnitude".strip())
    phase_ax.imshow(
        np.angle(values),
        aspect="auto",
        origin="lower",
        cmap="twilight",
        vmin=_PHASE_VMIN,
        vmax=_PHASE_VMAX,
    )
    phase_ax.set_xlabel("angular index")
    phase_ax.set_ylabel("radial index")
    phase_ax.set_title(f"{title} phase".strip())
    return magnitude_ax, phase_ax


# ======================================================================================
# Cartesian rendering, for display only
# ======================================================================================


def _cartesian_points(layout: PolarSampleLayout) -> np.ndarray:
    """Convert a layout's polar sample points to Cartesian ``(x, y)`` coordinates.

    The layout's angles follow ``pypft.geometry``'s image-coordinate convention --
    increasing angle rotates toward increasing row (downward on screen). Since
    ``imshow``'s ``origin="lower"`` expects ``y`` to increase upward, ``sin(angle)``
    is negated here, or a rendered image comes out upside down; see
    ``DESIGN_NOTES.md``, "Visualization: ``render_cartesian``'s ``grid.theta`` must
    be negated."

    :param layout: The layout whose sample points to convert.
    :type layout: pypft.methods.PolarSampleLayout
    :returns: An ``(n_radial * n_angular, 2)`` array of ``(x, y)`` points, in the
        C order of a ``(radial, angular)`` array.
    :rtype: np.ndarray

    """
    x = layout.radii * np.cos(layout.angles)[np.newaxis, :]
    y = -layout.radii * np.sin(layout.angles)[np.newaxis, :]
    return np.column_stack((x.ravel(), y.ravel()))


def render_cartesian(
    values: np.ndarray,
    *,
    layout: PolarSampleLayout,
    height: int,
    width: int,
    title: str = "",
    cmap: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Interpolate a physical-angle polar array onto a Cartesian grid, for display.

    The magnitude of ``values[k, i]`` is placed at ``layout.radii[k, i]``,
    ``layout.angles[i]`` and interpolated linearly onto a ``height`` by ``width``
    pixel grid spanning the layout's largest radius. **The output must never be fed
    back into a transform**: interpolating onto a Cartesian grid and back does not
    reproduce the original samples.

    :param values: A single sample ``(radial, angular)`` whose angular axis is a
        physical angle.
    :type values: np.ndarray
    :param layout: Where each sample of ``values`` sits.
    :type layout: pypft.methods.PolarSampleLayout
    :param height: The rendered image's height, in pixels.
    :type height: int
    :param width: The rendered image's width, in pixels.
    :type width: int
    :param title: The panel title, followed by "(Cartesian, interpolated)".
    :type title: str
    :param cmap: The colormap, or ``None`` for ``matplotlib``'s default.
    :type cmap: str | None
    :param ax: The ``Axes`` to render onto, or ``None`` to create one.
    :type ax: Axes | None
    :returns: ``ax``, with the interpolated Cartesian magnitude image drawn onto it.
    :rtype: Axes
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is not a single sample, its shape does not
        match ``layout``, or ``height``/``width`` is not positive.

    """
    NumpyValidator.type_is_ndarray(value=values)
    NumpyValidator.value_has_ndim_in(value=values, ndims=(POLAR_SAMPLE_NDIM,))
    _type_is_layout(value=layout)
    NumpyValidator.value1_shape_matches_value2(value1=values, value2=layout.radii)
    IntValidator.type_is_int(value=height)
    IntValidator.value_is_positive(value=height)
    IntValidator.type_is_int(value=width)
    IntValidator.value_is_positive(value=width)
    if ax is None:
        ax = _new_axes()
    else:
        MatplotlibValidator.type_is_axes(value=ax)

    points = _cartesian_points(layout=layout)
    magnitude = np.abs(values).ravel()
    extent = float(np.max(a=layout.radii))
    xi = np.linspace(-extent, extent, width)
    yi = np.linspace(-extent, extent, height)
    grid_x, grid_y = np.meshgrid(xi, yi)
    cartesian = griddata(points, magnitude, (grid_x, grid_y), method="linear")

    ax.imshow(
        cartesian,
        extent=(-extent, extent, -extent, extent),
        origin="lower",
        cmap=cmap,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title} (Cartesian, interpolated)".strip())
    return ax
